"""Held-out (test-set) lift of the weak-run concepts vs the Oracle-run concepts, all six datasets x 15 seeds.

Same definition as TRACKER P41/P53 ('paper' variant of src/analysis/heldout_slice_validation.py):
  top-5 LLM concepts of the run's clusters/results/0_feature_reliability.csv (LLM concepts only, ranked by
  |Spearman rho|), 90th-pct threshold and direction from the run's POOL scores, applied to test scores;
  lift = test error rate in slice / overall test error rate of the base model (TRUE errors); 1,000 permutations.
Base-model test predictions: runs/<ds>_<s>_static/baseline_test_predictions.csv (weak and Oracle share the base
model, verified in A4 run_validation.csv).
Test score sources (P53): ADE from fresh NLI (heldout_validation/fresh_nli/ade_corpus_test_fresh.csv, row-aligned);
others from the seed's runs/<ds>_<s>_static/test.csv column, falling back to the NLI cache.
The Oracle side must reproduce P53: ADE 1.39, AG 1.54, Amazon 1.46, Civil 2.94, IMDB 0.98, Tweet 0.91.
Writes heldout_lift_concepts.csv and heldout_lift_summary.csv here; refuses to overwrite.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src/analysis"))
from heldout_slice_validation import lift_and_perm, load_test_scores  # noqa: E402

DS = ["ade_corpus", "amazon", "imdb", "agnews", "tweet_eval", "civil_comments"]
HV = ROOT / "results/tables/heldout_validation"
rows = []
for ds in DS:
    llm = pd.read_csv(ROOT / f"static_llm_features/{ds}_llm_features.csv").iloc[:, 0].astype(str).tolist()
    tops = {}
    for s in range(1, 16):
        for tag, d in [("weak", f"{ds}_{s}_silver_fewshot_exact"), ("oracle", f"{ds}_{s}_static")]:
            run = ROOT / "runs" / d
            pool_cols = pd.read_csv(run / "clusters/0_data.csv", nrows=0).columns
            fr = pd.read_csv(run / "clusters/results/0_feature_reliability.csv")
            fr = fr[fr.feature.isin([f for f in llm if f in pool_cols])].assign(a=lambda x: x.error_correlation_rho.abs())
            tops[(s, tag)] = list(fr.sort_values("a", ascending=False).head(5)[["feature", "error_correlation_rho"]]
                                  .itertuples(index=False, name=None))
    feats = sorted({f for v in tops.values() for f, _ in v})
    fresh = pd.read_csv(HV / "fresh_nli/ade_corpus_test_fresh.csv").sort_values("test_row") if ds == "ade_corpus" else None
    test_texts = pd.read_csv(ROOT / f"runs/{ds}_1_static/test.csv", usecols=["text"]).text
    cache = load_test_scores(ds, feats, test_texts)
    for s in range(1, 16):
        base = ROOT / f"runs/{ds}_{s}_static"
        tp = pd.read_csv(base / "baseline_test_predictions.csv")
        te = (tp.pred != tp.label).to_numpy().astype(int)
        tcsv_cols = pd.read_csv(base / "test.csv", nrows=0).columns
        need = [f for f in feats if f in tcsv_cols and any(f == g for k, v in tops.items() if k[0] == s for g, _ in v)]
        tcsv = pd.read_csv(base / "test.csv", usecols=["text"] + need)
        assert len(tcsv) == len(tp) and (tcsv.text.fillna("").values == tp.text.fillna("").values).all()
        cache_al = cache.reindex(tp.text)
        rng = np.random.default_rng(s)
        for tag in ["weak", "oracle"]:
            run = ROOT / "runs" / (f"{ds}_{s}_silver_fewshot_exact" if tag == "weak" else f"{ds}_{s}_static")
            pool = pd.read_csv(run / "clusters/0_data.csv", usecols=["pred", "label"] + [f for f, _ in tops[(s, tag)]])
            pe = (pool.pred != pool.label).to_numpy().astype(int)
            for rank, (f, rho) in enumerate(tops[(s, tag)], 1):
                high = rho > 0
                pv = pool[f].to_numpy()
                thr = np.nanpercentile(pv, 90 if high else 10)
                if fresh is not None and f in fresh.columns:
                    assert len(fresh) == len(tp)
                    x, src = fresh[f].to_numpy(float), "fresh"
                elif f in tcsv.columns:
                    x, src = tcsv[f].to_numpy(float), "seed_test_csv"
                elif f in cache_al.columns:
                    x, src = cache_al[f].to_numpy(float), "nli_cache"
                else:
                    rows.append(dict(dataset=ds, seed=s, proxy=tag, rank=rank, feature=f, source="MISSING"))
                    continue
                ok = ~np.isnan(x)
                tm = (x >= thr) if high else (x <= thr)
                pr = lift_and_perm(pe, (pv >= thr) if high else (pv <= thr), rng)
                hr = lift_and_perm(te[ok], tm[ok], rng)
                rows.append(dict(dataset=ds, seed=s, proxy=tag, rank=rank, feature=f, direction="high" if high else "low",
                                 threshold=thr, source=src, test_coverage=ok.mean(), pool_lift=pr["lift"],
                                 test_lift=hr["lift"], test_p=hr["p"], test_n_slice=hr["n_slice"]))
    print(ds, "done", flush=True)

df = pd.DataFrame(rows)
seed_mean = df.groupby(["dataset", "proxy", "seed"]).test_lift.mean().unstack("proxy")
summ = []
for ds in DS:
    sm = seed_mean.loc[ds]
    d = sm.weak - sm.oracle
    n = d.notna().sum()
    se = d.std(ddof=1) / np.sqrt(n)
    from scipy import stats
    h = stats.t.ppf(0.975, n - 1) * se
    sub = df[df.dataset == ds]
    summ.append(dict(dataset=ds, oracle_test_lift=sm.oracle.mean(), oracle_seeds_gt1=int((sm.oracle > 1).sum()),
                     weak_test_lift=sm.weak.mean(), weak_seeds_gt1=int((sm.weak > 1).sum()),
                     weak_minus_oracle=d.mean(), ci_lo=d.mean() - h, ci_hi=d.mean() + h,
                     n_missing=int((sub.source == "MISSING").sum()),
                     sources=sub.source.value_counts().to_dict()))
summ = pd.DataFrame(summ)
for name, x in [("heldout_lift_concepts.csv", df), ("heldout_lift_summary.csv", summ)]:
    p = OUT / name
    if p.exists():
        raise SystemExit(f"refusing to overwrite {p}")
    x.to_csv(p, index=False)
print(summ.round(2).to_string())
