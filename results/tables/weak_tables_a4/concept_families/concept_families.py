"""Do weak-run concepts find a DIFFERENT error family, or LLM failures? (question from the user, 2026-11-22)

Per seed, on the pool (weak dir clusters/0_data.csv: same pool and NLI columns as the Oracle run):
  W = union of 90th-pct slices of the weak run's top-5 concepts, G = same for the Oracle run's top-5
  (selection as in src/statistics/permutation_test_lift.py). err = true base error, dis = LLM disagreement.
  - lift_W, lift_G:            error rate in slice / base error rate
  - novel = W \\ G:            share of pool, error lift there, share of all true errors only W covers
  - errors_covered:            share of true errors in W, in G, in W|G
  - false-alarm lift in W:     rate of (dis & ~err) in W / pool rate   (> 1 means W tracks LLM failures)
  - same for G as a reference.
Pool-level, in-sample for the Oracle concepts (they were selected on true errors in this pool).
Writes concept_families.csv and concept_families_summary.csv here; refuses to overwrite.
"""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
DS = ["ade_corpus", "amazon", "imdb", "agnews", "tweet_eval", "civil_comments"]


def top(run):
    fr = pd.read_csv(run / "clusters/results/0_feature_reliability.csv")
    fr = fr.assign(a=fr.error_correlation_rho.abs()).sort_values("a", ascending=False).head(5)
    return list(zip(fr.feature, fr.error_correlation_rho > 0))


def union_mask(df, concepts):
    m = np.zeros(len(df), bool)
    for f, high in concepts:
        if f in df.columns:
            v = df[f]
            thr = np.nanpercentile(v.dropna(), 90 if high else 10)
            m |= ((v >= thr) if high else (v <= thr)).to_numpy()
    return m


rows = []
for ds in DS:
    for s in range(1, 16):
        w, o = ROOT / f"runs/{ds}_{s}_silver_fewshot_exact", ROOT / f"runs/{ds}_{s}_static"
        cw, co = top(w), top(o)
        need = ["pred", "label", "performance"] + sorted({f for f, _ in cw + co})
        hdr = pd.read_csv(w / "clusters/0_data.csv", nrows=0).columns
        df = pd.read_csv(w / "clusters/0_data.csv", usecols=[c for c in need if c in hdr])
        err = (df.pred != df.label).to_numpy(); dis = (df.performance == 0).to_numpy(); fa = dis & ~err
        W, G = union_mask(df, cw), union_mask(df, co); N = W & ~G
        r = dict(dataset=ds, seed=s, base_error=err.mean(), share_W=W.mean(), share_G=G.mean(), share_novel=N.mean(),
                 lift_W=err[W].mean() / err.mean(), lift_G=err[G].mean() / err.mean(),
                 lift_novel=err[N].mean() / err.mean() if N.any() else np.nan,
                 errors_in_W=err[W].sum() / err.sum(), errors_in_G=err[G].sum() / err.sum(),
                 errors_in_union=err[W | G].sum() / err.sum(), errors_only_W=err[N].sum() / err.sum(),
                 fa_lift_W=fa[W].mean() / fa.mean(), fa_lift_G=fa[G].mean() / fa.mean(),
                 dis_precision_W=err[W & dis].mean() if (W & dis).any() else np.nan, dis_precision_pool=err[dis].mean())
        rows.append(r)
d = pd.DataFrame(rows)
for name, df_ in [("concept_families.csv", d), ("concept_families_summary.csv",
                  d.drop(columns="seed").groupby("dataset").mean().reindex(DS).reset_index())]:
    p = OUT / name
    if p.exists():
        raise SystemExit(f"refusing to overwrite {p}")
    df_.to_csv(p, index=False)
print(d.drop(columns="seed").groupby("dataset").mean().reindex(DS).round(2).T.to_string())
