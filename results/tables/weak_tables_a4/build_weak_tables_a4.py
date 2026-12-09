"""A4 (RUNS_TODO.md): rebuild the weak-supervision tables from the exact-parser, P58-fixed weak runs.

Inputs (read-only): runs/<ds>_<s>_silver_fewshot_exact (90 runs, jobs 24342601, 24353171-24353229,
24372806, 24372808), runs/<ds>_<s>_static (Oracle), logs/weak_exact_<ds>_seed<s>_*.log,
data/silver_labels/*_qwen3.5-9B_fewshot_exactparse.csv, kdd_paper/main.tex.
Writes only into this folder and refuses to overwrite an existing output file.

Outputs
  run_validation.csv          per seed: P58 checks (target written = proxy class-0 = silver disagreements),
                              pool match rate, base model identical to Oracle, signal precision/recall,
                              true-error and disagreement share of each selector's picks (exact-text match).
  accuracy_per_seed.csv       weak and Oracle accuracy per seed/method.
  weak_accuracy_table.csv/.tex  tab:detailed_weak_supervision: mean +/- SD over 15 seeds; bold = best;
                              dagger = paired t-test vs best not significant after Holm within the row
                              (same procedure as the paper caption). HL, EL2N use gold labels for their
                              scores (P59a) and are marked as gold controls; CoreSet is not run by this
                              pipeline (--).
  weak_label_quality.csv/.tex  tab:weak_label_quality from the exact-parse files (+ unparsed counts).
  weak_disagreement.csv       per dataset: base error, flagged share, precision, recall; enrichment as
                              RATIO OF MEANS (mean precision / mean base error; caption convention) and,
                              for reference, the mean of per-seed ratios.
  pick_true_error_share.csv   per dataset x selector: share of picks that are true base errors / disagreements.
  weak_comparisons.csv        WITHIN-RUN ONLY (user decision 2026-11-23): H_bound, S_bound, S_mass minus LC in
                              the weak runs, 6 datasets (18 tests). Standard TOST (Delta = 1 pp; p = max of the
                              two one-sided p, i.e. the 90% CI rule; user decision 2026-11-23). Holm over the 18
                              tests, applied to the t-test p and the TOST p separately. No weak-vs-Oracle accuracy
                              contrasts: budgets differ between the two (budget = number of S_bound exemplars).
  concept_overlap.csv         per seed: top-5 concepts (0_feature_reliability.csv, |Spearman rho|, as in
                              src/statistics/permutation_test_lift.py) weak vs Oracle, Jaccard, and pool lift
                              (90th pct slice, TRUE base errors) of each top-5 set. NOT the held-out (test)
                              lift: that needs test-set NLI scores for the weak-run concepts (separate step).
  paper_vs_new_accuracy.csv, paper_vs_new_label_quality.csv
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
DS = ["ade_corpus", "amazon", "imdb", "agnews", "tweet_eval", "civil_comments"]  # paper row order
DS_LABEL = {"ade_corpus": "ADE Corpus", "amazon": "Amazon Polarity", "imdb": "IMDB Reviews",
            "agnews": "AG News", "tweet_eval": "Tweet Eval", "civil_comments": "Civil Comments"}
METHODS = ["baseline_no_aug", "random", "coreset", "hl", "cw", "el2n", "lc", "mix50_random_lc",
           "det_basic_shap", "deterministic", "mix50"]
COL = {"baseline_no_aug": "Seed", "random": "Random", "coreset": "CoreSet", "hl": "High Loss",
       "cw": "Conf Wrong", "el2n": "EL2N", "lc": "Least Conf", "mix50_random_lc": "Random+LC",
       "det_basic_shap": "S_mass", "deterministic": "S_bound", "mix50": "H_bound"}
GOLD_CONTROLS = {"hl", "el2n"}  # P59a: scored with gold labels even in weak runs
PICK_METHODS = ["deterministic", "mix50", "det_basic_shap", "cw", "lc", "random"]
SILVER = {"ade_corpus": "ade_corpus_train", "agnews": "agnews_train", "amazon": "amazon_polarity_50k_train",
          "civil_comments": "civil_comments_train", "imdb": "imdb_train", "tweet_eval": "tweet_eval_train"}
SEEDS = range(1, 16)
TOP_K, PCT = 5, 90
written = []


def save(df_or_text, name):
    p = OUT / name
    if p.exists():
        raise SystemExit(f"refusing to overwrite {p}")
    if isinstance(df_or_text, pd.DataFrame):
        df_or_text.to_csv(p, index=False)
    else:
        p.write_text(df_or_text)
    written.append(name)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    out, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, p[i] * (len(p) - rank)))
        out[i] = run
    return out


def paired(d, delta=1.0):
    d = np.asarray(d, float)
    n, m = len(d), d.mean()
    se = d.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.975, n - 1) * se
    tost = max(1 - stats.t.cdf((m + delta) / se, n - 1), stats.t.cdf((m - delta) / se, n - 1))  # standard TOST
    return m, m - h, m + h, stats.ttest_1samp(d, 0).pvalue, tost


def top_concepts(run):
    fr = pd.read_csv(run / "clusters/results/0_feature_reliability.csv")
    fr = fr.assign(a=fr.error_correlation_rho.abs()).sort_values("a", ascending=False).head(TOP_K)
    return list(zip(fr.feature, np.where(fr.error_correlation_rho > 0, "high", "low")))


def pool_lift(df, err, concepts):
    """Mean lift of the concepts' 90th-pct slices on TRUE base errors (permutation_test_lift.py logic)."""
    lifts = []
    for f, direction in concepts:
        if f not in df.columns:
            continue
        v = df[f]
        thr = np.nanpercentile(v.dropna(), PCT if direction == "high" else 100 - PCT)
        mask = (v >= thr) if direction == "high" else (v <= thr)
        if mask.sum() and err.mean():
            lifts.append(err[mask.to_numpy()].mean() / err.mean())
    return (np.mean(lifts) if lifts else np.nan), len(lifts)


# ---------------------------------------------------------------- load accuracies + validate runs
acc, val, picks, cov = {}, [], [], []
for ds in DS:
    for s in SEEDS:
        wdir, odir = ROOT / f"runs/{ds}_{s}_silver_fewshot_exact", ROOT / f"runs/{ds}_{s}_static"
        ws = pd.read_csv(wdir / "aug_baselines_summary.csv").set_index("tag")["acc"]
        os_ = pd.read_csv(odir / "aug_baselines_summary.csv").set_index("tag")["acc"]
        for m in METHODS:
            if m in ws.index:
                acc[("weak", ds, s, m)] = 100 * ws[m]
            if m in os_.index:
                acc[("oracle", ds, s, m)] = 100 * os_[m]

        logs = sorted((ROOT / "logs").glob(f"weak_exact_{ds}_seed{s}_*.log"), key=lambda p: p.stat().st_mtime)
        log = logs[-1].read_text(errors="replace")
        w = re.search(r"Silver target written to \d+ cluster file\(s\): (\d+) disagreements", log)
        cc = re.search(r"Class counts: \{1: (\d+), 0: (\d+)\}", log)
        mr = re.search(r"Pool texts found in silver labels: ([0-9.]+)%", log)

        wp = pd.read_csv(wdir / "pool_predictions.csv", usecols=["text", "pred", "prob_pos", "label", "performance"])
        op = pd.read_csv(odir / "pool_predictions.csv", usecols=["pred", "prob_pos"])
        err = (wp.pred != wp.label).to_numpy()
        flag = (wp.performance == 0).to_numpy()
        cl = pd.read_csv(wdir / "clusters/0_data.csv")
        val.append({"dataset": ds, "seed": s, "log": logs[-1].name,
                    "summary_mtime": pd.Timestamp((wdir / "aug_baselines_summary.csv").stat().st_mtime, unit="s").strftime("%Y-%m-%d %H:%M"),
                    "pool_match_pct": float(mr.group(1)) if mr else np.nan,
                    "target_written": int(w.group(1)) if w else np.nan,
                    "proxy_class0": int(cc.group(2)) if cc else np.nan,
                    "pool_disagreements": int(flag.sum()),
                    "cluster_rows_eq_pool": len(cl) == len(wp),
                    "cluster_disagreements": int((cl.performance == 0).sum()),
                    "gold_errors": int(err.sum()),
                    "same_base_model_as_oracle": bool(len(wp) == len(op) and np.allclose(wp.prob_pos, op.prob_pos, atol=1e-6)),
                    "target_equals_gold_share": float((flag == err).mean()),
                    "pool_n": len(wp), "base_error": err.mean(), "flagged": flag.mean(),
                    "precision": err[flag].mean(), "recall": flag[err].mean()})

        # picks: exact-text match (clean_key collides on near-duplicate texts, P59b)
        e_map, d_map = dict(zip(wp.text, err)), dict(zip(wp.text, flag))
        # texts occurring more than once in the pool with different error/disagreement values: a pick there is ambiguous
        g = pd.DataFrame({"text": wp.text, "e": err, "d": flag}).groupby("text").nunique()
        ambiguous = set(g.index[(g.e > 1) | (g.d > 1)])
        for m in PICK_METHODS:
            f = wdir / f"selected_samples_{m}.csv"
            if not f.exists():
                continue
            t = pd.read_csv(f, usecols=["text"]).text
            e, d = t.map(e_map), t.map(d_map)
            picks.append({"dataset": ds, "seed": s, "method": m, "n": len(t), "unmatched": int(e.isna().sum()),
                          "ambiguous": int(t.isin(ambiguous).sum()),
                          "true_error_pct": 100 * e.dropna().astype(float).mean(),
                          "disagreement_pct": 100 * d.dropna().astype(float).mean()})

        # concept overlap weak vs Oracle; lifts on true errors in the weak dir's 0_data.csv (same pool, same NLI columns)
        cw_, co = top_concepts(wdir), top_concepts(odir)
        sw, so = {f for f, _ in cw_}, {f for f, _ in co}
        cerr = (cl.pred != cl.label).to_numpy().astype(float)
        lw, nw = pool_lift(cl, cerr, cw_)
        lo, no = pool_lift(cl, cerr, co)
        cov.append({"dataset": ds, "seed": s, "jaccard_top5": len(sw & so) / len(sw | so), "shared": len(sw & so),
                    "pool_lift_weak_top5": lw, "pool_lift_oracle_top5": lo, "n_concepts_weak": nw, "n_concepts_oracle": no,
                    "weak_top5": " | ".join(sorted(sw)), "oracle_top5": " | ".join(sorted(so))})

val = pd.DataFrame(val)
val["p58_ok"] = ((val.target_written == val.pool_disagreements) & (val.proxy_class0 == val.pool_disagreements)
                 & (val.cluster_disagreements == val.pool_disagreements) & val.cluster_rows_eq_pool)
assert val.p58_ok.all(), val[~val.p58_ok].to_string()
assert val.same_base_model_as_oracle.all(), "base model differs between weak and Oracle runs"
assert (val.target_equals_gold_share < 1).all(), "a weak run uses the gold error target"
# budget: number of S_bound exemplars; LC and H_bound use the same budget within a run (Codex review 2026-11-22)
_n = pd.DataFrame(picks).pivot_table(index=["dataset", "seed"], columns="method", values="n").reset_index()
val = val.merge(_n[["dataset", "seed", "deterministic", "lc", "mix50", "det_basic_shap"]].rename(columns={
    "deterministic": "budget_sbound", "lc": "n_lc", "mix50": "n_hbound", "det_basic_shap": "n_smass"}), on=["dataset", "seed"])
assert ((val.n_lc == val.budget_sbound) & (val.n_hbound == val.budget_sbound)).all(), "LC/H_bound budget != S_bound count"
assert len(val) == 90, "a run was dropped by the budget merge"  # Codex review v2
save(val, "run_validation.csv")

picks = pd.DataFrame(picks)
assert (picks.unmatched == 0).all(), "selected texts not found in the pool"
assert (picks.ambiguous == 0).all(), "a pick is a duplicated pool text with conflicting error/disagreement values"  # Codex review v2
assert (picks[picks.method == "deterministic"].disagreement_pct == 100).all(), "S_bound picked a non-disagreement"
pk = picks.groupby(["dataset", "method"])[["true_error_pct", "disagreement_pct"]].mean().reset_index()
pk = pk.merge(val.groupby("dataset").agg(pool_base_error_pct=("base_error", lambda x: 100 * x.mean()),
                                         signal_precision_pct=("precision", lambda x: 100 * x.mean())).reset_index(), on="dataset")
save(pk, "pick_true_error_share.csv")
save(pd.DataFrame(cov), "concept_overlap.csv")

per_seed = pd.DataFrame([{"setting": k[0], "dataset": k[1], "seed": k[2], "method": k[3], "acc": v} for k, v in acc.items()])
save(per_seed.sort_values(["setting", "dataset", "method", "seed"]), "accuracy_per_seed.csv")

# ---------------------------------------------------------------- table: tab:detailed_weak_supervision
rows = []
for ds in DS:
    vals = {m: pd.Series({s: acc[("weak", ds, s, m)] for s in SEEDS if ("weak", ds, s, m) in acc}) for m in METHODS}
    vals = {m: v for m, v in vals.items() if len(v)}
    means = {m: v.mean() for m, v in vals.items()}
    best = max(means, key=means.get)
    others = [m for m in vals if m != best]
    raw = []
    for m in others:
        common = vals[m].index.intersection(vals[best].index)
        raw.append(stats.ttest_rel(vals[m][common], vals[best][common]).pvalue if len(common) > 1 else 0.0)
    adj = dict(zip(others, holm(raw))) if others else {}
    raw = dict(zip(others, raw))
    for m in METHODS:
        base = {"dataset": ds, "method": m, "column": COL[m], "gold_control": m in GOLD_CONTROLS}
        if m not in vals:
            rows.append({**base, "mean": np.nan, "sd": np.nan, "n": 0, "best": False, "p_raw": np.nan,
                         "p_holm": np.nan, "dagger": False})
            continue
        rows.append({**base, "mean": vals[m].mean(), "sd": vals[m].std(ddof=1), "n": len(vals[m]), "best": m == best,
                     "p_raw": raw.get(m, np.nan), "p_holm": adj.get(m, np.nan),
                     "dagger": m != best and adj.get(m, 0) > 0.05})
tab = pd.DataFrame(rows)
assert (tab[tab.method != "coreset"].n == 15).all(), "a weak method is missing seeds"
save(tab, "weak_accuracy_table.csv")


def cell(r):
    if r.n == 0:
        return "--"
    c = f"{r['mean']:.1f} $\\pm$ {r.sd:.1f}"
    if r.best:
        return f"\\textbf{{{c}}}"
    return c + ("$^\\dagger$" if r.dagger else "")


tex = ["% A4 rebuild: exact-parser labels, P58-fixed weak runs (15 seeds). CoreSet not run (--).",
       "% Bold = numerically best per row; dagger = not significantly different from best",
       "% (paired t-test p > 0.05 after Holm-Bonferroni within the row), as in the paper's caption.",
       "% High Loss and EL2N score with gold labels (P59a): gold controls, not weak-supervision methods."]
for ds in DS:
    t = tab[tab.dataset == ds].set_index("method")
    tex.append(f"\\textbf{{{DS_LABEL[ds]}}} & " + " & ".join(cell(t.loc[m]) for m in METHODS) + " \\\\")
save("\n".join(tex) + "\n", "weak_accuracy_table.tex")

# ---------------------------------------------------------------- table: tab:weak_label_quality
lq = []
for ds in DS:
    f = ROOT / f"data/silver_labels/{SILVER[ds]}_qwen3.5-9B_fewshot_exactparse.csv"
    d = pd.read_csv(f, usecols=["label", "auditor_label"])
    y, a = d.label.astype(int).to_numpy(), pd.to_numeric(d.auditor_label, errors="coerce").fillna(-1).astype(int).to_numpy()
    parsed = a != -1
    assert set(np.unique(y)) <= {0, 1}, f"{ds}: labels are not binary"
    yp, ap = y[parsed], a[parsed]
    lq.append({"dataset": ds, "file": str(f.relative_to(ROOT)), "total": len(d), "unparsed_n": int((~parsed).sum()),
               "unparsed_pct": 100 * (~parsed).mean(),
               "agree_overall_pct": 100 * (a == y).mean(), "agree_parsed_pct": 100 * (ap == yp).mean(),
               "TN": int(((yp == 0) & (ap == 0)).sum()), "FP": int(((yp == 0) & (ap == 1)).sum()),
               "FN": int(((yp == 1) & (ap == 0)).sum()), "TP": int(((yp == 1) & (ap == 1)).sum()),
               "f1_class0_pct": 100 * f1_score(yp, ap, pos_label=0), "f1_class1_pct": 100 * f1_score(yp, ap, pos_label=1)})
lq = pd.DataFrame(lq)
lq = lq.merge(val.groupby("dataset").pool_match_pct.agg(["min", "max"]).add_prefix("pool_match_pct_").reset_index(), on="dataset")
save(lq, "weak_label_quality.csv")
save("\n".join(f"{DS_LABEL[r.dataset]} & {r.total:,} & {r.unparsed_pct:.1f}\\% & {r.agree_overall_pct:.1f}\\% & "
               f"{r.agree_parsed_pct:.1f}\\% & {r.TN:,} & {r.FP:,} & {r.FN:,} & {r.TP:,} & "
               f"{r.f1_class0_pct:.2f}\\% & {r.f1_class1_pct:.2f}\\% \\\\" for r in lq.itertuples()) + "\n",
     "weak_label_quality.tex")

# ---------------------------------------------------------------- disagreement signal
dg = val.groupby("dataset")[["base_error", "flagged", "precision", "recall"]].mean().reindex(DS)
dg["enrichment_ratio_of_means"] = dg.precision / dg.base_error
dg["enrichment_mean_of_ratios"] = (val.precision / val.base_error).groupby(val.dataset).mean().reindex(DS)
dg["true_errors_per_false_alarm"] = dg.precision / (1 - dg.precision)
save(dg.reset_index(), "weak_disagreement.csv")

# ---------------------------------------------------------------- comparisons (Holm within family)
cmp = []
for ds in DS:
    def series(setting, m):
        return pd.Series({s: acc[(setting, ds, s, m)] for s in SEEDS if (setting, ds, s, m) in acc})
    for a_ in ["mix50", "deterministic", "det_basic_shap"]:
        x, y = series("weak", a_), series("weak", "lc")
        c = x.index.intersection(y.index)
        m, lo, hi, p, tost = paired(x[c] - y[c])
        cmp.append({"dataset": ds, "comparison": f"weak: {COL[a_]} - LC", "n": len(c), "mean_pp": m,
                    "ci_lo": lo, "ci_hi": hi, "t_p": p, "tost_p": tost})
cmp = pd.DataFrame(cmp)
assert len(cmp) == 18 and (cmp.n == 15).all()
cmp["t_p_holm"] = holm(cmp.t_p)
cmp["tost_p_holm"] = holm(cmp.tost_p)
cmp["verdict_holm"] = np.select([cmp.t_p_holm < 0.05, cmp.tost_p_holm < 0.05], ["different", "equivalent (+/-1 pp)"],
                                "inconclusive")
save(cmp, "weak_comparisons.csv")

# ---------------------------------------------------------------- paper vs new
tex_src = (ROOT / "kdd_paper/main.tex").read_text()


def paper_rows(label):
    block = tex_src.split(f"\\label{{{label}}}", 1)[1].split("\\end{tabular}", 1)[0]
    return [l for l in block.splitlines() if "&" in l and not l.strip().startswith(("\\textbf{Dataset}", "&", "\\cmidrule"))]


pv = []
for line in paper_rows("tab:detailed_weak_supervision"):
    name = re.sub(r"\\textbf\{([^}]*)\}", r"\1", line.split("&")[0]).strip()
    ds = {v: k for k, v in DS_LABEL.items()}.get(name)
    if ds is None:
        continue
    for m, c in zip(METHODS, line.split("&")[1:]):
        mm = re.search(r"([0-9]+\.[0-9]+)\s*\$\\pm\$\s*([0-9]+\.[0-9]+)", c)
        new = tab[(tab.dataset == ds) & (tab.method == m)].iloc[0]
        pv.append({"dataset": ds, "column": COL[m], "paper_mean": float(mm.group(1)) if mm else np.nan,
                   "paper_sd": float(mm.group(2)) if mm else np.nan, "paper_bold": "textbf" in c,
                   "paper_dagger": "dagger" in c, "new_mean": round(new["mean"], 2), "new_sd": round(new.sd, 2),
                   "new_best": bool(new.best), "new_dagger": bool(new.dagger)})
save(pd.DataFrame(pv), "paper_vs_new_accuracy.csv")

ql = []
for line in paper_rows("tab:weak_label_quality"):
    parts = [p.strip().rstrip("\\").strip() for p in line.split("&")]
    ds = {v: k for k, v in DS_LABEL.items()}.get(parts[0])
    if ds is None:
        continue
    num = [float(re.search(r"[0-9][0-9,]*(?:\.[0-9]+)?", p).group(0).replace(",", "")) for p in parts[1:]]
    new = lq[lq.dataset == ds].iloc[0]
    for k, pvv in zip(["total", "unparsed_pct", "agree_overall_pct", "agree_parsed_pct", "TN", "FP", "FN", "TP",
                       "f1_class0_pct", "f1_class1_pct"], num):
        ql.append({"dataset": ds, "field": k, "paper": pvv, "new": round(float(new[k]), 2)})
save(pd.DataFrame(ql), "paper_vs_new_label_quality.csv")

print("wrote:", ", ".join(written))
