"""Rebuild Table 1 (DistilRoBERTa main results) from runs/*_static/aug_baselines_summary.csv,
optionally with the UHerding column (R3-1). Dagger rule from the paper's caption: not significantly
different from the row's best (paired t-test p > 0.05 after Holm-Bonferroni within the row).
Usage: python -I build_table1.py [--uherding]. Writes table1[_uherding].csv/.tex (refuses to overwrite)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
UH = "--uherding" in sys.argv
ROWS = [("ade_corpus", "ADE Corpus"), ("amazon", "Amazon Polarity"), ("imdb", "IMDB Reviews"), ("agnews", "AG News"),
        ("tweet_eval", "Tweet Eval"), ("civil_comments", "Civil Comments"), ("ag_mc", "AG News (4-class)")]
TAGS = ["baseline_no_aug", "random", "coreset", "hl", "cw", "el2n", "lc"] + (["uherding"] if UH else []) + \
       ["mix50_random_lc", "det_basic_shap", "deterministic", "mix50"]

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj

recs, tex = [], []
for ds, label in ROWS:
    acc = {}
    for s in range(1, 16):
        f = ROOT / f"runs/{ds}_{s}_static/aug_baselines_summary.csv"
        d = pd.read_csv(f).set_index("tag").acc
        acc[s] = {t: d.get(t, np.nan) for t in TAGS}
    a = pd.DataFrame(acc).T * 100                      # seeds x tags
    have = [t for t in TAGS if a[t].notna().all()]
    best = a[have].mean().idxmax()
    others = [t for t in have if t != best]
    p = [stats.ttest_rel(a[t], a[best]).pvalue for t in others]
    adj = dict(zip(others, holm(p)))
    cells = []
    for t in TAGS:
        if t not in have:
            cells.append("--"); recs.append(dict(dataset=ds, tag=t, n=int(a[t].notna().sum()))); continue
        m, sd = a[t].mean(), a[t].std(ddof=1)
        c = f"{m:.1f} $\\pm$ {sd:.1f}"
        if t == best or round(m, 1) == round(a[best].mean(), 1): c = f"\\textbf{{{c}}}"  # ties at displayed precision are bold, as in the paper
        elif adj[t] > 0.05: c += "$^\\dagger$"
        cells.append(c)
        recs.append(dict(dataset=ds, tag=t, n=15, mean=m, sd=sd, best=(t == best), p_holm_vs_best=adj.get(t, np.nan)))
    tex.append(f"\\textbf{{{label}}} & " + " & ".join(cells) + " \\\\")
name = "table1_uherding" if UH else "table1"
for ext, content in [("csv", None), ("tex", "\n".join(tex) + "\n")]:
    f = OUT / f"{name}.{ext}"
    assert not f.exists(), f"{f} exists"
    pd.DataFrame(recs).to_csv(f, index=False) if ext == "csv" else f.write_text(content)
print("\n".join(tex))
