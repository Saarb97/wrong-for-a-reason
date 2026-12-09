"""Candidate tables for the proceedings appendix (not inserted into paper.tex; the user chooses).
Each table is written to candidates/<name>.tex as a complete table environment ([H], as the
camera-ready appendix requires). Sources are named in each caption comment and in README.md."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RB = ROOT / "docs/reviews/2nd_rebuttal"
ORDER = ["ADE", "Amazon", "IMDB", "AG News", "Tweet Eval", "Civil Comments"]

from decimal import Decimal, ROUND_HALF_UP
def half_up(x, nd=1):
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))

def cell(d, lo, hi):
    return f"${d:+.2f}$ & $[{lo:+.2f}, {hi:+.2f}]$"

def verdict(lo, hi):
    eq = lo > -1 and hi < 1
    diff = lo > 0 or hi < 0
    if eq and diff: return "Eq.$^*$"
    return "Eq." if eq else ("Worse" if hi < 0 else ("Better" if lo > 0 else "Inc."))

# ---- C1: paired CIs + TOST, Oracle (rebuttal rule) ----
t = pd.read_csv(RB / "tost/coordinator_tost_FINAL.csv")
def get(bb, m, ds):
    r = t[(t.backbone == bb) & (t.method == m) & (t.dataset == ds)].iloc[0]
    return r.d_bar_pp, r.ci95_lo, r.ci95_hi
rows = []
for ds in ORDER:
    parts = []
    for bb, m in [("DistilRoBERTa", "H_bound"), ("DistilRoBERTa", "S_bound"), ("ModernBERT", "H_bound")]:
        d, lo, hi = get(bb, m, ds)
        parts.append(cell(d, lo, hi) + " & " + verdict(lo, hi))
    rows.append(f"{ds} & " + " & ".join(parts) + " \\\\")
c1 = r"""\begin{table*}[H]
\centering\small
% Source: results/tables/tost/coordinator_tost_FINAL.csv (= tost/FILL_IN_VALUES.md, the rebuttal's values).
\caption{Paired differences to LC (pp, 15 seeds) with 95\% confidence intervals. Equivalence (Eq.) follows the TOST rule of \citet{schuirmann1987}: the 95\% paired CI lies within $\pm$1 pp, judged per dataset. Worse = CI below zero; Inc. = inconclusive.}
\label{tab:tost_ci}
\begin{tabular}{@{}lccccccccc@{}}
\toprule
 & \multicolumn{3}{c}{DistilRoBERTa $\mathcal{H}_{bound}$} & \multicolumn{3}{c}{DistilRoBERTa $\mathcal{S}_{bound}$} & \multicolumn{3}{c}{ModernBERT $\mathcal{H}_{bound}$} \\
\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10}
Dataset & $\Delta$ & 95\% CI & & $\Delta$ & 95\% CI & & $\Delta$ & 95\% CI & \\ \midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
(OUT / "c1_tost_ci.tex").write_text(c1)

# ---- C2: compact weak supervision ----
A4 = RB / "weak_tables_a4"
q = pd.read_csv(A4 / "weak_label_quality.csv").set_index("dataset")
e = pd.read_csv(A4 / "equivalence_rebuttal_rule.csv")
dis = pd.read_csv(A4 / "weak_disagreement.csv").set_index("dataset")
KEY = {"ADE": "ade_corpus", "Amazon": "amazon", "IMDB": "imdb", "AG News": "agnews", "Tweet Eval": "tweet_eval", "Civil Comments": "civil_comments"}
rows = []
for ds in ORDER:
    k = KEY[ds]
    parts = [half_up(100 * q.loc[k, "unparsed_n"] / q.loc[k, "total"]), f"{q.loc[k,'agree_parsed_pct']:.1f}",
             f"{100*dis.loc[k,'precision']:.1f}", f"{dis.loc[k,'enrichment_ratio_of_means']:.1f}$\\times$"]
    for m in ["H_bound", "S_bound"]:
        r = e[(e.dataset == k) & (e.comparison == f"weak: {m} - LC")].iloc[0]
        parts.append(cell(r.mean_pp, r.ci_lo, r.ci_hi))
    rows.append(f"{ds} & " + " & ".join(parts) + " \\\\")
c2 = r"""\begin{table*}[H]
\centering\small
% Sources: weak_tables_a4/weak_label_quality.csv, weak_disagreement.csv, equivalence_rebuttal_rule.csv (A4 v2, 90 weak runs).
\caption{Weak supervision with Qwen3.5-9B labels (DistilRoBERTa, 15 seeds). Unparsed and parsed agreement (\%); precision = share of disagreements that are base errors (\%); enrichment = precision / base error rate. Right: method minus LC within the weak runs (pp) with 95\% paired CI.}
\label{tab:weak_compact}
\begin{tabular}{@{}lcccccccc@{}}
\toprule
Dataset & Unparsed & Parsed agr. & Precision & Enrichment & $\mathcal{H}_{bound}$ $\Delta$ & 95\% CI & $\mathcal{S}_{bound}$ $\Delta$ & 95\% CI \\ \midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
(OUT / "c2_weak_compact.tex").write_text(c2)
print(c1); print(c2)
