"""C3: budget sensitivity at 15 seeds (R2 W4a) from runs/<ds>_<s>{_target500,,_target2000}_static/aug_baselines_summary.csv.
Mean accuracy (%) for LC, S_bound, H_bound at B = 500 / 1,000 / 2,000; bold = best budget per method and dataset."""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[3]; OUT = Path(__file__).resolve().parent
DS = [("ade_corpus", "ADE"), ("amazon", "Amazon"), ("imdb", "IMDB"), ("agnews", "AG News"), ("tweet_eval", "Tweet Eval"), ("civil_comments", "Civil Comments")]
M = [("lc", "LC"), ("deterministic", r"$\mathcal{S}_{bound}$"), ("mix50", r"$\mathcal{H}_{bound}$")]
SUF = [("_target500", 500), ("", 1000), ("_target2000", 2000)]
rows, recs = [], []
for ds, lab in DS:
    cells = []
    for tag, mlab in M:
        means = []
        for suf, b in SUF:
            v = []
            for s in range(1, 16):
                d = pd.read_csv(ROOT / f"runs/{ds}_{s}{suf}_static/aug_baselines_summary.csv").set_index("tag").acc
                v.append(100 * d[tag])
            means.append(sum(v) / len(v)); recs.append(dict(dataset=ds, method=tag, budget=b, n=len(v), mean=means[-1]))
        best = max(round(x, 1) for x in means)
        cells.append(" / ".join(f"\\textbf{{{x:.1f}}}" if round(x, 1) == best else f"{x:.1f}" for x in means))
    rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
pd.DataFrame(recs).to_csv(OUT / "c3_budget.csv", index=False)
tex = r"""\begin{table}[H]
\centering\scriptsize
% Source: runs/<ds>_<s>{_target500,,_target2000}_static/aug_baselines_summary.csv (15 seeds each); c3_budget.csv.
\caption{Accuracy (\%, mean over 15 seeds) at budgets $B$ = 500 / 1,000 / 2,000. Bold: best budget per method and dataset.}
\label{tab:budget_compact}
\begin{tabular}{@{}lccc@{}}
\toprule
Dataset & LC & $\mathcal{S}_{bound}$ & $\mathcal{H}_{bound}$ \\ \midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
(OUT / "c3_budget.tex").write_text(tex); print(tex)
