"""Rows for tab:threshold_robustness from the 2026-11-28 rerun (same row order and format as the paper)."""
import math
from pathlib import Path
import pandas as pd
H = Path(__file__).resolve().parent
S = {pc: pd.read_csv(H / f"p{pc}" / "permutation_test_summary.csv").set_index("dataset") for pc in (75, 80, 90, 95)}
rows = []
for ds in ["Civil Comments", "ADE Corpus", "Tweet Eval", "Amazon", "AG News", "IMDB"]:
    lifts = [f"{S[pc].loc[ds, 'mean_lift']:.2f}" for pc in (75, 80, 90, 95)]
    ps = []
    for pc in (75, 80, 90, 95):
        p = S[pc].loc[ds, "aggregate_p_value"]
        ps.append(f"{p:.2f}" if p >= 0.01 else f"$<$\\!$10^{{-{math.floor(-math.log10(p))}}}$")
    rows.append(f"{ds} & " + " & ".join(lifts + ps) + " \\\\")
out = H / "threshold_robustness_rows.tex"
out.write_text("\n".join(rows) + "\n"); print(out.read_text())
