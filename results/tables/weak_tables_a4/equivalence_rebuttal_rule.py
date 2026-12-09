"""Equivalence verdicts for the weak runs under the rule stated in the public rebuttal (R1 Q1):
equivalence iff the 95% paired CI lies within [-1, +1] pp (Schuirmann TOST, each one-sided test at 2.5%),
judged per dataset, no multiple-testing correction (as in tost/FILL_IN_VALUES.md).
User decision 2026-11-25: use this rule everywhere in the camera-ready.
Input: weak_comparisons.csv (A4 v2; ci_lo/ci_hi are 95% paired t CIs, t_p_holm = Holm over the 18 tests).
Output: equivalence_rebuttal_rule.csv (refuses to overwrite)."""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
out = HERE / "equivalence_rebuttal_rule.csv"
assert not out.exists(), f"{out} exists"
c = pd.read_csv(HERE / "weak_comparisons.csv")
c["equivalent_95ci"] = (c.ci_lo > -1) & (c.ci_hi < 1)
c["different_holm"] = c.t_p_holm < 0.05
c["different_uncorrected"] = c.t_p < 0.05
c = c[["dataset", "comparison", "n", "mean_pp", "ci_lo", "ci_hi", "t_p", "t_p_holm",
       "different_uncorrected", "different_holm", "equivalent_95ci"]]
c.to_csv(out, index=False)
print(c.round(3).to_string(index=False))
print(c.groupby("comparison")[["equivalent_95ci", "different_holm", "different_uncorrected"]].sum())
