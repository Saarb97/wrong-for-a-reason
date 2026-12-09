"""C5: top concepts per dataset with held-out lift (Oracle proxy, DistilRoBERTa, 15 seeds).
Source: results/tables/weak_tables_a4/heldout_lift/heldout_lift_concepts.csv (proxy == 'oracle';
P41 'paper' variant, P53 score sources) and heldout_lift_summary.csv (dataset means).
Per dataset: mean held-out lift of the top-5 concepts and seeds with lift > 1; the two concepts most often in
the top 5 (number of seeds; mean held-out lift over those seeds)."""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[3]; OUT = Path(__file__).resolve().parent
H = ROOT / "results/tables/weak_tables_a4/heldout_lift"
c = pd.read_csv(H / "heldout_lift_concepts.csv"); c = c[c.proxy == "oracle"]
s = pd.read_csv(H / "heldout_lift_summary.csv").set_index("dataset")
DS = [("ade_corpus", "ADE"), ("amazon", "Amazon"), ("imdb", "IMDB"), ("agnews", "AG News"), ("tweet_eval", "Tweet Eval"), ("civil_comments", "Civil Comments")]
esc = lambda t: t.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("$", r"\$")
rows, recs = [], []
for ds, lab in DS:
    d = c[c.dataset == ds]
    g = d.groupby("feature").agg(seeds=("seed", "nunique"), lift=("test_lift", "mean")).sort_values(["seeds", "lift"], ascending=False)
    top = g.head(2)
    names = "; ".join(f"{esc(f)} ({int(r.seeds)}; {r.lift:.2f}$\\times$)" for f, r in top.iterrows())
    rows.append(f"{lab} & {s.loc[ds,'oracle_test_lift']:.2f}$\\times$ ({int(s.loc[ds,'oracle_seeds_gt1'])}/15) & {names} \\\\")
    for f, r in g.iterrows(): recs.append(dict(dataset=ds, feature=f, seeds=int(r.seeds), mean_test_lift=r.lift))
pd.DataFrame(recs).to_csv(OUT / "c5_concepts.csv", index=False)
tex = r"""\begin{table*}[H]
\centering\small
% Source: weak_tables_a4/heldout_lift/heldout_lift_concepts.csv + heldout_lift_summary.csv (Oracle proxy); c5_concepts.csv.
\caption{Held-out validation of the top-5 concepts (DistilRoBERTa, Oracle proxy, 15 seeds). Lift on the test set, with slice thresholds fixed on the pool; in brackets, seeds with lift $>1$. Right: the two concepts most often in the top 5 (seeds; mean held-out lift).}
\label{tab:concepts_heldout}
\begin{tabular}{@{}llp{0.62\textwidth}@{}}
\toprule
Dataset & Held-out lift & Most frequent top concepts \\ \midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
(OUT / "c5_concepts.tex").write_text(tex); print(tex)
