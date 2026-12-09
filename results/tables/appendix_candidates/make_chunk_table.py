"""C6: ADE chunk case study (R5 Q1). Source: results/tables/chunk_variant/ade_corpus_summary.json
(jobs 21982460-63). Ranking: the pilot's 'recomputed' ranking (|Spearman rho| with base errors on the pool),
not the paper's proxy ranking (P44), so the held-out lifts are comparable across rows but not with Table tost_ci / 4.4."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; OUT = Path(__file__).resolve().parent
d = json.load(open(ROOT / "results/tables/chunk_variant/ade_corpus_summary.json"))
inv, var = d["inventory"], d["variants"]
rows = [r"Original (4 chunks) & 99 & -- & " + f"{var['original']['test_lift']:.2f}$\\times$ ({var['original']['seeds_test_lift_gt1']}/15) \\\\"]
for k, lab in [("rerun", "Re-run, same chunks"), ("shuffle", "Shuffled pool"), ("chunk30k", "4$\\times$ smaller chunks (13)")]:
    rows.append(f"{lab} & {inv[k]['n_concepts']} & {100*inv[k][f'orig_covered_by_{k}@0.6']:.0f}\\% & "
                f"{var[k]['test_lift']:.2f}$\\times$ ({var[k]['seeds_test_lift_gt1']}/15) \\\\")
tex = r"""\begin{table}[H]
\centering\scriptsize
% Source: results/tables/chunk_variant/ade_corpus_summary.json (jobs 21982460-63).
\caption{ADE chunking case study (original Map-Reduce instruction). Concepts in the inventory; share of original concepts with a close match (name cosine $\geq$ 0.6); held-out lift of the top-5 concepts (pilot ranking by error correlation on the pool; seeds with lift $>1$).}
\label{tab:chunk_case}
\begin{tabular}{@{}lccc@{}}
\toprule
Variant & Concepts & Close match & Held-out lift \\ \midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
(OUT / "c6_chunk_case.tex").write_text(tex); print(tex)
