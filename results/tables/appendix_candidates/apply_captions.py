"""Replace the draft \caption lines of the generated candidate tables with Codex's captions (codex_output.txt)
and write the Codex paragraph to c4_mapreduce.tex. Run after the make_*.py scripts."""
from pathlib import Path
H = Path(__file__).resolve().parent
t = (H / "codex_output.txt").read_text().split("NOTES:")[0]
blocks = {b.split("\n", 1)[0].strip(): b.split("\n", 1)[1].strip() for b in t.split("=== ")[1:]}
for name in ["c1_tost_ci", "c2_weak_compact", "c3_budget", "c5_concepts", "c6_chunk_case"]:
    f = H / f"{name}.tex"; lines = f.read_text().split("\n")
    i = [k for k, l in enumerate(lines) if l.startswith("\\caption{")]; assert len(i) == 1, name
    lines[i[0]] = blocks[name]; f.write_text("\n".join(lines))
(H / "c4_mapreduce.tex").write_text("% Source: static_llm_features/*_llm_features.csv; paper 3.1. Written by Codex.\n" + blocks["c4_mapreduce"] + "\n")
print("captions applied; c4 written")
