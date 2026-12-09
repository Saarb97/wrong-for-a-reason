"""Re-parse the stored weak (silver) labels with the fixed map_label (RUNS_TODO A1; TRACKER P55-P57).

Reads data/silver_labels/<name>_qwen3.5-9B_fewshot.csv, re-parses EVERY row's `auditor_raw` with the
exact rule (last complete <label> tag whose body is exactly a class), and writes
<name>_qwen3.5-9B_fewshot_exactparse.csv with the same columns. Non-string raw outputs count as
unparsed (-1). Never overwrites: refuses if an output file already exists. Run from the repo root (env2).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "experiments"))
from generate_silver_labels_hf import map_label  # noqa: E402

LABEL_DIR = Path("data/silver_labels")
FILES = {
    "ade_corpus": "ade_corpus_train",
    "imdb": "imdb_train",
    "amazon": "amazon_polarity_50k_train",
    "tweet_eval": "tweet_eval_train",
    "agnews": "agnews_train",
    "civil_comments": "civil_comments_train",
}


def main():
    outputs = {t: LABEL_DIR / f"{f}_qwen3.5-9B_fewshot_exactparse.csv" for t, f in FILES.items()}
    existing = [str(p) for p in outputs.values() if p.exists()]
    if existing:
        raise SystemExit(f"refusing to overwrite: {existing}")

    for dataset_type, name in FILES.items():
        df = pd.read_csv(LABEL_DIR / f"{name}_qwen3.5-9B_fewshot.csv")
        stored = pd.to_numeric(df["auditor_label"], errors="coerce").fillna(-1).astype(int)
        df["auditor_label"] = [
            map_label(raw, dataset_type, "fewshot") if isinstance(raw, str) else -1 for raw in df["auditor_raw"]
        ]
        gold = df["label"].astype(int)
        parsed = df["auditor_label"] != -1
        print(
            f"{dataset_type}: n={len(df)} unparsed {100 * (~parsed).mean():.2f}% "
            f"overall {100 * (df['auditor_label'] == gold).mean():.2f}% "
            f"parsed {100 * (df.loc[parsed, 'auditor_label'] == gold[parsed]).mean():.2f}% "
            f"| labels changed vs stored: {(df['auditor_label'] != stored).sum()}"
        )
        with open(outputs[dataset_type], "x") as fh:
            df.to_csv(fh, index=False)


if __name__ == "__main__":
    main()
