"""Extract val features (NLP + NLI) without needing a model checkpoint.

Usage:
    python -u src/baselines/extract_val_features_only.py \
        --exp_dir runs/civil_comments_1_static
"""
import os
import sys
import json
import argparse
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import pandas as pd
from label_free_transfer import extract_val_features


def main(exp_dir: str):
    exp_dir = Path(exp_dir).resolve()

    # Load config
    with open(exp_dir / "config_resolved.json") as f:
        config = json.load(f)

    text_col = config["data"]["text_col"]
    val_path = exp_dir / config["exp"]["val_path"]
    val_df = pd.read_csv(val_path)
    print(f"Val set: {len(val_df)} samples")

    # LLM themes
    llm_themes_path = exp_dir / "clusters" / "llm_features_per_cluster.csv"
    if not llm_themes_path.exists():
        # Try static LLM features
        dataset_name = exp_dir.name.rsplit("_", 2)[0]  # e.g. civil_comments
        static_path = Path(f"static_llm_features/{dataset_name}_llm_features.csv")
        if static_path.exists():
            llm_themes_path = static_path
            print(f"Using static LLM features: {llm_themes_path}")
        else:
            raise FileNotFoundError(
                f"No LLM themes found at {llm_themes_path} or {static_path}"
            )

    # Output to label_free_transfer_shap subdir (where iterative script looks)
    out_dir = exp_dir / "label_free_transfer_shap"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "val_features.csv"

    if cache_path.exists():
        print(f"val_features.csv already exists at {cache_path}, skipping.")
        return

    val_features = extract_val_features(
        val_df, llm_themes_path, text_col, cache_path=cache_path
    )
    print(f"Saved {len(val_features)} rows x {len(val_features.columns)} cols to {cache_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", required=True)
    args = parser.parse_args()
    main(args.exp_dir)
