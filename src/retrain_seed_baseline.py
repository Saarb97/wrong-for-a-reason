"""Retrain seed baseline model and save as seed_model.pth.

This script retrains the seed-only baseline (no augmentation) from scratch
using the original train/val splits and saves the checkpoint separately
from best_model.pth (which gets overwritten by augmentation baselines).

Usage:
    python -u src/retrain_seed_baseline.py --exp_dir runs/ade_corpus_1_static
"""
import os
import sys
import json
import argparse
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils import set_all_seeds, ModelCfg
from adapters import REGISTRY as MODEL_REGISTRY


def retrain_seed(exp_dir: str):
    exp_dir = os.path.abspath(exp_dir)
    seed_model_path = os.path.join(exp_dir, "seed_model.pth")

    if os.path.exists(seed_model_path):
        print(f"seed_model.pth already exists at {seed_model_path}, skipping.")
        return

    # Load config
    config_path = os.path.join(exp_dir, "config_resolved.json")
    with open(config_path) as f:
        config = json.load(f)

    model_cfg_dict = config["model"]
    exp_cfg = config["exp"]
    data_cfg = config["data"]
    seed = exp_cfg["seed"]

    set_all_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load train/val splits
    train_df = pd.read_csv(os.path.join(exp_dir, exp_cfg["train_path"]))
    val_df = pd.read_csv(os.path.join(exp_dir, exp_cfg["val_path"]))
    text_col = data_cfg["text_col"]
    label_col = data_cfg["label_col"]

    print(f"Train: {len(train_df)}, Val: {len(val_df)}")

    # Build model config - save to seed_model.pth
    cfg = ModelCfg(
        adapter=model_cfg_dict["adapter"],
        name=model_cfg_dict["name"],
        ckpt_path=seed_model_path,
        freeze_encoder=model_cfg_dict.get("freeze_encoder", False),
        max_len=model_cfg_dict.get("max_len", 512),
        batch_size=model_cfg_dict.get("batch_size", 32),
        epochs=model_cfg_dict.get("epochs", 12),
        lr=model_cfg_dict.get("lr", 2e-5),
        early_patience=model_cfg_dict.get("early_patience", 4),
        seed=seed,
    )

    # Train from pretrained
    AdapterCls = MODEL_REGISTRY[cfg.adapter]
    adapter = AdapterCls(cfg, device)
    adapter.prepare()

    print(f"Training seed baseline (seed={seed})...")
    adapter.train(train_df, val_df, text_col, label_col)

    # Verify the checkpoint was saved
    if os.path.exists(seed_model_path):
        size_mb = os.path.getsize(seed_model_path) / 1e6
        print(f"Saved seed_model.pth ({size_mb:.1f} MB)")
    else:
        raise RuntimeError("seed_model.pth was not created!")

    # Quick sanity: predict on val to report error rate
    adapter.model.eval()
    out = adapter.predict(val_df, text_col, label_col)
    errors = (out["preds"] != val_df[label_col].values).sum()
    print(f"Seed baseline val error rate: {errors}/{len(val_df)} ({errors/len(val_df):.2%})")

    del adapter
    torch.cuda.empty_cache()
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", required=True)
    args = parser.parse_args()
    retrain_seed(args.exp_dir)
