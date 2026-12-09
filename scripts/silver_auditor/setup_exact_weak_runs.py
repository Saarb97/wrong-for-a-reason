"""Create NEW weak-supervision run dirs for the camera-ready reruns (RUNS_TODO A2; TRACKER P58).

For each seed, copies only the inputs that `--resume_from cluster_xgb` needs from the existing
runs/<ds>_<s>_silver_fewshot dir into runs/<ds>_<s>_silver_fewshot_exact (splits, pool predictions,
baseline test predictions, cluster inputs; best_model.pth is written by retraining, not read). Proxy, selection and augmentation outputs
are NOT copied, so nothing stale survives. Writes configs/<ds>_<s>_silver_fewshot_exact.yaml with the new
out_dir. Refuses to overwrite. The source dirs are only read. Run from the repo root.

Usage: python scripts/silver_auditor/setup_exact_weak_runs.py <dataset> <seed> [<seed> ...]
"""
import shutil
import sys
from pathlib import Path

import yaml

INPUT_FILES = [
    "train.csv", "val.csv", "pool.csv", "test.csv", "pool_predictions.csv",
    "baseline_test_predictions.csv",
    "clusters/0_data.csv", "clusters/llm_features_per_cluster.csv", "clusters/pool_feature_extraction.csv",
]


def main():
    dataset, seeds = sys.argv[1], sys.argv[2:]
    for seed in seeds:
        src = Path(f"runs/{dataset}_{seed}_silver_fewshot")
        dst = Path(f"runs/{dataset}_{seed}_silver_fewshot_exact")
        src_cfg = Path(f"configs/{dataset}_{seed}_silver_fewshot.yaml")
        dst_cfg = Path(f"configs/{dataset}_{seed}_silver_fewshot_exact.yaml")
        if dst.exists() or dst_cfg.exists():
            raise SystemExit(f"refusing to overwrite {dst} / {dst_cfg}")
        if len(list((src / "clusters").glob("*_data.csv"))) != 1:
            raise SystemExit(f"{src}: expected exactly one cluster file (k=1)")
        missing = [f for f in INPUT_FILES if not (src / f).exists()]
        if missing:
            raise SystemExit(f"{src}: missing inputs {missing}")

        cfg = yaml.safe_load(src_cfg.read_text())
        assert cfg["exp"]["out_dir"] == str(src), cfg["exp"]["out_dir"]
        cfg["exp"]["out_dir"] = str(dst)

        (dst / "clusters").mkdir(parents=True)
        for f in INPUT_FILES:
            shutil.copy2(src / f, dst / f)
        with open(dst_cfg, "x") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
        print(f"created {dst} and {dst_cfg}")


if __name__ == "__main__":
    main()
