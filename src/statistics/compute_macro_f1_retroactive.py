"""
Retroactively compute Macro-F1 for all existing prediction files and update
aug_baselines_summary.csv in each run directory.

Uses multiprocessing across run directories (12 cores).

Usage:
    python src/statistics/compute_macro_f1_retroactive.py
    python src/statistics/compute_macro_f1_retroactive.py --pattern "runs/*_static/"
"""

import argparse
import glob
import os
import re
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from joblib import Parallel, delayed


def compute_f1_for_preds_file(preds_path: Path) -> Optional[Dict]:
    """Compute Macro-F1 from a single prediction CSV file."""
    try:
        df = pd.read_csv(preds_path)
        if "label" not in df.columns or "pred" not in df.columns:
            return None
        macro_f1 = float(f1_score(df["label"], df["pred"], average="macro"))
        return {"path": str(preds_path), "macro_f1": macro_f1}
    except Exception as e:
        print(f"  ERROR reading {preds_path}: {e}")
        return None


def process_run_dir(run_dir: Path) -> Dict:
    """Process one run directory: compute Macro-F1 for all preds files, update summary."""
    summary_path = run_dir / "aug_baselines_summary.csv"
    if not summary_path.exists():
        return {"run": run_dir.name, "status": "no_summary", "n_updated": 0}

    summary_df = pd.read_csv(summary_path)

    # Find all prediction files
    preds_files = sorted(run_dir.glob("preds_*.csv"))
    combined_path = run_dir / "test_predictions_combined.csv"
    if not preds_files and not combined_path.exists():
        return {"run": run_dir.name, "status": "no_preds", "n_updated": 0}

    # Build tag -> macro_f1 mapping
    tag_to_f1 = {}
    for pf in preds_files:
        result = compute_f1_for_preds_file(pf)
        if result is None:
            continue
        # Extract tag from filename: preds_aug_random.csv -> random, preds_baseline_no_aug.csv -> baseline_no_aug
        fname = pf.stem  # e.g. "preds_aug_random" or "preds_baseline_no_aug"
        if fname.startswith("preds_aug_"):
            tag = fname[len("preds_aug_"):]
        elif fname.startswith("preds_"):
            tag = fname[len("preds_"):]
        else:
            continue
        tag_to_f1[tag] = result["macro_f1"]

    # Load from combined file
    if combined_path.exists():
        try:
            combined_df = pd.read_csv(combined_path)
            pred_cols = [c for c in combined_df.columns if c.startswith("pred_")]
            label_col = "label" if "label" in combined_df.columns else combined_df.columns[1]
            for col in pred_cols:
                tag = col.replace("pred_", "")
                if tag in tag_to_f1:
                    continue
                macro_f1 = f1_score(combined_df[label_col], combined_df[col], average='macro')
                tag_to_f1[tag] = macro_f1
        except Exception:
            pass

    # Update summary DataFrame
    if "macro_f1" not in summary_df.columns:
        summary_df["macro_f1"] = np.nan

    n_updated = 0
    for idx, row in summary_df.iterrows():
        tag = row["tag"]
        if tag in tag_to_f1:
            summary_df.at[idx, "macro_f1"] = tag_to_f1[tag]
            n_updated += 1

    # Save updated summary
    summary_df.to_csv(summary_path, index=False)

    return {"run": run_dir.name, "status": "ok", "n_updated": n_updated,
            "n_tags": len(tag_to_f1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pattern", type=str, default="runs/*_static/",
                        help="Glob pattern for run directories")
    parser.add_argument("--n_jobs", type=int, default=12)
    args = parser.parse_args()

    run_dirs = sorted(
        [Path(p) for p in glob.glob(args.pattern) if Path(p).is_dir()]
    )
    if "*_static" in args.pattern:
        run_dirs = [d for d in run_dirs if d.name.split('_')[-2].isdigit()]
    print(f"Found {len(run_dirs)} run directories")

    results = Parallel(n_jobs=args.n_jobs, verbose=10)(
        delayed(process_run_dir)(d) for d in run_dirs
    )

    # Summary
    ok = [r for r in results if r["status"] == "ok"]
    skipped = [r for r in results if r["status"] != "ok"]
    total_updated = sum(r["n_updated"] for r in ok)

    print(f"\nDone: {len(ok)} runs updated, {len(skipped)} skipped")
    print(f"Total prediction files with Macro-F1: {total_updated}")

    if skipped:
        print("\nSkipped runs:")
        for r in skipped:
            print(f"  {r['run']}: {r['status']}")

    # Also produce a combined CSV for easy analysis
    all_rows = []
    for d in run_dirs:
        summary_path = d / "aug_baselines_summary.csv"
        if summary_path.exists():
            df = pd.read_csv(summary_path)
            df["run"] = d.name
            # Extract dataset name
            name = d.name
            m = re.match(r"(.+?)_\d+", name)
            df["dataset"] = m.group(1) if m else name
            all_rows.append(df[["run", "dataset", "tag", "acc", "roc_auc", "pr_auc", "macro_f1"]])

    if all_rows:
        combined = pd.concat(all_rows, ignore_index=True)
        out_path = Path("figures/macro_f1_all_runs.csv")
        os.makedirs("figures", exist_ok=True)
        combined.to_csv(out_path, index=False)
        print(f"\nCombined results saved to {out_path}")

        # Print per-dataset, per-method summary
        print("\n=== Macro-F1 Summary (mean ± std across seeds) ===")
        pivot = combined.groupby(["dataset", "tag"])["macro_f1"].agg(["mean", "std", "count"])
        pivot = pivot.reset_index()
        pivot["summary"] = pivot.apply(
            lambda r: f"{r['mean']:.4f} ± {r['std']:.4f} (n={int(r['count'])})", axis=1
        )
        for ds in sorted(pivot["dataset"].unique()):
            print(f"\n--- {ds} ---")
            ds_data = pivot[pivot["dataset"] == ds].sort_values("mean", ascending=False)
            for _, row in ds_data.iterrows():
                print(f"  {row['tag']:25s} {row['summary']}")


if __name__ == "__main__":
    main()
