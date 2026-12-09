#!/usr/bin/env python3
"""
Aggregate results from adaptive iterative label-free AL experiments.

Produces:
1. CSV with per-round accuracy for all dataset/seed/method combos
2. Summary CSV with final accuracy (mean ± std across seeds)
3. Learning curve data ready for plotting

Usage:
    python src/baselines/aggregate_iterative_results.py
    python src/baselines/aggregate_iterative_results.py --output_dir figures/iterative_al
"""

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


DATASETS = ["ade_corpus", "imdb", "amazon", "agnews", "civil_comments", "tweet_eval"]
SEEDS = [1, 2, 3, 4, 5]
METHODS = ["pure_lc", "xgb_transfer", "knn", "lc_semantic",
           "lc_semantic_adaptive", "twostage_xgb_lc", "xgb_uncertainty",
           "proto2_boundary", "proto3_hybrid",
           "shap_knn_boundary", "shap_knn_hybrid"]


def discover_methods(runs_dir: Path) -> list:
    """Auto-discover all method directories that have results.json."""
    found = set(METHODS)
    for ds in DATASETS:
        for seed in SEEDS:
            al_dir = runs_dir / f"{ds}_{seed}_static" / "adaptive_iterative_al"
            if al_dir.exists():
                for d in al_dir.iterdir():
                    if d.is_dir() and (d / "results.json").exists():
                        found.add(d.name)
    return sorted(found)


def collect_results(runs_dir: Path) -> pd.DataFrame:
    """Collect all results.json into a single DataFrame."""
    rows = []
    all_methods = discover_methods(runs_dir)

    for ds in DATASETS:
        for seed in SEEDS:
            exp_dir = runs_dir / f"{ds}_{seed}_static"

            for method in all_methods:
                result_path = exp_dir / "adaptive_iterative_al" / method / "results.json"
                if not result_path.exists():
                    continue

                with open(result_path) as f:
                    data = json.load(f)

                ref_accs = data.get("reference_accuracies", {})

                for r in data["rounds"]:
                    rows.append({
                        "dataset": ds,
                        "seed": seed,
                        "method": method,
                        "round": r["round"],
                        "n_added": r["n_added_cumulative"],
                        "accuracy": r["accuracy"],
                        "batch_errors": r["batch_errors"],
                        "batch_precision": r["batch_precision"],
                        "val_error_rate": r.get("val_error_rate"),
                        "train_size": r["train_size"],
                        "ref_seed_acc": ref_accs.get("seed"),
                        "ref_oracle_lc_acc": ref_accs.get("oracle_lc"),
                        "ref_oracle_det_acc": ref_accs.get("oracle_det"),
                    })

    return pd.DataFrame(rows)


def compute_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean ± std across seeds for each dataset/method at each round."""
    summary = df.groupby(["dataset", "method", "round", "n_added"]).agg(
        acc_mean=("accuracy", "mean"),
        acc_std=("accuracy", "std"),
        acc_min=("accuracy", "min"),
        acc_max=("accuracy", "max"),
        n_seeds=("accuracy", "count"),
        batch_precision_mean=("batch_precision", "mean"),
        val_error_rate_mean=("val_error_rate", "mean"),
    ).reset_index()

    return summary


def compute_final_table(df: pd.DataFrame) -> pd.DataFrame:
    """Compute final-round table with paired t-tests."""
    max_round = df["round"].max()
    final = df[df["round"] == max_round].copy()

    rows = []
    for ds in DATASETS:
        ds_data = final[final["dataset"] == ds]
        if ds_data.empty:
            continue

        # Get reference accuracies (same across methods)
        ref_seed = ds_data["ref_seed_acc"].dropna().iloc[0] if "ref_seed_acc" in ds_data else None
        ref_lc = ds_data["ref_oracle_lc_acc"].dropna().iloc[0] if "ref_oracle_lc_acc" in ds_data else None

        # Collect per-method results
        method_accs = {}
        for method in ds_data["method"].unique():
            m_data = ds_data[ds_data["method"] == method]
            if len(m_data) < 2:
                continue
            method_accs[method] = m_data["accuracy"].values

        if not method_accs:
            continue

        # Find best method
        means = {m: np.mean(v) for m, v in method_accs.items()}
        best_method = max(means, key=means.get)
        best_accs = method_accs[best_method]

        for method, accs in method_accs.items():
            row = {
                "dataset": ds,
                "method": method,
                "acc_mean": np.mean(accs),
                "acc_std": np.std(accs),
                "n_seeds": len(accs),
                "is_best": method == best_method,
            }

            # Practical gain over seed
            if ref_seed is not None:
                row["gain_over_seed"] = np.mean(accs) - ref_seed

            # Transfer gap vs oracle LC
            if ref_lc is not None:
                row["gap_vs_oracle_lc"] = ref_lc - np.mean(accs)
                # % of oracle gain retained
                if ref_seed is not None and ref_lc > ref_seed:
                    oracle_gain = ref_lc - ref_seed
                    our_gain = np.mean(accs) - ref_seed
                    row["pct_oracle_retained"] = (our_gain / oracle_gain) * 100

            # Paired t-test vs best (if not best)
            if method != best_method and len(accs) == len(best_accs):
                t_stat, p_val = stats.ttest_rel(accs, best_accs)
                row["p_vs_best"] = p_val
            else:
                row["p_vs_best"] = None

            # Reference values
            row["ref_seed_acc"] = ref_seed
            row["ref_oracle_lc_acc"] = ref_lc

            rows.append(row)

    return pd.DataFrame(rows)


def print_status(runs_dir: Path):
    """Print completion status."""
    all_methods = discover_methods(runs_dir)
    total = 0
    done = 0
    missing = []

    for ds in DATASETS:
        for seed in SEEDS:
            for method in all_methods:
                total += 1
                result_path = (runs_dir / f"{ds}_{seed}_static" /
                              "adaptive_iterative_al" / method / "results.json")
                if result_path.exists():
                    done += 1
                else:
                    missing.append(f"{ds}_{seed}/{method}")

    print(f"Completion: {done}/{total} ({done/total:.0%})")
    if missing and len(missing) <= 20:
        print(f"Missing ({len(missing)}):")
        for m in missing:
            print(f"  {m}")
    elif missing:
        print(f"Missing: {len(missing)} jobs")


def main():
    parser = argparse.ArgumentParser(description="Aggregate iterative AL results")
    parser.add_argument("--runs_dir", type=str, default="runs",
                        help="Directory containing experiment runs")
    parser.add_argument("--output_dir", type=str, default="figures/iterative_al",
                        help="Output directory for CSVs")
    parser.add_argument("--status", action="store_true",
                        help="Only print completion status")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    output_dir = Path(args.output_dir)

    if args.status:
        print_status(runs_dir)
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect
    print("Collecting results...")
    df = collect_results(runs_dir)
    if df.empty:
        print("No results found!")
        print_status(runs_dir)
        return

    print(f"Found {len(df)} round entries across "
          f"{df['dataset'].nunique()} datasets, "
          f"{df['seed'].nunique()} seeds, "
          f"{df['method'].nunique()} methods")

    # Save raw data
    raw_path = output_dir / "iterative_al_raw.csv"
    df.to_csv(raw_path, index=False)
    print(f"Raw data: {raw_path}")

    # Summary (mean ± std per round)
    summary = compute_summary(df)
    summary_path = output_dir / "iterative_al_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Summary: {summary_path}")

    # Final table
    final = compute_final_table(df)
    final_path = output_dir / "iterative_al_final.csv"
    final.to_csv(final_path, index=False)
    print(f"Final table: {final_path}")

    # Print final table
    print(f"\n{'='*80}")
    print("FINAL ACCURACY (last round)")
    print(f"{'='*80}")
    print(f"{'Dataset':<18} | {'Method':<14} | {'Acc':>12} | {'Gain/Seed':>10} | "
          f"{'Gap/Oracle':>10} | {'% Retained':>10}")
    print("-" * 80)

    for ds in DATASETS:
        ds_rows = final[final["dataset"] == ds].sort_values("acc_mean", ascending=False)
        for _, row in ds_rows.iterrows():
            best_mark = "*" if row["is_best"] else " "
            acc_str = f"{row['acc_mean']:.4f}±{row['acc_std']:.4f}"
            gain_str = f"{row.get('gain_over_seed', 0):+.4f}" if pd.notna(row.get("gain_over_seed")) else "N/A"
            gap_str = f"{row.get('gap_vs_oracle_lc', 0):+.4f}" if pd.notna(row.get("gap_vs_oracle_lc")) else "N/A"
            pct_str = f"{row.get('pct_oracle_retained', 0):.0f}%" if pd.notna(row.get("pct_oracle_retained")) else "N/A"
            print(f"{ds:<18} | {best_mark}{row['method']:<13} | {acc_str:>12} | "
                  f"{gain_str:>10} | {gap_str:>10} | {pct_str:>10}")
        # Print reference line
        if len(ds_rows) > 0:
            ref = ds_rows.iloc[0]
            if pd.notna(ref.get("ref_seed_acc")) and pd.notna(ref.get("ref_oracle_lc_acc")):
                print(f"{'':>18} | {'(ref seed)':<14} | {ref['ref_seed_acc']:>12.4f} |")
                print(f"{'':>18} | {'(ref orc LC)':<14} | {ref['ref_oracle_lc_acc']:>12.4f} |")
        print("-" * 80)

    # Print status
    print()
    print_status(runs_dir)


if __name__ == "__main__":
    main()
