"""
Meta-model calibration analysis for the Oracle Error Predictor.
Extracts ROC-AUC, PR-AUC, Balanced Accuracy, and Brier score
from OOF predictions across all experiments.

Produces:
  - metamodel_calibration_table.csv  (per-run and aggregated metrics)
  - metamodel_pr_curves.pdf          (6-subplot PR curves per dataset)
"""

import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, balanced_accuracy_score, brier_score_loss,
    average_precision_score
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DATASETS = ["imdb", "ade_corpus", "amazon", "agnews", "tweet_eval", "civil_comments"]
DATASET_LABELS = {
    "imdb": "IMDB",
    "ade_corpus": "ADE Corpus",
    "amazon": "Amazon",
    "agnews": "AG News",
    "tweet_eval": "Tweet Eval",
    "civil_comments": "Civil Comments",
}


def classify_dataset(run_name: str) -> str:
    for ds in DATASETS:
        if run_name.startswith(ds):
            return ds
    return "other"


def is_static_run(run_name: str) -> bool:
    return run_name.endswith("_static")


def load_oof(oof_path: Path) -> pd.DataFrame:
    df = pd.read_csv(oof_path)
    # Columns: row_id, true, pred, cluster, p_0, p_1
    # Meta-model predicts success (1) = correct, failure (0) = error
    # So p_1 = P(success), p_0 = P(failure)
    return df


def compute_metrics(df: pd.DataFrame) -> Dict[str, float]:
    y_true = df["true"].values
    y_pred = df["pred"].values
    p_success = df["p_1"].values  # probability of success (class 1)

    metrics = {}
    metrics["n_samples"] = len(df)
    metrics["n_errors"] = int((y_true == 0).sum())
    metrics["error_rate"] = float((y_true == 0).mean())

    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, p_success))
    except Exception:
        metrics["roc_auc"] = float("nan")

    try:
        metrics["pr_auc"] = float(average_precision_score(y_true, p_success))
    except Exception:
        metrics["pr_auc"] = float("nan")

    # PR-AUC for the failure class (predicting errors)
    try:
        y_failure = 1 - y_true  # 1 = failure
        p_failure = 1 - p_success
        metrics["pr_auc_failure"] = float(average_precision_score(y_failure, p_failure))
    except Exception:
        metrics["pr_auc_failure"] = float("nan")

    metrics["balanced_acc"] = float(balanced_accuracy_score(y_true, y_pred))

    # Brier score (lower is better)
    metrics["brier_score"] = float(brier_score_loss(y_true, p_success))

    return metrics


def get_pr_curve_data(df: pd.DataFrame):
    """Get precision-recall curve data for the failure class."""
    y_failure = 1 - df["true"].values
    p_failure = 1 - df["p_1"].values
    precision, recall, thresholds = precision_recall_curve(y_failure, p_failure)
    return precision, recall


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    runs_dir = Path(__file__).parent.parent.parent / "runs"
    if not runs_dir.exists():
        print(f"Runs directory not found: {runs_dir}")
        sys.exit(1)

    # Collect all static runs
    results = []
    pr_curves = {}  # dataset -> list of (precision, recall) tuples

    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        if not is_static_run(run_dir.name):
            continue

        ds = classify_dataset(run_dir.name)
        if ds == "other":
            continue

        # Structural filter: standard runs have the format {dataset_name}_{seed}_static
        parts = run_dir.name.split('_')
        if len(parts) >= 3 and parts[-1] == "static" and parts[-2].isdigit():
            expected_ds = "_".join(parts[:-2])
            if expected_ds != ds:
                continue
        else:
            continue

        oof_path = run_dir / "clusters" / "xgboost_files" / "oof_predictions.csv"
        if not oof_path.exists():
            continue

        try:
            df = load_oof(oof_path)
            metrics = compute_metrics(df)
            metrics["run"] = run_dir.name
            metrics["dataset"] = ds
            results.append(metrics)

            # Collect PR curve data
            if ds not in pr_curves:
                pr_curves[ds] = []
            prec, rec = get_pr_curve_data(df)
            pr_curves[ds].append((prec, rec))
        except Exception as e:
            print(f"Error processing {run_dir.name}: {e}")

    if not results:
        print("No results found.")
        sys.exit(1)

    df_results = pd.DataFrame(results)

    # Per-dataset aggregation
    agg = df_results.groupby("dataset").agg({
        "roc_auc": ["mean", "std", "count"],
        "pr_auc_failure": ["mean", "std"],
        "balanced_acc": ["mean", "std"],
        "brier_score": ["mean", "std"],
        "error_rate": ["mean"],
    }).round(4)

    print("\n=== Meta-Model Calibration Summary (Static Runs) ===\n")
    for ds in DATASETS:
        if ds not in df_results["dataset"].values:
            continue
        subset = df_results[df_results["dataset"] == ds]
        n = len(subset)
        label = DATASET_LABELS.get(ds, ds)
        print(f"\n{label} (N={n} runs):")
        print(f"  ROC-AUC:       {subset['roc_auc'].mean():.4f} ± {subset['roc_auc'].std():.4f}")
        print(f"  PR-AUC (fail): {subset['pr_auc_failure'].mean():.4f} ± {subset['pr_auc_failure'].std():.4f}")
        print(f"  Balanced Acc:  {subset['balanced_acc'].mean():.4f} ± {subset['balanced_acc'].std():.4f}")
        print(f"  Brier Score:   {subset['brier_score'].mean():.4f} ± {subset['brier_score'].std():.4f}")
        print(f"  Error Rate:    {subset['error_rate'].mean():.4f}")

    # Save detailed results
    out_dir = Path(__file__).parent.parent / "figures"
    out_dir.mkdir(exist_ok=True)

    df_results.to_csv(out_dir / "metamodel_calibration_table.csv", index=False)
    print(f"\nSaved detailed results to {out_dir / 'metamodel_calibration_table.csv'}")

    # Generate LaTeX-ready summary
    print("\n=== LaTeX Table ===\n")
    print(r"\begin{table}[h]")
    print(r"\centering\small")
    print(r"\caption{\textbf{Oracle Meta-Model Discrimination and Calibration.} Metrics computed on Out-of-Fold predictions across all static runs per dataset. ROC-AUC and PR-AUC (Failure) measure discrimination for predicting model errors; Balanced Accuracy uses fold-specific threshold moving; Brier Score measures calibration (lower is better).}")
    print(r"\label{tab:metamodel_calibration}")
    print(r"\begin{tabular}{@{}lcccc@{}}")
    print(r"\toprule")
    print(r"\textbf{Dataset} & \textbf{ROC-AUC} & \textbf{PR-AUC (Fail)} & \textbf{Bal. Acc.} & \textbf{Brier} \\ \midrule")
    for ds in DATASETS:
        if ds not in df_results["dataset"].values:
            continue
        subset = df_results[df_results["dataset"] == ds]
        label = DATASET_LABELS.get(ds, ds)
        roc = f"{subset['roc_auc'].mean():.3f} $\\pm$ {subset['roc_auc'].std():.3f}"
        prauc = f"{subset['pr_auc_failure'].mean():.3f} $\\pm$ {subset['pr_auc_failure'].std():.3f}"
        bacc = f"{subset['balanced_acc'].mean():.3f} $\\pm$ {subset['balanced_acc'].std():.3f}"
        brier = f"{subset['brier_score'].mean():.4f}"
        print(f"\\textbf{{{label}}} & {roc} & {prauc} & {bacc} & {brier} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")

    # Generate PR curves figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        axes = axes.flatten()

        for idx, ds in enumerate(DATASETS):
            ax = axes[idx]
            label = DATASET_LABELS.get(ds, ds)

            if ds in pr_curves and pr_curves[ds]:
                # Plot individual run curves in light color
                for prec, rec in pr_curves[ds]:
                    ax.plot(rec, prec, alpha=0.15, color="steelblue", linewidth=0.5)

                # Plot mean curve
                # Interpolate all curves to common recall grid
                recall_grid = np.linspace(0, 1, 200)
                prec_interp = []
                for prec, rec in pr_curves[ds]:
                    # Reverse for monotonic interpolation
                    prec_interp.append(np.interp(recall_grid, rec[::-1], prec[::-1]))
                mean_prec = np.mean(prec_interp, axis=0)
                ax.plot(recall_grid, mean_prec, color="steelblue", linewidth=2, label="Mean PR")

                # Baseline (error rate)
                subset = df_results[df_results["dataset"] == ds]
                err_rate = subset["error_rate"].mean()
                ax.axhline(y=err_rate, color="red", linestyle="--", alpha=0.5, label=f"Random ({err_rate:.2f})")

                ax.set_title(label, fontsize=12, fontweight="bold")
                ax.set_xlabel("Recall")
                ax.set_ylabel("Precision")
                ax.set_xlim([0, 1])
                ax.set_ylim([0, 1])
                ax.legend(fontsize=8, loc="upper right")
            else:
                ax.text(0.5, 0.5, f"{label}\n(no data)", ha="center", va="center")
                ax.set_title(label, fontsize=12)

        plt.suptitle("Meta-Model PR Curves (Failure Class, OOF Predictions)", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(out_dir / "metamodel_pr_curves.pdf", bbox_inches="tight", dpi=150)
        print(f"\nSaved PR curves to {out_dir / 'metamodel_pr_curves.pdf'}")
    except ImportError:
        print("matplotlib not available; skipping PR curve figure")


if __name__ == "__main__":
    main()
