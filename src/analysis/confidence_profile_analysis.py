#!/usr/bin/env python3
"""
Confidence Profile Analysis — Quantify the Hardness Trap.

Computes base-model confidence metrics on samples selected by each augmentation
method, providing evidence that det_basic_shap selects confidently-wrong samples
(the "Hardness Trap") while deterministic (Strategy II) avoids them.

Usage:
    python src/analysis/confidence_profile_analysis.py
"""

import sys
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import get_cpu_cores

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RUNS_DIR = PROJECT_ROOT / "runs"
FIGURES_DIR = PROJECT_ROOT / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

CORE_DATASETS = ["imdb", "ade_corpus", "amazon"]
METHODS = [
    "deterministic",
    "det_basic_shap",
    "lc",
    "cw",
    "hl",
    "el2n",
    "random",
    "mix50",
]
# Narrative order for violin plot: LC → Strat II → Pure SHAP → Conf Wrong → High Loss → EL2N → Random
VIOLIN_ORDER = ["lc", "deterministic", "det_basic_shap", "cw", "hl", "el2n", "random"]
METHOD_LABELS = {
    "deterministic": "Strategy II\n(SHAP+CW pen.)",
    "det_basic_shap": "Pure SHAP",
    "lc": "Least Conf.",
    "cw": "Conf. Wrong",
    "hl": "High Loss",
    "el2n": "EL2N",
    "random": "Random",
    "mix50": "Mix50",
}
DATASET_LABELS = {
    "imdb": "IMDB",
    "ade_corpus": "ADE",
    "amazon": "Amazon",
}

# Thresholds
CONF_WRONG_THRESHOLD = 0.9
NEAR_BOUNDARY_MARGIN = 0.1


# ---------------------------------------------------------------------------
# Per-run processing
# ---------------------------------------------------------------------------

def process_run(run_dir: Path) -> Optional[List[Dict]]:
    """Process a single run directory, returning one row per method."""
    pool_pred_path = run_dir / "pool_predictions.csv"
    if not pool_pred_path.exists():
        return None

    pool = pd.read_csv(pool_pred_path)
    if "prob_pos" not in pool.columns or "performance" not in pool.columns:
        return None

    # Parse dataset and seed from directory name like imdb_3_static
    name = run_dir.name  # e.g. imdb_3_static
    parts = name.replace("_static", "").rsplit("_", 1)
    if len(parts) != 2:
        return None
    dataset, seed_str = parts
    try:
        seed = int(seed_str)
    except ValueError:
        return None

    if dataset not in CORE_DATASETS:
        return None

    # Pre-compute pool confidence
    pool["confidence"] = pool["prob_pos"].clip(0, 1).apply(lambda p: max(p, 1 - p))
    pool["margin"] = (pool["prob_pos"] - 0.5).abs()

    rows = []
    for method in METHODS:
        sel_path = run_dir / f"selected_samples_{method}.csv"
        if not sel_path.exists():
            continue

        sel = pd.read_csv(sel_path)
        if "text" not in sel.columns:
            continue

        # Merge on text
        merged = sel[["text"]].merge(pool, on="text", how="inner")
        if len(merged) == 0:
            continue

        n_selected = len(merged)
        n_errors = int((merged["performance"] == 0).sum())
        conf = merged["confidence"]
        margin = merged["margin"]
        is_error = merged["performance"] == 0

        conf_wrong = ((is_error) & (conf > CONF_WRONG_THRESHOLD)).sum()
        near_boundary = (margin < NEAR_BOUNDARY_MARGIN).sum()

        rows.append({
            "dataset": dataset,
            "seed": seed,
            "method": method,
            "n_selected": n_selected,
            "n_errors": n_errors,
            "pct_errors": n_errors / n_selected if n_selected else np.nan,
            "mean_confidence": conf.mean(),
            "median_confidence": conf.median(),
            "std_confidence": conf.std(),
            "mean_margin": margin.mean(),
            "pct_conf_wrong": conf_wrong / n_selected if n_selected else np.nan,
            "pct_near_boundary": near_boundary / n_selected if n_selected else np.nan,
        })

    return rows if rows else None


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate(per_run: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-run results to mean ± std per dataset × method."""
    metrics = [
        "mean_confidence", "median_confidence", "mean_margin",
        "pct_errors", "pct_conf_wrong", "pct_near_boundary",
    ]
    agg_dict = {m: ["mean", "std", "count"] for m in metrics}
    summary = per_run.groupby(["dataset", "method"]).agg(agg_dict).reset_index()
    # Flatten multi-level columns
    summary.columns = [
        f"{a}_{b}" if b else a
        for a, b in summary.columns
    ]
    return summary


def make_paper_table(per_run: pd.DataFrame) -> pd.DataFrame:
    """Create a concise paper-ready table: method × metric (averaged across datasets)."""
    metrics = [
        "mean_confidence", "pct_conf_wrong", "pct_near_boundary", "pct_errors",
    ]
    rows = []
    for method in METHODS:
        mdf = per_run[per_run["method"] == method]
        if mdf.empty:
            continue
        row = {"Method": METHOD_LABELS.get(method, method).replace("\n", " ")}
        for m in metrics:
            vals = mdf[m]
            row[f"{m}_mean"] = vals.mean()
            row[f"{m}_std"] = vals.std()
        rows.append(row)

    table = pd.DataFrame(rows)
    # Rename for readability
    rename = {
        "mean_confidence_mean": "Avg Confidence",
        "mean_confidence_std": "Avg Conf. (std)",
        "pct_conf_wrong_mean": "% Conf. Wrong (>0.9)",
        "pct_conf_wrong_std": "% Conf. Wrong (std)",
        "pct_near_boundary_mean": "% Near Boundary (<0.1)",
        "pct_near_boundary_std": "% Near Bndry (std)",
        "pct_errors_mean": "% Errors",
        "pct_errors_std": "% Errors (std)",
    }
    table.rename(columns=rename, inplace=True)
    return table


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_confidently_wrong_bar(per_run: pd.DataFrame):
    """Bar chart: % confidently wrong by method, with error bars across seeds."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    palette = sns.color_palette("Set2", len(METHODS))
    method_colors = dict(zip(METHODS, palette))

    for ax, dataset in zip(axes, CORE_DATASETS):
        ddf = per_run[per_run["dataset"] == dataset]
        means, stds, colors, labels = [], [], [], []
        for method in METHODS:
            mdf = ddf[ddf["method"] == method]
            if mdf.empty:
                continue
            means.append(mdf["pct_conf_wrong"].mean() * 100)
            stds.append(mdf["pct_conf_wrong"].std() * 100)
            colors.append(method_colors[method])
            labels.append(METHOD_LABELS.get(method, method).replace("\n", " "))

        x = np.arange(len(labels))
        ax.bar(x, means, yerr=stds, color=colors, capsize=3, edgecolor="black",
               linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_title(DATASET_LABELS.get(dataset, dataset), fontsize=12)
        ax.set_ylabel("% Confidently Wrong (conf > 0.9)" if ax == axes[0] else "")
        ax.axhline(0, color="gray", linewidth=0.5)

    fig.suptitle("Hardness Trap: % of Selected Samples That Are Confidently Wrong",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    path = FIGURES_DIR / "confidently_wrong_bar.pdf"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


def plot_confidence_distribution(per_run: pd.DataFrame, all_merged: pd.DataFrame):
    """Violin plot of confidence distribution per method (narrative order, with annotations)."""
    if all_merged.empty:
        print("  Skipping confidence distribution plot (no merged data)")
        return

    fig, ax = plt.subplots(figsize=(12, 5.5))

    # Use narrative order: LC → Strat II → Pure SHAP → Conf Wrong → High Loss → EL2N → Random
    order = VIOLIN_ORDER
    present = [m for m in order if m in all_merged["method"].unique()]
    present_labels = [METHOD_LABELS.get(m, m).replace("\n", " ") for m in present]

    sns.violinplot(
        data=all_merged[all_merged["method"].isin(present)],
        x="method", y="confidence", order=present,
        palette="Set2", inner="quartile", cut=0, ax=ax,
    )
    ax.set_xticklabels(present_labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Base Model Confidence", fontsize=11)
    ax.set_xlabel("")
    ax.set_title("Confidence Distribution of Selected Samples by Method", fontsize=13,
                 fontweight="bold")

    # Decision boundary line
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)

    # Hardness trap zone (confidence > 0.9)
    ax.axhspan(0.9, 1.0, color="#e74c3c", alpha=0.08, zorder=0)
    ax.text(len(present) - 0.5, 0.95, "Hardness Trap Zone",
            ha="right", va="center", fontsize=8, color="#c0392b", fontstyle="italic")

    # Boundary zone (confidence < 0.6)
    ax.axhspan(0.5, 0.6, color="#3498db", alpha=0.08, zorder=0)
    ax.text(len(present) - 0.5, 0.55, "Boundary Zone",
            ha="right", va="center", fontsize=8, color="#2980b9", fontstyle="italic")

    ax.set_ylim(0.48, 1.02)

    plt.tight_layout()
    path = FIGURES_DIR / "confidence_distribution.pdf"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


def plot_margin_violin(all_merged: pd.DataFrame):
    """Violin plot of margin (|p - 0.5|) per method."""
    if all_merged.empty:
        print("  Skipping margin violin plot (no merged data)")
        return

    fig, ax = plt.subplots(figsize=(12, 5))
    present = [m for m in METHODS if m in all_merged["method"].unique()]
    present_labels = [METHOD_LABELS.get(m, m).replace("\n", " ") for m in present]

    sns.violinplot(
        data=all_merged[all_merged["method"].isin(present)],
        x="method", y="margin", order=present,
        palette="Set2", inner="quartile", cut=0, ax=ax,
    )
    ax.set_xticklabels(present_labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Margin |p - 0.5|", fontsize=11)
    ax.set_xlabel("")
    ax.set_title("Margin Distribution of Selected Samples by Method", fontsize=13,
                 fontweight="bold")
    ax.axhline(NEAR_BOUNDARY_MARGIN, color="red", linestyle="--", linewidth=0.8,
               label=f"Near-boundary threshold ({NEAR_BOUNDARY_MARGIN})")
    ax.legend(fontsize=9)

    plt.tight_layout()
    path = FIGURES_DIR / "margin_distribution.pdf"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Collect per-sample merged data (for distribution plots)
# ---------------------------------------------------------------------------

def collect_merged_samples(run_dir: Path, max_per_method: int = 500) -> Optional[List[Dict]]:
    """Collect individual sample-level data for distribution plots (subsampled)."""
    pool_pred_path = run_dir / "pool_predictions.csv"
    if not pool_pred_path.exists():
        return None

    pool = pd.read_csv(pool_pred_path)
    if "prob_pos" not in pool.columns:
        return None

    name = run_dir.name
    parts = name.replace("_static", "").rsplit("_", 1)
    if len(parts) != 2:
        return None
    dataset, seed_str = parts
    try:
        seed = int(seed_str)
    except ValueError:
        return None
    if dataset not in CORE_DATASETS:
        return None

    pool["confidence"] = pool["prob_pos"].clip(0, 1).apply(lambda p: max(p, 1 - p))
    pool["margin"] = (pool["prob_pos"] - 0.5).abs()

    records = []
    for method in METHODS:
        sel_path = run_dir / f"selected_samples_{method}.csv"
        if not sel_path.exists():
            continue
        sel = pd.read_csv(sel_path)
        if "text" not in sel.columns:
            continue
        merged = sel[["text"]].merge(pool, on="text", how="inner")
        if merged.empty:
            continue
        # Subsample for plotting efficiency
        if len(merged) > max_per_method:
            merged = merged.sample(n=max_per_method, random_state=seed)
        for _, r in merged.iterrows():
            records.append({
                "dataset": dataset,
                "seed": seed,
                "method": method,
                "confidence": r["confidence"],
                "margin": r["margin"],
                "performance": r["performance"],
            })
    return records if records else None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("Confidence Profile Analysis — Quantifying the Hardness Trap")
    print("=" * 70)

    # Discover run directories
    run_dirs = sorted(RUNS_DIR.glob("*_static"))
    run_dirs = [r for r in run_dirs if r.is_dir()
                and "beta" not in r.name
                and "only" not in r.name]
    print(f"\nFound {len(run_dirs)} static run directories")

    # Filter to core datasets
    core_runs = []
    for r in run_dirs:
        parts = r.name.replace("_static", "").rsplit("_", 1)
        if len(parts) == 2 and parts[0] in CORE_DATASETS:
            core_runs.append(r)
    print(f"Core dataset runs: {len(core_runs)}")

    n_jobs = min(get_cpu_cores(), 8)
    print(f"Using {n_jobs} parallel workers\n")

    # --- Step 1: Per-run metrics ---
    print("Step 1: Computing per-run confidence metrics...")
    raw_results = Parallel(n_jobs=n_jobs)(
        delayed(process_run)(r) for r in core_runs
    )
    all_rows = []
    for res in raw_results:
        if res is not None:
            all_rows.extend(res)

    per_run = pd.DataFrame(all_rows)
    if per_run.empty:
        print("ERROR: No data collected. Check that run directories have expected files.")
        return

    per_run_path = FIGURES_DIR / "confidence_profile_per_run.csv"
    per_run.to_csv(per_run_path, index=False)
    print(f"  Saved per-run data: {per_run_path}")
    print(f"  Rows: {len(per_run)} ({per_run['dataset'].nunique()} datasets, "
          f"{per_run['method'].nunique()} methods, "
          f"{per_run['seed'].nunique()} seeds)")

    # --- Step 2: Aggregated table ---
    print("\nStep 2: Aggregating results...")
    summary = aggregate(per_run)
    summary_path = FIGURES_DIR / "confidence_profile_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"  Saved summary: {summary_path}")

    # --- Step 3: Paper table ---
    paper_table = make_paper_table(per_run)
    paper_path = FIGURES_DIR / "confidence_profile_table.csv"
    paper_table.to_csv(paper_path, index=False)
    print(f"  Saved paper table: {paper_path}")

    # Print paper table
    print("\n" + "=" * 70)
    print("PAPER TABLE: Confidence Profile by Method (averaged across all runs)")
    print("=" * 70)
    fmt_table = paper_table.copy()
    for col in fmt_table.columns:
        if fmt_table[col].dtype == float:
            fmt_table[col] = fmt_table[col].map(lambda x: f"{x:.3f}")
    print(fmt_table.to_string(index=False))

    # --- Step 4: Per-dataset breakdown ---
    print("\n" + "=" * 70)
    print("PER-DATASET BREAKDOWN")
    print("=" * 70)
    for dataset in CORE_DATASETS:
        ddf = per_run[per_run["dataset"] == dataset]
        if ddf.empty:
            continue
        print(f"\n--- {DATASET_LABELS.get(dataset, dataset)} ---")
        for method in METHODS:
            mdf = ddf[ddf["method"] == method]
            if mdf.empty:
                continue
            print(f"  {METHOD_LABELS.get(method, method).replace(chr(10), ' '):25s} | "
                  f"Conf: {mdf['mean_confidence'].mean():.3f}±{mdf['mean_confidence'].std():.3f} | "
                  f"%CW: {mdf['pct_conf_wrong'].mean()*100:5.1f}±{mdf['pct_conf_wrong'].std()*100:.1f} | "
                  f"%Bndry: {mdf['pct_near_boundary'].mean()*100:5.1f}±{mdf['pct_near_boundary'].std()*100:.1f} | "
                  f"%Err: {mdf['pct_errors'].mean()*100:5.1f}±{mdf['pct_errors'].std()*100:.1f}")

    # --- Step 5: Statistical tests (det_basic_shap vs deterministic) ---
    print("\n" + "=" * 70)
    print("STATISTICAL TESTS: det_basic_shap vs deterministic")
    print("=" * 70)
    for dataset in CORE_DATASETS:
        ddf = per_run[per_run["dataset"] == dataset]
        shap_vals = ddf[ddf["method"] == "det_basic_shap"].sort_values("seed")
        det_vals = ddf[ddf["method"] == "deterministic"].sort_values("seed")
        if shap_vals.empty or det_vals.empty:
            continue
        # Align on seed
        common_seeds = set(shap_vals["seed"]) & set(det_vals["seed"])
        s = shap_vals[shap_vals["seed"].isin(common_seeds)].sort_values("seed")
        d = det_vals[det_vals["seed"].isin(common_seeds)].sort_values("seed")

        for metric, label in [
            ("pct_conf_wrong", "% Conf. Wrong"),
            ("mean_confidence", "Avg Confidence"),
        ]:
            t, p = stats.ttest_rel(s[metric].values, d[metric].values)
            diff = s[metric].mean() - d[metric].mean()
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            print(f"  {DATASET_LABELS.get(dataset, dataset):8s} {label:20s}: "
                  f"diff={diff:+.4f}, t={t:.2f}, p={p:.4f} {sig}")

    # --- Step 6: Figures ---
    print("\nStep 6: Generating figures...")
    plot_confidently_wrong_bar(per_run)

    # Collect sample-level data for distribution plots
    print("  Collecting sample-level data for distribution plots...")
    sample_results = Parallel(n_jobs=n_jobs)(
        delayed(collect_merged_samples)(r) for r in core_runs
    )
    all_samples = []
    for res in sample_results:
        if res is not None:
            all_samples.extend(res)
    all_merged = pd.DataFrame(all_samples)
    if not all_merged.empty:
        plot_confidence_distribution(per_run, all_merged)
        plot_margin_violin(all_merged)
    else:
        print("  WARNING: No sample-level data for distribution plots")

    print("\nDone. All outputs in:", FIGURES_DIR)


if __name__ == "__main__":
    main()
