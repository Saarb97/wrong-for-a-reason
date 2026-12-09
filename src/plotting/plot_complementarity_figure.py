#!/usr/bin/env python3
"""
Figure 2: Complementarity of Semantic and Uncertainty Selection.

Grouped horizontal stacked bars per dataset showing:
- Baseline errors fixed by Protocol II only
- Baseline errors fixed by both Protocol II and LC
- Baseline errors fixed by LC only

A second panel shows Protocol III vs LC for comparison.

Data source: preds_aug_deterministic.csv, preds_aug_lc.csv, preds_aug_mix50.csv,
and baseline_test_predictions.csv across runs.

Output: figures/complementarity_overlap.pdf
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import get_cpu_cores

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RUNS_DIR = PROJECT_ROOT / "runs"
FIGURES_DIR = PROJECT_ROOT / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

DATASET_PREFIXES = {
    "imdb": "IMDB",
    "amazon": "Amazon",
    "ade_corpus": "ADE",
    "agnews": "AG News",
    "tweet_eval": "Tweet Eval",
    "civil_comments": "Civil Comm.",
}

DATASET_ORDER = ["IMDB", "Amazon", "ADE", "AG News", "Tweet Eval", "Civil Comm."]


def compute_discordant(run_dir):
    """Compute fix counts for a single run."""
    combined_path = run_dir / "test_predictions_combined.csv"
    if not combined_path.exists():
        return None

    try:
        df = pd.read_csv(combined_path)

        label = df["label"].values
        pred_base = df["pred_baseline_no_aug"].values
        pred_det = df["pred_deterministic"].values
        pred_lc = df["pred_lc"].values

        base_correct = (pred_base == label)
        det_correct = (pred_det == label)
        lc_correct = (pred_lc == label)
        base_wrong = ~base_correct

        result = {
            "n_base_errors": int(base_wrong.sum()),
            "det_only_fix": int((base_wrong & det_correct & ~lc_correct).sum()),
            "lc_only_fix": int((base_wrong & lc_correct & ~det_correct).sum()),
            "both_fix": int((base_wrong & det_correct & lc_correct).sum()),
        }

        # Protocol III if available
        if "pred_mix50" in df.columns:
            pred_mix50 = df["pred_mix50"].values
            mix50_correct = (pred_mix50 == label)
            result["mix50_only_fix"] = int((base_wrong & mix50_correct & ~lc_correct).sum())
            result["mix50_lc_only_fix"] = int((base_wrong & lc_correct & ~mix50_correct).sum())
            result["mix50_both_fix"] = int((base_wrong & mix50_correct & lc_correct).sum())

        return result
    except Exception:
        return None


def main():
    # Collect data per dataset
    data = {}
    for prefix, display in DATASET_PREFIXES.items():
        run_dirs = []
        for run_dir in sorted(RUNS_DIR.glob(f"{prefix}_*_static")):
            if any(x in run_dir.name for x in ["beta", "only", "target", "modernbert", "llama", "filtered"]):
                continue
            parts = run_dir.name.split('_')
            if not parts[-2].isdigit():
                continue
            run_dirs.append(run_dir)

        if not run_dirs:
            continue

        n_jobs = min(get_cpu_cores(), len(run_dirs))
        results = Parallel(n_jobs=n_jobs)(
            delayed(compute_discordant)(rd) for rd in run_dirs
        )
        results = [r for r in results if r is not None]

        if results:
            agg = {}
            for key in results[0].keys():
                agg[key] = sum(r.get(key, 0) for r in results)
            data[display] = agg

    if not data:
        print("No data found!")
        return

    # Print summary
    print(f"{'Dataset':<14s} {'II Only':>9s} {'Both':>8s} {'LC Only':>9s} "
          f"{'Jaccard':>8s} {'III Only':>9s} {'III+LC':>8s} {'LC Only*':>9s}")
    for ds in DATASET_ORDER:
        if ds not in data:
            continue
        d = data[ds]
        total = d["det_only_fix"] + d["lc_only_fix"] + d["both_fix"]
        jaccard = d["both_fix"] / total if total > 0 else 0
        line = (f"{ds:<14s} {d['det_only_fix']:9d} {d['both_fix']:8d} "
                f"{d['lc_only_fix']:9d} {jaccard:8.3f}")
        if "mix50_only_fix" in d:
            line += (f" {d['mix50_only_fix']:9d} {d['mix50_both_fix']:8d} "
                     f"{d['mix50_lc_only_fix']:9d}")
        print(line)

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)

    y_pos = np.arange(len(DATASET_ORDER))
    bar_h = 0.6

    for ax_idx, (title, key_only, key_both, key_lc_only, label_a, label_b) in enumerate([
        ("Protocol II vs LC",
         "det_only_fix", "both_fix", "lc_only_fix",
         "Protocol II only", "LC only"),
        ("Protocol III vs LC",
         "mix50_only_fix", "mix50_both_fix", "mix50_lc_only_fix",
         "Protocol III only", "LC only"),
    ]):
        ax = axes[ax_idx]

        a_only_pct = []
        both_pct = []
        b_only_pct = []
        jaccards = []

        for ds in DATASET_ORDER:
            d = data.get(ds, {})
            a = d.get(key_only, 0)
            b = d.get(key_lc_only, 0)
            both = d.get(key_both, 0)
            total = a + b + both
            if total > 0:
                a_only_pct.append(100 * a / d["n_base_errors"])
                both_pct.append(100 * both / d["n_base_errors"])
                b_only_pct.append(100 * b / d["n_base_errors"])
                jaccards.append(both / total)
            else:
                a_only_pct.append(0)
                both_pct.append(0)
                b_only_pct.append(0)
                jaccards.append(0)

        a_only_pct = np.array(a_only_pct)
        both_pct = np.array(both_pct)
        b_only_pct = np.array(b_only_pct)

        # Stacked horizontal bars: [A only | Shared | LC only]
        color_a = "#2980b9"
        color_shared = "#95a5a6"
        color_b = "#e67e22"

        ax.barh(y_pos, a_only_pct, bar_h,
                color=color_a, edgecolor="white", linewidth=0.5,
                label=label_a)
        ax.barh(y_pos, both_pct, bar_h, left=a_only_pct,
                color=color_shared, edgecolor="white", linewidth=0.5,
                label="Both fix")
        ax.barh(y_pos, b_only_pct, bar_h, left=a_only_pct + both_pct,
                color=color_b, edgecolor="white", linewidth=0.5,
                label=label_b)

        # Jaccard annotations
        for i in range(len(DATASET_ORDER)):
            right = a_only_pct[i] + both_pct[i] + b_only_pct[i]
            ax.text(right + 0.5, y_pos[i],
                    f"J={jaccards[i]:.2f}",
                    va="center", fontsize=7.5, color="#555555")

        ax.set_yticks(y_pos)
        ax.set_yticklabels(DATASET_ORDER, fontsize=10)
        ax.invert_yaxis()
        ax.set_xlabel("% of Baseline Errors", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(loc="lower right", fontsize=7.5, framealpha=0.95)
        ax.grid(axis="x", linestyle=":", alpha=0.4)
        ax.set_axisbelow(True)

        # Set consistent x limits
        max_x = max(a_only_pct + both_pct + b_only_pct) + 5
        ax.set_xlim(0, max_x)

    plt.tight_layout()

    fig.savefig(FIGURES_DIR / "complementarity_overlap.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "complementarity_overlap.png", dpi=300, bbox_inches="tight")
    print(f"\nSaved to {FIGURES_DIR / 'complementarity_overlap.pdf'}")
    plt.close()


if __name__ == "__main__":
    main()
