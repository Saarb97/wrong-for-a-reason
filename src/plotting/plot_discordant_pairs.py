#!/usr/bin/env python3
"""
Figure 6: Total Fixes vs Breaks — Strat II vs LC.

Grouped horizontal bar chart for each dataset showing total samples fixed
and total samples broken by each method (Strat II and LC).

This gives an honest comparison: both methods fix more than they break
(net positive), but LC has a better fix/break ratio on most datasets.

Data source: preds_aug_deterministic.csv, preds_aug_lc.csv, and
baseline_test_predictions.csv across runs.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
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


def load_dynamic():
    """Compute fix and break counts from prediction files across all seeds."""
    if not HAS_PANDAS:
        return None

    keys = ["fix_det", "fix_lc", "broke_det", "broke_lc", "total"]
    agg = {ds: {k: 0 for k in keys} for ds in DATASET_ORDER}
    any_data = False

    for prefix, display in DATASET_PREFIXES.items():
        for run_dir in sorted(RUNS_DIR.glob(f"{prefix}_*_static")):
            if "beta" in run_dir.name or "only" in run_dir.name:
                continue
            det_path = run_dir / "preds_aug_deterministic.csv"
            lc_path = run_dir / "preds_aug_lc.csv"
            baseline_path = run_dir / "baseline_test_predictions.csv"

            if not (det_path.exists() and lc_path.exists() and baseline_path.exists()):
                continue

            try:
                det = pd.read_csv(det_path)
                lc = pd.read_csv(lc_path)
                baseline = pd.read_csv(baseline_path)

                if "label" not in det.columns or "pred" not in det.columns:
                    continue
                if "pred" not in baseline.columns:
                    continue

                det_correct = (det["pred"] == det["label"]).values
                lc_correct = (lc["pred"] == lc["label"]).values
                base_correct = (baseline["pred"] == baseline["label"]).values
                base_wrong = ~base_correct

                # Total fixed (baseline wrong → augmented correct)
                agg[display]["fix_det"] += int((base_wrong & det_correct).sum())
                agg[display]["fix_lc"] += int((base_wrong & lc_correct).sum())

                # Total broke (baseline correct → augmented wrong)
                agg[display]["broke_det"] += int((base_correct & ~det_correct).sum())
                agg[display]["broke_lc"] += int((base_correct & ~lc_correct).sum())

                agg[display]["total"] += len(det)
                any_data = True
            except Exception:
                continue

    return agg if any_data else None


def main():
    data = load_dynamic()

    if not data or not any(v["total"] > 0 for v in data.values()):
        print("ERROR: Could not load dynamic data. This figure requires prediction files.")
        return

    print("Loaded dynamic data from prediction files\n")

    # Print summary
    print(f"{'Dataset':<14s} {'Fix II':>8s} {'Fix LC':>8s} {'Broke II':>9s} "
          f"{'Broke LC':>9s} {'Net II':>8s} {'Net LC':>8s}")
    for ds in DATASET_ORDER:
        d = data[ds]
        net_det = d["fix_det"] - d["broke_det"]
        net_lc = d["fix_lc"] - d["broke_lc"]
        print(f"{ds:<14s} {d['fix_det']:8d} {d['fix_lc']:8d} {d['broke_det']:9d} "
              f"{d['broke_lc']:9d} {net_det:+8d} {net_lc:+8d}")

    # Normalize to % of test predictions
    fix_det_pct = []
    fix_lc_pct = []
    broke_det_pct = []
    broke_lc_pct = []

    for ds in DATASET_ORDER:
        d = data[ds]
        total = d["total"]
        scale = 100.0 / total if total > 0 else 0
        fix_det_pct.append(d["fix_det"] * scale)
        fix_lc_pct.append(d["fix_lc"] * scale)
        broke_det_pct.append(d["broke_det"] * scale)
        broke_lc_pct.append(d["broke_lc"] * scale)

    fix_det_pct = np.array(fix_det_pct)
    fix_lc_pct = np.array(fix_lc_pct)
    broke_det_pct = np.array(broke_det_pct)
    broke_lc_pct = np.array(broke_lc_pct)

    # --- Plot: diverging grouped bars ---
    fig, ax = plt.subplots(figsize=(10, 5.5))

    y_pos = np.arange(len(DATASET_ORDER))
    bar_h = 0.35  # height per bar within a group

    # Strat II bars (top of each pair)
    ax.barh(y_pos - bar_h / 2, fix_det_pct, bar_h,
            color="#27ae60", edgecolor="black", linewidth=0.5,
            label="Strat II: Fixed")
    ax.barh(y_pos - bar_h / 2, -broke_det_pct, bar_h,
            color="#e74c3c", edgecolor="black", linewidth=0.5,
            label="Strat II: Broke")

    # LC bars (bottom of each pair)
    ax.barh(y_pos + bar_h / 2, fix_lc_pct, bar_h,
            color="#2ecc71", edgecolor="black", linewidth=0.5,
            label="LC: Fixed", hatch="//", alpha=0.85)
    ax.barh(y_pos + bar_h / 2, -broke_lc_pct, bar_h,
            color="#e67e22", edgecolor="black", linewidth=0.5,
            label="LC: Broke", hatch="//", alpha=0.85)

    # Value labels
    for i in range(len(DATASET_ORDER)):
        # Strat II fix
        if fix_det_pct[i] > 0.3:
            ax.text(fix_det_pct[i] + 0.1, y_pos[i] - bar_h / 2,
                    f"{fix_det_pct[i]:.1f}%", va="center", ha="left", fontsize=7.5)
        # Strat II broke
        if broke_det_pct[i] > 0.3:
            ax.text(-broke_det_pct[i] - 0.1, y_pos[i] - bar_h / 2,
                    f"{broke_det_pct[i]:.1f}%", va="center", ha="right", fontsize=7.5)
        # LC fix
        if fix_lc_pct[i] > 0.3:
            ax.text(fix_lc_pct[i] + 0.1, y_pos[i] + bar_h / 2,
                    f"{fix_lc_pct[i]:.1f}%", va="center", ha="left", fontsize=7.5)
        # LC broke
        if broke_lc_pct[i] > 0.3:
            ax.text(-broke_lc_pct[i] - 0.1, y_pos[i] + bar_h / 2,
                    f"{broke_lc_pct[i]:.1f}%", va="center", ha="right", fontsize=7.5)

    # Zero line
    ax.axvline(0, color="black", linewidth=1.0)

    # Net accuracy difference annotation
    for i, ds in enumerate(DATASET_ORDER):
        d = data[ds]
        total = d["total"]
        if total == 0:
            continue
        net_det = (d["fix_det"] - d["broke_det"]) * 100.0 / total
        net_lc = (d["fix_lc"] - d["broke_lc"]) * 100.0 / total
        # Show both nets
        right_edge = max(fix_det_pct[i], fix_lc_pct[i])
        ax.text(right_edge + 1.2, y_pos[i],
                f"net: II {net_det:+.2f}% | LC {net_lc:+.2f}%",
                va="center", fontsize=7, color="#555555")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(DATASET_ORDER, fontsize=11)
    ax.invert_yaxis()

    ax.set_xlabel("% of Test Predictions", fontsize=11)
    ax.set_title("Sample Selection Impact: Fixes (right) vs Breaks (left)",
                 fontsize=13, fontweight="bold")

    ax.legend(loc="upper center", fontsize=8, framealpha=0.95, ncol=4,
              bbox_to_anchor=(0.5, -0.10))
    # Pad right side just enough for net annotations
    max_right = max(fix_det_pct.max(), fix_lc_pct.max())
    ax.set_xlim(None, max_right + 3.8)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.set_axisbelow(True)

    plt.tight_layout()

    fig.savefig(FIGURES_DIR / "discordant_pairs.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "discordant_pairs.png", dpi=300, bbox_inches="tight")
    print(f"\nSaved to {FIGURES_DIR}")
    plt.close()


if __name__ == "__main__":
    main()
