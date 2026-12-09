#!/usr/bin/env python3
"""
Protocol III vs LC Overlap Analysis.

Determines whether Protocol III's semantic half contributes unique error fixes,
or if its LC parity is just because it's 50% LC.

Computes per dataset (6 datasets x 15 seeds):
1. Discordant pairs: baseline errors fixed by Protocol III only vs LC only vs both
2. Comparison with Protocol II unique fixes
3. Summary statistics for decision gate

Output: figures/protocol3_vs_lc_overlap.csv + printed summary
"""

import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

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


def analyze_seed(run_dir: Path, display_name: str):
    """Analyze discordant pairs for a single seed."""
    mix50_path = run_dir / "preds_aug_mix50.csv"
    lc_path = run_dir / "preds_aug_lc.csv"
    det_path = run_dir / "preds_aug_deterministic.csv"
    baseline_path = run_dir / "baseline_test_predictions.csv"

    if not all(p.exists() for p in [mix50_path, lc_path, det_path, baseline_path]):
        return None

    try:
        mix50 = pd.read_csv(mix50_path)
        lc = pd.read_csv(lc_path)
        det = pd.read_csv(det_path)
        baseline = pd.read_csv(baseline_path)

        for df in [mix50, lc, det, baseline]:
            if "label" not in df.columns or "pred" not in df.columns:
                return None

        base_correct = (baseline["pred"] == baseline["label"]).values
        mix50_correct = (mix50["pred"] == mix50["label"]).values
        lc_correct = (lc["pred"] == lc["label"]).values
        det_correct = (det["pred"] == det["label"]).values
        base_wrong = ~base_correct

        n_test = len(baseline)
        n_base_errors = int(base_wrong.sum())

        # Protocol III vs LC discordant pairs
        mix50_fixes_base = base_wrong & mix50_correct
        lc_fixes_base = base_wrong & lc_correct
        det_fixes_base = base_wrong & det_correct

        # Unique fixes
        mix50_only_fixes = mix50_fixes_base & ~lc_fixes_base
        lc_only_fixes = lc_fixes_base & ~mix50_fixes_base
        both_fix = mix50_fixes_base & lc_fixes_base

        # Protocol II unique fixes (for comparison)
        det_only_fixes = det_fixes_base & ~lc_fixes_base
        lc_only_fixes_vs_det = lc_fixes_base & ~det_fixes_base

        # Protocol III unique fixes that are also fixed by Protocol II
        # (i.e., fixes that likely come from semantic component)
        mix50_unique_also_det = mix50_only_fixes & det_correct
        # Protocol III unique fixes that are NOT fixed by Protocol II
        # (i.e., fixes that likely come from LC component or interaction)
        mix50_unique_not_det = mix50_only_fixes & ~det_correct

        # LC unique fixes (vs III) that are also fixed by Protocol II
        lc_unique_also_det = lc_only_fixes & det_correct
        # LC unique fixes (vs III) that are NOT fixed by Protocol II
        lc_unique_not_det = lc_only_fixes & ~det_correct

        # Protocol III breaks (correct -> wrong)
        mix50_breaks = base_correct & ~mix50_correct
        lc_breaks = base_correct & ~lc_correct

        # Discordant pairs (Protocol III vs LC on full test set)
        mix50_wins = mix50_correct & ~lc_correct
        lc_wins = lc_correct & ~mix50_correct

        return {
            "dataset": display_name,
            "run": run_dir.name,
            "n_test": n_test,
            "n_base_errors": n_base_errors,
            # Protocol III vs LC: error fixes
            "mix50_only_fixes": int(mix50_only_fixes.sum()),
            "lc_only_fixes": int(lc_only_fixes.sum()),
            "both_fix": int(both_fix.sum()),
            "mix50_total_fixes": int(mix50_fixes_base.sum()),
            "lc_total_fixes": int(lc_fixes_base.sum()),
            # Protocol II reference
            "det_only_fixes": int(det_only_fixes.sum()),
            "det_total_fixes": int(det_fixes_base.sum()),
            # Semantic attribution of III's unique fixes
            "mix50_unique_also_det": int(mix50_unique_also_det.sum()),
            "mix50_unique_not_det": int(mix50_unique_not_det.sum()),
            # LC unique fixes (vs III) attribution
            "lc_unique_also_det": int(lc_unique_also_det.sum()),
            "lc_unique_not_det": int(lc_unique_not_det.sum()),
            # Breaks
            "mix50_breaks": int(mix50_breaks.sum()),
            "lc_breaks": int(lc_breaks.sum()),
            # Full discordant (on all test samples)
            "mix50_wins": int(mix50_wins.sum()),
            "lc_wins": int(lc_wins.sum()),
        }
    except Exception as e:
        print(f"  Error processing {run_dir.name}: {e}")
        return None


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", type=str, default=None,
                        help="Backbone filter (e.g., 'modernbert'). Default: DistilRoBERTa.")
    args = parser.parse_args()
    suffix = f"_{args.backbone}" if args.backbone else ""

    tasks = []
    for prefix, display in DATASET_PREFIXES.items():
        pattern = f"{prefix}_*_{args.backbone}_static" if args.backbone else f"{prefix}_*_static"
        for run_dir in sorted(RUNS_DIR.glob(pattern)):
            name = run_dir.name
            if any(x in name for x in ["beta", "only", "target", "filtered"]):
                continue
            if args.backbone is None and any(x in name for x in ["modernbert", "llama"]):
                continue
            tasks.append((run_dir, display))

    n_jobs = min(get_cpu_cores(), len(tasks))
    results = Parallel(n_jobs=n_jobs)(
        delayed(analyze_seed)(run_dir, display) for run_dir, display in tasks
    )
    results = [r for r in results if r is not None]

    if not results:
        print("No valid experiments found!")
        return

    df = pd.DataFrame(results)

    # Save raw results
    output_path = FIGURES_DIR / f"protocol3_vs_lc_overlap{suffix}.csv"
    df.to_csv(output_path, index=False)
    print(f"Raw results saved to: {output_path}")

    # Aggregate by dataset
    print("\n" + "=" * 90)
    print("PROTOCOL III vs LC OVERLAP ANALYSIS")
    print("=" * 90)

    summary_rows = []

    for ds in DATASET_ORDER:
        subset = df[df["dataset"] == ds]
        if len(subset) == 0:
            continue

        n_seeds = len(subset)
        total_base_errors = subset["n_base_errors"].sum()
        total_mix50_only = subset["mix50_only_fixes"].sum()
        total_lc_only = subset["lc_only_fixes"].sum()
        total_both = subset["both_fix"].sum()
        total_det_only = subset["det_only_fixes"].sum()
        total_mix50_unique_from_sem = subset["mix50_unique_also_det"].sum()
        total_mix50_unique_from_lc = subset["mix50_unique_not_det"].sum()
        total_lc_unique_also_det = subset["lc_unique_also_det"].sum()
        total_lc_unique_not_det = subset["lc_unique_not_det"].sum()

        pct_mix50_only = 100 * total_mix50_only / total_base_errors if total_base_errors > 0 else 0
        pct_lc_only = 100 * total_lc_only / total_base_errors if total_base_errors > 0 else 0
        pct_both = 100 * total_both / total_base_errors if total_base_errors > 0 else 0

        # What fraction of III's unique fixes are attributable to semantic component?
        pct_semantic_attr = (
            100 * total_mix50_unique_from_sem / total_mix50_only
            if total_mix50_only > 0 else 0
        )
        pct_lc_attr = (
            100 * total_mix50_unique_from_lc / total_mix50_only
            if total_mix50_only > 0 else 0
        )

        # What fraction of LC's unique fixes (vs III) are also fixed by II?
        pct_lc_unique_from_det = (
            100 * total_lc_unique_also_det / total_lc_only
            if total_lc_only > 0 else 0
        )

        # Net (III vs LC)
        total_mix50_wins = subset["mix50_wins"].sum()
        total_lc_wins = subset["lc_wins"].sum()
        net = total_mix50_wins - total_lc_wins
        total_test = subset["n_test"].sum()
        net_pct = 100 * net / total_test if total_test > 0 else 0

        # Fix Jaccard between III and LC (on baseline errors)
        fix_jaccard = total_both / (total_mix50_only + total_lc_only + total_both) if (total_mix50_only + total_lc_only + total_both) > 0 else 0

        print(f"\n{'=' * 50}")
        print(f"  {ds} (N={n_seeds} seeds)")
        print(f"{'=' * 50}")
        print(f"  Total baseline errors (aggregated): {total_base_errors}")
        print(f"  Protocol III only fixes: {total_mix50_only} ({pct_mix50_only:.1f}%)")
        print(f"  LC only fixes:           {total_lc_only} ({pct_lc_only:.1f}%)")
        print(f"  Both fix:                {total_both} ({pct_both:.1f}%)")
        print(f"  Fix Jaccard (III vs LC):  {fix_jaccard:.3f}")
        print(f"  Net (III - LC):          {net:+d} ({net_pct:+.2f}%)")
        print("  ---")
        print("  III unique fixes attribution:")
        print(f"    Also fixed by II (semantic): {total_mix50_unique_from_sem} ({pct_semantic_attr:.1f}%)")
        print(f"    NOT fixed by II (LC/interaction): {total_mix50_unique_from_lc} ({pct_lc_attr:.1f}%)")
        print("  LC unique fixes (vs III) attribution:")
        print(f"    Also fixed by II:    {total_lc_unique_also_det} ({pct_lc_unique_from_det:.1f}%)")
        print(f"    NOT fixed by II:     {total_lc_unique_not_det} ({100-pct_lc_unique_from_det:.1f}%)")

        summary_rows.append({
            "Dataset": ds,
            "N_seeds": n_seeds,
            "Base_errors": total_base_errors,
            "III_only_fixes": total_mix50_only,
            "LC_only_fixes": total_lc_only,
            "Both_fix": total_both,
            "Fix_Jaccard": fix_jaccard,
            "Net_III_minus_LC": net,
            "Net_pct": net_pct,
            "II_only_fixes": total_det_only,
            "III_unique_from_semantic": total_mix50_unique_from_sem,
            "III_unique_from_lc": total_mix50_unique_from_lc,
            "Pct_semantic_attribution": pct_semantic_attr,
            "LC_unique_also_det": total_lc_unique_also_det,
            "LC_unique_not_det": total_lc_unique_not_det,
        })

    # Overall summary
    print("\n" + "=" * 90)
    print("OVERALL SUMMARY")
    print("=" * 90)

    sum_df = pd.DataFrame(summary_rows)
    total_iii_unique = sum_df["III_only_fixes"].sum()
    total_lc_unique = sum_df["LC_only_fixes"].sum()
    total_both = sum_df["Both_fix"].sum()
    total_semantic = sum_df["III_unique_from_semantic"].sum()
    total_from_lc = sum_df["III_unique_from_lc"].sum()
    total_lc_unique_also_det = sum_df["LC_unique_also_det"].sum()
    total_lc_unique_not_det = sum_df["LC_unique_not_det"].sum()

    print("\n  Across all 6 datasets (aggregated):")
    print(f"    Protocol III unique fixes: {total_iii_unique}")
    print(f"    LC unique fixes:           {total_lc_unique}")
    print(f"    Shared fixes:              {total_both}")
    if total_iii_unique > 0:
        print(f"    III unique from semantic (also fixed by II): {total_semantic} "
              f"({100*total_semantic/total_iii_unique:.1f}%)")
        print(f"    III unique from LC/interaction (NOT fixed by II): {total_from_lc} "
              f"({100*total_from_lc/total_iii_unique:.1f}%)")
    if total_lc_unique > 0:
        print(f"    LC unique (vs III) also fixed by II: {total_lc_unique_also_det} "
              f"({100*total_lc_unique_also_det/total_lc_unique:.1f}%)")
        print(f"    LC unique (vs III) NOT fixed by II: {total_lc_unique_not_det} "
              f"({100*total_lc_unique_not_det/total_lc_unique:.1f}%)")

    mean_jaccard = sum_df["Fix_Jaccard"].mean()
    print(f"    Mean fix Jaccard:          {mean_jaccard:.3f}")

    # Decision gate
    print("\n" + "=" * 90)
    print("DECISION GATE")
    print("=" * 90)

    if total_iii_unique > 0:
        semantic_ratio = total_semantic / total_iii_unique
    else:
        semantic_ratio = 0

    if semantic_ratio > 0.3 and total_iii_unique > total_lc_unique * 0.5:
        print("\n  RESULT: Protocol III's semantic half contributes meaningful unique fixes.")
        print(f"  {100*semantic_ratio:.0f}% of III's unique fixes are also fixed by Protocol II.")
        print("  RECOMMENDATION: Elevate Protocol III in the paper.")
    else:
        print("\n  RESULT: Protocol III is primarily LC-driven.")
        print(f"  Only {100*semantic_ratio:.0f}% of III's unique fixes overlap with Protocol II.")
        print("  RECOMMENDATION: Keep current treatment.")

    print()


if __name__ == "__main__":
    main()
