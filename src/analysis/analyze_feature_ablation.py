#!/usr/bin/env python3
"""
Analyze feature ablation experiments (NLP-only vs LLM-only vs Full).

Compares deterministic method performance across:
- Full features (from *_static runs, seeds 1-5)
- LLM-only features (from *_only_llm runs)
- NLP-only features (from *_only_nlp runs)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


def extract_deterministic_accuracy(run_dir: Path) -> float | None:
    """Extract deterministic method accuracy from aug_baselines_summary.csv."""
    summary_path = run_dir / "aug_baselines_summary.csv"
    if not summary_path.exists():
        return None

    df = pd.read_csv(summary_path)
    det_row = df[df['tag'] == 'deterministic']
    if len(det_row) == 0:
        return None

    return det_row['acc'].values[0]


def extract_lc_accuracy(run_dir: Path) -> float | None:
    """Extract LC baseline accuracy from aug_baselines_summary.csv."""
    summary_path = run_dir / "aug_baselines_summary.csv"
    if not summary_path.exists():
        return None

    df = pd.read_csv(summary_path)
    lc_row = df[df['tag'] == 'lc']
    if len(lc_row) == 0:
        return None

    return lc_row['acc'].values[0]


def main():
    runs_dir = Path(__file__).parent.parent.parent / "runs"

    datasets = ["imdb", "ade_corpus", "amazon"]
    seeds = range(1, 6)

    results = []

    for dataset in datasets:
        for seed in seeds:
            # Get full features (static) run - these match seeds 1-5
            static_dir = runs_dir / f"{dataset}_{seed}_static"
            llm_dir = runs_dir / f"{dataset}_{seed}_only_llm"
            nlp_dir = runs_dir / f"{dataset}_{seed}_only_nlp"

            full_acc = extract_deterministic_accuracy(static_dir) if static_dir.exists() else None
            llm_acc = extract_deterministic_accuracy(llm_dir) if llm_dir.exists() else None
            nlp_acc = extract_deterministic_accuracy(nlp_dir) if nlp_dir.exists() else None

            # Also get LC for reference
            lc_acc = extract_lc_accuracy(static_dir) if static_dir.exists() else None

            results.append({
                'dataset': dataset,
                'seed': seed,
                'full_features': full_acc,
                'llm_only': llm_acc,
                'nlp_only': nlp_acc,
                'lc_baseline': lc_acc
            })

    df = pd.DataFrame(results)

    # Save raw results
    output_path = runs_dir.parent / "feature_ablation_results.csv"
    df.to_csv(output_path, index=False)
    print(f"Saved raw results to: {output_path}")

    # Compute summary statistics per dataset
    summary = []
    for dataset in datasets:
        dset_df = df[df['dataset'] == dataset]

        full_vals = dset_df['full_features'].dropna().values
        llm_vals = dset_df['llm_only'].dropna().values
        nlp_vals = dset_df['nlp_only'].dropna().values
        lc_vals = dset_df['lc_baseline'].dropna().values

        row = {
            'dataset': dataset,
            'n_seeds': len(full_vals),
            'full_mean': np.mean(full_vals) * 100 if len(full_vals) > 0 else np.nan,
            'full_std': np.std(full_vals) * 100 if len(full_vals) > 0 else np.nan,
            'llm_mean': np.mean(llm_vals) * 100 if len(llm_vals) > 0 else np.nan,
            'llm_std': np.std(llm_vals) * 100 if len(llm_vals) > 0 else np.nan,
            'nlp_mean': np.mean(nlp_vals) * 100 if len(nlp_vals) > 0 else np.nan,
            'nlp_std': np.std(nlp_vals) * 100 if len(nlp_vals) > 0 else np.nan,
            'lc_mean': np.mean(lc_vals) * 100 if len(lc_vals) > 0 else np.nan,
        }

        # Compute p-values for comparisons
        if len(full_vals) >= 3 and len(llm_vals) >= 3:
            _, p_full_vs_llm = stats.ttest_rel(full_vals, llm_vals)
            row['p_full_vs_llm'] = p_full_vs_llm
            row['diff_full_vs_llm'] = (np.mean(full_vals) - np.mean(llm_vals)) * 100

        if len(full_vals) >= 3 and len(nlp_vals) >= 3:
            _, p_full_vs_nlp = stats.ttest_rel(full_vals, nlp_vals)
            row['p_full_vs_nlp'] = p_full_vs_nlp
            row['diff_full_vs_nlp'] = (np.mean(full_vals) - np.mean(nlp_vals)) * 100

        if len(llm_vals) >= 3 and len(nlp_vals) >= 3:
            _, p_llm_vs_nlp = stats.ttest_rel(llm_vals, nlp_vals)
            row['p_llm_vs_nlp'] = p_llm_vs_nlp
            row['diff_llm_vs_nlp'] = (np.mean(llm_vals) - np.mean(nlp_vals)) * 100

        summary.append(row)

    summary_df = pd.DataFrame(summary)
    summary_path = runs_dir.parent / "feature_ablation_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved summary to: {summary_path}")

    # Print results
    print("\n" + "="*80)
    print("FEATURE ABLATION RESULTS (Deterministic Method Accuracy)")
    print("="*80)

    for _, row in summary_df.iterrows():
        print(f"\n{row['dataset'].upper()} (n={row['n_seeds']})")
        print("-" * 40)
        print(f"  Full Features:  {row['full_mean']:.2f}% ± {row['full_std']:.2f}%")
        print(f"  LLM-only:       {row['llm_mean']:.2f}% ± {row['llm_std']:.2f}%")
        print(f"  NLP-only:       {row['nlp_mean']:.2f}% ± {row['nlp_std']:.2f}%")
        print(f"  LC baseline:    {row['lc_mean']:.2f}%")

        print("\n  Comparisons:")
        if 'diff_full_vs_llm' in row and not np.isnan(row.get('diff_full_vs_llm', np.nan)):
            sig = "**" if row['p_full_vs_llm'] < 0.05 else ""
            print(f"    Full vs LLM-only: {row['diff_full_vs_llm']:+.2f}% (p={row['p_full_vs_llm']:.4f}){sig}")
        if 'diff_full_vs_nlp' in row and not np.isnan(row.get('diff_full_vs_nlp', np.nan)):
            sig = "**" if row['p_full_vs_nlp'] < 0.05 else ""
            print(f"    Full vs NLP-only: {row['diff_full_vs_nlp']:+.2f}% (p={row['p_full_vs_nlp']:.4f}){sig}")
        if 'diff_llm_vs_nlp' in row and not np.isnan(row.get('diff_llm_vs_nlp', np.nan)):
            sig = "**" if row['p_llm_vs_nlp'] < 0.05 else ""
            print(f"    LLM vs NLP-only:  {row['diff_llm_vs_nlp']:+.2f}% (p={row['p_llm_vs_nlp']:.4f}){sig}")

    # Overall assessment
    print("\n" + "="*80)
    print("ASSESSMENT")
    print("="*80)

    # Check if Full beats both ablations on each dataset
    for _, row in summary_df.iterrows():
        dataset = row['dataset']
        full_wins_llm = row.get('diff_full_vs_llm', 0) > 0
        full_wins_nlp = row.get('diff_full_vs_nlp', 0) > 0

        if full_wins_llm and full_wins_nlp:
            print(f"{dataset}: Full features outperforms both ablations ✓")
        elif full_wins_llm:
            print(f"{dataset}: Full > LLM-only, but NLP-only competitive")
        elif full_wins_nlp:
            print(f"{dataset}: Full > NLP-only, but LLM-only competitive")
        else:
            print(f"{dataset}: Ablations competitive with full features ⚠")


if __name__ == "__main__":
    main()
