"""
Aggregated McNemar analysis for comparing methods across multiple experiment runs.

This module provides:
1. Aggregation of discordant pairs across runs
2. Combined McNemar tests with multiple comparison correction
3. Cochran's Q test for repeated measures
4. Publication-ready summary tables
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import glob
from scipy import stats
from tqdm import tqdm


# Global predictions cache to avoid redundant CSV reads
PREDICTIONS_CACHE = {}

def load_predictions(run_dir: Path, method: str) -> Optional[pd.DataFrame]:
    """
    Load prediction file for a given method from a run directory (cached in memory).
    """
    cache_key = (str(run_dir), method)
    if cache_key in PREDICTIONS_CACHE:
        return PREDICTIONS_CACHE[cache_key]

    from utils import load_predictions
    try:
        df = load_predictions(run_dir, method)
        df_filtered = df[['label', 'pred']].copy()
        PREDICTIONS_CACHE[cache_key] = df_filtered
        return df_filtered
    except Exception:
        PREDICTIONS_CACHE[cache_key] = None
        return None


def compute_discordant_pairs(y_true: np.ndarray,
                              preds_a: np.ndarray,
                              preds_b: np.ndarray) -> Tuple[int, int]:
    """
    Compute discordant pairs for McNemar's test.

    Args:
        y_true: Ground truth labels
        preds_a: Predictions from method A
        preds_b: Predictions from method B

    Returns:
        Tuple of (n_01, n_10) where:
        - n_01: A wrong, B correct
        - n_10: A correct, B wrong
    """
    correct_a = (preds_a == y_true)
    correct_b = (preds_b == y_true)

    n_01 = np.sum(~correct_a & correct_b)  # A wrong, B correct
    n_10 = np.sum(correct_a & ~correct_b)  # A correct, B wrong

    return n_01, n_10


def mcnemar_test(n_01: int, n_10: int, exact: bool = True) -> Tuple[float, float]:
    """
    Perform McNemar's test.

    Args:
        n_01: Count where A wrong, B correct
        n_10: Count where A correct, B wrong
        exact: Use exact binomial test (recommended for small samples)

    Returns:
        Tuple of (statistic, p_value)
    """
    n = n_01 + n_10

    if n == 0:
        return 0.0, 1.0

    if exact:
        # Exact binomial test (recommended)
        result = stats.binomtest(n_01, n, 0.5)
        p_value = result.pvalue
        statistic = (n_01 - n_10) / np.sqrt(n_01 + n_10) if n > 0 else 0
    else:
        # Chi-square approximation with continuity correction
        statistic = (max(0, abs(n_01 - n_10) - 1)) ** 2 / (n_01 + n_10)
        p_value = stats.chi2.sf(statistic, 1)

    return statistic, p_value


def aggregate_mcnemar_across_runs(runs: List[Path],
                                   method_a: str,
                                   method_b: str) -> Dict:
    """
    Aggregate McNemar test statistics across multiple runs.

    Uses the approach from: "Meta-analysis of McNemar tests"
    - Sum discordant pairs across runs
    - Perform combined test on aggregated counts

    Args:
        runs: List of run directories
        method_a: First method name
        method_b: Second method name

    Returns:
        Dictionary with aggregated statistics
    """
    total_n_01 = 0  # method_a wrong, method_b correct
    total_n_10 = 0  # method_a correct, method_b wrong
    per_run_results = []

    for run_dir in runs:
        df_a = load_predictions(run_dir, method_a)
        df_b = load_predictions(run_dir, method_b)

        if df_a is None or df_b is None:
            continue

        if 'label' not in df_a.columns or 'pred' not in df_a.columns:
            continue
        if 'label' not in df_b.columns or 'pred' not in df_b.columns:
            continue

        y_true = df_a['label'].values
        preds_a = df_a['pred'].values
        preds_b = df_b['pred'].values

        n_01, n_10 = compute_discordant_pairs(y_true, preds_a, preds_b)
        total_n_01 += n_01
        total_n_10 += n_10

        # Per-run test
        stat, pval = mcnemar_test(n_01, n_10)
        per_run_results.append({
            'run': run_dir.name,
            'n_01': n_01,
            'n_10': n_10,
            'statistic': stat,
            'p_value': pval
        })

    # Aggregated test
    agg_stat, agg_pval = mcnemar_test(total_n_01, total_n_10)

    return {
        'method_a': method_a,
        'method_b': method_b,
        'total_n_01': total_n_01,
        'total_n_10': total_n_10,
        'total_discordant': total_n_01 + total_n_10,
        'aggregated_statistic': agg_stat,
        'aggregated_p_value': agg_pval,
        'n_runs': len(per_run_results),
        'per_run_results': per_run_results,
        'significant_at_05': agg_pval < 0.05,
        'significant_at_01': agg_pval < 0.01,
        'winner': method_b if total_n_01 > total_n_10 else (method_a if total_n_10 > total_n_01 else 'tie')
    }


def holm_bonferroni_correction(p_values: List[float], alpha: float = 0.05) -> List[bool]:
    """
    Apply Holm-Bonferroni correction for multiple comparisons.

    Args:
        p_values: List of p-values
        alpha: Significance level

    Returns:
        List of booleans indicating significance after correction
    """
    n = len(p_values)
    sorted_indices = np.argsort(p_values)
    sorted_pvals = np.array(p_values)[sorted_indices]

    significant = [False] * n

    for i, (idx, pval) in enumerate(zip(sorted_indices, sorted_pvals)):
        adjusted_alpha = alpha / (n - i)
        if pval <= adjusted_alpha:
            significant[idx] = True
        else:
            break  # Stop once a test fails

    return significant


def run_aggregated_analysis(runs_pattern: str = "runs/*/",
                            run_filter: str = None,
                            methods: List[str] = None,
                            baseline_method: str = 'baseline_no_aug',
                            output_file: str = "aggregated_mcnemar_results.csv") -> pd.DataFrame:
    """
    Run full aggregated McNemar analysis comparing each method to baseline.

    Args:
        runs_pattern: Glob pattern for run directories
        run_filter: Filter runs by substring (e.g., 'static')
        methods: List of methods to compare
        baseline_method: Baseline method name
        output_file: Output CSV path

    Returns:
        DataFrame with aggregated results
    """
    if methods is None:
        methods = [
            'random', 'lc', 'entropy', 'cw', 'hl', 'el2n',
            'dens', 'kctr', 'kpur', 'cfail', 'deterministic',
            'det_basic_shap', 'mix50', 'mix50_basic', 'mix50_random'
        ]

    # Get run directories
    run_dirs = [Path(d) for d in glob.glob(runs_pattern)]

    if run_filter:
        if run_filter == "static":
            clean_dirs = []
            for d in run_dirs:
                parts = d.name.split('_')
                if len(parts) >= 3 and parts[-1] == "static" and parts[-2].isdigit():
                    ds_prefix = "_".join(parts[:-2])
                    valid_ds = ['ade_corpus', 'amazon', 'imdb', 'sst2', 'yelp', 'ecthr', 'agnews', 'civil_comments', 'tweet_eval', 'ag_mc']
                    if ds_prefix in valid_ds:
                        clean_dirs.append(d)
            run_dirs = clean_dirs
        else:
            run_dirs = [d for d in run_dirs if run_filter in str(d)]

    # Group runs by dataset
    dataset_runs = {}
    for run_dir in run_dirs:
        run_name = run_dir.name

        if 'old_runs' in str(run_dir):
            continue

        if 'ade_corpus' in run_name:
            dataset = 'ADE Corpus'
        elif 'amazon' in run_name:
            dataset = 'Amazon Polarity'
        elif 'imdb' in run_name:
            dataset = 'IMDB Reviews'
        elif 'sst2' in run_name:
            dataset = 'SST-2'
        elif 'yelp' in run_name:
            dataset = 'Yelp Polarity'
        elif 'ecthr' in run_name:
            dataset = 'ECtHR'
        elif 'agnews' in run_name:
            dataset = 'AG News'
        elif 'civil_comments' in run_name:
            dataset = 'Civil Comments'
        elif 'tweet_eval' in run_name:
            dataset = 'Tweet Eval'
        else:
            continue

        if dataset not in dataset_runs:
            dataset_runs[dataset] = []
        dataset_runs[dataset].append(run_dir)

    print(f"Found {len(run_dirs)} runs across {len(dataset_runs)} datasets")
    for dataset, runs in dataset_runs.items():
        print(f"  {dataset}: {len(runs)} runs")

    # Run analysis for each dataset and method
    all_results = []

    for dataset, runs in dataset_runs.items():
        print(f"\nAnalyzing {dataset}...")

        for method in tqdm(methods, desc="Methods"):
            result = aggregate_mcnemar_across_runs(runs, baseline_method, method)

            if result['n_runs'] == 0:
                continue

            all_results.append({
                'dataset': dataset,
                'method': method,
                'vs_baseline': baseline_method,
                'n_runs': result['n_runs'],
                'total_n_01': result['total_n_01'],  # baseline wrong, method correct
                'total_n_10': result['total_n_10'],  # baseline correct, method wrong
                'total_discordant': result['total_discordant'],
                'net_improvement': result['total_n_01'] - result['total_n_10'],
                'aggregated_statistic': result['aggregated_statistic'],
                'p_value': result['aggregated_p_value'],
                'significant_05': result['significant_at_05'],
                'significant_01': result['significant_at_01'],
                'winner': result['winner']
            })

    df = pd.DataFrame(all_results)

    if len(df) == 0:
        print("Warning: No results found!")
        return df

    # Apply Holm-Bonferroni correction per dataset
    df['significant_corrected'] = False
    for dataset in df['dataset'].unique():
        mask = df['dataset'] == dataset
        p_vals = df.loc[mask, 'p_value'].tolist()
        corrected = holm_bonferroni_correction(p_vals)
        df.loc[mask, 'significant_corrected'] = corrected

    # Sort by dataset and improvement
    df = df.sort_values(['dataset', 'net_improvement'], ascending=[True, False])

    # Save results
    df.to_csv(output_file, index=False)
    print(f"\nSaved aggregated McNemar results to {output_file}")

    return df


def create_pairwise_comparison_table(runs_pattern: str = "runs/*/",
                                     run_filter: str = None,
                                     methods: List[str] = None,
                                     output_file: str = "pairwise_mcnemar.csv") -> pd.DataFrame:
    """
    Create pairwise McNemar comparison between our methods and baselines.

    Args:
        runs_pattern: Glob pattern for run directories
        run_filter: Filter runs by substring
        methods: Methods to compare
        output_file: Output CSV path

    Returns:
        DataFrame with pairwise comparison results
    """
    our_methods = ['deterministic', 'det_basic_shap', 'mix50', 'mix50_basic']
    baseline_methods = ['random', 'lc', 'el2n', 'cw', 'hl']

    if methods:
        our_methods = [m for m in methods if m in our_methods]
        baseline_methods = [m for m in methods if m in baseline_methods]

    # Get run directories
    run_dirs = [Path(d) for d in glob.glob(runs_pattern)]

    if run_filter:
        if run_filter == "static":
            clean_dirs = []
            for d in run_dirs:
                parts = d.name.split('_')
                if len(parts) >= 3 and parts[-1] == "static" and parts[-2].isdigit():
                    ds_prefix = "_".join(parts[:-2])
                    valid_ds = ['ade_corpus', 'amazon', 'imdb', 'sst2', 'yelp', 'ecthr', 'agnews', 'civil_comments', 'tweet_eval', 'ag_mc']
                    if ds_prefix in valid_ds:
                        clean_dirs.append(d)
            run_dirs = clean_dirs
        else:
            run_dirs = [d for d in run_dirs if run_filter in str(d)]

    # Group runs by dataset
    dataset_runs = {}
    for run_dir in run_dirs:
        run_name = run_dir.name

        if 'ade_corpus' in run_name:
            dataset = 'ADE Corpus'
        elif 'amazon' in run_name:
            dataset = 'Amazon Polarity'
        elif 'imdb' in run_name:
            dataset = 'IMDB Reviews'
        elif 'sst2' in run_name:
            dataset = 'SST-2'
        elif 'yelp' in run_name:
            dataset = 'Yelp Polarity'
        elif 'ecthr' in run_name:
            dataset = 'ECtHR'
        elif 'agnews' in run_name:
            dataset = 'AG News'
        elif 'civil_comments' in run_name:
            dataset = 'Civil Comments'
        elif 'tweet_eval' in run_name:
            dataset = 'Tweet Eval'
        else:
            continue

        if dataset not in dataset_runs:
            dataset_runs[dataset] = []
        dataset_runs[dataset].append(run_dir)

    # Run pairwise comparisons
    all_results = []

    for dataset, runs in dataset_runs.items():
        for our_method in our_methods:
            for baseline in baseline_methods:
                result = aggregate_mcnemar_across_runs(runs, baseline, our_method)

                if result['n_runs'] == 0:
                    continue

                all_results.append({
                    'dataset': dataset,
                    'our_method': our_method,
                    'baseline': baseline,
                    'n_runs': result['n_runs'],
                    'our_wins': result['total_n_01'],  # baseline wrong, ours correct
                    'baseline_wins': result['total_n_10'],  # baseline correct, ours wrong
                    'net_improvement': result['total_n_01'] - result['total_n_10'],
                    'p_value': result['aggregated_p_value'],
                    'significant_05': result['significant_at_05'],
                    'winner': result['winner']
                })

    df = pd.DataFrame(all_results)

    if len(df) > 0:
        df.to_csv(output_file, index=False)
        print(f"Saved pairwise comparison to {output_file}")

    return df


def print_summary(df: pd.DataFrame):
    """Print summary of aggregated McNemar results."""
    print("\n" + "=" * 80)
    print("AGGREGATED MCNEMAR ANALYSIS SUMMARY")
    print("=" * 80)

    for dataset in df['dataset'].unique():
        print(f"\n### {dataset} ###")
        subset = df[df['dataset'] == dataset].copy()
        subset = subset.sort_values('net_improvement', ascending=False)

        print(f"{'Method':<20} {'Net Impr':<10} {'p-value':<12} {'Sig (corr)':<12} {'Winner':<15}")
        print("-" * 70)

        for _, row in subset.iterrows():
            sig_marker = "**" if row['significant_corrected'] else ("*" if row['significant_05'] else "")
            print(f"{row['method']:<20} {row['net_improvement']:<10} {row['p_value']:<12.4f} {sig_marker:<12} {row['winner']:<15}")


def main(run_filter: str = None):
    """Main execution function."""
    print("=" * 80)
    print("Aggregated McNemar Analysis for Publication")
    print("=" * 80)

    if run_filter:
        print(f"Filtering for runs containing: '{run_filter}'")

    # Run aggregated analysis vs baseline
    print("\n[1/2] Running aggregated McNemar analysis vs baseline...")
    df = run_aggregated_analysis(
        runs_pattern="runs/*/",
        run_filter=run_filter,
        output_file="aggregated_mcnemar_results.csv"
    )

    if len(df) > 0:
        print_summary(df)

    # Run pairwise comparisons
    print("\n[2/2] Running pairwise comparisons (our methods vs baselines)...")
    pairwise_df = create_pairwise_comparison_table(
        runs_pattern="runs/*/",
        run_filter=run_filter,
        output_file="pairwise_mcnemar.csv"
    )

    print("\n" + "=" * 80)
    print("Analysis complete! Generated files:")
    print("  - aggregated_mcnemar_results.csv: Methods vs baseline")
    print("  - pairwise_mcnemar.csv: Our methods vs each baseline")
    print("=" * 80)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Aggregated McNemar analysis")
    parser.add_argument("--filter", type=str, default=None,
                        help="Filter runs to those containing this string (e.g., 'static')")
    args = parser.parse_args()
    main(run_filter=args.filter)
