"""Permutation test for non-random error clustering in semantic feature space."""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
import glob
from scipy import stats
from dataclasses import dataclass
import sys
from joblib import Parallel, delayed

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import get_cpu_cores


@dataclass
class PermutationTestResult:
    """Results from a single permutation test."""
    feature: str
    direction: str  # 'high' or 'low'
    observed_lift: float
    observed_error_rate_in_slice: float
    observed_error_rate_overall: float
    null_mean: float
    null_std: float
    p_value: float
    effect_size_z: float  # (observed - null_mean) / null_std
    n_slice: int
    n_total: int
    percentile: int

    def is_significant(self, alpha: float = 0.01) -> bool:
        return self.p_value < alpha

    def to_dict(self) -> dict:
        return {
            'feature': self.feature,
            'direction': self.direction,
            'observed_lift': self.observed_lift,
            'observed_error_rate_slice': self.observed_error_rate_in_slice,
            'observed_error_rate_overall': self.observed_error_rate_overall,
            'null_mean_lift': self.null_mean,
            'null_std_lift': self.null_std,
            'p_value': self.p_value,
            'effect_size_z': self.effect_size_z,
            'n_slice': self.n_slice,
            'n_total': self.n_total,
            'percentile': self.percentile,
            'significant_001': self.p_value < 0.01,
            'significant_005': self.p_value < 0.05,
        }


@dataclass
class AggregatedPermutationResult:
    """Aggregated results across all features for a dataset."""
    dataset: str
    n_runs: int
    n_features_tested: int
    n_features_significant: int  # At p < 0.01
    mean_lift: float
    mean_effect_size: float
    combined_p_value: float  # Fisher's method
    aggregate_test_statistic: float
    aggregate_p_value: float
    interpretation: str

    def to_dict(self) -> dict:
        return {
            'dataset': self.dataset,
            'n_runs': self.n_runs,
            'n_features_tested': self.n_features_tested,
            'n_features_significant': self.n_features_significant,
            'pct_features_significant': self.n_features_significant / max(1, self.n_features_tested) * 100,
            'mean_lift': self.mean_lift,
            'mean_effect_size': self.mean_effect_size,
            'combined_p_value_fisher': self.combined_p_value,
            'aggregate_test_statistic': self.aggregate_test_statistic,
            'aggregate_p_value': self.aggregate_p_value,
            'interpretation': self.interpretation,
        }


def load_pool_with_errors(run_dir: Path) -> Optional[pd.DataFrame]:
    """Load pool data with error labels (1 if pred wrong, 0 otherwise)."""
    # The 0_data.csv file contains all data including NLI entailment features
    # This is the cluster 0 data file (since we use single-cluster mode)
    cluster_data_file = run_dir / "clusters" / "0_data.csv"

    if cluster_data_file.exists():
        df = pd.read_csv(cluster_data_file)
        # Compute errors from pred vs label
        if 'pred' in df.columns and 'label' in df.columns:
            df['error'] = (df['pred'] != df['label']).astype(int)
            return df
        return None

    # Fallback: try pool_predictions.csv + pool_feature_extraction.csv
    pool_pred_file = run_dir / "pool_predictions.csv"

    if not pool_pred_file.exists():
        return None

    # Load predictions to get error labels
    preds_df = pd.read_csv(pool_pred_file)
    errors = (preds_df['pred'] != preds_df['label']).astype(int)

    # Load pool features
    features_file = run_dir / "clusters" / "pool_feature_extraction.csv"
    if features_file.exists():
        features_df = pd.read_csv(features_file)
        # Merge features with errors
        if 'text' in features_df.columns and 'text' in preds_df.columns:
            merged = preds_df.merge(features_df, on='text', how='left')
        else:
            merged = pd.concat([preds_df, features_df.iloc[:len(preds_df)]], axis=1)
    else:
        merged = preds_df.copy()

    merged['error'] = errors.values
    return merged


def load_feature_reliability(run_dir: Path) -> Optional[pd.DataFrame]:
    """Load feature reliability showing which features correlate with errors."""
    fr_file = run_dir / "clusters" / "results" / "0_feature_reliability.csv"
    if not fr_file.exists():
        return None
    return pd.read_csv(fr_file)


def get_top_features(fr_df: pd.DataFrame, top_k: int = 5) -> List[Tuple[str, str, float]]:
    """Get top-k features by absolute correlation with errors."""
    fr_df = fr_df.copy()
    fr_df['abs_correlation'] = fr_df['error_correlation_rho'].abs()
    fr_df = fr_df.sort_values('abs_correlation', ascending=False).head(top_k)

    results = []
    for _, row in fr_df.iterrows():
        feature = row['feature']
        corr = row['error_correlation_rho']
        direction = 'high' if corr > 0 else 'low'
        results.append((feature, direction, corr))

    return results


def compute_lift(errors: np.ndarray, slice_mask: np.ndarray) -> Tuple[float, float, float]:
    """Compute lift: error_rate_in_slice / overall_error_rate."""
    overall_error_rate = errors.mean()

    n_slice = slice_mask.sum()
    if n_slice == 0 or overall_error_rate == 0:
        return 1.0, 0.0, overall_error_rate

    error_rate_in_slice = errors[slice_mask].mean()
    lift = error_rate_in_slice / overall_error_rate

    return lift, error_rate_in_slice, overall_error_rate


def create_slice_mask(values: pd.Series, direction: str, percentile: int = 90) -> np.ndarray:
    """Create boolean mask for slice (percentile threshold, high or low)."""
    if values.isna().all():
        return np.zeros(len(values), dtype=bool)

    if direction == 'high':
        threshold = np.nanpercentile(values.dropna(), percentile)
        return values >= threshold
    else:
        threshold = np.nanpercentile(values.dropna(), 100 - percentile)
        return values <= threshold


def permutation_test_single_feature(
    pool_df: pd.DataFrame,
    feature: str,
    direction: str,
    n_permutations: int = 1000,
    percentile: int = 90
) -> Optional[PermutationTestResult]:
    """Run permutation test for a single feature (H0: random distribution)."""
    if feature not in pool_df.columns:
        return None

    values = pool_df[feature]
    errors = pool_df['error'].values

    if values.isna().all():
        return None

    # Create slice mask
    slice_mask = create_slice_mask(values, direction, percentile)
    n_slice = slice_mask.sum()
    n_total = len(pool_df)

    if n_slice < 10:  # Too small
        return None

    # Compute observed lift
    observed_lift, observed_err_slice, overall_err = compute_lift(errors, slice_mask)

    # Permutation null distribution
    null_lifts = []
    for _ in range(n_permutations):
        # Shuffle error labels (maintain marginal error rate)
        shuffled_errors = np.random.permutation(errors)
        null_lift, _, _ = compute_lift(shuffled_errors, slice_mask)
        null_lifts.append(null_lift)

    null_lifts = np.array(null_lifts)
    null_mean = null_lifts.mean()
    null_std = null_lifts.std()

    # Compute p-value (one-sided: observed > null)
    # +1 in numerator and denominator for continuity correction
    p_value = (np.sum(null_lifts >= observed_lift) + 1) / (n_permutations + 1)

    # Effect size (z-score)
    effect_size = (observed_lift - null_mean) / (null_std + 1e-9)

    return PermutationTestResult(
        feature=feature,
        direction=direction,
        observed_lift=observed_lift,
        observed_error_rate_in_slice=observed_err_slice,
        observed_error_rate_overall=overall_err,
        null_mean=null_mean,
        null_std=null_std,
        p_value=p_value,
        effect_size_z=effect_size,
        n_slice=n_slice,
        n_total=n_total,
        percentile=percentile
    )


def run_permutation_tests_single_run(
    run_dir: Path,
    n_permutations: int = 1000,
    top_k_features: int = 5,
    percentile: int = 90,
    n_jobs: int = 1
) -> List[PermutationTestResult]:
    """Run permutation tests for a single experiment run."""

    pool_df = load_pool_with_errors(run_dir)
    if pool_df is None:
        return []

    fr_df = load_feature_reliability(run_dir)
    if fr_df is None:
        return []

    # Get top features
    top_features = get_top_features(fr_df, top_k=top_k_features)

    if n_jobs > 1 and len(top_features) > 1:
        results = Parallel(n_jobs=min(n_jobs, len(top_features)))(
            delayed(permutation_test_single_feature)(
                pool_df, feature, direction,
                n_permutations=n_permutations,
                percentile=percentile
            )
            for feature, direction, correlation in top_features
        )
        results = [r for r in results if r is not None]
    else:
        results = []
        for feature, direction, correlation in top_features:
            result = permutation_test_single_feature(
                pool_df, feature, direction,
                n_permutations=n_permutations,
                percentile=percentile
            )
            if result is not None:
                results.append(result)

    return results


def fishers_combined_pvalue(p_values: List[float]) -> float:
    """Combine p-values using Fisher's method."""
    if len(p_values) == 0:
        return 1.0

    # Clip p-values to avoid log(0)
    p_values = np.clip(p_values, 1e-10, 1.0)

    chi2_stat = -2 * np.sum(np.log(p_values))
    df = 2 * len(p_values)

    combined_p = 1 - stats.chi2.cdf(chi2_stat, df)
    return combined_p


def aggregate_results_by_dataset(
    results: List[PermutationTestResult],
    dataset: str,
    n_runs: int
) -> AggregatedPermutationResult:
    """Aggregate permutation test results for a single dataset."""

    if len(results) == 0:
        return AggregatedPermutationResult(
            dataset=dataset,
            n_runs=n_runs,
            n_features_tested=0,
            n_features_significant=0,
            mean_lift=1.0,
            mean_effect_size=0.0,
            combined_p_value=1.0,
            aggregate_test_statistic=0.0,
            aggregate_p_value=1.0,
            interpretation="No features tested"
        )

    # Compute statistics
    lifts = [r.observed_lift for r in results]
    effect_sizes = [r.effect_size_z for r in results]
    p_values = [r.p_value for r in results]

    n_significant = sum(1 for r in results if r.is_significant(0.01))

    mean_lift = np.mean(lifts)
    mean_effect = np.mean(effect_sizes)
    combined_p = fishers_combined_pvalue(p_values)

    # Aggregate test: one-sample t-test that mean lift > 1
    t_stat, t_p = stats.ttest_1samp(lifts, 1.0)
    # One-sided test (lift > 1)
    aggregate_p = t_p / 2 if t_stat > 0 else 1 - t_p / 2

    # Interpretation
    if combined_p < 0.001 and mean_effect > 2.0:
        interpretation = "STRONG: Errors cluster non-randomly (p < 0.001, effect > 2 SD)"
    elif combined_p < 0.01 and mean_effect > 1.0:
        interpretation = "MODERATE: Evidence of error clustering (p < 0.01, effect > 1 SD)"
    elif combined_p < 0.05:
        interpretation = "WEAK: Suggestive evidence of clustering (p < 0.05)"
    else:
        interpretation = "NONE: No evidence of non-random clustering"

    return AggregatedPermutationResult(
        dataset=dataset,
        n_runs=n_runs,
        n_features_tested=len(results),
        n_features_significant=n_significant,
        mean_lift=mean_lift,
        mean_effect_size=mean_effect,
        combined_p_value=combined_p,
        aggregate_test_statistic=t_stat,
        aggregate_p_value=aggregate_p,
        interpretation=interpretation
    )


def _detect_dataset(run_name: str) -> Optional[str]:
    """Detect dataset name from run directory name."""
    if 'ade_corpus' in run_name:
        return 'ADE Corpus'
    elif 'amazon' in run_name:
        return 'Amazon'
    elif 'imdb' in run_name:
        return 'IMDB'
    elif 'sst2' in run_name:
        return 'SST-2'
    elif 'yelp' in run_name:
        return 'Yelp'
    elif 'ecthr' in run_name:
        return 'ECtHR'
    elif 'agnews' in run_name:
        return 'AG News'
    elif 'civil_comments' in run_name:
        return 'Civil Comments'
    elif 'tweet_eval' in run_name:
        return 'Tweet Eval'
    return None


def _extract_run_num(run_name: str) -> int:
    """Extract run number from run directory name."""
    for p in run_name.split('_'):
        if p.isdigit():
            return int(p)
    return 0


def _process_single_run(run_dir: Path, n_permutations: int, top_k_features: int,
                         percentile: int, n_feature_jobs: int) -> List[dict]:
    """Process a single run directory. Returns list of result dicts."""
    run_name = run_dir.name
    dataset = _detect_dataset(run_name)
    if dataset is None:
        return []

    run_num = _extract_run_num(run_name)

    results = run_permutation_tests_single_run(
        run_dir,
        n_permutations=n_permutations,
        top_k_features=top_k_features,
        percentile=percentile,
        n_jobs=n_feature_jobs
    )

    rows = []
    for r in results:
        row = r.to_dict()
        row['dataset'] = dataset
        row['run'] = run_num
        row['run_dir'] = str(run_dir)
        row['_result_obj'] = r
        rows.append(row)
    return rows


def run_all_permutation_tests(
    runs_pattern: str = "runs/*_static/",
    n_permutations: int = 1000,
    top_k_features: int = 5,
    percentile: int = 90
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run permutation tests on all experiments (parallelized)."""
    run_dirs = [Path(d) for d in glob.glob(runs_pattern)]
    run_dirs = [d for d in run_dirs if d.is_dir() and 'old_runs' not in str(d)]
    if "*_static" in runs_pattern:
        run_dirs = [d for d in run_dirs if d.name.split('_')[-2].isdigit()]
    print(f"Found {len(run_dirs)} experiment runs")

    n_cpus = get_cpu_cores()
    n_runs = len(run_dirs)

    # Decide parallelism strategy: parallelize across runs, with features
    # parallelized within each run if there are spare cores
    if n_runs >= n_cpus:
        n_run_jobs = n_cpus
        n_feature_jobs = 1
    else:
        n_run_jobs = n_runs
        n_feature_jobs = max(1, n_cpus // max(1, n_runs))

    print(f"Using {n_run_jobs} parallel run jobs, {n_feature_jobs} feature jobs per run ({n_cpus} CPUs)")

    all_run_rows = Parallel(n_jobs=n_run_jobs)(
        delayed(_process_single_run)(
            run_dir, n_permutations, top_k_features, percentile, n_feature_jobs
        )
        for run_dir in run_dirs
    )

    # Flatten
    all_feature_results = []
    dataset_results = {}
    for run_rows in all_run_rows:
        for row in run_rows:
            result_obj = row.pop('_result_obj')
            all_feature_results.append(row)
            dataset = row['dataset']
            if dataset not in dataset_results:
                dataset_results[dataset] = []
            dataset_results[dataset].append(result_obj)

    # Create feature-level DataFrame
    feature_df = pd.DataFrame(all_feature_results)

    # Aggregate by dataset
    aggregated_results = []
    for dataset, results in dataset_results.items():
        n_runs = len(set(r['run'] for r in all_feature_results if r['dataset'] == dataset))
        agg = aggregate_results_by_dataset(results, dataset, n_runs)
        aggregated_results.append(agg.to_dict())

    aggregated_df = pd.DataFrame(aggregated_results)

    return feature_df, aggregated_df


def print_results(feature_df: pd.DataFrame, aggregated_df: pd.DataFrame):
    """Print formatted results."""
    print("\n" + "=" * 90)
    print("PERMUTATION TEST RESULTS: Non-Random Error Clustering")
    print("=" * 90)
    print("\nH0: Errors are randomly distributed with respect to semantic features")
    print("H1: Errors cluster in high-semantic-score regions (lift > 1)")
    print("=" * 90)

    # Dataset-level summary
    print("\n### DATASET-LEVEL SUMMARY ###\n")
    print(f"{'Dataset':<15} {'N Runs':>8} {'Features':>10} {'Signif':>8} {'Mean Lift':>12} {'Effect (z)':>12} {'Combined p':>12} {'Result':>10}")
    print("-" * 100)

    for _, row in aggregated_df.iterrows():
        signif_pct = row['pct_features_significant']
        result = "PASS" if row['combined_p_value_fisher'] < 0.01 else "FAIL"

        print(f"{row['dataset']:<15} {row['n_runs']:>8} {row['n_features_tested']:>10} "
              f"{signif_pct:>7.1f}% {row['mean_lift']:>11.2f}x {row['mean_effect_size']:>11.2f} "
              f"{row['combined_p_value_fisher']:>11.2e} {result:>10}")

    print("\n" + "-" * 100)
    print("\nInterpretations:")
    for _, row in aggregated_df.iterrows():
        print(f"  {row['dataset']}: {row['interpretation']}")

    # Feature-level details
    print("\n\n### TOP FEATURES BY EFFECT SIZE ###\n")

    if len(feature_df) > 0:
        # Group by dataset and show top features
        for dataset in feature_df['dataset'].unique():
            ds_df = feature_df[feature_df['dataset'] == dataset]
            ds_df = ds_df.sort_values('effect_size_z', ascending=False)

            print(f"\n{dataset}:")
            print(f"  {'Feature':<40} {'Direction':>10} {'Lift':>8} {'Effect(z)':>10} {'p-value':>12}")
            print("  " + "-" * 85)

            for _, row in ds_df.head(5).iterrows():
                signif = "**" if row['p_value'] < 0.01 else ("*" if row['p_value'] < 0.05 else "")
                print(f"  {row['feature'][:40]:<40} {row['direction']:>10} "
                      f"{row['observed_lift']:>7.2f}x {row['effect_size_z']:>9.2f} "
                      f"{row['p_value']:>11.3e} {signif}")

    # Success criteria check
    print("\n\n### SUCCESS CRITERIA CHECK ###\n")

    n_datasets_pass = sum(1 for _, row in aggregated_df.iterrows()
                          if row['combined_p_value_fisher'] < 0.01)
    n_datasets = len(aggregated_df)

    print("Criterion: p < 0.01 for at least 2/3 datasets")
    print(f"Result: {n_datasets_pass}/{n_datasets} datasets pass")

    if n_datasets_pass >= 2:
        print("\nCONCLUSION: EVIDENCE SUPPORTS semantic weak regions exist")
        print("  Errors cluster non-randomly in semantic feature space.")
    else:
        print("\nCONCLUSION: INSUFFICIENT evidence for semantic weak regions")
        print("  Error clustering is not statistically significant across datasets.")


def main(
    runs_pattern: str = "runs/*_static/",
    n_permutations: int = 1000,
    top_k_features: int = 5,
    percentile: int = 90,
    output_dir: str = "."
):
    """Main function to run all permutation tests."""

    print(f"Running permutation tests with {n_permutations} permutations")
    print(f"Testing top-{top_k_features} features at {100-percentile}% coverage (p{percentile})")

    # Run tests
    feature_df, aggregated_df = run_all_permutation_tests(
        runs_pattern=runs_pattern,
        n_permutations=n_permutations,
        top_k_features=top_k_features,
        percentile=percentile
    )

    # Save results
    output_path = Path(output_dir)

    feature_file = output_path / "permutation_test_features.csv"
    feature_df.to_csv(feature_file, index=False)
    print(f"\nSaved feature-level results to {feature_file}")

    agg_file = output_path / "permutation_test_summary.csv"
    aggregated_df.to_csv(agg_file, index=False)
    print(f"Saved aggregated results to {agg_file}")

    # Print results
    print_results(feature_df, aggregated_df)

    return feature_df, aggregated_df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Permutation test for non-random error clustering")
    parser.add_argument("--pattern", type=str, default="runs/*_static/",
                        help="Glob pattern for experiment directories")
    parser.add_argument("--n_permutations", type=int, default=1000,
                        help="Number of permutations for null distribution")
    parser.add_argument("--top_k", type=int, default=5,
                        help="Number of top features to test")
    parser.add_argument("--percentile", type=int, default=90,
                        help="Percentile threshold for slices (90 = top 10%)")
    parser.add_argument("--output", type=str, default=".",
                        help="Output directory for results")

    args = parser.parse_args()

    main(
        runs_pattern=args.pattern,
        n_permutations=args.n_permutations,
        top_k_features=args.top_k,
        percentile=args.percentile,
        output_dir=args.output
    )
