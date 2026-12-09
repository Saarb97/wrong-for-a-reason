"""Bootstrap confidence interval analysis for experiment results."""

import pandas as pd
import numpy as np
import scipy.stats as stats
from pathlib import Path
from typing import Dict, List, Tuple
import glob
from tqdm import tqdm


def bootstrap_accuracy_with_indices(is_correct: np.ndarray,
                                    indices: List[np.ndarray],
                                    confidence_level: float = 0.95) -> Tuple[float, float, float]:
    """Calculate bootstrap CI using pre-computed 1D indices (highly optimized 1D memory access)."""
    n_iterations = len(indices)
    accuracies = np.zeros(n_iterations, dtype=np.float32)
    
    for i in range(n_iterations):
        accuracies[i] = is_correct[indices[i]].mean()

    mean_acc = float(accuracies.mean())

    # Calculate confidence interval using percentile method
    alpha = 1 - confidence_level
    ci_lower = float(np.percentile(accuracies, alpha/2 * 100))
    ci_upper = float(np.percentile(accuracies, (1 - alpha/2) * 100))

    return mean_acc, ci_lower, ci_upper


def bootstrap_accuracy(y_true: np.ndarray, y_pred: np.ndarray,
                       n_iterations: int = 1000,
                       confidence_level: float = 0.95,
                       random_state: int = 42) -> Tuple[float, float, float]:
    """Calculate bootstrap CI for accuracy (highly optimized & memory-efficient)."""
    rng = np.random.RandomState(random_state)
    n_samples = len(y_true)
    is_correct = (y_true == y_pred)
    indices = [rng.randint(0, n_samples, size=n_samples, dtype=np.int32) for _ in range(n_iterations)]
    return bootstrap_accuracy_with_indices(is_correct, indices, confidence_level)


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h effect size for difference in proportions (arcsin transformation)."""
    phi1 = 2 * np.arcsin(np.sqrt(p1))
    phi2 = 2 * np.arcsin(np.sqrt(p2))
    return phi1 - phi2


def analyze_single_run(run_dir: Path, methods: List[str]) -> Dict:
    """Analyze single run with bootstrap CI (optimizing memory allocations by sharing indices)."""
    results = {}
    indices = None
    n_iterations = 1000
    random_state = 42

    from utils import load_predictions
    for method in methods:
        try:
            df = load_predictions(run_dir, method)
        except Exception:
            continue

        if 'label' not in df.columns or 'pred' not in df.columns:
            continue

        y_true = df['label'].values
        y_pred = df['pred'].values
        n_samples = len(y_true)

        # Generate 1D indices once per run directory
        if indices is None or len(indices[0]) != n_samples:
            rng = np.random.RandomState(random_state)
            indices = [rng.randint(0, n_samples, size=n_samples, dtype=np.int32) for _ in range(n_iterations)]

        is_correct = (y_true == y_pred)
        mean_acc, ci_lower, ci_upper = bootstrap_accuracy_with_indices(is_correct, indices)

        results[method] = {
            'accuracy': mean_acc,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'ci_width': ci_upper - ci_lower,
            'n_samples': n_samples
        }

    return results


def aggregate_bootstrap_results(runs_pattern: str = "runs/*/",
                                methods: List[str] = None,
                                output_file: str = "bootstrap_results.csv",
                                run_filter: str = None) -> pd.DataFrame:
    """Aggregate bootstrap results across all experiment runs."""
    if methods is None:
        # Auto-detect methods from first run
        methods = [
            'baseline_no_aug', 'random', 'lc', 'entropy', 'cw', 'hl', 'el2n',
            'dens', 'kctr', 'kpur', 'cfail', 'deterministic', 'det_basic_shap',
            'mix50', 'mix50_basic', 'mix50_random'
        ]

    cached_results = []
    cached_runs = set()
    output_path = Path(output_file)
    if output_path.exists():
        try:
            cache_df = pd.read_csv(output_path)
            if len(cache_df) > 0 and "run" in cache_df.columns:
                cached_runs = set(cache_df["run"].unique())
                cached_results = cache_df.to_dict('records')
                print(f"Loaded {len(cached_runs)} already analyzed runs from cache.")
        except Exception as e:
            print(f"Warning: Could not load cache from {output_file}: {e}")

    run_dirs = glob.glob(runs_pattern)

    # Apply run filter if specified
    if run_filter:
        if run_filter == "static":
            clean_dirs = []
            for d in run_dirs:
                run_name = Path(d).name
                parts = run_name.split('_')
                if len(parts) >= 3 and parts[-1] == "static" and parts[-2].isdigit():
                    ds_prefix = "_".join(parts[:-2])
                    valid_ds = ['ade_corpus', 'amazon', 'imdb', 'agnews', 'civil_comments', 'tweet_eval']
                    if ds_prefix in valid_ds:
                        clean_dirs.append(d)
            run_dirs = clean_dirs
        else:
            run_dirs = [d for d in run_dirs if run_filter in d]

    # Filter out already cached runs
    run_dirs = [d for d in run_dirs if Path(d).name not in cached_runs]

    print(f"Found {len(run_dirs)} experiment runs to analyze")

    if len(run_dirs) > 0:
        from joblib import Parallel, delayed

        def process_one_run(run_dir_str):
            run_dir = Path(run_dir_str)
            run_name = run_dir.name

            # Skip old runs
            if 'old_runs' in str(run_dir):
                return []

            # Extract dataset and run number
            dataset = None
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
                return []

            # Analyze this run
            run_results = analyze_single_run(run_dir, methods)

            # Format results
            rows = []
            for method, stats in run_results.items():
                rows.append({
                    'run': run_name,
                    'dataset': dataset,
                    'method': method,
                    'accuracy': stats['accuracy'],
                    'ci_lower': stats['ci_lower'],
                    'ci_upper': stats['ci_upper'],
                    'ci_width': stats['ci_width'],
                    'n_samples': stats['n_samples']
                })
            return rows

        print("Analyzing runs in parallel...")
        results_lists = Parallel(n_jobs=-1)(
            delayed(process_one_run)(d) for d in tqdm(run_dirs, desc="Processing runs")
        )
        
        # Flatten and combine with cached results
        new_results = [row for sublist in results_lists for row in sublist]
        all_results = cached_results + new_results
    else:
        all_results = cached_results

    # Convert to DataFrame and save
    df = pd.DataFrame(all_results)
    if len(df) > 0:
        df.to_csv(output_file, index=False)

    # Convert to DataFrame
    df = pd.DataFrame(all_results)

    if len(df) == 0:
        print("Warning: No results found!")
        return df

    # Save raw results
    df.to_csv(output_file, index=False)
    print(f"\nSaved bootstrap results to {output_file}")

    return df


def calculate_effect_sizes(df: pd.DataFrame,
                           baseline_method: str = 'baseline_no_aug',
                           output_file: str = "effect_sizes.csv") -> pd.DataFrame:
    """Calculate Cohen's h effect sizes comparing each method to baseline."""
    effect_sizes = []

    for dataset in df['dataset'].unique():
        for run in df[df['dataset'] == dataset]['run'].unique():
            # Get baseline accuracy for this run
            baseline_df = df[(df['run'] == run) & (df['method'] == baseline_method)]

            if len(baseline_df) == 0:
                continue

            baseline_acc = baseline_df.iloc[0]['accuracy']

            # Calculate effect size for each method
            for method in df['method'].unique():
                if method == baseline_method:
                    continue

                method_df = df[(df['run'] == run) & (df['method'] == method)]

                if len(method_df) == 0:
                    continue

                method_acc = method_df.iloc[0]['accuracy']

                # Calculate Cohen's h
                h = cohens_h(method_acc, baseline_acc)

                effect_sizes.append({
                    'run': run,
                    'dataset': dataset,
                    'method': method,
                    'baseline_acc': baseline_acc,
                    'method_acc': method_acc,
                    'cohens_h': h,
                    'effect_size_interpretation': interpret_cohens_h(h)
                })

    es_df = pd.DataFrame(effect_sizes)

    if len(es_df) > 0:
        es_df.to_csv(output_file, index=False)
        print(f"Saved effect sizes to {output_file}")

    return es_df


def interpret_cohens_h(h: float) -> str:
    """Interpret Cohen's h effect size magnitude."""
    abs_h = abs(h)
    if abs_h < 0.2:
        return "negligible"
    elif abs_h < 0.5:
        return "small"
    elif abs_h < 0.8:
        return "medium"
    else:
        return "large"


def summarize_by_dataset(df: pd.DataFrame,
                         output_file: str = "bootstrap_summary_by_dataset.csv") -> pd.DataFrame:
    """Summarize bootstrap results by dataset (aggregating across runs)."""
    summary = []

    for dataset in df['dataset'].unique():
        for method in df['method'].unique():
            subset = df[(df['dataset'] == dataset) & (df['method'] == method)]

            if len(subset) == 0:
                continue

            # Aggregate across runs
            mean_acc = subset['accuracy'].mean()
            std_acc = subset['accuracy'].std()

            # Average CI width (indicates precision)
            mean_ci_width = subset['ci_width'].mean()

            # Range of CI across runs
            min_ci_lower = subset['ci_lower'].min()
            max_ci_upper = subset['ci_upper'].max()

            n_runs = len(subset)
            if n_runs > 1:
                sem = std_acc / np.sqrt(n_runs)
                t_crit = stats.t.ppf(0.975, df=n_runs - 1)
                ci_lower = mean_acc - t_crit * sem
                ci_upper = mean_acc + t_crit * sem
            else:
                ci_lower = mean_acc
                ci_upper = mean_acc

            summary.append({
                'dataset': dataset,
                'method': method,
                'mean_accuracy': mean_acc,
                'std_accuracy': std_acc if n_runs > 1 else 0.0,
                'mean_ci_width': mean_ci_width,
                'aggregate_ci_lower': ci_lower,
                'aggregate_ci_upper': ci_upper,
                'n_runs': n_runs
            })

    summary_df = pd.DataFrame(summary)

    if len(summary_df) > 0:
        summary_df.to_csv(output_file, index=False)
        print(f"Saved dataset summary to {output_file}")

    return summary_df


def create_publication_table(summary_df: pd.DataFrame,
                            effect_sizes_df: pd.DataFrame,
                            output_file: str = "publication_table_1.csv") -> pd.DataFrame:
    """Create publication-ready table with mean [95% CI] and effect sizes."""
    # Method name mapping for publication
    method_names = {
        'baseline_no_aug': 'Baseline (No Aug)',
        'random': 'Random',
        'lc': 'Least Confidence',
        'entropy': 'Entropy',
        'cw': 'Confident Wrong',
        'hl': 'High Loss',
        'el2n': 'EL2N',
        'dens': 'Density',
        'kctr': 'K-Center',
        'kpur': 'KNN Purity',
        'cfail': 'Cluster Failure',
        'deterministic': 'Ours (Deterministic)',
        'det_basic_shap': 'Ours (Pure)',
        'mix50': 'Ours (Mix50)',
        'mix50_basic': 'Ours (Mix50-Basic)',
        'mix50_random': 'LC + Random'
    }

    # Handle empty effect sizes dataframe
    if len(effect_sizes_df) == 0:
        print("Warning: No effect sizes calculated. Creating table without effect sizes.")
        es_summary = pd.DataFrame(columns=['dataset', 'method', 'cohens_h', 'effect_size_interpretation'])
    else:
        # Aggregate effect sizes by dataset and method
        es_summary = effect_sizes_df.groupby(['dataset', 'method']).agg({
            'cohens_h': 'mean',
            'effect_size_interpretation': lambda x: x.mode()[0] if len(x) > 0 else 'unknown'
        }).reset_index()

    # Merge summary with effect sizes
    pub_table = summary_df.merge(es_summary, on=['dataset', 'method'], how='left')

    # Format for publication
    pub_table['Method'] = pub_table['method'].map(method_names)
    pub_table['Accuracy (%)'] = pub_table.apply(
        lambda row: f"{row['mean_accuracy']*100:.2f} [{row['aggregate_ci_lower']*100:.2f}, {row['aggregate_ci_upper']*100:.2f}]",
        axis=1
    )
    pub_table['Effect Size'] = pub_table.apply(
        lambda row: f"{row['cohens_h']:.3f} ({row['effect_size_interpretation']})"
        if pd.notna(row.get('cohens_h')) else 'N/A',
        axis=1
    )

    # Select and order columns
    pub_table = pub_table[['dataset', 'Method', 'Accuracy (%)', 'Effect Size', 'n_runs']]

    # Pivot by dataset
    pub_table_wide = pub_table.pivot(index='Method', columns='dataset', values='Accuracy (%)')

    # Add effect size column (using first dataset as reference)
    first_dataset = pub_table['dataset'].iloc[0]
    effect_size_col = pub_table[pub_table['dataset'] == first_dataset][['Method', 'Effect Size']].set_index('Method')
    pub_table_wide = pub_table_wide.merge(effect_size_col, left_index=True, right_index=True, how='left')

    # Reorder columns: datasets, then effect size
    dataset_cols = [col for col in pub_table_wide.columns if col != 'Effect Size']
    pub_table_wide = pub_table_wide[dataset_cols + ['Effect Size']]

    pub_table_wide.to_csv(output_file)
    print(f"Saved publication table to {output_file}")

    return pub_table_wide


def main(run_filter: str = None):
    """Run bootstrap analysis pipeline."""
    print("=" * 80)
    print("Bootstrap Confidence Interval Analysis for A* Publication Standards")
    print("=" * 80)

    if run_filter:
        print(f"Filtering for runs containing: '{run_filter}'")

    # Step 1: Bootstrap analysis
    print("\n[Step 1/5] Running bootstrap analysis on experiment runs...")
    bootstrap_df = aggregate_bootstrap_results(
        runs_pattern="runs/*/",
        output_file="bootstrap_results.csv",
        run_filter=run_filter
    )

    if len(bootstrap_df) == 0:
        print("ERROR: No results found. Check that experiment runs exist in 'runs/' directory")
        return

    print(f"Analyzed {len(bootstrap_df)} method-run combinations")

    # Step 2: Calculate effect sizes
    print("\n[Step 2/5] Calculating effect sizes (Cohen's h)...")
    effect_sizes_df = calculate_effect_sizes(
        bootstrap_df,
        baseline_method='baseline_no_aug',
        output_file="effect_sizes.csv"
    )

    print(f"Calculated {len(effect_sizes_df)} effect sizes")

    # Step 3: Summarize by dataset
    print("\n[Step 3/5] Summarizing results by dataset...")
    summary_df = summarize_by_dataset(
        bootstrap_df,
        output_file="bootstrap_summary_by_dataset.csv"
    )

    # Step 4: Create publication table
    print("\n[Step 4/5] Creating publication-ready Table 1...")
    pub_table = create_publication_table(
        summary_df,
        effect_sizes_df,
        output_file="publication_table_1_bootstrap.csv"
    )

    print("\n[Step 5/5] Summary statistics:")
    print("\nMean effect sizes by method (across all datasets):")
    if len(effect_sizes_df) > 0:
        es_by_method = effect_sizes_df.groupby('method')['cohens_h'].agg(['mean', 'std', 'count'])
        es_by_method = es_by_method.sort_values('mean', ascending=False)
        print(es_by_method.head(10))

    print("\n" + "=" * 80)
    print("Analysis complete! Generated files:")
    print("  - bootstrap_results.csv: Per-run bootstrap CIs")
    print("  - effect_sizes.csv: Cohen's h effect sizes")
    print("  - bootstrap_summary_by_dataset.csv: Aggregated by dataset")
    print("  - publication_table_1_bootstrap.csv: Publication-ready table")
    print("=" * 80)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Bootstrap analysis for experiment results")
    parser.add_argument("--filter", type=str, default=None,
                        help="Filter runs to those containing this string (e.g., 'static')")
    args = parser.parse_args()
    main(run_filter=args.filter)
