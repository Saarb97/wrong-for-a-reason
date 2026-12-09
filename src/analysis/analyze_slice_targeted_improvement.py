"""
Analyze whether targeting semantic slices improves accuracy ON THOSE SPECIFIC SLICES.

Key question: If we identify feature X as a weak spot and target it,
does accuracy on test samples with high feature X improve more than LC?

This is the core proof: targeted repair vs shotgun repair.

NEW (2026-01-26): Added Specificity Ratio analysis.
Specificity = Improvement_in_slice / Improvement_outside_slice
- If specificity > 1.5: Concentrated improvement (targeting works)
- If specificity ~ 1.0: Uniform improvement (no targeting effect)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import glob
from scipy import stats
from tqdm import tqdm


def load_feature_reliability(run_dir: Path) -> Optional[pd.DataFrame]:
    """Load feature reliability analysis showing which features correlate with errors."""
    fr_file = run_dir / "clusters" / "results" / "0_feature_reliability.csv"
    if not fr_file.exists():
        return None
    return pd.read_csv(fr_file)


def load_feature_directions(run_dir: Path) -> Optional[Dict[str, str]]:
    """
    Load feature directions from 0_feature_reliability.csv.

    Positive correlation = 'high' values correlate with errors (select high percentile)
    Negative correlation = 'low' values correlate with errors (select low percentile)

    Returns:
        Dictionary mapping feature name to direction ('high' or 'low')
    """
    fr_file = run_dir / "clusters" / "results" / "0_feature_reliability.csv"
    if not fr_file.exists():
        return None

    fr_df = pd.read_csv(fr_file)
    directions = {}
    for _, row in fr_df.iterrows():
        feature = row['feature']
        rho = row['error_correlation_rho']
        # Positive correlation means HIGH values correlate with errors
        # Negative correlation means LOW values correlate with errors
        directions[feature] = 'high' if rho > 0 else 'low'
    return directions


def load_test_with_features(run_dir: Path) -> Optional[pd.DataFrame]:
    """Load test data which includes semantic features (NLI entailment scores)."""
    test_file = run_dir / "test.csv"
    if not test_file.exists():
        return None
    return pd.read_csv(test_file)


def load_predictions(run_dir: Path, method: str) -> Optional[pd.DataFrame]:
    """Load predictions for a given method."""
    import sys
    # Add parent directory to path to import utils
    parent_dir = str(run_dir.resolve().parents[1])
    if parent_dir not in sys.path:
        sys.path.append(parent_dir)
    from utils import load_predictions as utils_load_predictions
    try:
        method_name = "baseline_no_aug" if method == "baseline" else method
        return utils_load_predictions(run_dir, method_name)
    except Exception:
        return None


def get_high_lift_features(fr_df: pd.DataFrame,
                           min_lift: float = 1.2,
                           min_correlation: float = 0.05,
                           top_k: int = 10) -> Tuple[List[str], Dict[str, str]]:
    """
    Get features with high lift (error concentration).

    Now considers BOTH positive and negative correlations, since:
    - Positive correlation: HIGH feature values -> more errors
    - Negative correlation: LOW feature values -> more errors

    Returns:
        Tuple of (list of feature names, dict mapping feature -> direction)
    """
    # Compute absolute correlation for filtering and ranking
    fr_df = fr_df.copy()
    fr_df['abs_correlation'] = fr_df['error_correlation_rho'].abs()

    # Filter for features that correlate with errors (either direction)
    fr_df = fr_df[fr_df['abs_correlation'] > min_correlation].copy()

    # Compute lift if not present
    if 'lift' not in fr_df.columns and 'slice_error_rate' in fr_df.columns and 'global_error_rate' in fr_df.columns:
        fr_df['lift'] = fr_df['slice_error_rate'] / fr_df['global_error_rate']

    # Sort by absolute correlation (strongest signals first)
    fr_df = fr_df.sort_values('abs_correlation', ascending=False)

    # Get top features and their directions
    top_df = fr_df.head(top_k)
    features = top_df['feature'].tolist()

    # Build direction dict: positive rho = 'high', negative rho = 'low'
    directions = {}
    for _, row in top_df.iterrows():
        feature = row['feature']
        rho = row['error_correlation_rho']
        directions[feature] = 'high' if rho > 0 else 'low'

    return features, directions


def identify_slice_samples(test_df: pd.DataFrame,
                           feature: str,
                           direction: str = 'high',
                           percentile: float = 75) -> pd.Series:
    """
    Identify which test samples are in a semantic slice.

    For 'high' direction: selects samples with feature values >= high percentile
    For 'low' direction: selects samples with feature values <= low percentile

    Args:
        test_df: Test dataframe with feature columns
        feature: Name of the feature column
        direction: 'high' or 'low' - determines which tail of the distribution to select
        percentile: Percentile threshold (e.g., 75 means top/bottom 25%)

    Returns:
        Boolean Series indicating slice membership
    """
    if feature not in test_df.columns:
        return pd.Series(False, index=test_df.index)

    values = test_df[feature]
    if values.isna().all():
        return pd.Series(False, index=test_df.index)

    if direction == 'high':
        # High values correlate with errors -> select samples with HIGH values
        threshold = np.nanpercentile(values.dropna(), percentile)
        return values >= threshold
    else:
        # Low values correlate with errors -> select samples with LOW values
        # Use (100 - percentile) to select the bottom tail
        threshold = np.nanpercentile(values.dropna(), 100 - percentile)
        return values <= threshold


def compute_slice_accuracy(pred_df: pd.DataFrame, slice_mask: pd.Series) -> Tuple[float, int]:
    """Compute accuracy on a slice of samples."""
    slice_preds = pred_df[slice_mask]
    if len(slice_preds) == 0:
        return np.nan, 0

    correct = (slice_preds['pred'] == slice_preds['label']).sum()
    total = len(slice_preds)
    return correct / total * 100, total


def compute_specificity_ratio(
    baseline_pred: pd.DataFrame,
    method_pred: pd.DataFrame,
    slice_mask: pd.Series
) -> Dict[str, float]:
    """
    Compute targeting specificity ratio.

    Specificity = Improvement_in_slice / Improvement_outside_slice

    If specificity > 1.5: Concentrated improvement (targeting works)
    If specificity ~ 1.0: Uniform improvement (no targeting effect)
    If specificity < 1.0: Method improves more OUTSIDE the target slice

    Returns:
        Dict with specificity ratio and component values
    """
    # Get accuracy changes in-slice and outside-slice
    baseline_correct = (baseline_pred['pred'] == baseline_pred['label']).values
    method_correct = (method_pred['pred'] == method_pred['label']).values

    # In-slice improvement
    in_slice_mask = slice_mask.values
    baseline_acc_in = baseline_correct[in_slice_mask].mean() * 100
    method_acc_in = method_correct[in_slice_mask].mean() * 100
    improvement_in = method_acc_in - baseline_acc_in

    # Outside-slice improvement
    out_slice_mask = ~in_slice_mask
    baseline_acc_out = baseline_correct[out_slice_mask].mean() * 100
    method_acc_out = method_correct[out_slice_mask].mean() * 100
    improvement_out = method_acc_out - baseline_acc_out

    # Compute specificity ratio
    # Handle edge cases: if improvement_out is near zero or negative
    if improvement_out <= 0.001:
        # If no improvement outside but improvement inside, ratio is very high
        if improvement_in > 0:
            specificity = 10.0  # Cap at 10x
        else:
            specificity = 1.0  # Both zero or negative
    else:
        specificity = improvement_in / improvement_out

    return {
        'specificity_ratio': specificity,
        'improvement_in_slice': improvement_in,
        'improvement_outside_slice': improvement_out,
        'baseline_acc_in_slice': baseline_acc_in,
        'method_acc_in_slice': method_acc_in,
        'baseline_acc_outside': baseline_acc_out,
        'method_acc_outside': method_acc_out,
        'n_in_slice': in_slice_mask.sum(),
        'n_outside_slice': out_slice_mask.sum(),
    }


def analyze_single_run(run_dir: Path) -> List[Dict]:
    """Analyze slice-specific improvements for a single run."""
    run_name = run_dir.name

    # Determine dataset
    if 'ade_corpus' in run_name:
        dataset = 'ADE Corpus'
    elif 'amazon' in run_name:
        dataset = 'Amazon'
    elif 'imdb' in run_name:
        dataset = 'IMDB'
    elif 'tweet_eval' in run_name:
        dataset = 'Tweet Eval'
    elif 'sst2' in run_name:
        dataset = 'SST-2'
    elif 'yelp' in run_name:
        dataset = 'Yelp'
    elif 'civil_comments' in run_name:
        dataset = 'Civil Comments'
    elif 'ecthr' in run_name:
        dataset = 'ECtHR'
    elif 'agnews' in run_name:
        dataset = 'AG News'
    else:
        # Use run name as dataset if not recognized
        dataset = run_name.split('_')[0].upper()

    # Load data
    fr_df = load_feature_reliability(run_dir)
    if fr_df is None:
        print(f"  No feature reliability for {run_name}")
        return []

    test_df = load_test_with_features(run_dir)
    if test_df is None:
        print(f"  No test data for {run_name}")
        return []

    # Load predictions for different methods
    methods = ['baseline', 'lc', 'deterministic', 'mix50', 'random',
               'det_basic_shap', 'hl', 'cw', 'el2n', 'coreset']
    predictions = {}
    for method in methods:
        pred_df = load_predictions(run_dir, method)
        if pred_df is not None:
            predictions[method] = pred_df

    if 'baseline' not in predictions:
        print(f"  No baseline predictions for {run_name}")
        return []

    # Get high-lift features with their directions
    high_lift_features, feature_directions = get_high_lift_features(
        fr_df, min_lift=1.2, min_correlation=0.03, top_k=10
    )

    if len(high_lift_features) == 0:
        print(f"  No high-lift features for {run_name}")
        return []

    results = []

    for feature in high_lift_features:
        # Get direction for this feature
        direction = feature_directions.get(feature, 'high')

        # Identify slice samples in test set using correct direction
        slice_mask = identify_slice_samples(test_df, feature, direction=direction, percentile=75)
        slice_size = slice_mask.sum()

        if slice_size < 10:  # Too small to be meaningful
            continue

        # Get feature lift from reliability data
        feature_row = fr_df[fr_df['feature'] == feature]
        if len(feature_row) == 0:
            continue

        correlation = feature_row['error_correlation_rho'].values[0]

        # Compute accuracy for each method on this slice
        method_accuracies = {}
        for method, pred_df in predictions.items():
            acc, n = compute_slice_accuracy(pred_df, slice_mask)
            method_accuracies[method] = acc

        # Also compute overall accuracy (not just slice)
        overall_accuracies = {}
        for method, pred_df in predictions.items():
            correct = (pred_df['pred'] == pred_df['label']).sum()
            overall_accuracies[method] = correct / len(pred_df) * 100

        # Compute improvements over baseline
        baseline_slice_acc = method_accuracies.get('baseline', np.nan)
        baseline_overall_acc = overall_accuracies.get('baseline', np.nan)

        result = {
            'run': run_name,
            'dataset': dataset,
            'feature': feature,
            'direction': direction,  # Added: 'high' or 'low'
            'correlation_with_error': correlation,
            'slice_size': slice_size,
            'test_size': len(test_df),
            'slice_pct': slice_size / len(test_df) * 100,
            'baseline_slice_acc': baseline_slice_acc,
            'baseline_overall_acc': baseline_overall_acc,
        }

        # Add per-method results
        for method in ['lc', 'deterministic', 'mix50', 'random',
                        'det_basic_shap', 'hl', 'cw', 'el2n', 'coreset']:
            if method in method_accuracies:
                slice_acc = method_accuracies[method]
                overall_acc = overall_accuracies[method]

                result[f'{method}_slice_acc'] = slice_acc
                result[f'{method}_overall_acc'] = overall_acc
                result[f'{method}_slice_improvement'] = slice_acc - baseline_slice_acc
                result[f'{method}_overall_improvement'] = overall_acc - baseline_overall_acc

                # Compute specificity ratio
                if method in predictions and 'baseline' in predictions:
                    spec = compute_specificity_ratio(
                        predictions['baseline'],
                        predictions[method],
                        slice_mask
                    )
                    result[f'{method}_specificity'] = spec['specificity_ratio']
                    result[f'{method}_imp_in_slice'] = spec['improvement_in_slice']
                    result[f'{method}_imp_outside'] = spec['improvement_outside_slice']

        results.append(result)

    return results


def analyze_all_runs(runs_pattern: str = "runs/*_static/",
                     run_filter: str = None) -> pd.DataFrame:
    """Analyze all runs and aggregate results."""
    run_dirs = [Path(d) for d in glob.glob(runs_pattern)]

    if run_filter:
        run_dirs = [d for d in run_dirs if run_filter in str(d)]

    # Filter out old_runs
    run_dirs = [d for d in run_dirs if 'old_runs' not in str(d)]

    print(f"Found {len(run_dirs)} runs to analyze")

    all_results = []
    for run_dir in tqdm(run_dirs, desc="Analyzing runs"):
        results = analyze_single_run(run_dir)
        all_results.extend(results)

    return pd.DataFrame(all_results)


def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize results across runs, grouped by dataset and feature."""
    if len(df) == 0:
        return pd.DataFrame()

    # Build aggregation dict dynamically based on available columns
    ALL_METHODS = ['lc', 'deterministic', 'mix50', 'random',
                   'det_basic_shap', 'hl', 'cw', 'el2n', 'coreset']
    agg_dict = {
        'correlation_with_error': 'mean',
        'slice_size': 'mean',
        'slice_pct': 'mean',
        'baseline_slice_acc': 'mean',
        'run': 'count'
    }
    for method in ALL_METHODS:
        for suffix in ['slice_acc', 'overall_acc', 'slice_improvement',
                        'overall_improvement', 'specificity']:
            col = f'{method}_{suffix}'
            if col in df.columns:
                agg_dict[col] = 'mean'

    # Filter to only columns that exist
    agg_dict = {k: v for k, v in agg_dict.items() if k in df.columns}
    agg_dict['run'] = 'count'  # Always count runs

    # Group by dataset and feature
    summary = df.groupby(['dataset', 'feature']).agg(agg_dict).rename(columns={'run': 'n_runs'}).reset_index()

    # Compute key comparison: deterministic vs LC on slice improvement
    summary['det_vs_lc_slice'] = summary['deterministic_slice_improvement'] - summary['lc_slice_improvement']

    # Sort by the key metric
    summary = summary.sort_values(['dataset', 'det_vs_lc_slice'], ascending=[True, False])

    return summary


def print_key_findings(df: pd.DataFrame, summary: pd.DataFrame):
    """Print key findings in a readable format."""
    print("\n" + "=" * 90)
    print("TARGETED SLICE IMPROVEMENT ANALYSIS")
    print("=" * 90)
    print("\nKey Question: Does targeting semantic slice X improve accuracy ON X more than LC?")
    print("=" * 90)

    ALL_METHODS = ['random', 'hl', 'cw', 'el2n', 'lc',
                   'det_basic_shap', 'deterministic', 'mix50', 'coreset']
    METHOD_NAMES = {
        'random': 'Random', 'hl': 'H.Loss', 'cw': 'C.Wrong', 'el2n': 'EL2N',
        'lc': 'LC', 'det_basic_shap': 'Strat I', 'deterministic': 'Strat II',
        'mix50': 'Strat III', 'coreset': 'CoreSet'
    }

    for dataset in df['dataset'].unique():
        print(f"\n### {dataset} ###")

        ds_summary = summary[summary['dataset'] == dataset].head(5)

        if len(ds_summary) == 0:
            print("  No data")
            continue

        # Determine which methods have data
        available = [m for m in ALL_METHODS if f'{m}_slice_acc' in ds_summary.columns
                     and ds_summary[f'{m}_slice_acc'].notna().any()]

        # Header
        hdr = f"{'Feature':<40s} {'Slice%':>6} {'Base':>6}"
        for m in available:
            hdr += f" {METHOD_NAMES[m]:>8}"
        print(f"\n{hdr}")
        print("-" * (55 + 9 * len(available)))

        for _, row in ds_summary.iterrows():
            feature = row['feature'][:39]
            line = f"{feature:<40s} {row['slice_pct']:>5.1f}% {row['baseline_slice_acc']:>5.1f}%"
            for m in available:
                col = f'{m}_slice_acc'
                val = row.get(col, np.nan)
                if pd.notna(val):
                    line += f" {val:>7.1f}%"
                else:
                    line += f" {'N/A':>8}"
            print(line)

        # Improvement summary
        ds_data = df[df['dataset'] == dataset]
        print("\n  --- Slice Improvement over Baseline ---")
        imps = []
        for m in available:
            col = f'{m}_slice_improvement'
            if col in ds_data.columns:
                imp = ds_data[col].mean()
                imps.append((m, imp))
        imps.sort(key=lambda x: x[1], reverse=True)
        for m, imp in imps:
            print(f"    {METHOD_NAMES[m]:<12s} {imp:+.2f}%")

        # Statistical test: best method vs LC
        if len(ds_data) >= 3 and 'lc_slice_improvement' in ds_data.columns:
            lc_imp = ds_data['lc_slice_improvement'].values
            for m in ['det_basic_shap', 'deterministic', 'mix50']:
                col = f'{m}_slice_improvement'
                if col in ds_data.columns:
                    m_imp = ds_data[col].values
                    valid = ~(np.isnan(m_imp) | np.isnan(lc_imp))
                    if valid.sum() >= 3:
                        t, p = stats.ttest_rel(m_imp[valid], lc_imp[valid])
                        diff = m_imp[valid].mean() - lc_imp[valid].mean()
                        print(f"  {METHOD_NAMES[m]} vs LC: {diff:+.2f}% (t={t:.2f}, p={p:.3f})")


def analyze_by_dataset_aggregate(df: pd.DataFrame):
    """Aggregate analysis at the dataset level."""
    print("\n" + "=" * 90)
    print("DATASET-LEVEL SUMMARY: Slice Improvement by Method")
    print("=" * 90)

    print(f"\n{'Dataset':<20} {'Method':<15} {'Slice Imp':>10} {'Overall Imp':>12} {'Δ Slice-Overall':>16}")
    print("-" * 75)

    ALL_METHODS = ['random', 'hl', 'cw', 'el2n', 'lc',
                   'det_basic_shap', 'deterministic', 'mix50', 'coreset']
    METHOD_NAMES = {
        'random': 'Random', 'hl': 'High Loss', 'cw': 'Conf Wrong', 'el2n': 'EL2N',
        'lc': 'LC', 'det_basic_shap': 'Strat I', 'deterministic': 'Strat II',
        'mix50': 'Strat III', 'coreset': 'CoreSet'
    }

    for dataset in df['dataset'].unique():
        ds_data = df[df['dataset'] == dataset]

        for method in ALL_METHODS:
            slice_col = f'{method}_slice_improvement'
            overall_col = f'{method}_overall_improvement'

            if slice_col in ds_data.columns and overall_col in ds_data.columns:
                slice_imp = ds_data[slice_col].mean()
                overall_imp = ds_data[overall_col].mean()
                if np.isnan(slice_imp):
                    continue
                delta = slice_imp - overall_imp

                print(f"{dataset:<20} {METHOD_NAMES.get(method,method):<15} {slice_imp:>+9.2f}% {overall_imp:>+11.2f}% {delta:>+15.2f}%")
        print()


def analyze_specificity(df: pd.DataFrame):
    """
    Analyze targeting specificity ratio across datasets.

    Specificity = Improvement_in_slice / Improvement_outside_slice

    Success criteria:
    - Deterministic specificity > 1.5 (concentrated improvement)
    - LC specificity ~ 1.0 (uniform improvement)
    - Paired t-test: deterministic specificity > LC specificity, p < 0.05
    """
    print("\n" + "=" * 90)
    print("SPECIFICITY RATIO ANALYSIS")
    print("=" * 90)
    print("\nSpecificity = Improvement_in_slice / Improvement_outside_slice")
    print("- Specificity > 1.5: Concentrated improvement (targeting works)")
    print("- Specificity ~ 1.0: Uniform improvement (no targeting effect)")
    print("=" * 90)

    # Check if specificity columns exist
    if 'deterministic_specificity' not in df.columns:
        print("\nWARNING: Specificity columns not found. Re-run analysis.")
        return

    print(f"\n{'Dataset':<20} {'Method':<15} {'Specificity':>12} {'Imp In':>10} {'Imp Out':>10} {'Result':>15}")
    print("-" * 90)

    specificity_summary = []

    ALL_METHODS = ['random', 'hl', 'cw', 'el2n', 'lc',
                   'det_basic_shap', 'deterministic', 'mix50', 'coreset']
    METHOD_NAMES = {
        'random': 'Random', 'hl': 'High Loss', 'cw': 'Conf Wrong', 'el2n': 'EL2N',
        'lc': 'LC', 'det_basic_shap': 'Strat I', 'deterministic': 'Strat II',
        'mix50': 'Strat III', 'coreset': 'CoreSet'
    }

    for dataset in df['dataset'].unique():
        ds_data = df[df['dataset'] == dataset]

        for method in ALL_METHODS:
            spec_col = f'{method}_specificity'
            imp_in_col = f'{method}_imp_in_slice'
            imp_out_col = f'{method}_imp_outside'

            if spec_col not in ds_data.columns:
                continue
            spec_vals = ds_data[spec_col].dropna()
            if len(spec_vals) == 0:
                continue

            spec_mean = spec_vals.mean()
            spec_std = spec_vals.std()
            imp_in = ds_data[imp_in_col].mean() if imp_in_col in ds_data.columns else np.nan
            imp_out = ds_data[imp_out_col].mean() if imp_out_col in ds_data.columns else np.nan

            # Determine result
            if spec_mean > 1.5:
                result = "CONCENTRATED"
            elif spec_mean > 1.1:
                result = "slight focus"
            elif spec_mean > 0.9:
                result = "uniform"
            else:
                result = "diffuse"

            print(f"{dataset:<20} {METHOD_NAMES.get(method,method):<15} {spec_mean:>11.2f}x {imp_in:>+9.2f}% {imp_out:>+9.2f}% {result:>15}")

            specificity_summary.append({
                'dataset': dataset,
                'method': method,
                'specificity_mean': spec_mean,
                'specificity_std': spec_std,
                'improvement_in_slice': imp_in,
                'improvement_outside': imp_out,
            })

        print()

    # Statistical comparison: deterministic vs LC specificity
    print("\n### STATISTICAL TEST: Deterministic vs LC Specificity ###\n")

    for dataset in df['dataset'].unique():
        ds_data = df[df['dataset'] == dataset]

        if 'deterministic_specificity' in ds_data.columns and 'lc_specificity' in ds_data.columns:
            det_spec = ds_data['deterministic_specificity'].dropna().values
            lc_spec = ds_data['lc_specificity'].dropna().values

            n_pairs = min(len(det_spec), len(lc_spec))
            if n_pairs >= 3:
                # Paired t-test
                t_stat, p_value = stats.ttest_rel(det_spec[:n_pairs], lc_spec[:n_pairs])
                # One-sided: is det > lc?
                p_one_sided = p_value / 2 if t_stat > 0 else 1 - p_value / 2

                det_mean = det_spec.mean()
                lc_mean = lc_spec.mean()
                diff = det_mean - lc_mean

                result = "Det > LC" if p_one_sided < 0.05 and diff > 0 else "No diff"
                signif = "**" if p_one_sided < 0.01 else ("*" if p_one_sided < 0.05 else "")

                print(f"{dataset}: Det={det_mean:.2f}x vs LC={lc_mean:.2f}x (diff={diff:+.2f})")
                print(f"  Paired t-test: t={t_stat:.2f}, p={p_one_sided:.4f} {signif} -> {result}")
            else:
                print(f"{dataset}: Insufficient data for paired test (n={n_pairs})")

    # Save specificity summary
    spec_df = pd.DataFrame(specificity_summary)
    spec_df.to_csv("specificity_analysis.csv", index=False)
    print("\nSaved specificity analysis to specificity_analysis.csv")

    # Success criteria check
    print("\n### SUCCESS CRITERIA CHECK ###")
    print("Target: Deterministic specificity > 1.5, LC specificity ~ 1.0")

    n_pass = 0
    for dataset in df['dataset'].unique():
        ds_data = df[df['dataset'] == dataset]
        if 'deterministic_specificity' in ds_data.columns:
            det_spec = ds_data['deterministic_specificity'].mean()
            lc_spec = ds_data.get('lc_specificity', pd.Series([1.0])).mean()

            passes = det_spec > 1.5 and lc_spec < 1.5
            if passes:
                n_pass += 1
            status = "PASS" if passes else "FAIL"
            print(f"  {dataset}: Det={det_spec:.2f}x, LC={lc_spec:.2f}x -> {status}")

    print(f"\nResult: {n_pass}/{len(df['dataset'].unique())} datasets pass criteria")


def main(run_filter: str = None, runs_pattern: str = "runs/*_static/"):
    print("=" * 90)
    print("Analyzing Targeted Slice Improvement")
    print("=" * 90)

    if run_filter:
        print(f"Filtering for runs containing: '{run_filter}'")

    # Analyze all runs
    df = analyze_all_runs(runs_pattern=runs_pattern, run_filter=run_filter)

    if len(df) == 0:
        print("ERROR: No results found!")
        return

    # Save raw results
    df.to_csv("slice_targeted_improvement_raw.csv", index=False)
    print(f"\nSaved raw results to slice_targeted_improvement_raw.csv ({len(df)} rows)")

    # Summarize
    summary = summarize_results(df)
    summary.to_csv("slice_targeted_improvement_summary.csv", index=False)
    print(f"Saved summary to slice_targeted_improvement_summary.csv ({len(summary)} rows)")

    # Print findings
    print_key_findings(df, summary)
    analyze_by_dataset_aggregate(df)

    # NEW: Specificity ratio analysis
    analyze_specificity(df)

    print("\n" + "=" * 90)
    print("KEY INSIGHT:")
    print("If 'Det-LC' > 0 for a slice, it means targeting that semantic weak spot")
    print("improves accuracy on that SPECIFIC slice more than LC's general approach.")
    print("\nIf Specificity > 1.5, the method concentrates improvement IN the target slice,")
    print("proving that targeting semantic slices causes slice-specific repair.")
    print("=" * 90)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--filter", type=str, default=None, help="Filter runs by name")
    parser.add_argument("--pattern", type=str, default="runs/*_static/", help="Glob pattern for runs")
    args = parser.parse_args()
    main(run_filter=args.filter, runs_pattern=args.pattern)
