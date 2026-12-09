#!/usr/bin/env python3
"""
Civil Comments Annotation Ambiguity Analysis

Tests whether the high-error semantic slices in Civil Comments correspond to
samples with high annotation ambiguity (toxicity scores near the 0.5
binarization threshold).

The original Civil Comments dataset provides a continuous toxicity score
(mean of crowd-worker ratings, 0-1). Samples near 0.5 have maximum
annotator disagreement. If our semantic error slices concentrate near this
threshold, it provides direct evidence that "model errors" in these regions
reflect annotation ambiguity, not model confusion.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from datasets import load_dataset


def load_original_toxicity_scores():
    """Load original Civil Comments data with continuous toxicity scores.

    Returns a pandas DataFrame with 'text' and 'toxicity' columns for fast merging.
    """
    print("Loading original Civil Comments dataset from HuggingFace...")
    dataset = load_dataset("google/civil_comments")
    train_data = dataset['train']

    print(f"  Total samples in HF train split: {len(train_data)}")

    # Convert directly to pandas (uses Arrow, much faster than row-by-row)
    print("  Converting to pandas DataFrame...")
    tox_df = train_data.to_pandas()[['text', 'toxicity']]

    # Drop duplicates keeping first (some texts may appear multiple times)
    tox_df = tox_df.drop_duplicates(subset='text', keep='first')
    print(f"  Built lookup with {len(tox_df)} unique texts")
    return tox_df


def compute_semantic_slice(test_df, feature_reliability_path, percentile=75):
    """
    Compute the semantic error slice using aggregate top-3 features
    at the given percentile threshold (matching the paper's methodology).
    """
    # Load feature reliability rankings
    feat_rel = pd.read_csv(feature_reliability_path)

    # Get top 3 features by absolute error correlation (same as slice_definitions.py AM3)
    feat_rel['abs_rho'] = feat_rel['error_correlation_rho'].abs()
    top_features = feat_rel.nlargest(3, 'abs_rho')['feature'].tolist()

    print(f"  Top 3 error-correlated features: {top_features}")

    # Check which features are available in test_df columns
    available = [f for f in top_features if f in test_df.columns]
    if len(available) < len(top_features):
        missing = set(top_features) - set(available)
        print(f"  WARNING: Missing features in test data: {missing}")
    if len(available) == 0:
        print("  WARNING: No features available, returning empty slice")
        return np.zeros(len(test_df), dtype=bool), available

    # For each feature, normalize to [0,1] range, then sum
    normalized_scores = np.zeros(len(test_df))
    for feat in available:
        vals = test_df[feat].values
        vmin, vmax = vals.min(), vals.max()
        if vmax > vmin:
            normalized_scores += (vals - vmin) / (vmax - vmin)
        else:
            normalized_scores += 0.5

    # Threshold at given percentile
    threshold = np.percentile(normalized_scores, percentile)
    slice_mask = normalized_scores >= threshold

    # Quality gate: minimum aggregate score (matching slice_definitions.py)
    MIN_AGGREGATE_SCORE = 0.3
    slice_mask = slice_mask & (normalized_scores > MIN_AGGREGATE_SCORE * len(available))

    return slice_mask, available


def run_analysis(run_dirs, tox_df, output_path):
    """Run the annotation ambiguity analysis across multiple experiment runs."""

    all_results = []

    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        run_name = run_dir.name

        # Load test data with features
        test_path = run_dir / "test.csv"
        pred_path = run_dir / "baseline_test_predictions.csv"
        feat_rel_path = run_dir / "clusters" / "results" / "0_feature_reliability.csv"

        if not all(p.exists() for p in [test_path, pred_path, feat_rel_path]):
            print(f"  Skipping {run_name}: missing files")
            continue

        test_df = pd.read_csv(test_path)
        pred_df = pd.read_csv(pred_path)

        # Match toxicity scores via index-preserving map (not merge, to avoid row duplication)
        tox_lookup = tox_df.set_index('text')['toxicity']
        test_df['toxicity'] = test_df['text'].map(tox_lookup)
        matched = test_df['toxicity'].notna().sum()
        total = len(test_df)
        print(f"\n  [{run_name}] Matched {matched}/{total} samples ({matched/total:.1%})")

        if matched < total * 0.3:
            print(f"  WARNING: Very low match rate ({matched/total:.1%}), skipping")
            continue

        # Drop unmatched and align predictions
        valid_mask = test_df['toxicity'].notna()
        test_df = test_df[valid_mask].copy()
        pred_df = pred_df[valid_mask.values].copy()
        test_df = test_df.reset_index(drop=True)
        pred_df = pred_df.reset_index(drop=True)

        # Add error indicator
        test_df['is_error'] = (pred_df['pred'].values != test_df['label'].values).astype(int)

        # Compute semantic slice
        slice_mask, top_feats = compute_semantic_slice(
            test_df, feat_rel_path, percentile=75
        )

        if slice_mask.sum() == 0:
            print(f"  Skipping {run_name}: empty slice (features not in test data)")
            continue

        # Compute distance from binarization threshold
        test_df['dist_from_threshold'] = (test_df['toxicity'] - 0.5).abs()

        # --- Core analysis ---
        in_slice = test_df[slice_mask]
        out_slice = test_df[~slice_mask]

        result = {
            'run': run_name,
            'n_test': len(test_df),
            'n_in_slice': slice_mask.sum(),
            'slice_pct': slice_mask.mean(),
            # Toxicity scores
            'mean_tox_in': in_slice['toxicity'].mean(),
            'mean_tox_out': out_slice['toxicity'].mean(),
            'median_tox_in': in_slice['toxicity'].median(),
            'median_tox_out': out_slice['toxicity'].median(),
            # Distance from threshold (lower = more ambiguous)
            'mean_dist_in': in_slice['dist_from_threshold'].mean(),
            'mean_dist_out': out_slice['dist_from_threshold'].mean(),
            # Fraction near threshold (within 0.15 of 0.5 => 0.35-0.65)
            'frac_near_thresh_in': ((in_slice['toxicity'] >= 0.35) &
                                     (in_slice['toxicity'] <= 0.65)).mean(),
            'frac_near_thresh_out': ((out_slice['toxicity'] >= 0.35) &
                                      (out_slice['toxicity'] <= 0.65)).mean(),
            # Error rates (for reference)
            'error_rate_in': in_slice['is_error'].mean(),
            'error_rate_out': out_slice['is_error'].mean(),
            'error_lift': in_slice['is_error'].mean() / max(out_slice['is_error'].mean(), 1e-9),
            # Top features used
            'top_features': ', '.join(top_feats),
        }

        # Statistical tests
        # KS test: are toxicity distributions different?
        ks_stat, ks_p = stats.ks_2samp(
            in_slice['toxicity'].values,
            out_slice['toxicity'].values
        )
        result['ks_stat'] = ks_stat
        result['ks_p'] = ks_p

        # T-test on distance from threshold (in-slice should be CLOSER to 0.5)
        t_stat, t_p = stats.ttest_ind(
            in_slice['dist_from_threshold'].values,
            out_slice['dist_from_threshold'].values,
            alternative='less'  # in-slice distance < out-slice distance
        )
        result['ttest_dist_stat'] = t_stat
        result['ttest_dist_p'] = t_p

        # Mann-Whitney U on distance (non-parametric)
        u_stat, u_p = stats.mannwhitneyu(
            in_slice['dist_from_threshold'].values,
            out_slice['dist_from_threshold'].values,
            alternative='less'
        )
        result['mannwhitney_dist_p'] = u_p

        # Cohen's d for distance from threshold
        pooled_std = np.sqrt(
            (in_slice['dist_from_threshold'].var() * (len(in_slice) - 1) +
             out_slice['dist_from_threshold'].var() * (len(out_slice) - 1)) /
            (len(in_slice) + len(out_slice) - 2)
        )
        result['cohens_d_dist'] = (
            (in_slice['dist_from_threshold'].mean() - out_slice['dist_from_threshold'].mean())
            / pooled_std
        ) if pooled_std > 0 else 0.0

        all_results.append(result)

        print(f"  Mean toxicity: in-slice={result['mean_tox_in']:.3f}, "
              f"out-slice={result['mean_tox_out']:.3f}")
        print(f"  Mean dist from 0.5: in-slice={result['mean_dist_in']:.3f}, "
              f"out-slice={result['mean_dist_out']:.3f}")
        print(f"  Frac near threshold: in-slice={result['frac_near_thresh_in']:.3f}, "
              f"out-slice={result['frac_near_thresh_out']:.3f}")
        print(f"  KS test: stat={ks_stat:.3f}, p={ks_p:.2e}")
        print(f"  T-test (dist < out): t={t_stat:.3f}, p={t_p:.2e}")

    if not all_results:
        print("No results computed!")
        return None

    results_df = pd.DataFrame(all_results)

    # Drop rows with NaN (runs where features were missing)
    valid_mask = results_df['mean_tox_in'].notna()
    print(f"\nValid runs: {valid_mask.sum()} of {len(results_df)}")
    results_df = results_df[valid_mask].copy()

    if len(results_df) == 0:
        print("No valid results after filtering NaN!")
        return None

    # --- Aggregate summary across seeds ---
    print("\n" + "="*70)
    print("AGGREGATE RESULTS ACROSS ALL SEEDS")
    print("="*70)

    n_seeds = len(results_df)

    # Mean toxicity in vs out
    mean_tox_in = results_df['mean_tox_in'].mean()
    mean_tox_out = results_df['mean_tox_out'].mean()
    print("\nMean toxicity score:")
    print(f"  In semantic slice:  {mean_tox_in:.4f} (± {results_df['mean_tox_in'].std():.4f})")
    print(f"  Outside slice:      {mean_tox_out:.4f} (± {results_df['mean_tox_out'].std():.4f})")

    # Mean distance from threshold
    mean_dist_in = results_df['mean_dist_in'].mean()
    mean_dist_out = results_df['mean_dist_out'].mean()
    print("\nMean distance from binarization threshold (|toxicity - 0.5|):")
    print(f"  In semantic slice:  {mean_dist_in:.4f} (± {results_df['mean_dist_in'].std():.4f})")
    print(f"  Outside slice:      {mean_dist_out:.4f} (± {results_df['mean_dist_out'].std():.4f})")
    print(f"  Difference:         {mean_dist_in - mean_dist_out:.4f}")

    # Fraction near threshold
    frac_in = results_df['frac_near_thresh_in'].mean()
    frac_out = results_df['frac_near_thresh_out'].mean()
    print("\nFraction of samples within ±0.15 of threshold (0.35-0.65):")
    print(f"  In semantic slice:  {frac_in:.4f} ({frac_in:.1%})")
    print(f"  Outside slice:      {frac_out:.4f} ({frac_out:.1%})")
    print(f"  Ratio:              {frac_in/max(frac_out, 1e-9):.2f}x")

    # Aggregate statistical tests (paired t-test across seeds)
    t_agg, p_agg = stats.ttest_rel(
        results_df['mean_dist_in'].values,
        results_df['mean_dist_out'].values,
        alternative='less'
    )
    print(f"\nPaired t-test across {n_seeds} seeds (dist_in < dist_out):")
    print(f"  t = {t_agg:.3f}, p = {p_agg:.2e}")

    # Mean Cohen's d
    mean_d = results_df['cohens_d_dist'].mean()
    print(f"\nMean Cohen's d (distance from threshold): {mean_d:.3f}")

    # Error rates for reference
    print("\nError rates (for reference):")
    print(f"  In slice:  {results_df['error_rate_in'].mean():.3f}")
    print(f"  Out slice: {results_df['error_rate_out'].mean():.3f}")
    print(f"  Lift:      {results_df['error_lift'].mean():.2f}x")

    # --- Also analyze error samples specifically ---
    print("\n" + "="*70)
    print("ANALYSIS OF ERROR SAMPLES ONLY")
    print("="*70)
    print("(Do model errors in the slice have more ambiguous toxicity scores?)")

    # We need to redo this at the sample level for one representative run
    # Use a run that had valid features (pick from results)
    valid_runs = results_df['run'].tolist()
    rep_run = None
    for rd in run_dirs:
        if Path(rd).name in valid_runs:
            rep_run = rd
            break
    if rep_run is None:
        print("  No valid representative run found, skipping detailed analysis")
        results_df.to_csv(output_path, index=False)
        return results_df
    rep_dir = Path(rep_run)
    test_df = pd.read_csv(rep_dir / "test.csv")
    pred_df = pd.read_csv(rep_dir / "baseline_test_predictions.csv")
    tox_lookup = tox_df.set_index('text')['toxicity']
    test_df['toxicity'] = test_df['text'].map(tox_lookup)
    test_df = test_df[test_df['toxicity'].notna()].copy()
    pred_df = pred_df.iloc[:len(test_df)]
    test_df['is_error'] = (pred_df['pred'].values != test_df['label'].values).astype(int)
    test_df['dist_from_threshold'] = (test_df['toxicity'] - 0.5).abs()

    feat_rel_path = rep_dir / "clusters" / "results" / "0_feature_reliability.csv"
    slice_mask, _ = compute_semantic_slice(test_df, feat_rel_path, percentile=75)

    test_df['in_slice'] = slice_mask
    errors_in_slice = test_df[(test_df['is_error'] == 1) & (test_df['in_slice'])]
    errors_out_slice = test_df[(test_df['is_error'] == 1) & (~test_df['in_slice'])]

    print(f"\n  Errors in slice: {len(errors_in_slice)}")
    print(f"  Errors outside:  {len(errors_out_slice)}")

    if len(errors_in_slice) > 0 and len(errors_out_slice) > 0:
        print("\n  Mean toxicity of errors:")
        print(f"    In slice:  {errors_in_slice['toxicity'].mean():.4f}")
        print(f"    Outside:   {errors_out_slice['toxicity'].mean():.4f}")
        print("\n  Mean dist from 0.5 of errors:")
        print(f"    In slice:  {errors_in_slice['dist_from_threshold'].mean():.4f}")
        print(f"    Outside:   {errors_out_slice['dist_from_threshold'].mean():.4f}")

        frac_err_in = ((errors_in_slice['toxicity'] >= 0.35) &
                        (errors_in_slice['toxicity'] <= 0.65)).mean()
        frac_err_out = ((errors_out_slice['toxicity'] >= 0.35) &
                         (errors_out_slice['toxicity'] <= 0.65)).mean()
        print("\n  Frac errors near threshold (0.35-0.65):")
        print(f"    In slice:  {frac_err_in:.3f} ({frac_err_in:.1%})")
        print(f"    Outside:   {frac_err_out:.3f} ({frac_err_out:.1%})")

    # --- Toxicity histogram bins ---
    print("\n" + "="*70)
    print("TOXICITY DISTRIBUTION (representative run)")
    print("="*70)
    bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    in_slice_data = test_df[test_df['in_slice']]
    out_slice_data = test_df[~test_df['in_slice']]

    in_hist, _ = np.histogram(in_slice_data['toxicity'], bins=bins)
    out_hist, _ = np.histogram(out_slice_data['toxicity'], bins=bins)

    in_pct = in_hist / in_hist.sum() * 100
    out_pct = out_hist / out_hist.sum() * 100

    print(f"\n{'Bin':>10s} | {'In Slice %':>10s} | {'Outside %':>10s} | {'Ratio':>6s}")
    print("-" * 45)
    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        ratio = in_pct[i] / max(out_pct[i], 0.01)
        print(f"  {lo:.1f}-{hi:.1f}  | {in_pct[i]:>9.1f}% | {out_pct[i]:>9.1f}% | {ratio:>5.2f}x")

    # Save results
    results_df.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")

    return results_df


def main():
    parser = argparse.ArgumentParser(
        description="Analyze annotation ambiguity in Civil Comments semantic error slices"
    )
    parser.add_argument(
        "--run_pattern", default="runs/civil_comments_*_static",
        help="Glob pattern for experiment run directories"
    )
    parser.add_argument(
        "--output", default="analysis_output_civil_ambiguity.csv",
        help="Output CSV path"
    )
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent

    # Find run directories
    run_dirs = sorted(project_root.glob(args.run_pattern))
    run_dirs = [r for r in run_dirs if 'modernbert' not in r.name
                and 'llama' not in r.name and 'filtered' not in r.name]
    print(f"Found {len(run_dirs)} experiment runs")

    if not run_dirs:
        print("No runs found!")
        sys.exit(1)

    # Load original toxicity scores
    tox_df = load_original_toxicity_scores()

    # Run analysis
    output_path = project_root / args.output
    results = run_analysis(run_dirs, tox_df, output_path)

    if results is not None:
        print("\nDone.")


if __name__ == "__main__":
    main()
