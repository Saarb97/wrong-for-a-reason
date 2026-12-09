"""
Test-set specificity analysis: Does Strat II improve MORE inside the semantic
slice than outside, compared to LC?

Approach:
1. Define semantic slice on TEST set using top SHAP features (top 25% of
   aggregate normalized score — same method as per_slice_performance.py)
2. Load test predictions for baseline, LC, deterministic, mix50
3. Compute accuracy in-slice and out-of-slice for each method
4. Specificity ratio = improvement_in_slice / improvement_outside_slice
5. Aggregate across N=15 seeds per dataset, with paired t-tests

This directly answers: "Does targeting semantic regions improve performance
specifically in those regions?"
"""

import sys
import os
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def load_feature_ranking(run_dir):
    """Load SHAP feature ranking from experiment."""
    results_dir = run_dir / 'clusters' / 'results'

    # Try all_clusters_examples.csv
    f = results_dir / 'all_clusters_examples.csv'
    if f.exists():
        df = pd.read_csv(f)
        if 'feature' in df.columns and 'mean_shap' in df.columns:
            return (
                df.groupby('feature')['mean_shap']
                .mean().abs()
                .sort_values(ascending=False)
                .reset_index()
            )

    # Try 0_feature_reliability.csv
    f = results_dir / '0_feature_reliability.csv'
    if f.exists():
        df = pd.read_csv(f)
        if 'feature' in df.columns and 'error_correlation_rho' in df.columns:
            return (
                df.assign(abs_rho=df['error_correlation_rho'].abs())
                .sort_values('abs_rho', ascending=False)
                [['feature', 'abs_rho']]
                .rename(columns={'abs_rho': 'mean_shap'})
                .reset_index(drop=True)
            )
    return None


def compute_slice_mask(df, top_features, percentile=75):
    """Top 25% of aggregate normalized feature scores."""
    available = [f for f in top_features if f in df.columns]
    if len(available) < 2:
        return None, available

    scores = pd.DataFrame()
    for f in available:
        vals = pd.to_numeric(df[f], errors='coerce').values
        vmin, vmax = np.nanmin(vals), np.nanmax(vals)
        if vmax - vmin > 0:
            scores[f] = (vals - vmin) / (vmax - vmin)
        else:
            scores[f] = 0.0

    agg = scores.mean(axis=1).values
    threshold = np.nanpercentile(agg, percentile)
    return agg >= threshold, available


def load_preds(run_dir, method):
    """Load prediction file for a method."""
    if method == 'baseline':
        f = run_dir / 'preds_baseline_no_aug.csv'
    else:
        f = run_dir / f'preds_aug_{method}.csv'
    if not f.exists():
        return None
    return pd.read_csv(f)


def analyze_run(run_dir):
    """Analyze one run: compute in-slice vs out-of-slice accuracy for each method."""
    run_name = run_dir.name

    # Determine dataset
    for prefix, label in [('ade_corpus', 'ADE'), ('amazon', 'Amazon'),
                           ('imdb', 'IMDB'), ('agnews', 'AG News'),
                           ('tweet_eval', 'Tweet Eval'),
                           ('civil_comments', 'Civil Comm.')]:
        if run_name.startswith(prefix):
            dataset = label
            break
    else:
        return None

    # Load test data (has NLI features)
    test_file = run_dir / 'test.csv'
    if not test_file.exists():
        return None
    test_df = pd.read_csv(test_file)

    # Load feature ranking
    feat_rank = load_feature_ranking(run_dir)
    if feat_rank is None:
        return None

    top_n = min(10, len(feat_rank))
    top_features = feat_rank.head(top_n)['feature'].tolist()

    # Compute slice on TEST set
    mask, used_features = compute_slice_mask(test_df, top_features, percentile=75)
    if mask is None:
        return None

    n_in = mask.sum()
    n_out = (~mask).sum()
    n_total = len(mask)

    if n_in < 20 or n_out < 20:
        return None

    # Load predictions
    methods = ['baseline', 'lc', 'deterministic', 'mix50', 'random',
               'det_basic_shap', 'hl', 'cw']
    preds = {}
    for m in methods:
        p = load_preds(run_dir, m)
        if p is not None and len(p) == n_total:
            preds[m] = (p['pred'] == p['label']).values

    if 'baseline' not in preds:
        return None

    baseline_correct = preds['baseline']
    baseline_acc_in = baseline_correct[mask].mean() * 100
    baseline_acc_out = baseline_correct[~mask].mean() * 100
    baseline_err_in = 100 - baseline_acc_in
    baseline_err_out = 100 - baseline_acc_out

    result = {
        'run': run_name,
        'dataset': dataset,
        'n_total': n_total,
        'n_in_slice': int(n_in),
        'n_out_slice': int(n_out),
        'slice_pct': n_in / n_total * 100,
        'n_features_used': len(used_features),
        'baseline_acc_in': baseline_acc_in,
        'baseline_acc_out': baseline_acc_out,
        'baseline_err_in': baseline_err_in,
        'baseline_err_out': baseline_err_out,
        'error_lift': baseline_err_in / max(baseline_err_out, 0.01),
    }

    for m in methods:
        if m == 'baseline' or m not in preds:
            continue

        correct = preds[m]
        acc_in = correct[mask].mean() * 100
        acc_out = correct[~mask].mean() * 100

        imp_in = acc_in - baseline_acc_in
        imp_out = acc_out - baseline_acc_out

        # Specificity: improvement inside / improvement outside
        if imp_out > 0.01:
            specificity = imp_in / imp_out
        elif imp_in > 0.01:
            specificity = 10.0  # Large (capped)
        else:
            specificity = 1.0  # Both ~0

        result[f'{m}_acc_in'] = acc_in
        result[f'{m}_acc_out'] = acc_out
        result[f'{m}_imp_in'] = imp_in
        result[f'{m}_imp_out'] = imp_out
        result[f'{m}_specificity'] = specificity

    return result


def main():
    runs_dir = Path(__file__).parent.parent / 'runs'
    run_dirs = sorted(runs_dir.glob('*_static'))
    run_dirs = [r for r in run_dirs if 'beta' not in r.name
                and 'only' not in r.name
                and not r.name.startswith(('sst2', 'yelp', 'ecthr'))]

    print(f"Found {len(run_dirs)} run directories")

    results = []
    for rd in run_dirs:
        r = analyze_run(rd)
        if r is not None:
            results.append(r)
            print(f"  {rd.name}: slice={r['n_in_slice']}/{r['n_total']} "
                  f"({r['slice_pct']:.1f}%), lift={r['error_lift']:.2f}x")
        else:
            print(f"  {rd.name}: SKIPPED")

    df = pd.DataFrame(results)
    if len(df) == 0:
        print("No results!")
        return

    out = runs_dir.parent / 'test_specificity_raw.csv'
    df.to_csv(out, index=False)
    print(f"\nSaved {len(df)} rows to {out}")

    # ======================================================================
    # AGGREGATE BY DATASET
    # ======================================================================
    print("\n" + "=" * 110)
    print("TEST-SET SPECIFICITY: Improvement in-slice vs out-of-slice")
    print("Slice = top 25% of aggregate SHAP feature scores on TEST data")
    print("=" * 110)

    datasets = ['IMDB', 'ADE', 'Amazon', 'AG News', 'Tweet Eval', 'Civil Comm.']
    focus = ['lc', 'deterministic', 'mix50']

    print(f"\n{'Dataset':<15} {'Method':<15} {'Imp In':>8} {'Imp Out':>8} "
          f"{'Specif.':>8} {'Base Err In':>11} {'Lift':>6} {'N':>3}")
    print("-" * 85)

    for dataset in datasets:
        ds = df[df['dataset'] == dataset]
        if len(ds) == 0:
            continue

        for method in focus:
            imp_in_col = f'{method}_imp_in'
            imp_out_col = f'{method}_imp_out'
            spec_col = f'{method}_specificity'

            if imp_in_col not in ds.columns:
                continue

            vals = ds[[imp_in_col, imp_out_col, spec_col]].dropna()
            if len(vals) == 0:
                continue

            imp_in = vals[imp_in_col].mean()
            imp_out = vals[imp_out_col].mean()
            spec = vals[spec_col].mean()
            lift = ds['error_lift'].mean()
            base_err = ds['baseline_err_in'].mean()

            print(f"{dataset:<15} {method:<15} {imp_in:>+7.2f}% {imp_out:>+7.2f}% "
                  f"{spec:>7.2f}x {base_err:>10.1f}% {lift:>5.2f}x {len(vals):>3}")
        print()

    # ======================================================================
    # STATISTICAL TESTS
    # ======================================================================
    print("\n" + "=" * 110)
    print("PAIRED TESTS: Strat II vs LC specificity")
    print("=" * 110)

    for dataset in datasets:
        ds = df[df['dataset'] == dataset]
        if len(ds) < 3:
            continue

        det_spec = ds['deterministic_specificity'].dropna().values
        lc_spec = ds['lc_specificity'].dropna().values
        n = min(len(det_spec), len(lc_spec))

        if n < 3:
            continue

        t, p = stats.ttest_rel(det_spec[:n], lc_spec[:n])
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"

        print(f"{dataset:<15} Det={det_spec.mean():.2f}x vs LC={lc_spec.mean():.2f}x "
              f"(diff={det_spec[:n].mean()-lc_spec[:n].mean():+.2f}, "
              f"t={t:.2f}, p={p:.4f}) {sig}")

    # ======================================================================
    # KEY QUESTION: Is Det specificity > 1.0?
    # (Does it improve MORE inside than outside?)
    # ======================================================================
    print("\n" + "=" * 110)
    print("ONE-SAMPLE TEST: Is method specificity > 1.0?")
    print("(>1.0 means improvement concentrates in the semantic slice)")
    print("=" * 110)

    for dataset in datasets:
        ds = df[df['dataset'] == dataset]
        if len(ds) < 3:
            continue

        for method in focus:
            col = f'{method}_specificity'
            if col not in ds.columns:
                continue
            vals = ds[col].dropna().values
            if len(vals) < 3:
                continue

            t, p = stats.ttest_1samp(vals, 1.0)
            p_one = p / 2 if t > 0 else 1 - p / 2
            sig = "***" if p_one < 0.001 else "**" if p_one < 0.01 else "*" if p_one < 0.05 else "ns"

            print(f"{dataset:<15} {method:<15} "
                  f"mean={vals.mean():.2f}x ± {vals.std():.2f} "
                  f"(t={t:.2f}, p_one={p_one:.4f}) {sig}")
        print()

    # ======================================================================
    # SUMMARY TABLE (paper-ready)
    # ======================================================================
    print("\n" + "=" * 110)
    print("PAPER-READY SUMMARY")
    print("=" * 110)
    print(f"\n{'Dataset':<15} {'Err Lift':>9} "
          f"{'LC Spec':>8} {'Det Spec':>9} {'Mix50 Spec':>11} "
          f"{'Det>LC p':>9} {'Det>1 p':>8}")
    print("-" * 75)

    for dataset in datasets:
        ds = df[df['dataset'] == dataset]
        if len(ds) < 3:
            continue

        lift = ds['error_lift'].mean()

        specs = {}
        for m in focus:
            col = f'{m}_specificity'
            if col in ds.columns:
                specs[m] = ds[col].dropna().values

        lc_mean = specs.get('lc', np.array([np.nan])).mean()
        det_mean = specs.get('deterministic', np.array([np.nan])).mean()
        mix_mean = specs.get('mix50', np.array([np.nan])).mean()

        # Det vs LC
        det_v = specs.get('deterministic', np.array([]))
        lc_v = specs.get('lc', np.array([]))
        n = min(len(det_v), len(lc_v))
        if n >= 3:
            _, p_vs = stats.ttest_rel(det_v[:n], lc_v[:n])
        else:
            p_vs = np.nan

        # Det > 1
        if len(det_v) >= 3:
            t1, p1 = stats.ttest_1samp(det_v, 1.0)
            p_gt1 = p1 / 2 if t1 > 0 else 1 - p1 / 2
        else:
            p_gt1 = np.nan

        print(f"{dataset:<15} {lift:>8.2f}x "
              f"{lc_mean:>7.2f}x {det_mean:>8.2f}x {mix_mean:>10.2f}x "
              f"{p_vs:>9.4f} {p_gt1:>8.4f}")


if __name__ == '__main__':
    main()
