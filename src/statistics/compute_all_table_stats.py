#!/usr/bin/env python3
"""
Comprehensive statistical testing for all paper tables.

For each metric (accuracy, macro-F1, PR-AUC, ECE):
  - Loads per-seed values for all 6 datasets x 9 methods
  - Identifies best method per dataset (highest for acc/F1/PR-AUC, lowest for ECE)
  - Runs paired t-test of each method vs best (paired by seed)
  - Applies Holm-Bonferroni correction within each dataset row
  - Outputs bolding decisions, mean +/- std, corrected p-values

Also computes paired CIs and Cohen's d for Protocol II vs LC.

WARNING: Running this script immediately overwrites existing output reference files
(e.g., table_stats_*.csv, paired_ci_*.csv, and main_table_latex.txt) in the output directory.
"""

import sys
import os
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.metrics import f1_score, average_precision_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ── Constants ────────────────────────────────────────────────────────────────

METHODS = ['baseline_no_aug', 'random', 'coreset', 'hl', 'cw', 'el2n', 'lc', 'mix50_random_lc',
           'det_basic_shap', 'deterministic', 'mix50']

METHOD_LABELS = {
    'baseline_no_aug': 'Seed',
    'random': 'Random',
    'coreset': 'CoreSet',
    'hl': 'High Loss',
    'cw': 'Conf Wrong',
    'el2n': 'EL2N',
    'lc': 'LC',
    'mix50_random_lc': 'Random+LC',
    'det_basic_shap': 'Protocol I',
    'deterministic': 'Protocol II',
    'mix50': 'Protocol III',
}

DATASETS = ['imdb', 'ade_corpus', 'amazon', 'agnews', 'tweet_eval', 'civil_comments']

DATASET_LABELS = {
    'imdb': 'IMDB',
    'ade_corpus': 'ADE',
    'amazon': 'Amazon',
    'agnews': 'AG News',
    'tweet_eval': 'Tweet Eval',
    'civil_comments': 'Civil Comm.',
    'ag_mc': 'AG News (4-class)',
}

PAPER_DATASET_ORDER = {
    'accuracy': ['ade_corpus', 'amazon', 'imdb', 'agnews', 'tweet_eval', 'civil_comments', 'ag_mc'],
    'macro_f1': ['ade_corpus', 'amazon', 'imdb', 'agnews', 'tweet_eval', 'civil_comments', 'ag_mc'],
    'pr_auc': ['imdb', 'ade_corpus', 'amazon', 'agnews', 'tweet_eval', 'civil_comments', 'ag_mc'],
    'ece': ['imdb', 'ade_corpus', 'amazon', 'agnews', 'tweet_eval', 'civil_comments', 'ag_mc'],
}


def compute_ece(y_true, probs, n_bins=15):
    """Compute Expected Calibration Error."""
    confidences = np.maximum(probs, 1 - probs)
    predictions = (probs >= 0.5).astype(int)
    accuracies = (predictions == y_true).astype(float)
    bin_boundaries = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        prop_in_bin = in_bin.mean()
        if prop_in_bin > 0:
            avg_conf = confidences[in_bin].mean()
            avg_acc = accuracies[in_bin].mean()
            ece += np.abs(avg_acc - avg_conf) * prop_in_bin
    return ece


def get_run_dirs(runs_dir, dataset, backbone=None):
    """Get sorted list of run dirs for a dataset, optionally filtered by backbone."""
    if backbone == 'silver_fewshot':
        pattern = f'{dataset}_*_silver_fewshot'
    elif backbone:
        pattern = f'{dataset}_*_{backbone}_static'
    else:
        pattern = f'{dataset}_*_static'
    dirs = sorted(runs_dir.glob(pattern))
    dirs = [r for r in dirs if
            'beta' not in r.name and 'only' not in r.name
            and 'target' not in r.name and 'filtered' not in r.name]
    if not backbone:
        dirs = [r for r in dirs if r.name.split('_')[-2].isdigit()]
    return dirs


def extract_seed_number(run_dir):
    """Extract seed number from run directory name like 'imdb_3_static' -> 3."""
    parts = run_dir.name.split('_')
    # Find the numeric part before 'static' or 'silver'
    for i, p in enumerate(parts):
        if (p == 'static' or p == 'silver') and i > 0:
            try:
                return int(parts[i - 1])
            except ValueError:
                pass
    return None


def _load_pred_file_slim(run_dir, method):
    """Load only label/pred/prob_pos columns from prediction file using load_predictions utility."""
    from utils import load_predictions
    try:
        df = load_predictions(run_dir, method)
        use_cols = [c for c in ['label', 'pred', 'prob_pos'] if c in df.columns]
        if not use_cols:
            return None
        return df[use_cols]
    except Exception:
        return None


def _check_nan(val):
    """Check if a value is NaN (handles both float NaN and pandas NA)."""
    try:
        return pd.isna(val)
    except (TypeError, ValueError):
        return val is None


def _load_dataset(args):
    """Load all metric data for a single dataset. Used for parallel execution."""
    if len(args) == 3:
        ds, runs_dir, backbone = args
    else:
        ds, runs_dir = args
        backbone = None
    run_dirs = get_run_dirs(runs_dir, ds, backbone=backbone)
    run_dirs_sorted = sorted(run_dirs, key=lambda d: extract_seed_number(d) or 0)

    ds_data = {m: {'acc': [], 'f1': [], 'prauc': [], 'ece': []} for m in METHODS}

    # Cache summary DataFrames per run_dir
    summary_cache = {}
    for run_dir in run_dirs_sorted:
        summary_file = run_dir / 'aug_baselines_summary.csv'
        if summary_file.exists():
            summary_cache[run_dir] = pd.read_csv(summary_file)

    for method in METHODS:
        for run_dir in run_dirs_sorted:
            df_summary = summary_cache.get(run_dir)

            # Try to get metrics from summary CSV
            row = None
            if df_summary is not None:
                rows = df_summary[df_summary['tag'] == method]
                if len(rows) > 0:
                    row = rows.iloc[0]

            has_pred = (run_dir / ("preds_baseline_no_aug.csv" if method == 'baseline_no_aug' else f"preds_aug_{method}.csv")).exists() or (run_dir / "test_predictions_combined.csv").exists()

            # If no summary row and no pred file, skip this run
            if row is None and not has_pred:
                continue

            # If no summary row but pred file exists, compute all from predictions
            if row is None:
                df_pred = _load_pred_file_slim(run_dir, method)
                if df_pred is None:
                    continue
                if 'label' in df_pred.columns and 'pred' in df_pred.columns:
                    preds = df_pred['pred'].values
                    labels = df_pred['label'].values
                    ds_data[method]['acc'].append(np.mean(preds == labels))
                    ds_data[method]['f1'].append(
                        f1_score(labels, preds, average='macro'))
                else:
                    continue
                if 'prob_pos' in df_pred.columns:
                    try:
                        ds_data[method]['prauc'].append(
                            average_precision_score(labels, df_pred['prob_pos'].values))
                    except ValueError:
                        ds_data[method]['prauc'].append(np.nan)
                    
                    try:
                        ds_data[method]['ece'].append(
                            compute_ece(labels, df_pred['prob_pos'].values))
                    except ValueError:
                        ds_data[method]['ece'].append(np.nan)
                else:
                    ds_data[method]['prauc'].append(np.nan)
                    ds_data[method]['ece'].append(np.nan)
                continue

            # Normal path: summary row exists
            ds_data[method]['acc'].append(row['acc'])
            f1_from_summary = row.get('macro_f1', np.nan)
            prauc_from_summary = row.get('pr_auc', np.nan)

            # Load pred file (always needed for ECE, and as fallback)
            df_pred = _load_pred_file_slim(run_dir, method)

            # Macro-F1
            if not _check_nan(f1_from_summary):
                ds_data[method]['f1'].append(f1_from_summary)
            elif df_pred is not None and 'label' in df_pred.columns and 'pred' in df_pred.columns:
                ds_data[method]['f1'].append(
                    f1_score(df_pred['label'].values, df_pred['pred'].values, average='macro'))
            else:
                ds_data[method]['f1'].append(np.nan)

            # PR-AUC
            if not _check_nan(prauc_from_summary):
                ds_data[method]['prauc'].append(prauc_from_summary)
            elif df_pred is not None and 'label' in df_pred.columns and 'prob_pos' in df_pred.columns:
                try:
                    ds_data[method]['prauc'].append(
                        average_precision_score(df_pred['label'].values, df_pred['prob_pos'].values))
                except ValueError:
                    ds_data[method]['prauc'].append(np.nan)
            else:
                ds_data[method]['prauc'].append(np.nan)

            # ECE
            if df_pred is not None and 'label' in df_pred.columns and 'prob_pos' in df_pred.columns:
                try:
                    ds_data[method]['ece'].append(
                        compute_ece(df_pred['label'].values, df_pred['prob_pos'].values))
                except ValueError:
                    ds_data[method]['ece'].append(np.nan)
            else:
                ds_data[method]['ece'].append(np.nan)

    return ds, ds_data


def load_per_seed_data(runs_dir, backbone=None):
    """
    Load per-seed metric values for all datasets and methods.
    Uses multiprocessing across datasets for speed.

    Returns dict: {metric: {dataset: {method: [values_per_seed]}}}
    """
    from multiprocessing import Pool

    data = {'accuracy': {}, 'macro_f1': {}, 'pr_auc': {}, 'ece': {}}

    args_list = [(ds, runs_dir, backbone) for ds in DATASETS]

    with Pool(min(len(DATASETS), 6)) as pool:
        results = pool.map(_load_dataset, args_list)

    for ds, ds_data in results:
        for method in METHODS:
            data['accuracy'].setdefault(ds, {})[method] = ds_data[method]['acc']
            data['macro_f1'].setdefault(ds, {})[method] = ds_data[method]['f1']
            data['pr_auc'].setdefault(ds, {})[method] = ds_data[method]['prauc']
            data['ece'].setdefault(ds, {})[method] = ds_data[method]['ece']

    return data


def holm_bonferroni(pvalues):
    """
    Apply Holm-Bonferroni correction to a list of p-values.
    Returns corrected p-values (same order as input).
    """
    n = len(pvalues)
    if n == 0:
        return []

    # Sort by p-value
    indexed = sorted(enumerate(pvalues), key=lambda x: x[1])
    corrected = [0.0] * n

    cummax = 0.0
    for rank, (orig_idx, pval) in enumerate(indexed):
        adjusted = pval * (n - rank)
        adjusted = min(adjusted, 1.0)
        cummax = max(cummax, adjusted)
        corrected[orig_idx] = cummax

    return corrected


def compute_table_stats(data, metric, higher_is_better=True):
    """
    For a given metric, compute:
    - mean and std per dataset x method
    - paired t-test of each method vs best
    - Holm-Bonferroni correction
    - bolding decisions

    Returns a DataFrame with columns:
      dataset, method, mean, std, n, best_method, pval_raw, pval_corrected, is_bold
    """
    results = []

    for ds in DATASETS:
        ds_data = data[metric].get(ds, {})

        # Find best method by mean
        means = {}
        for method in METHODS:
            vals = ds_data.get(method, [])
            vals_clean = [v for v in vals if not np.isnan(v)]
            if vals_clean:
                means[method] = np.mean(vals_clean)

        if not means:
            continue

        if higher_is_better:
            best_method = max(means, key=means.get)
        else:
            best_method = min(means, key=means.get)

        best_vals = ds_data[best_method]

        # Paired t-test of each method vs best
        raw_pvals = {}
        for method in METHODS:
            if method == best_method:
                raw_pvals[method] = 1.0
                continue

            vals = ds_data.get(method, [])
            if len(vals) != len(best_vals) or len(vals) < 2:
                raw_pvals[method] = 0.0  # cannot test
                continue

            # Compute paired differences
            diffs = []
            for v1, v2 in zip(vals, best_vals):
                if not np.isnan(v1) and not np.isnan(v2):
                    diffs.append(v1 - v2)

            if len(diffs) < 2:
                raw_pvals[method] = 0.0
                continue

            # Paired t-test (two-sided)
            t_stat, p_val = stats.ttest_rel(
                [v for v, b in zip(vals, best_vals) if not np.isnan(v) and not np.isnan(b)],
                [b for v, b in zip(vals, best_vals) if not np.isnan(v) and not np.isnan(b)]
            )
            raw_pvals[method] = p_val

        # Apply Holm-Bonferroni (exclude the best method itself)
        methods_to_correct = [m for m in METHODS if m != best_method and m in raw_pvals]
        pvals_to_correct = [raw_pvals[m] for m in methods_to_correct]
        corrected = holm_bonferroni(pvals_to_correct)
        corrected_pvals = dict(zip(methods_to_correct, corrected))
        corrected_pvals[best_method] = 1.0

        for method in METHODS:
            vals = ds_data.get(method, [])
            vals_clean = [v for v in vals if not np.isnan(v)]
            if not vals_clean:
                continue

            p_corr = corrected_pvals.get(method, 0.0)
            is_bold = (method == best_method) or (p_corr > 0.05)

            results.append({
                'dataset': ds,
                'dataset_label': DATASET_LABELS[ds],
                'method': method,
                'method_label': METHOD_LABELS[method],
                'mean': np.mean(vals_clean),
                'std': np.std(vals_clean, ddof=1) if len(vals_clean) > 1 else 0.0,
                'n': len(vals_clean),
                'best_method': best_method,
                'pval_raw': raw_pvals.get(method, np.nan),
                'pval_corrected': p_corr,
                'is_bold': is_bold,
            })

    return pd.DataFrame(results)


def compute_paired_ci_and_cohen(data, method_a='deterministic', method_b='lc'):
    """
    Compute paired CI and Cohen's d for method_a - method_b across datasets.
    Uses: d_bar +/- t_{0.025, N-1} * s_d / sqrt(N)
    Cohen's d = d_bar / s_d
    """
    results = []

    for ds in DATASETS:
        vals_a = data['accuracy'].get(ds, {}).get(method_a, [])
        vals_b = data['accuracy'].get(ds, {}).get(method_b, [])

        if len(vals_a) != len(vals_b) or len(vals_a) < 2:
            continue

        # Per-seed differences (in percentage points)
        diffs = [(a - b) * 100 for a, b in zip(vals_a, vals_b)]
        n = len(diffs)
        d_bar = np.mean(diffs)
        s_d = np.std(diffs, ddof=1)
        se = s_d / np.sqrt(n)
        t_crit = stats.t.ppf(0.975, df=n - 1)

        ci_lower = d_bar - t_crit * se
        ci_upper = d_bar + t_crit * se
        cohen_d = d_bar / s_d if s_d > 0 else 0.0

        results.append({
            'dataset': ds,
            'dataset_label': DATASET_LABELS[ds],
            'n': n,
            'd_bar_pp': d_bar,
            's_d_pp': s_d,
            'se_pp': se,
            'ci_lower_pp': ci_lower,
            'ci_upper_pp': ci_upper,
            'cohen_d': cohen_d,
            't_crit': t_crit,
        })

    return pd.DataFrame(results)


def format_table_latex(df_stats, metric, higher_is_better=True, fmt='.4f', scale=1.0,
                       include_std=True, dataset_order=None):
    """Generate LaTeX table rows from stats DataFrame."""
    if df_stats.empty or 'dataset' not in df_stats.columns:
        return []
    if dataset_order is None:
        dataset_order = DATASETS

    lines = []
    for ds in dataset_order:
        ds_label = DATASET_LABELS[ds]
        ds_rows = df_stats[df_stats['dataset'] == ds]
        if ds_rows.empty:
            continue

        cells = []
        for method in METHODS:
            row = ds_rows[ds_rows['method'] == method]
            if row.empty:
                cells.append('---')
                continue

            r = row.iloc[0]
            val = r['mean'] * scale
            std = r['std'] * scale

            if include_std:
                cell = f'{val:{fmt}} $\\pm$ {std:{fmt}}'
            else:
                cell = f'{val:{fmt}}'

            if r['is_bold']:
                cell = f'\\textbf{{{cell}}}'

            cells.append(cell)

        lines.append(f"\\textbf{{{ds_label}}} & {' & '.join(cells)} \\\\")

    return lines


def main():
    global DATASETS
    import argparse
    parser = argparse.ArgumentParser(description="Compute table statistics")
    parser.add_argument('--backbone', type=str, default=None,
                        help="Backbone filter (e.g., 'modernbert'). Default: DistilRoBERTa runs.")
    parser.add_argument('--runs-dir', type=str, default=None,
                        help="Custom runs directory path (default: project_root/runs).")
    parser.add_argument('--datasets', nargs='+', type=str, default=None,
                        help="Specific datasets to process (e.g. ag_mc).")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent.parent
    runs_dir = Path(args.runs_dir) if args.runs_dir else project_root / 'runs'
    output_dir = project_root / 'figures'
    output_dir.mkdir(exist_ok=True)

    if args.datasets:
        DATASETS = [d for d in args.datasets if d in DATASET_LABELS]

    backbone_label = args.backbone or "distilroberta"
    suffix = f"_{args.backbone}" if args.backbone else ""
    if args.datasets and len(args.datasets) == 1 and args.datasets[0] == 'ag_mc':
        suffix += "_mc"

    # Automatically increment suffix to avoid overwriting existing files
    base_suffix = suffix
    counter = 1
    while any((output_dir / f'{name}{suffix}.csv').exists() for name in [
        'table_stats_accuracy', 'table_stats_macro_f1', 'table_stats_pr_auc', 'table_stats_ece',
        'paired_ci_protocol2_vs_lc', 'paired_ci_protocol3_vs_lc'
    ]) or (output_dir / f'main_table_latex{suffix}.txt').exists():
        suffix = f"{base_suffix}_{counter}"
        counter += 1

    print(f"Loading per-seed data from {runs_dir} (suffix: '{suffix}')...")
    data = load_per_seed_data(runs_dir, backbone=args.backbone)

    # Verify data counts
    for ds in DATASETS:
        n = len(data['accuracy'][ds].get('lc', []))
        print(f"  {ds}: {n} seeds")

    # ── Compute stats for each metric ────────────────────────────────────

    metrics_config = {
        'accuracy': {'higher_is_better': True, 'fmt': '.1f', 'scale': 100, 'include_std': True},
        'macro_f1': {'higher_is_better': True, 'fmt': '.1f', 'scale': 100, 'include_std': True},
        'pr_auc': {'higher_is_better': True, 'fmt': '.4f', 'scale': 1, 'include_std': True},
        'ece': {'higher_is_better': False, 'fmt': '.4f', 'scale': 1, 'include_std': True},
    }

    all_stats = {}
    for metric, cfg in metrics_config.items():
        print(f"\n{'='*60}")
        print(f"  {metric.upper()}")
        print(f"{'='*60}")

        df_stats = compute_table_stats(data, metric, cfg['higher_is_better'])
        all_stats[metric] = df_stats

        # Save full stats
        outpath = output_dir / f'table_stats_{metric}{suffix}.csv'
        df_stats.to_csv(outpath, index=False)
        print(f"Saved to {outpath}")

        # Print bolding summary
        if not df_stats.empty and 'dataset' in df_stats.columns:
            for ds in DATASETS:
                ds_rows = df_stats[df_stats['dataset'] == ds]
                if ds_rows.empty:
                    continue
                best = ds_rows.iloc[0]['best_method']
                bold_methods = ds_rows[ds_rows['is_bold']]['method_label'].tolist()
                print(f"  {DATASET_LABELS[ds]:15s} best={METHOD_LABELS[best]:15s} bold: {bold_methods}")

        # Print LaTeX rows
        ds_order = PAPER_DATASET_ORDER.get(metric, DATASETS)
        print(f"\n  LaTeX rows ({metric}):")
        lines = format_table_latex(df_stats, metric, cfg['higher_is_better'],
                                   cfg['fmt'], cfg['scale'], cfg['include_std'],
                                   dataset_order=ds_order)
        for line in lines:
            print(f"    {line}")

    # ── Paired CIs: Protocol II vs LC ────────────────────────────────────

    print(f"\n{'='*60}")
    print("  PAIRED CIs: Protocol II vs LC (accuracy, pp)")
    print(f"{'='*60}")

    df_ci = compute_paired_ci_and_cohen(data)
    ci_path = output_dir / f'paired_ci_protocol2_vs_lc{suffix}.csv'
    df_ci.to_csv(ci_path, index=False)
    print(f"Saved to {ci_path}")

    for _, r in df_ci.iterrows():
        ci_str = f"[{r['ci_lower_pp']:+.2f}, {r['ci_upper_pp']:+.2f}]"
        print(f"  {r['dataset_label']:15s} d_bar={r['d_bar_pp']:+.2f}pp  "
              f"CI={ci_str}  Cohen's d={r['cohen_d']:.2f}  (N={int(r['n'])})")

    # ── Paired CIs: Protocol III vs LC ────────────────────────────────────

    print(f"\n{'='*60}")
    print("  PAIRED CIs: Protocol III vs LC (accuracy, pp)")
    print(f"{'='*60}")

    # Compute Protocol III vs LC comparisons
    rows_p3 = []
    for ds in DATASETS:
        lc_vals = data['accuracy'][ds].get('lc', [])
        mix50_vals = data['accuracy'][ds].get('mix50', [])

        if len(lc_vals) != len(mix50_vals) or len(lc_vals) == 0:
            continue

        lc_arr = np.array(lc_vals) * 100
        mix50_arr = np.array(mix50_vals) * 100
        diff = mix50_arr - lc_arr
        d_bar = diff.mean()
        s_d = diff.std(ddof=1)
        se = s_d / np.sqrt(len(diff))
        t_crit = stats.t.ppf(0.975, len(diff) - 1)
        ci_lower = d_bar - t_crit * se
        ci_upper = d_bar + t_crit * se
        cohen_d = d_bar / s_d if s_d > 0 else 0.0

        rows_p3.append({
            'dataset': ds,
            'dataset_label': DATASET_LABELS[ds],
            'n': len(diff),
            'd_bar_pp': d_bar,
            's_d_pp': s_d,
            'se_pp': se,
            'ci_lower_pp': ci_lower,
            'ci_upper_pp': ci_upper,
            'cohen_d': cohen_d,
            't_crit': t_crit
        })

    df_ci_p3 = pd.DataFrame(rows_p3)
    ci_p3_path = output_dir / f'paired_ci_protocol3_vs_lc{suffix}.csv'
    df_ci_p3.to_csv(ci_p3_path, index=False)
    print(f"Saved to {ci_p3_path}")

    for _, r in df_ci_p3.iterrows():
        ci_str = f"[{r['ci_lower_pp']:+.2f}, {r['ci_upper_pp']:+.2f}]"
        print(f"  {r['dataset_label']:15s} d_bar={r['d_bar_pp']:+.2f}pp  "
              f"CI={ci_str}  Cohen's d={r['cohen_d']:.2f}  (N={int(r['n'])})")

    # ── Regime Classification ────────────────────────────────────────────────

    print(f"\n{'='*60}")
    print("  REGIME CLASSIFICATION")
    print(f"{'='*60}")

    for ds in DATASETS:
        lc_vals = data['accuracy'][ds].get('lc', [])
        det_vals = data['accuracy'][ds].get('deterministic', [])
        mix50_vals = data['accuracy'][ds].get('mix50', [])

        if len(lc_vals) == 0 or len(det_vals) == 0 or len(mix50_vals) == 0:
            continue

        # Find CIs from dataframes
        det_row = df_ci[df_ci['dataset'] == ds]
        mix50_row = df_ci_p3[df_ci_p3['dataset'] == ds]

        if not det_row.empty:
            det_ci_lower = det_row.iloc[0]['ci_lower_pp']
            det_ci_upper = det_row.iloc[0]['ci_upper_pp']

            if det_ci_lower > 0:
                det_regime = "Protocol II WIN"
            elif det_ci_upper < 0:
                det_regime = "LC WIN"
            else:
                det_regime = "PARITY"

            print(f"  {DATASET_LABELS[ds]:20s} Protocol II:  {det_regime:15s} "
                  f"CI=[{det_ci_lower:+.2f}, {det_ci_upper:+.2f}]")

        if not mix50_row.empty:
            mix50_ci_lower = mix50_row.iloc[0]['ci_lower_pp']
            mix50_ci_upper = mix50_row.iloc[0]['ci_upper_pp']

            if mix50_ci_lower > 0:
                mix50_regime = "Protocol III WIN"
            elif mix50_ci_upper < 0:
                mix50_regime = "LC WIN"
            else:
                mix50_regime = "PARITY"

            print(f"  {' '*20} Protocol III: {mix50_regime:15s} "
                  f"CI=[{mix50_ci_lower:+.2f}, {mix50_ci_upper:+.2f}]")

    # ── LaTeX Table for Main Results ──────────────────────────────────────────

    print(f"\n{'='*60}")
    print("  MAIN TABLE LATEX (Table 1)")
    print(f"{'='*60}")

    df_acc = all_stats['accuracy']
    ds_order = PAPER_DATASET_ORDER['accuracy']

    for ds in ds_order:
        ds_rows = df_acc[df_acc['dataset'] == ds]
        if ds_rows.empty:
            continue

        ds_label = DATASET_LABELS[ds]
        cells = []

        for method in METHODS:
            row = ds_rows[ds_rows['method'] == method]
            if row.empty:
                cells.append("--")
                continue

            r = row.iloc[0]
            cell = f"{r['mean']*100:.1f} $\\pm$ {r['std']*100:.1f}"
            if r['is_bold']:
                cell = f"\\textbf{{{cell}}}"
            cells.append(cell)

        line = f"\\textbf{{{ds_label}}} & {' & '.join(cells)} \\\\"
        print(f"  {line}")

    # Save LaTeX table
    latex_path = output_dir / f'main_table_latex{suffix}.txt'
    with open(latex_path, 'w') as f:
        for ds in ds_order:
            ds_rows = df_acc[df_acc['dataset'] == ds]
            if ds_rows.empty:
                continue

            ds_label = DATASET_LABELS[ds]
            cells = []

            for method in METHODS:
                row = ds_rows[ds_rows['method'] == method]
                if row.empty:
                    cells.append("--")
                    continue

                r = row.iloc[0]
                cell = f"{r['mean']*100:.1f} $\\pm$ {r['std']*100:.1f}"
                if r['is_bold']:
                    cell = f"\\textbf{{{cell}}}"
                cells.append(cell)

            line = f"\\textbf{{{ds_label}}} & {' & '.join(cells)} \\\\"
            f.write(line + '\n')

    print(f"Saved to {latex_path}")

    # ── Print summary of changes needed ──────────────────────────────────

    print(f"\n{'='*60}")
    print("  SUMMARY OF BOLDING CHANGES")
    print(f"{'='*60}")

    for metric in ['accuracy', 'macro_f1', 'pr_auc', 'ece']:
        df = all_stats[metric]
        print(f"\n  {metric.upper()}:")
        for ds in DATASETS:
            ds_rows = df[df['dataset'] == ds]
            bold_list = ds_rows[ds_rows['is_bold']]['method_label'].tolist()
            print(f"    {DATASET_LABELS[ds]:15s} [{len(bold_list)} bold]: {', '.join(bold_list)}")


if __name__ == '__main__':
    main()
