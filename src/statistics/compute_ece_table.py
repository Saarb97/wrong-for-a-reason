#!/usr/bin/env python3
"""
C4: Compute ECE (Expected Calibration Error) from existing prediction files.
Generates a supplementary table showing calibration across methods and datasets.
"""

import sys
import os
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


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
            avg_confidence_in_bin = confidences[in_bin].mean()
            avg_accuracy_in_bin = accuracies[in_bin].mean()
            ece += np.abs(avg_accuracy_in_bin - avg_confidence_in_bin) * prop_in_bin
    return ece


def get_dataset_name(run_dir):
    """Extract dataset name from run directory."""
    name = os.path.basename(run_dir)
    for ds in ['civil_comments', 'tweet_eval', 'ade_corpus', 'agnews', 'amazon', 'imdb']:
        if name.startswith(ds):
            return ds
    return None


def main():
    runs_dir = Path(__file__).parent.parent.parent / 'runs'

    # Methods we care about (paper table order)
    methods = ['baseline_no_aug', 'random', 'hl', 'cw', 'el2n', 'lc',
               'det_basic_shap', 'deterministic', 'mix50']
    method_labels = {
        'baseline_no_aug': 'No Aug',
        'random': 'Random',
        'hl': 'High Loss',
        'cw': 'Conf Wrong',
        'el2n': 'EL2N',
        'lc': 'LC',
        'det_basic_shap': 'Strat I',
        'deterministic': 'Strat II',
        'mix50': 'Strat III'
    }

    datasets = ['imdb', 'ade_corpus', 'amazon', 'agnews', 'tweet_eval', 'civil_comments']
    dataset_labels = {
        'imdb': 'IMDB', 'ade_corpus': 'ADE', 'amazon': 'Amazon',
        'agnews': 'AG News', 'tweet_eval': 'Tweet Eval', 'civil_comments': 'Civil Comm.'
    }

    results = []

    for ds in datasets:
        # Find all static runs for this dataset (exclude beta, only_*)
        pattern = f'{ds}_*_static'
        run_dirs = sorted(runs_dir.glob(pattern))
        run_dirs = [r for r in run_dirs if 'beta' not in r.name and 'only' not in r.name
                    and 'target' not in r.name and 'filtered' not in r.name]
        run_dirs = [r for r in run_dirs if r.name.split('_')[-2].isdigit()]

        for method in methods:
            eces = []
            for run_dir in run_dirs:
                from utils import load_predictions
                try:
                    df = load_predictions(run_dir, method)
                except Exception:
                    continue

                if 'label' not in df.columns or 'prob_pos' not in df.columns:
                    continue

                ece = compute_ece(df['label'].values, df['prob_pos'].values)
                eces.append(ece)

            if eces:
                results.append({
                    'dataset': ds,
                    'dataset_label': dataset_labels[ds],
                    'method': method,
                    'method_label': method_labels[method],
                    'mean_ece': np.mean(eces),
                    'std_ece': np.std(eces),
                    'n_runs': len(eces)
                })

    df_results = pd.DataFrame(results)

    # Save raw results
    output_path = runs_dir.parent / 'ece_calibration_results.csv'
    df_results.to_csv(output_path, index=False)
    print(f"Saved raw ECE results to {output_path}")

    # Create pivot table for paper
    pivot = df_results.pivot_table(
        index='dataset_label', columns='method_label',
        values='mean_ece', aggfunc='first'
    )
    # Reorder columns
    col_order = [method_labels[m] for m in methods if method_labels[m] in pivot.columns]
    pivot = pivot[col_order]

    # Format for display
    print("\n=== ECE Calibration Table (Mean across seeds) ===")
    print(pivot.to_string(float_format=lambda x: f'{x:.4f}'))

    # Also create mean ± std version
    print("\n=== ECE with Std Dev ===")
    for ds in datasets:
        ds_label = dataset_labels[ds]
        row = []
        for method in methods:
            mask = (df_results['dataset'] == ds) & (df_results['method'] == method)
            sub = df_results[mask]
            if len(sub) > 0:
                row.append(f"{sub.iloc[0]['mean_ece']:.4f} ± {sub.iloc[0]['std_ece']:.4f}")
            else:
                row.append('---')
        print(f"{ds_label:15s} | " + " | ".join(row))

    # LaTeX table
    print("\n=== LaTeX Table ===")
    print("\\begin{table}[h]")
    print("\\centering\\small")
    print("\\caption{Expected Calibration Error (ECE, lower is better) across methods and datasets. Mean over $N=15$ seeds.}")
    print("\\label{tab:ece}")
    print("\\resizebox{\\columnwidth}{!}{%")
    cols = " & ".join([f"\\textbf{{{method_labels[m]}}}" for m in methods if any((df_results['method'] == m))])
    print(f"\\begin{{tabular}}{{@{{}}l{'c' * len(methods)}@{{}}}}")
    print("\\toprule")
    print(f"\\textbf{{Dataset}} & {cols} \\\\ \\midrule")

    for ds in datasets:
        ds_label = dataset_labels[ds]
        vals = []
        ece_vals = []
        for method in methods:
            mask = (df_results['dataset'] == ds) & (df_results['method'] == method)
            sub = df_results[mask]
            if len(sub) > 0:
                v = sub.iloc[0]['mean_ece']
                ece_vals.append(v)
                vals.append(v)
            else:
                ece_vals.append(float('inf'))
                vals.append(None)

        # Bold minimum
        min_ece = min([v for v in ece_vals if v < float('inf')], default=float('inf'))
        formatted = []
        for v in vals:
            if v is None:
                formatted.append('---')
            elif abs(v - min_ece) < 0.0005:
                formatted.append(f"\\textbf{{{v:.4f}}}")
            else:
                formatted.append(f"{v:.4f}")

        print(f"\\textbf{{{ds_label}}} & {' & '.join(formatted)} \\\\")

    print("\\bottomrule")
    print("\\end{tabular}}")
    print("\\end{table}")


if __name__ == '__main__':
    main()
