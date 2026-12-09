#!/usr/bin/env python3
"""
C22: Extract PR-AUC from existing aug_baselines_summary.csv files.
Generates a supplementary table.
"""

import sys
import os
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def main():
    runs_dir = Path(__file__).parent.parent.parent / 'runs'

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
        pattern = f'{ds}_*_static'
        run_dirs = sorted(runs_dir.glob(pattern))
        run_dirs = [r for r in run_dirs if 'beta' not in r.name and 'only' not in r.name
                    and 'target' not in r.name and 'filtered' not in r.name]
        run_dirs = [r for r in run_dirs if r.name.split('_')[-2].isdigit()]

        for run_dir in run_dirs:
            summary_file = run_dir / 'aug_baselines_summary.csv'
            if not summary_file.exists():
                continue

            df = pd.read_csv(summary_file)
            for _, row in df.iterrows():
                tag = row['tag']
                if tag in methods:
                    results.append({
                        'dataset': ds,
                        'dataset_label': dataset_labels[ds],
                        'method': tag,
                        'method_label': method_labels.get(tag, tag),
                        'run': run_dir.name,
                        'pr_auc': row.get('pr_auc', np.nan),
                        'roc_auc': row.get('roc_auc', np.nan),
                        'accuracy': row.get('acc', np.nan),
                    })

    df_results = pd.DataFrame(results)

    # Save raw
    output_path = runs_dir.parent / 'prauc_roc_auc_results.csv'
    df_results.to_csv(output_path, index=False)
    print(f"Saved raw results to {output_path}")

    # Aggregate by dataset x method
    agg = df_results.groupby(['dataset', 'dataset_label', 'method', 'method_label']).agg(
        mean_prauc=('pr_auc', 'mean'),
        std_prauc=('pr_auc', 'std'),
        mean_rocauc=('roc_auc', 'mean'),
        std_rocauc=('roc_auc', 'std'),
        mean_acc=('accuracy', 'mean'),
        n_runs=('pr_auc', 'count')
    ).reset_index()

    agg_path = runs_dir.parent / 'prauc_roc_auc_summary.csv'
    agg.to_csv(agg_path, index=False)
    print(f"Saved aggregated results to {agg_path}")

    # Display
    print("\n=== PR-AUC Table (Mean ± Std, N seeds) ===")
    for ds in datasets:
        ds_label = dataset_labels[ds]
        print(f"\n{ds_label}:")
        for method in methods:
            mask = (agg['dataset'] == ds) & (agg['method'] == method)
            sub = agg[mask]
            if len(sub) > 0:
                r = sub.iloc[0]
                print(f"  {r['method_label']:12s}: PR-AUC={r['mean_prauc']:.4f}±{r['std_prauc']:.4f}  "
                      f"ROC-AUC={r['mean_rocauc']:.4f}±{r['std_rocauc']:.4f}  (n={int(r['n_runs'])})")

    # LaTeX table
    print("\n=== LaTeX PR-AUC Table ===")
    print("\\begin{table}[h]")
    print("\\centering\\small")
    print("\\caption{PR-AUC across methods and datasets (Mean $\\pm$ Std, $N=15$ seeds). Higher is better.}")
    print("\\label{tab:prauc}")
    ncols = sum(1 for m in methods if any(agg['method'] == m))
    print("\\resizebox{\\columnwidth}{!}{%")
    print(f"\\begin{{tabular}}{{@{{}}l{'c' * ncols}@{{}}}}")
    print("\\toprule")
    active_methods = [m for m in methods if any(agg['method'] == m)]
    header = " & ".join([f"\\textbf{{{method_labels[m]}}}" for m in active_methods])
    print(f"\\textbf{{Dataset}} & {header} \\\\ \\midrule")

    for ds in datasets:
        ds_label = dataset_labels[ds]
        vals = []
        raw_vals = []
        for method in active_methods:
            mask = (agg['dataset'] == ds) & (agg['method'] == method)
            sub = agg[mask]
            if len(sub) > 0:
                v = sub.iloc[0]['mean_prauc']
                raw_vals.append(v)
                vals.append((v, sub.iloc[0]['std_prauc']))
            else:
                raw_vals.append(-1)
                vals.append(None)

        best = max([v for v in raw_vals if v > 0], default=0)
        formatted = []
        for item in vals:
            if item is None:
                formatted.append('---')
            else:
                v, s = item
                if abs(v - best) < 0.001:
                    formatted.append(f"\\textbf{{{v:.3f}}}")
                else:
                    formatted.append(f"{v:.3f}")
        print(f"\\textbf{{{ds_label}}} & {' & '.join(formatted)} \\\\")

    print("\\bottomrule")
    print("\\end{tabular}}")
    print("\\end{table}")


if __name__ == '__main__':
    main()
