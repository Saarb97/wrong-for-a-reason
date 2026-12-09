import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import f1_score
import re
from scipy.stats import ttest_rel

# Collect CoreSet results from preds files
coreset_results = []
coreset_results = []
for run_dir in sorted(Path('runs').glob('*_static')):
    run = run_dir.name
    m = re.match(r'(.+?)_\d+', run)
    ds = m.group(1) if m else run
    
    coreset_path = run_dir / "preds_aug_coreset.csv"
    combined_path = run_dir / "test_predictions_combined.csv"
    
    df = None
    pred_col = None
    
    if coreset_path.exists():
        df = pd.read_csv(coreset_path)
        pred_col = 'pred'
    elif combined_path.exists():
        temp_df = pd.read_csv(combined_path)
        if 'pred_coreset' in temp_df.columns:
            df = temp_df
            pred_col = 'pred_coreset'
            
    if df is not None and pred_col is not None:
        acc = (df[pred_col] == df['label']).mean()
        f1 = f1_score(df['label'], df[pred_col], average='macro')
        coreset_results.append({'run': run, 'dataset': ds, 'acc': acc, 'macro_f1': f1, 'tag': 'coreset'})

coreset_df = pd.DataFrame(coreset_results)
print(f"Found {len(coreset_results)} CoreSet result files")

# Load all other results
all_rows = []
for p in sorted(Path('runs').glob('*_static/aug_baselines_summary.csv')):
    run = p.parent.name
    m = re.match(r'(.+?)_\d+', run)
    ds = m.group(1) if m else run
    df = pd.read_csv(p)
    df['run'] = run
    df['dataset'] = ds
    if 'macro_f1' in df.columns:
        all_rows.append(df[['run', 'dataset', 'tag', 'acc', 'macro_f1']])

existing_df = pd.concat(all_rows, ignore_index=True)

# Combine
combined = pd.concat([existing_df, coreset_df[['run', 'dataset', 'tag', 'acc', 'macro_f1']]], ignore_index=True)

# Focus on core methods for comparison
core_tags = ['baseline_no_aug', 'random', 'hl', 'cw', 'el2n', 'lc', 'det_basic_shap', 'deterministic', 'mix50', 'coreset']
tag_names = {
    'baseline_no_aug': 'Seed (no aug)',
    'random': 'Random',
    'hl': 'High Loss',
    'cw': 'Conf Wrong',
    'el2n': 'EL2N',
    'lc': 'LC',
    'det_basic_shap': 'Strat I (Pure SHAP)',
    'deterministic': 'Strat II (SHAP+CW)',
    'mix50': 'Strat III (Hybrid)',
    'coreset': 'CoreSet'
}

datasets = ['ade_corpus', 'imdb', 'civil_comments']
ds_names = {'ade_corpus': 'ADE Corpus', 'imdb': 'IMDB', 'civil_comments': 'Civil Comments'}

print('=' * 80)
print('CORESET BASELINE ANALYSIS')
print('=' * 80)

for ds in datasets:
    print('\n' + '=' * 60)
    print(ds_names[ds])
    print('=' * 60)
    
    ds_data = combined[(combined['dataset'] == ds) & (combined['tag'].isin(core_tags))]
    
    stats = ds_data.groupby('tag').agg(
        acc_mean=('acc', 'mean'),
        acc_std=('acc', 'std'),
        f1_mean=('macro_f1', 'mean'),
        f1_std=('macro_f1', 'std'),
        n=('acc', 'count')
    ).reindex(core_tags).dropna(subset=['acc_mean'])
    
    header = f'{"Method":<25s} {"Acc (%)":>12s} {"Macro-F1 (%)":>14s} {"N":>4s}'
    print('\n' + header)
    print('-' * 58)
    for tag in core_tags:
        if tag not in stats.index:
            continue
        r = stats.loc[tag]
        name = tag_names[tag]
        print(f'{name:<25s} {r["acc_mean"]*100:6.2f} +/- {r["acc_std"]*100:4.2f} {r["f1_mean"]*100:7.2f} +/- {r["f1_std"]*100:4.2f} {int(r["n"]):4d}')
    
    print('\n--- CoreSet Pairwise Comparisons ---')
    coreset_runs = set(ds_data[ds_data['tag'] == 'coreset']['run'])
    
    for compare_tag in ['random', 'lc', 'deterministic', 'mix50', 'baseline_no_aug']:
        compare_runs = set(ds_data[ds_data['tag'] == compare_tag]['run'])
        shared = coreset_runs & compare_runs
        if not shared:
            continue
        
        cs_vals = ds_data[(ds_data['tag'] == 'coreset') & (ds_data['run'].isin(shared))].set_index('run')['acc']
        cp_vals = ds_data[(ds_data['tag'] == compare_tag) & (ds_data['run'].isin(shared))].set_index('run')['acc']
        
        shared_sorted = sorted(shared)
        cs = np.array([cs_vals[r] for r in shared_sorted])
        cp = np.array([cp_vals[r] for r in shared_sorted])
        diff = (cs - cp) * 100

        if len(diff) > 1:
            t, p = ttest_rel(cs, cp)
        else:
            t, p = float('nan'), float('nan')
        
        name = tag_names[compare_tag]
        sign = '+' if diff.mean() > 0 else ''
        print(f'  CoreSet vs {name:<20s}: {sign}{diff.mean():.2f}pp (n={len(shared)}, p={p:.4f})')

print('\n' + '=' * 60)
print('OVERALL RANKING (Accuracy, mean across datasets)')
print('=' * 60)
overall = combined[combined['tag'].isin(core_tags) & combined['dataset'].isin(datasets)]
overall_stats = overall.groupby('tag')['acc'].agg(['mean', 'std', 'count']).reindex(core_tags).dropna()
overall_stats = overall_stats.sort_values('mean', ascending=False)
header = f'\n{"Method":<25s} {"Acc (%)":>12s} {"N":>4s}'
print(header)
print('-' * 44)
for tag in overall_stats.index:
    r = overall_stats.loc[tag]
    name = tag_names[tag]
    print(f'{name:<25s} {r["mean"]*100:6.2f} +/- {r["std"]*100:4.2f} {int(r["count"]):4d}')
