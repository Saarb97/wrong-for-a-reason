import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats

datasets = ['imdb', 'ade_corpus', 'amazon', 'agnews', 'tweet_eval', 'civil_comments']
methods = ['baseline_no_aug', 'lc', 'deterministic', 'mix50']
runs_dir = Path('runs')

# Gather raw per-seed data first
data_by_ds = {}
for ds in datasets:
    data_by_ds[ds] = {m: [] for m in methods}
    for seed in range(1, 16):
        run_dir = runs_dir / f"{ds}_{seed}_silver_fewshot"
        summary_file = run_dir / "aug_baselines_summary.csv"
        if summary_file.exists():
            df = pd.read_csv(summary_file)
            for method in methods:
                row = df[df['tag'] == method]
                if len(row) > 0:
                    data_by_ds[ds][method].append(row.iloc[0]['acc'] * 100)

results = []
for ds in datasets:
    lc_accs = data_by_ds[ds]['lc']
    mix50_accs = data_by_ds[ds]['mix50']
    
    # ensure equal length for paired test
    min_len = min(len(lc_accs), len(mix50_accs))
    if min_len >= 2:
        lc_arr = lc_accs[:min_len]
        mix50_arr = mix50_accs[:min_len]
        diffs = [m - l for m, l in zip(mix50_arr, lc_arr)]
        t_stat, p_val = stats.ttest_rel(mix50_arr, lc_arr)
        
        # Calculate Cohen's d and CI
        n = min_len
        d_bar = np.mean(diffs)
        s_d = np.std(diffs, ddof=1)
        se = s_d / np.sqrt(n)
        t_crit = stats.t.ppf(0.975, df=n - 1)
        ci_lower = d_bar - t_crit * se
        ci_upper = d_bar + t_crit * se
        
        results.append({
            'Dataset': ds,
            'LC Mean': np.mean(lc_arr),
            'Mix50 Mean': np.mean(mix50_arr),
            'Diff (pp)': d_bar,
            'p-value': p_val,
            'CI 95%': f"[{ci_lower:+.2f}, {ci_upper:+.2f}]",
            'Stat_Sig (<0.05)': "Yes" if p_val < 0.05 else "No",
            'Regime': "Protocol III WIN" if ci_lower > 0 else ("LC WIN" if ci_upper < 0 else "PARITY")
        })

df_res = pd.DataFrame(results)
if not df_res.empty:
    print(df_res.to_string(index=False, float_format="%.4f"))
else:
    print("No summary data found for silver_fewshot runs.")
