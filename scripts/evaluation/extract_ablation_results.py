import os
import pandas as pd
import numpy as np

datasets = ["amazon", "agnews", "civil_comments", "tweet_eval", "ade_corpus", "imdb"]
sweeps = ["gpt5mini", "target500", "target2000", "beta05", "beta2"]
methods = ["baseline_no_aug", "random", "coreset", "lc", "det_basic_shap", "deterministic", "mix50"]

def get_results():
    results = []
    for ds in datasets:
        for sweep in sweeps:
            for seed in range(1, 16):
                run_name = f"{ds}_{seed}_{sweep}_static"
                summary_path = f"runs/{run_name}/aug_baselines_summary.csv"
                if os.path.exists(summary_path):
                    df = pd.read_csv(summary_path)
                    for _, row in df.iterrows():
                        method = row['tag']
                        if method in methods:
                            results.append({
                                'Dataset': ds,
                                'Sweep': sweep,
                                'Seed': seed,
                                'Method': method,
                                'Accuracy': row.get('acc', np.nan)
                            })
    return pd.DataFrame(results)

df = get_results()

if len(df) == 0:
    print("No data found!")
    exit(0)

# Calculate means
means = df.groupby(['Dataset', 'Sweep', 'Method'])[['Accuracy']].mean().reset_index()

# Generate markdown table for Accuracy
out_md = "# Ablation & GPT-5-mini Sweep Results\n\n"

for metric in ['Accuracy']:
    out_md += f"## {metric}\n\n"
    for sweep in sweeps:
        out_md += f"### Sweep: `{sweep}`\n\n"
        sweep_df = means[means['Sweep'] == sweep]
        
        if len(sweep_df) == 0:
            out_md += "No data.\n\n"
            continue
            
        pivot = sweep_df.pivot(index='Dataset', columns='Method', values=metric)
        # Ensure columns are in order
        cols = [m for m in methods if m in pivot.columns]
        pivot = pivot[cols]
        
        # Format as percentage
        pivot = pivot * 100
        
        out_md += pivot.round(2).to_markdown() + "\n\n"

with open("ablation_results.md", "w") as f:
    f.write(out_md)

print("Results written to ablation_results.md")
