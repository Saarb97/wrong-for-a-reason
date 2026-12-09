
import os
import re
import pandas as pd

LOGS_DIR = "logs/runtime_test"

def extract_times(log_path):
    base_train = None
    total_runtime = None
    mix50_train = None
    
    if not os.path.exists(log_path):
        return None
        
    with open(log_path, 'r') as f:
        content = f.read()
        
    m_base = re.search(r"BASE MODEL TRAINING TIME: ([\d\.]+) seconds", content)
    if m_base:
        base_train = float(m_base.group(1))
        
    m_total = re.search(r"TOTAL PIPELINE RUNTIME: ([\d\.]+) seconds", content)
    if m_total:
        total_runtime = float(m_total.group(1))
        
    # mix50 training time
    m_mix50 = re.search(r"Training aug_mix50 ended in ([\d\.]+) seconds", content)
    if m_mix50:
        mix50_train = float(m_mix50.group(1))
        
    return {
        "base_train": base_train,
        "total_runtime": total_runtime,
        "mix50_train": mix50_train
    }

def main():
    results = []
    datasets = ["ade_corpus", "imdb", "amazon", "agnews", "tweet_eval", "civil_comments"]
    
    for ds in datasets:
        cached_log = f"{LOGS_DIR}/rt_cached_{ds}.out"
        fresh_log = f"{LOGS_DIR}/rt_fresh_{ds}.out"
        
        c_times = extract_times(cached_log)
        f_times = extract_times(fresh_log)
        
        if c_times:
            results.append({
                "dataset": ds,
                "mode": "cached",
                **c_times
            })
        if f_times:
            results.append({
                "dataset": ds,
                "mode": "fresh",
                **f_times
            })
            
    df = pd.DataFrame(results)
    if not df.empty:
        print(df.to_string(index=False))
        # Pivot for easier comparison
        pivot_df = df.pivot(index='dataset', columns='mode', values=['total_runtime', 'base_train'])
        print("\nSummary Pivot:")
        print(pivot_df)
        
        # Calculate marginal Protocol 3 time
        df['protocol3_marginal'] = df['total_runtime'] - df['base_train']
        print("\nProtocol 3 Marginal Time (Total - Base Train):")
        print(df[['dataset', 'mode', 'protocol3_marginal']])
    else:
        print("No results found in logs yet.")

if __name__ == "__main__":
    main()
