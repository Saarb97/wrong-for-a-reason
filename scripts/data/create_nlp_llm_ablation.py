import os
import pandas as pd
import shutil

# Configuration
RUNS_DIR = "runs"
TARGET_SUFFIXES = ["only_nlp", "only_llm"]

DATASETS = ["ade_corpus", "amazon", "imdb"]
SEEDS = [1, 2, 3, 4, 5]

def ablate_data():
    print(f"🚀 Starting ablation in '{RUNS_DIR}'...")
    
    for dataset in DATASETS:
        for seed in SEEDS:
            for suffix in TARGET_SUFFIXES:
                # Construct folder path
                folder_name = f"{dataset}_{seed}_{suffix}"
                file_path = os.path.join(RUNS_DIR, folder_name, "clusters", "0_data.csv")
                
                if not os.path.exists(file_path):
                    print(f"⚠️  File not found: {file_path}")
                    continue
                
                # --- SAFETY BACKUP ---
                backup_path = file_path + ".bak"
                if not os.path.exists(backup_path):
                    shutil.copy(file_path, backup_path)
                # ---------------------

                try:
                    # Read CSV (assuming no header? or header=0? 
                    # Default is header=0. If strictly data, use header=None)
                    # Assuming standard format with headers based on typical experiment dumps
                    df = pd.read_csv(file_path)
                    
                    original_shape = df.shape
                    
                    if suffix == "only_nlp":
                        # logic: Remove everything including and after column 65
                        # Python slicing [:65] keeps indices 0 to 64 (65 columns total)
                        df_ablated = df.iloc[:, :65]
                        
                    elif suffix == "only_llm":
                        # logic: Remove columns between 7th (index 6) and 63rd (index 62) inclusive
                        # We keep 0-5 ([:6]) and 63-end ([63:])
                        # This effectively drops indices 6 to 62
                        part1 = df.iloc[:, :6]
                        part2 = df.iloc[:, 63:]
                        df_ablated = pd.concat([part1, part2], axis=1)
                    
                    # Save back to CSV
                    df_ablated.to_csv(file_path, index=False)
                    
                    print(f"✅ Modified {folder_name}: {original_shape} -> {df_ablated.shape}")

                except Exception as e:
                    print(f"❌ Error processing {folder_name}: {e}")

if __name__ == "__main__":
    # Ensure pandas is installed
    try:
        import pandas
        ablate_data()
    except ImportError:
        print("❌ Error: 'pandas' library is missing. Please run: pip install pandas")