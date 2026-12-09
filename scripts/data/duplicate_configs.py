import os
import shutil

# Configuration
RUNS_DIR = "runs"
SOURCE_SUFFIX = "241225"
TARGET_SUFFIXES = ["only_nlp", "only_llm"]

DATASETS = ["ade_corpus", "amazon", "imdb"]
SEEDS = [1, 2, 3, 4, 5]

def duplicate_runs():
    print(f"🚀 Starting run duplication in '{RUNS_DIR}'...")
    
    if not os.path.exists(RUNS_DIR):
        print(f"❌ Error: Runs directory '{RUNS_DIR}' does not exist.")
        return

    for dataset in DATASETS:
        for seed in SEEDS:
            # Construct the source folder name matching the config pattern
            source_folder_name = f"{dataset}_{seed}_{SOURCE_SUFFIX}"
            source_path = os.path.join(RUNS_DIR, source_folder_name)
            
            # Check if source experiment exists
            if not os.path.exists(source_path):
                print(f"⚠️  Skipping source {source_folder_name} (not found)")
                continue

            for target_suffix in TARGET_SUFFIXES:
                target_folder_name = f"{dataset}_{seed}_{target_suffix}"
                target_path = os.path.join(RUNS_DIR, target_folder_name)
                
                if os.path.exists(target_path):
                    print(f"ℹ️  Target {target_folder_name} already exists. Skipping.")
                    continue
                
                print(f"📂 Copying {source_folder_name} -> {target_folder_name}...")
                
                try:
                    # copytree copies the directory and all its contents
                    shutil.copytree(source_path, target_path)
                except Exception as e:
                    print(f"❌ Failed to copy {source_folder_name} to {target_folder_name}: {e}")

    print("✅ Migration complete.")

if __name__ == "__main__":
    duplicate_runs()