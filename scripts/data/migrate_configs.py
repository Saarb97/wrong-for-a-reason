import os
import yaml

# Configuration
SOURCE_DIR = "configs"
DEST_DIR = "configs"
OLD_SUFFIX = "181225"
NEW_SUFFIX = "241225"

DATASETS = ["ade_corpus", "amazon", "imdb"]
SEEDS = [1, 2, 3, 4, 5]

# Ensure destination exists
os.makedirs(DEST_DIR, exist_ok=True)

# --- MAGIC FORMATTER ---
# This forces the dumper to use the '|' style for multiline strings
def str_presenter(dumper, data):
    if len(data.splitlines()) > 1:  # check for multiline string
        return dumper.represent_scalar('tag:yaml.org,2002:str', data, style='|')
    return dumper.represent_scalar('tag:yaml.org,2002:str', data)

yaml.add_representer(str, str_presenter)
# -----------------------

def migrate():
    print(f"🚀 Starting migration from '{SOURCE_DIR}' to '{DEST_DIR}'...")
    
    for dataset in DATASETS:
        for seed in SEEDS:
            # Construct filenames
            old_filename = f"{dataset}_{seed}_{OLD_SUFFIX}.yaml"
            new_filename = f"{dataset}_{seed}_{NEW_SUFFIX}.yaml"
            
            old_path = os.path.join(SOURCE_DIR, old_filename)
            new_path = os.path.join(DEST_DIR, new_filename)
            
            if not os.path.exists(old_path):
                print(f"⚠️  Skipping {old_filename} (not found)")
                continue
                
            # Read YAML
            with open(old_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            # --- MODIFY CONFIG ---
            
            # 1. Update out_dir for EVERYONE
            if 'exp' in config and 'out_dir' in config['exp']:
                old_out = config['exp']['out_dir']
                new_out = old_out.replace(OLD_SUFFIX, NEW_SUFFIX)
                config['exp']['out_dir'] = new_out
            
            # # 2. Update Model Name (IMDB ONLY)
            # if dataset == "imdb":
            #     print(f"   🔄 Swapping IMDB model to distilroberta-base for seed {seed}")
            #     config['model']['name'] = "distilbert/distilroberta-base"
                
            # --- SAVE CONFIG ---
            
            with open(new_path, 'w', encoding='utf-8') as f:
                # allow_unicode=True fixes the \u2014 issue
                # default_flow_style=False keeps the structure nested
                # sort_keys=False preserves the order
                yaml.dump(config, f, 
                          default_flow_style=False, 
                          sort_keys=False, 
                          allow_unicode=True) 
                
            print(f"✅ Generated: {new_filename}")

if __name__ == "__main__":
    migrate()