import yaml
import os

datasets = ["amazon", "agnews", "civil_comments", "tweet_eval"]
seeds = range(1, 16)

for ds in datasets:
    for seed in seeds:
        base_config = f"configs/{ds}_{seed}_static.yaml"
        out_config = f"configs/{ds}_{seed}_gpt5mini_static.yaml"
        
        if not os.path.exists(base_config):
            print(f"Missing {base_config}")
            continue
            
        with open(base_config, "r") as f:
            data = yaml.safe_load(f)
            
        # Update pipe section
        data["pipe"]["static_llm_features_path"] = f"static_llm_features/{ds}_gpt5mini_dspy_llm_features.csv"
        data["pipe"]["openai_model"] = "gpt-4o-mini"
        
        # Update out_dir
        data["exp"]["out_dir"] = f"runs/{ds}_{seed}_gpt5mini_static"
        
        with open(out_config, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)
            
        print(f"Created {out_config}")
