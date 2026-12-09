import os
import sys
import time
import pandas as pd
import yaml
import dspy
from dotenv import load_dotenv

# Path adjusted to project root /src when running from scripts/data/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/src")
import llm_api_feature_extraction as lfe

load_dotenv()

MODEL = "gpt-4o-mini"
DATASETS = ["amazon", "agnews", "civil_comments", "tweet_eval"]

def main():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        sys.exit("OPENAI_API_KEY not set")
        
    lm = dspy.LM(MODEL, api_key=api_key, cache=False)
    dspy.configure(lm=lm)

    for ds in DATASETS:
        config_path = f"configs/{ds}_1_static.yaml"
        with open(config_path) as f:
            c = yaml.safe_load(f)
            
        instruction = c["pipe"]["llm_instruction"]
        input_csv = c["exp"]["official_train_path"]
        output_csv = f"static_llm_features/{ds}_gpt5mini_dspy_llm_features.csv"
        
        print(f"\n--- Generating for {ds} ---")
        print(f"Input: {input_csv}, Output: {output_csv}")
        
        t0 = time.time()
        feats = lfe.llm_feature_extraction_for_cluster_csv_dspy(
            text_file_loc=input_csv,
            text_col_name=c["data"]["text_col"],
            instruction=instruction,
            model=MODEL,
        )
        dt = time.time() - t0
        print(f"Generated {len(feats)} features in {dt:.1f}s")
        
        pd.DataFrame({"0": feats}).to_csv(output_csv, index=False)

if __name__ == "__main__":
    main()
