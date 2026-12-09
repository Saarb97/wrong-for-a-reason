import pandas as pd
import glob
import os
import argparse

def merge_chunks(base_name, num_chunks):
    chunks = []
    for i in range(num_chunks):
        chunk_path = f"data/silver_labels/{base_name}_chunk{i}.csv"
        if os.path.exists(chunk_path):
            print(f"Loading {chunk_path}...")
            chunks.append(pd.read_csv(chunk_path))
        else:
            print(f"Warning: Chunk {i} missing ({chunk_path})")
    
    if chunks:
        merged = pd.concat(chunks, ignore_index=True)
        output_path = f"data/silver_labels/{base_name}.csv"
        print(f"Saving merged file to {output_path} ({len(merged)} rows)")
        merged.to_csv(output_path, index=False)
    else:
        print(f"No chunks found for {base_name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pattern", type=str, required=True, help="Base name pattern (e.g., 'amazon_polarity_50k_train_qwen3.5-9B_fewshot')")
    parser.add_argument("--num_chunks", type=int, default=10)
    args = parser.parse_args()
    
    merge_chunks(args.pattern, args.num_chunks)
