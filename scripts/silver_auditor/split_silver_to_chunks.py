import pandas as pd
import os

def split_existing_to_chunks(base_name, num_chunks=10):
    input_path = f"data/silver_labels/{base_name}.csv"
    if not os.path.exists(input_path):
        print(f"No existing file for {base_name}")
        return
    
    print(f"Splitting {input_path} into {num_chunks} chunks...")
    df = pd.read_csv(input_path)
    
    # We need to know the ORIGINAL total size to split correctly
    # Amazon, AG News, and Civil Comments are all 50,000
    total_rows = 50000 
    chunk_size = total_rows // num_chunks
    
    for i in range(num_chunks):
        start = i * chunk_size
        end = (i + 1) * chunk_size if i < num_chunks - 1 else total_rows
        
        # In the script, we slice the ORIGINAL df and then resume based on the chunk file.
        # So we need to save the rows from the PARTIAL df that fall into this slice.
        # But wait, the partial df only has the first N rows of the original df.
        
        # Actually, the partial df IS the first N rows of the original df.
        # So we can just slice the partial df.
        chunk_df = df.iloc[start:end]
        
        if len(chunk_df) > 0:
            output_path = f"data/silver_labels/{base_name}_chunk{i}.csv"
            print(f"Saving {len(chunk_df)} rows to {output_path}")
            chunk_df.to_csv(output_path, index=False)
        else:
            print(f"No rows for chunk {i} yet.")

if __name__ == "__main__":
    datasets = [
        "amazon_polarity_50k_train_qwen3.5-9B_fewshot",
        "agnews_train_qwen3.5-9B_fewshot",
        "civil_comments_train_qwen3.5-9B_fewshot"
    ]
    for ds in datasets:
        split_existing_to_chunks(ds)
