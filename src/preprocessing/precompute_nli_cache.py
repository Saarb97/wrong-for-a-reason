"""
Precompute NLI scores for an entire dataset and save as a parquet cache.

Strategy:
  1. Load seed 1's 0_data.csv to extract already-computed NLI scores
  2. Load the full dataset (train + test) to find ALL unique texts
  3. Identify texts not covered by seed 1's pool
  4. Compute NLI scores only for those missing texts using NLIProcessor
  5. Merge and save as data/{dataset}_nli_cache.parquet

Usage:
  python src/preprocessing/precompute_nli_cache.py --dataset agnews
  python src/preprocessing/precompute_nli_cache.py --dataset civil_comments
  python src/preprocessing/precompute_nli_cache.py --dataset tweet_eval
"""

import argparse
import os
import time

import pandas as pd

from calc_gen_ai_features import NLIProcessor, _check_ai_features_file
from experiment_main import clean_text_column

# Dataset config: maps dataset name to paths and seed 1 run dir
DATASET_CONFIG = {
    "agnews": {
        "seed1_run": "runs/agnews_1_static",
        "train_csv": "data/agnews_train.csv",
        "test_csv": "data/agnews_test.csv",
        "text_col": "text",
    },
    "civil_comments": {
        "seed1_run": "runs/civil_comments_1_static",
        "train_csv": "data/civil_comments_train.csv",
        "test_csv": "data/civil_comments_test.csv",
        "text_col": "text",
    },
    "tweet_eval": {
        "seed1_run": "runs/tweet_eval_1_static",
        "train_csv": "data/tweet_eval_train.csv",
        "test_csv": "data/tweet_eval_test.csv",
        "text_col": "text",
    },
}


def get_nli_columns(data_df, text_col):
    """Identify NLI score columns in a 0_data.csv DataFrame.

    NLI columns are everything after the 'cluster' column, excluding
    standard pipeline columns.
    """
    cols = list(data_df.columns)
    if "cluster" not in cols:
        raise ValueError("No 'cluster' column found in 0_data.csv")
    cluster_idx = cols.index("cluster")
    # Everything after 'cluster' is an NLI theme column
    nli_cols = cols[cluster_idx + 1:]
    return nli_cols


def main():
    parser = argparse.ArgumentParser(description="Precompute NLI cache for a dataset")
    parser.add_argument("--dataset", required=True, choices=list(DATASET_CONFIG.keys()),
                        help="Dataset to precompute NLI for")
    parser.add_argument("--sentence_batch_size", type=int, default=128,
                        help="NLI sentence batch size")
    parser.add_argument("--max_pairs_per_batch", type=int, default=2048,
                        help="Max premise-hypothesis pairs per GPU batch")
    args = parser.parse_args()

    cfg = DATASET_CONFIG[args.dataset]
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    seed1_dir = os.path.join(project_root, cfg["seed1_run"])
    clusters_dir = os.path.join(seed1_dir, "clusters")
    data_path = os.path.join(clusters_dir, "0_data.csv")
    llm_features_path = os.path.join(clusters_dir, "llm_features_per_cluster.csv")
    text_col = cfg["text_col"]

    # 1. Load seed 1's 0_data.csv with NLI scores
    print(f"Loading seed 1 data from {data_path}...")
    seed1_data = pd.read_csv(data_path)
    nli_cols = get_nli_columns(seed1_data, text_col)
    print(f"Found {len(nli_cols)} NLI theme columns")
    print(f"Seed 1 pool: {len(seed1_data)} texts")

    # Extract text -> NLI scores mapping from seed 1
    seed1_cache = seed1_data[[text_col] + nli_cols].copy()
    seed1_cache = seed1_cache.drop_duplicates(subset=[text_col])
    print(f"Unique texts in seed 1 pool: {len(seed1_cache)}")

    # 2. Load full dataset to find ALL unique texts
    train_path = os.path.join(project_root, cfg["train_csv"])
    test_path = os.path.join(project_root, cfg["test_csv"])

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Apply same text cleaning as the pipeline so texts match seed 1's pool
    train_df = clean_text_column(train_df, text_col)
    test_df = clean_text_column(test_df, text_col, is_test=True)

    all_texts = pd.concat([
        train_df[[text_col]],
        test_df[[text_col]]
    ]).drop_duplicates(subset=[text_col])
    print(f"Total unique texts in full dataset (after cleaning): {len(all_texts)}")

    # 3. Find missing texts
    seed1_texts = set(seed1_cache[text_col].astype(str).values)
    all_texts[text_col] = all_texts[text_col].astype(str)
    missing_mask = ~all_texts[text_col].isin(seed1_texts)
    missing_texts = all_texts[missing_mask][text_col].tolist()
    print(f"Missing texts (not in seed 1 pool): {len(missing_texts)}")

    # 4. Compute NLI scores for missing texts
    if len(missing_texts) > 0:
        print(f"\nComputing NLI scores for {len(missing_texts)} missing texts...")

        # Load hypotheses from the LLM features file
        clustered, cols = _check_ai_features_file(llm_features_path)
        # For single cluster mode, column "0" has all hypotheses
        hypotheses_raw = []
        for col in cols:
            feats = clustered[str(col)].dropna().astype(str).tolist()
            hypotheses_raw.extend(feats)
        # Deduplicate while preserving order: NLI processor returns dicts keyed
        # by hypothesis, so duplicates collapse into one column in the output CSV.
        seen = set()
        hypotheses = []
        for h in hypotheses_raw:
            if h not in seen:
                seen.add(h)
                hypotheses.append(h)
        if len(hypotheses) != len(hypotheses_raw):
            print(f"Deduplicated hypotheses: {len(hypotheses_raw)} -> {len(hypotheses)}")
        print(f"Total hypotheses: {len(hypotheses)}")
        assert len(hypotheses) == len(nli_cols), (
            f"Hypothesis count ({len(hypotheses)}) != NLI column count ({len(nli_cols)}). "
            f"Check LLM features file."
        )

        # Initialize NLI processor
        processor = NLIProcessor()

        # Process in batches
        t0 = time.time()
        all_scores = []
        batch_size = args.sentence_batch_size

        for i in range(0, len(missing_texts), batch_size):
            batch = missing_texts[i:i + batch_size]
            # Filter empty
            valid = [(idx, t) for idx, t in enumerate(batch) if t.strip()]
            if valid:
                valid_indices, valid_sentences = zip(*valid)
                batch_results = processor._compute_probabilities_batched(
                    list(valid_sentences), hypotheses, args.max_pairs_per_batch
                )
            else:
                valid_indices = []
                batch_results = []

            # Reconstruct full batch
            result_idx = 0
            for j in range(len(batch)):
                if j in set(valid_indices):
                    all_scores.append(batch_results[result_idx])
                    result_idx += 1
                else:
                    all_scores.append({h: 0.0 for h in hypotheses})

            if (i // batch_size) % 10 == 0:
                print(f"  Processed {min(i + batch_size, len(missing_texts))}/{len(missing_texts)} texts")

        elapsed = time.time() - t0
        print(f"NLI computation done in {elapsed:.1f}s")

        # Build missing scores DataFrame
        missing_scores_df = pd.DataFrame(all_scores)
        missing_scores_df.columns = nli_cols  # Ensure column names match
        missing_scores_df.insert(0, text_col, missing_texts)
    else:
        print("No missing texts; seed 1 pool covers all texts.")
        missing_scores_df = pd.DataFrame(columns=[text_col] + nli_cols)

    # 5. Merge seed 1 scores + new scores
    full_cache = pd.concat([seed1_cache, missing_scores_df], ignore_index=True)
    full_cache = full_cache.drop_duplicates(subset=[text_col])
    print(f"\nFull cache: {len(full_cache)} unique texts with NLI scores")

    # Verify no NaN in NLI columns
    nan_count = full_cache[nli_cols].isna().sum().sum()
    if nan_count > 0:
        print(f"WARNING: {nan_count} NaN values in NLI columns")
    else:
        print("No NaN values in NLI columns")

    # 6. Save cache
    cache_path = os.path.join(project_root, "data", f"{args.dataset}_nli_cache.parquet")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    full_cache.to_parquet(cache_path, index=False)
    print(f"\nCache saved to: {cache_path}")
    print(f"Columns: {text_col} + {len(nli_cols)} NLI columns")

    # Verification: check seed 1 texts match exactly
    print("\n--- Verification ---")
    seed1_subset = full_cache[full_cache[text_col].isin(seed1_texts)]
    print(f"Seed 1 texts in cache: {len(seed1_subset)} (expected: {len(seed1_cache)})")


if __name__ == "__main__":
    main()
