"""
Patch NLI scores in experiment runs using precomputed NLI caches.

For each affected run:
  1. Load the run's clusters/0_data.csv
  2. Load the NLI cache from data/{dataset}_nli_cache.parquet
  3. Drop existing NLI columns (everything after 'cluster')
  4. Join cached NLI scores by text
  5. Write updated 0_data.csv

No GPU needed. Runs in seconds per experiment.

Usage:
  python src/preprocessing/patch_nli_scores.py --dataset agnews
  python src/preprocessing/patch_nli_scores.py --dataset civil_comments
  python src/preprocessing/patch_nli_scores.py --dataset tweet_eval
  python src/preprocessing/patch_nli_scores.py --all
"""

import argparse
import os
import hashlib

import pandas as pd
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Which runs need patching per dataset
PATCH_CONFIG = {
    "agnews": {
        "seeds": list(range(2, 16)),  # seeds 2-15
        "run_pattern": "runs/agnews_{seed}_static",
        "cache_path": "data/agnews_nli_cache.parquet",
        "text_col": "text",
    },
    "civil_comments": {
        "seeds": list(range(2, 16)),  # seeds 2-15
        "run_pattern": "runs/civil_comments_{seed}_static",
        "cache_path": "data/civil_comments_nli_cache.parquet",
        "text_col": "text",
    },
    "tweet_eval": {
        "seeds": list(range(6, 16)),  # seeds 6-15
        "run_pattern": "runs/tweet_eval_{seed}_static",
        "cache_path": "data/tweet_eval_nli_cache.parquet",
        "text_col": "text",
    },
}


def get_nli_columns(cols):
    """Return column names after 'cluster' (the NLI theme columns)."""
    if "cluster" not in cols:
        return []
    cluster_idx = cols.index("cluster")
    return cols[cluster_idx + 1:]


def patch_run(run_dir, cache_df, nli_cols, text_col):
    """Patch a single run's 0_data.csv with cached NLI scores.

    Returns True if patched successfully, False otherwise.
    """
    data_path = os.path.join(run_dir, "clusters", "0_data.csv")
    if not os.path.exists(data_path):
        print(f"  SKIP: {data_path} not found")
        return False

    # Load current data
    df = pd.read_csv(data_path)
    cols = list(df.columns)

    # Find and drop existing NLI columns
    existing_nli = get_nli_columns(cols)
    if existing_nli:
        df = df.drop(columns=existing_nli)

    # Join with cache
    df[text_col] = df[text_col].astype(str)
    cache_lookup = cache_df[[text_col] + nli_cols].copy()
    cache_lookup[text_col] = cache_lookup[text_col].astype(str)

    merged = df.merge(cache_lookup, on=text_col, how="left")

    # Verify no missing NLI scores
    nan_count = merged[nli_cols].isna().sum().sum()
    if nan_count > 0:
        # Find how many rows have any NaN
        rows_with_nan = merged[nli_cols].isna().any(axis=1).sum()
        print(f"  WARNING: {rows_with_nan} rows missing NLI scores ({nan_count} total NaN values)")
        # Fill NaN with 0.0 as fallback
        merged[nli_cols] = merged[nli_cols].fillna(0.0)

    # Verify row count unchanged
    if len(merged) != len(df):
        print(f"  ERROR: Row count changed from {len(df)} to {len(merged)} (likely duplicate text matches)")
        # Deduplicate keeping first occurrence
        merged = merged.drop_duplicates(subset=list(df.columns[:5]), keep="first")
        if len(merged) != len(df):
            print("  FATAL: Cannot fix row count. Skipping.")
            return False

    # Write back
    merged.to_csv(data_path, index=False)
    print(f"  OK: {os.path.basename(run_dir)} ({len(merged)} rows, {len(nli_cols)} NLI cols)")
    return True


def verify_seed1(dataset, cache_df, nli_cols, text_col):
    """Verify seed 1's NLI scores match the cache exactly."""
    seed1_runs = {
        "agnews": "runs/agnews_1_static",
        "civil_comments": "runs/civil_comments_1_static",
        "tweet_eval": "runs/tweet_eval_1_static",
    }
    run_dir = os.path.join(PROJECT_ROOT, seed1_runs[dataset])
    data_path = os.path.join(run_dir, "clusters", "0_data.csv")

    if not os.path.exists(data_path):
        print(f"  Seed 1 verification skipped: {data_path} not found")
        return

    df = pd.read_csv(data_path)
    existing_nli = get_nli_columns(list(df.columns))

    if not existing_nli:
        print("  Seed 1 verification skipped: no NLI columns found")
        return

    # Compare scores for matching texts
    df[text_col] = df[text_col].astype(str)
    cache_df_str = cache_df.copy()
    cache_df_str[text_col] = cache_df_str[text_col].astype(str)

    merged = df[[text_col] + existing_nli].merge(
        cache_df_str[[text_col] + nli_cols],
        on=text_col,
        how="inner",
        suffixes=("_orig", "_cache")
    )

    # Compare values
    max_diff = 0.0
    for col in existing_nli:
        if col in nli_cols:
            orig = merged[f"{col}_orig"].values
            cached = merged[f"{col}_cache"].values
            diff = np.abs(orig - cached).max()
            max_diff = max(max_diff, diff)

    print(f"  Seed 1 verification: {len(merged)} texts compared, max diff = {max_diff:.8f}")
    if max_diff > 1e-6:
        print("  WARNING: Non-trivial differences detected!")
    else:
        print("  PASS: Seed 1 scores match cache exactly.")


def main():
    parser = argparse.ArgumentParser(description="Patch NLI scores from precomputed cache")
    parser.add_argument("--dataset", choices=list(PATCH_CONFIG.keys()),
                        help="Dataset to patch")
    parser.add_argument("--all", action="store_true",
                        help="Patch all datasets")
    parser.add_argument("--verify_only", action="store_true",
                        help="Only verify seed 1 matches, do not patch")
    args = parser.parse_args()

    if not args.dataset and not args.all:
        parser.error("Specify --dataset or --all")

    datasets = list(PATCH_CONFIG.keys()) if args.all else [args.dataset]

    for dataset in datasets:
        cfg = PATCH_CONFIG[dataset]
        cache_path = os.path.join(PROJECT_ROOT, cfg["cache_path"])
        text_col = cfg["text_col"]

        print(f"\n{'='*60}")
        print(f"Dataset: {dataset}")
        print(f"Cache: {cache_path}")

        if not os.path.exists(cache_path):
            print(f"ERROR: Cache not found at {cache_path}. Run precompute_nli_cache.py first.")
            continue

        cache_df = pd.read_parquet(cache_path)
        nli_cols = [c for c in cache_df.columns if c != text_col]
        print(f"Cache: {len(cache_df)} texts, {len(nli_cols)} NLI columns")

        # Verify seed 1
        verify_seed1(dataset, cache_df, nli_cols, text_col)

        if args.verify_only:
            continue

        # Patch each seed's run
        patched = 0
        failed = 0
        for seed in cfg["seeds"]:
            run_dir = os.path.join(PROJECT_ROOT, cfg["run_pattern"].format(seed=seed))
            if patch_run(run_dir, cache_df, nli_cols, text_col):
                patched += 1
            else:
                failed += 1

        print(f"\nSummary for {dataset}: {patched} patched, {failed} failed/skipped")

        # Verify LLM features are identical
        seed1_llm = os.path.join(PROJECT_ROOT, f"runs/{dataset.replace('_', '_') + '_1_static' if dataset != 'agnews' else 'agnews_1_static'}/clusters/llm_features_per_cluster.csv")
        if os.path.exists(seed1_llm):
            with open(seed1_llm, "rb") as f:
                seed1_md5 = hashlib.md5(f.read()).hexdigest()
            print(f"Seed 1 LLM features MD5: {seed1_md5}")

            for seed in cfg["seeds"]:
                run_dir = os.path.join(PROJECT_ROOT, cfg["run_pattern"].format(seed=seed))
                llm_path = os.path.join(run_dir, "clusters", "llm_features_per_cluster.csv")
                if os.path.exists(llm_path):
                    with open(llm_path, "rb") as f:
                        md5 = hashlib.md5(f.read()).hexdigest()
                    status = "OK" if md5 == seed1_md5 else "MISMATCH"
                    if status == "MISMATCH":
                        print(f"  Seed {seed} LLM features: {status} ({md5})")


if __name__ == "__main__":
    main()
