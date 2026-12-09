"""
Precompute text embeddings for entire dataset files and save as parquet.

Computes Qwen3-Embedding-4B embeddings once per dataset and caches them.
Any experiment can then look up embeddings for its pool/train samples by
matching text content, avoiding redundant GPU computation across seeds.

Output: data/{dataset}_embeddings.parquet
  Columns: text (str), emb_0, emb_1, ..., emb_{d-1} (float32)

Usage:
    python src/precompute_embeddings.py --datasets imdb ade_corpus civil_comments
    python src/precompute_embeddings.py --all

On SLURM:
    sbatch precompute_embeddings.sbatch
"""

import argparse
import sys
import re
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

# Dataset name -> (train_csv, test_csv, text_col)
DATASET_FILES = {
    "imdb":             ("data/imdb_train.csv",              "data/imdb_test.csv",              "text"),
    "ade_corpus":       ("data/ade_corpus_train.csv",        "data/ade_corpus_test.csv",        "text"),
    "civil_comments":   ("data/civil_comments_train.csv",    "data/civil_comments_test.csv",    "text"),
    "amazon":           ("data/amazon_polarity_50k_train.csv","data/amazon_polarity_50k_test.csv","text"),
    "agnews":           ("data/agnews_train.csv",            "data/agnews_test.csv",            "text"),
    "tweet_eval":       ("data/tweet_eval_train.csv",        "data/tweet_eval_test.csv",        "text"),
    "sst2":             ("data/sst2_train.csv",              "data/sst2_test.csv",              "text"),
    "yelp":             ("data/yelp_polarity_50k_train.csv", "data/yelp_polarity_50k_test.csv", "text"),
    "ecthr":            ("data/ecthr_train.csv",             "data/ecthr_test.csv",             "text"),
}


def clean_text(text: str) -> str:
    """Apply the same text cleaning as experiment_main.py.

    This ensures cached embeddings match the cleaned text used in experiments.
    """
    # Pre-compile regex patterns
    url_pattern = re.compile(r'https?://\S+|www\.\S+')
    whitespace_pattern = re.compile(r'\s+')

    # 1. Remove URLs
    text = url_pattern.sub('', text)

    # 2. Filter non-printable characters (keep emojis/punctuation)
    if not text.isprintable():
        text = "".join(ch for ch in text if ch.isprintable())

    # 3. Normalize whitespace
    text = whitespace_pattern.sub(' ', text)

    return text.strip()


def get_embedding_model():
    """Load the sentence-transformer embedding model (cached)."""
    if not hasattr(get_embedding_model, "_model"):
        from sentence_transformers import SentenceTransformer
        print("Loading embedding model (Qwen/Qwen3-Embedding-4B)...")
        get_embedding_model._model = SentenceTransformer(
            "Qwen/Qwen3-Embedding-4B",
            trust_remote_code=True
        )
        print("Embedding model loaded.")
    return get_embedding_model._model


def precompute_dataset(dataset: str, output_dir: str = "data", batch_size: int = 64):
    """Compute and save embeddings for one dataset."""
    if dataset not in DATASET_FILES:
        print(f"Unknown dataset: {dataset}")
        return

    train_csv, test_csv, text_col = DATASET_FILES[dataset]
    out_path = Path(output_dir) / f"{dataset}_embeddings.parquet"

    if out_path.exists():
        print(f"Embeddings already exist: {out_path}, skipping.")
        return

    # Load all texts from train + test
    dfs = []
    for csv_path in [train_csv, test_csv]:
        p = Path(csv_path)
        if p.exists():
            df = pd.read_csv(p)
            dfs.append(df[[text_col]])
            print(f"  Loaded {len(df)} texts from {csv_path}")
        else:
            print(f"  WARNING: {csv_path} not found, skipping")

    if not dfs:
        print(f"No data found for {dataset}")
        return

    all_texts = pd.concat(dfs, ignore_index=True)
    # Deduplicate texts (same text may appear in train and test)
    all_texts = all_texts.drop_duplicates(subset=[text_col]).reset_index(drop=True)
    print(f"  Total unique texts for {dataset}: {len(all_texts)}")

    # Apply text cleaning (same as experiment_main.py)
    print("  Applying text cleaning (URL removal, whitespace normalization)...")
    all_texts[text_col] = all_texts[text_col].apply(clean_text)
    # Remove any texts that became empty after cleaning
    all_texts = all_texts[all_texts[text_col].str.len() > 0].reset_index(drop=True)
    print(f"  After cleaning: {len(all_texts)} texts")

    # Compute embeddings
    model = get_embedding_model()
    texts = all_texts[text_col].tolist()
    print(f"  Computing embeddings ({len(texts)} texts, batch_size={batch_size})...")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    # Build parquet DataFrame: text + embedding columns
    emb_cols = [f"emb_{i}" for i in range(embeddings.shape[1])]
    emb_df = pd.DataFrame(embeddings, columns=emb_cols)
    result = pd.concat([all_texts[[text_col]].reset_index(drop=True), emb_df], axis=1)
    result.to_parquet(out_path, index=False)
    print(f"  Saved {len(result)} embeddings to {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


def load_cached_embeddings(dataset: str, texts: List[str],
                           text_col: str = "text",
                           data_dir: str = "data") -> np.ndarray:
    """Load precomputed embeddings for a list of texts.

    Returns numpy array of shape (len(texts), embedding_dim).
    Falls back to computing embeddings if cache doesn't exist.
    """
    parquet_path = Path(data_dir) / f"{dataset}_embeddings.parquet"
    if not parquet_path.exists():
        return None

    # Load parquet and build text -> index lookup
    cached = pd.read_parquet(parquet_path)
    emb_cols = [c for c in cached.columns if c.startswith("emb_")]

    # Build lookup dict: text -> row index
    text_to_idx = {}
    for i, t in enumerate(cached[text_col]):
        text_to_idx[t] = i

    # Look up each requested text
    embeddings = np.zeros((len(texts), len(emb_cols)), dtype=np.float32)
    found = 0
    missing = []
    for i, t in enumerate(texts):
        idx = text_to_idx.get(t)
        if idx is not None:
            embeddings[i] = cached.iloc[idx][emb_cols].values.astype(np.float32)
            found += 1
        else:
            missing.append(i)

    if missing:
        print(f"  WARNING: {len(missing)}/{len(texts)} texts not found in cache, computing on the fly (batch_size=64)")
        model = get_embedding_model()
        missing_texts = [texts[i] for i in missing]
        missing_embs = model.encode(missing_texts, batch_size=64,
                                     show_progress_bar=True, normalize_embeddings=True)
        for j, idx in enumerate(missing):
            embeddings[idx] = missing_embs[j]
    else:
        print(f"  All {found} embeddings loaded from cache")

    return embeddings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="Dataset names to precompute")
    parser.add_argument("--all", action="store_true",
                        help="Precompute all known datasets")
    parser.add_argument("--output_dir", type=str, default="data")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    if args.all:
        datasets = list(DATASET_FILES.keys())
    elif args.datasets:
        datasets = args.datasets
    else:
        datasets = ["imdb", "ade_corpus", "civil_comments"]

    # Filter to datasets whose source files exist
    valid = []
    for ds in datasets:
        if ds not in DATASET_FILES:
            print(f"Unknown dataset: {ds}, skipping")
            continue
        train_csv = Path(DATASET_FILES[ds][0])
        if not train_csv.exists():
            print(f"Train file not found for {ds}: {train_csv}, skipping")
            continue
        valid.append(ds)

    print(f"Precomputing embeddings for {len(valid)} datasets: {valid}\n")

    for ds in valid:
        print(f"=== {ds} ===")
        precompute_dataset(ds, args.output_dir, args.batch_size)
        print()

    print("Done.")


if __name__ == "__main__":
    main()
