import os
from typing import Optional, List

import dspy
import numpy as np
import pandas as pd
import tiktoken
from dotenv import load_dotenv
import re
import time

load_dotenv()

# ---- Lazy-loaded embedding model for semantic deduplication ----
_DEDUP_EMBEDDER = None
_DEDUP_EMBEDDER_LOCK = None
_DEDUP_MODEL_NAME = os.environ.get('DEDUPE_MODEL', 'all-MiniLM-L6-v2')

def _get_dedup_embedder():
    """
    Lazy-load a sentence-transformer for feature deduplication.

    Default: all-MiniLM-L6-v2 (fast, 384 dims, good for short phrases)
    Override via DEDUPE_MODEL env var if needed.

    Falls back to Jaccard if sentence-transformers is unavailable.
    """
    global _DEDUP_EMBEDDER, _DEDUP_EMBEDDER_LOCK

    if _DEDUP_EMBEDDER_LOCK is None:
        import threading
        _DEDUP_EMBEDDER_LOCK = threading.Lock()

    if _DEDUP_EMBEDDER is None:
        with _DEDUP_EMBEDDER_LOCK:
            if _DEDUP_EMBEDDER is None:  # Double-check after acquiring lock
                try:
                    from sentence_transformers import SentenceTransformer
                    print(f"[dedupe] Loading embedding model ({_DEDUP_MODEL_NAME})...")
                    _DEDUP_EMBEDDER = SentenceTransformer(_DEDUP_MODEL_NAME)
                    print("[dedupe] Model loaded successfully.")
                except ImportError:
                    print("[dedupe] sentence-transformers not installed. Falling back to Jaccard.")
                    _DEDUP_EMBEDDER = False
                except Exception as e:
                    print(f"[dedupe] Warning: Could not load embedding model: {e}")
                    print("[dedupe] Falling back to Jaccard-based deduplication.")
                    _DEDUP_EMBEDDER = False  # Mark as failed, don't retry

    return _DEDUP_EMBEDDER if _DEDUP_EMBEDDER else None


def set_dedup_embedder(embedder):
    """
    Set a custom embedder for semantic deduplication.

    Useful for reusing an already-loaded model (e.g., QwenSbertBackend).
    The embedder must have an `encode(texts, ...)` method that returns numpy arrays.

    Example:
        from embedding_backends import QwenSbertBackend
        backend = QwenSbertBackend()
        set_dedup_embedder(backend.model)  # Reuse the loaded model
    """
    global _DEDUP_EMBEDDER
    _DEDUP_EMBEDDER = embedder
    print(f"[dedupe] Using custom embedder: {type(embedder).__name__}")
_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_RATE_LIMIT_RE = re.compile(r"try again in\s+([0-9.]+)s", re.IGNORECASE)

class SubthemeExtraction(dspy.Signature):
    """Extract exactly 25 distinct subthemes from the provided text."""
    instruction: str = dspy.InputField(desc="The instruction.")
    texts: str = dspy.InputField(desc="The texts to analyze.")
    # Output field: The themes and subthemes as a nested dictionary
    themes: dict[str, list[str]] = dspy.OutputField(
        desc=(
            "A dictionary where each key is a main theme (as a string), and the value is a list of five "
            "specific subthemes related to that theme. Exactly five themes are required, and each theme must have exactly five subthemes."
        ),
        validator=lambda themes: (
                isinstance(themes, dict) and
                len(themes) == 5 and
                all(len(subthemes) == 5 for subthemes in themes.values())
        )
    )

class SubthemeExtractor(dspy.Module):
    signature = SubthemeExtraction

    def __init__(self, max_retries: int = 5, margin: float = 5.0):
        super().__init__()
        self.chain_of_thought = dspy.ChainOfThought(SubthemeExtraction)
        self.max_retries = max_retries
        self.margin = margin

    def forward(self, texts, instruction):
        last_err = None
        for attempt in range(self.max_retries):
            try:
                return self.chain_of_thought(texts=texts, instruction=instruction)
            except Exception as e:
                msg = str(e)
                if "429" not in msg and "rate limit" not in msg.lower():
                    raise  # not a rate-limit error

                # extract server wait time
                m = _RATE_LIMIT_RE.search(msg)
                wait = float(m.group(1)) if m else 55.0
                sleep_for = wait + self.margin
                print(f"[retry {attempt+1}/{self.max_retries}] Rate limited. Sleeping {sleep_for:.1f}s...")
                time.sleep(sleep_for)
                last_err = e
        raise RuntimeError(f"SubthemeExtractor failed after {self.max_retries} retries") from last_err


# ---------- DSPy signature & module for compressing to 50 features----------
class FeatureCompression(dspy.Signature):
    """
    Given a noisy, long list of candidate features (short phrases), compress them into
    exactly 100 distinct, specific, non-overlapping features. Prefer actionable, concrete
    phrasing; merge duplicates/paraphrases; avoid redundancy and overly broad items.
    Output must be exactly 100 strings, each <= 12 words.
    """
    instruction: str = dspy.InputField(desc="Compression instruction and constraints.")
    features: str = dspy.InputField(desc="One feature per line.")
    compressed_features: list[str] = dspy.OutputField(
        desc="Exactly 100 unique, specific features (short phrases).",
        validator=lambda xs: isinstance(xs, list) and len(xs) == 100 and len({x.strip().lower() for x in xs}) == 100
    )

class FeatureCompressor(dspy.Module):
    signature = FeatureCompression
    def __init__(self):
        super().__init__()
        self.cot = dspy.ChainOfThought(FeatureCompression)

    def forward(self, instruction: str, features: str):
        return self.cot(instruction=instruction, features=features)


def _count_cluster_files(clusters_files_loc: str):
    # Match files with the pattern "<cluster>_data.csv"
    cluster_files = [
        f for f in os.listdir(clusters_files_loc)
        if os.path.isfile(os.path.join(clusters_files_loc, f)) and f.endswith("_data.csv")
    ]
    return len(cluster_files)


def _count_tokens(prompt: str, model: str="gpt-4o"):
    encoding = tiktoken.encoding_for_model(model)
    return len(encoding.encode(prompt))

def _normalize_feature(s: str) -> str:
    # lower, strip, collapse spaces
    return re.sub(r"\s+", " ", s.strip().lower())

def _tokenize(s: str) -> set:
    return set(_WORD_RE.findall(_normalize_feature(s)))

def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0

def dedupe_features_locally(features: list[str], jaccard_threshold: float = 0.90) -> list[str]:
    """
    Deterministic pass: remove exact dupes and very near paraphrases by token Jaccard.
    Keeps the first occurrence. Good pre-filter before LLM compression.
    """
    seen_norm = set()
    kept = []
    kept_tokens = []

    for f in features:
        if not isinstance(f, str):
            continue
        f_norm = _normalize_feature(f)
        if not f_norm or f_norm in seen_norm:
            continue

        f_tok = _tokenize(f_norm)
        is_dup = False
        for kt in kept_tokens:
            if _jaccard(f_tok, kt) >= jaccard_threshold:
                print(f"DEBUG: {f_tok} and {kt} are duplicates")
                is_dup = True
                break
        if not is_dup:
            kept.append(f.strip())
            kept_tokens.append(f_tok)
            seen_norm.add(f_norm)

    return kept


def dedupe_features_semantic(
    features: List[str],
    similarity_threshold: float = 0.85,
    embedder=None
) -> List[str]:
    """
    Remove semantic duplicates using sentence embeddings.
    Much more accurate than Jaccard for paraphrase detection.

    Examples of what this catches that Jaccard misses:
    - "poor acting quality" vs "bad acting performances" (Jaccard ~0.20, semantic ~0.90)
    - "confusing plot" vs "unclear storyline" (Jaccard ~0.00, semantic ~0.85)

    Args:
        features: List of feature strings to deduplicate
        similarity_threshold: Cosine similarity threshold (0.85 = fairly aggressive dedup)
        embedder: Optional pre-loaded embedding model. If None, uses lightweight default.

    Returns:
        Deduplicated list of features (first occurrence kept)
    """
    if not features:
        return []

    # Filter invalid entries
    valid_features = [f.strip() for f in features if isinstance(f, str) and f.strip()]
    if not valid_features:
        return []

    # Get embedder (lazy-load if needed)
    if embedder is None:
        embedder = _get_dedup_embedder()

    # Fall back to Jaccard if embedding not available
    if embedder is None:
        print("[dedupe] Using Jaccard fallback (embedding model unavailable)")
        return dedupe_features_locally(features, jaccard_threshold=0.90)

    try:
        # Embed all features
        embeddings = embedder.encode(
            valid_features,
            batch_size=64,
            normalize_embeddings=True,  # L2 normalize for cosine similarity via dot product
            show_progress_bar=False,
            convert_to_numpy=True
        )

        # Greedy deduplication: keep first occurrence, skip if too similar to any kept
        kept_indices = []
        kept_embeddings = []

        for i, (feat, emb) in enumerate(zip(valid_features, embeddings)):
            if not kept_embeddings:
                kept_indices.append(i)
                kept_embeddings.append(emb)
                continue

            # Compute cosine similarities with all kept embeddings (dot product since normalized)
            similarities = np.dot(np.array(kept_embeddings), emb)

            if similarities.max() < similarity_threshold:
                kept_indices.append(i)
                kept_embeddings.append(emb)
            else:
                # Log what we're deduplicating (for debugging)
                most_similar_idx = kept_indices[similarities.argmax()]
                if os.environ.get('DEBUG_DEDUPE'):
                    print(f"[dedupe] Removing '{feat}' (similar to '{valid_features[most_similar_idx]}', "
                          f"sim={similarities.max():.3f})")

        kept_features = [valid_features[i] for i in kept_indices]

        removed_count = len(valid_features) - len(kept_features)
        if removed_count > 0:
            print(f"[dedupe] Semantic deduplication: {len(valid_features)} -> {len(kept_features)} "
                  f"(removed {removed_count} duplicates, threshold={similarity_threshold})")

        return kept_features

    except Exception as e:
        print(f"[dedupe] Embedding-based dedup failed: {e}. Falling back to Jaccard.")
        return dedupe_features_locally(features, jaccard_threshold=0.90)


def dedupe_features_hybrid(
    features: List[str],
    jaccard_threshold: float = 0.95,
    semantic_threshold: float = 0.85
) -> List[str]:
    """
    Two-stage deduplication:
    1. Fast Jaccard pass to remove near-exact duplicates (threshold=0.95)
    2. Semantic pass to catch paraphrases (threshold=0.85)

    This is more efficient than pure semantic dedup on large feature lists.
    """
    # Stage 1: Fast Jaccard (catches "poor acting" vs "poor acting quality")
    stage1 = dedupe_features_locally(features, jaccard_threshold=jaccard_threshold)
    print(f"[dedupe] Stage 1 (Jaccard {jaccard_threshold}): {len(features)} -> {len(stage1)}")

    # Stage 2: Semantic (catches "poor acting" vs "bad performances")
    stage2 = dedupe_features_semantic(stage1, similarity_threshold=semantic_threshold)
    print(f"[dedupe] Stage 2 (Semantic {semantic_threshold}): {len(stage1)} -> {len(stage2)}")

    return stage2

def _compress_once_with_dspy(all_features: list[str],
                             model_instruction: str,
                             batch_soft_limit: int = 300) -> list[str]:
    """
    Compress a (reasonably sized) list into EXACTLY 100 via DSPy in one shot.
    If input is too big for one prompt, raise to use map-reduce instead.
    """
    if len(all_features) > batch_soft_limit:
        raise ValueError("Input too large for single-shot compression; use map-reduce.")

    # One-per-line string
    feat_text = "\n".join(f.strip() for f in all_features if isinstance(f, str) and f.strip())

    compressor = FeatureCompressor()
    result = compressor(instruction=model_instruction, features=feat_text)
    return result.compressed_features


def compress_features_map_reduce(features: list[str],
                                 model_instruction: str,
                                 per_batch: int = 250,
                                 use_semantic_dedupe: bool = True) -> list[str]:
    """
    Map-reduce compression:
      1) Split features into batches of ~per_batch
      2) Compress each batch -> 100
      3) Concatenate all batch-outputs and do a final compression -> 100

    Args:
        features: Raw feature list to compress
        model_instruction: Instruction for LLM compression
        per_batch: Batch size for chunking
        use_semantic_dedupe: If True, use embedding-based deduplication (recommended)
    """
    # Choose deduplication strategy
    dedupe_fn = dedupe_features_hybrid if use_semantic_dedupe else dedupe_features_locally

    chunks = []
    cur = []
    for f in features:
        if isinstance(f, str) and f.strip():
            cur.append(f.strip())
            if len(cur) >= per_batch:
                chunks.append(cur)
                cur = []
    if cur:
        chunks.append(cur)

    intermediate = []
    for i, ch in enumerate(chunks, 1):
        try:
            local = dedupe_fn(ch)
            out50 = _compress_once_with_dspy(local, model_instruction, batch_soft_limit=300)
            intermediate.extend(out50)
        except Exception as e:
            print(f"[compress batch {i}] falling back to dedupe only due to error: {e}")
            intermediate.extend(dedupe_fn(ch))

    # Merge with semantic deduplication to catch cross-batch duplicates
    merged = dedupe_fn(intermediate)

    # Final compression
    if len(merged) <= 50:
        # Not enough features to compress to 100, just return what we have
        # (Can't "compress" 50 to 100 - that would be expansion/invention)
        print(f"[compress] Only {len(merged)} features after dedupe, returning as-is (no expansion)")
        return merged

    if len(merged) <= 100:
        # Between 50-100: return as-is, close enough to target
        print(f"[compress] {len(merged)} features after dedupe, returning as-is")
        return merged

    # More than 100: compress to exactly 100
    try:
        return _compress_once_with_dspy(merged, model_instruction, batch_soft_limit=300)
    except Exception as e:
        print(f"[final compress] error: {e}. Returning top 100 after dedupe.")
        return merged[:100]

def can_single_shot(features: list[str], instruction: str, model: str="gpt-4o-mini",
                    token_limit: int = 128_000,
                    reserve_for_overhead: int = 10_000,   # JSON, CoT, system, etc.
                    reserve_for_output: int = 3_000       # 50 short lines + formatting
) -> bool:
    body = "\n".join(f.strip() for f in features if isinstance(f, str) and f.strip())
    return (_count_tokens(instruction, model)
            + _count_tokens(body, model)
            + reserve_for_overhead
            + reserve_for_output) < token_limit

def compress_features_to_100_single_shot(features: list[str], model: str="gpt-4o-mini",
                                          use_semantic_dedupe: bool = True) -> list[str]:
    """
    Compress a list of features to ~100 unique features.

    Uses hybrid deduplication (Jaccard + semantic embeddings) by default,
    then LLM compression if needed.

    Args:
        features: Raw feature list
        model: OpenAI model for compression
        use_semantic_dedupe: Use embedding-based deduplication (recommended)
    """
    # Deduplicate using hybrid approach (Jaccard + semantic)
    if use_semantic_dedupe:
        base = dedupe_features_hybrid(features)
    else:
        base = dedupe_features_locally(features, jaccard_threshold=0.90)

    print(f"[compress] After deduplication: {len(features)} -> {len(base)} features")

    # If we already have <=100 after deduplication, return as-is
    if len(base) <= 100:
        print(f"[compress] {len(base)} features <= 100, returning without LLM compression")
        return base

    instruction = (
        "You are given candidate features (one per line). Compress them into EXACTLY 100 "
        "unique, specific, non-overlapping features.\n"
        "Rules:\n"
        "• Merge duplicates/paraphrases; prefer the most precise phrasing.\n"
        "• Do NOT invent concepts that are not represented in the input.\n"
        "• Keep each feature ≤ 12 words. No numbering or bullets.\n"
        "Return a JSON array of 100 strings."
    )

    # Prefer single-shot if it fits; otherwise use the map-reduce path.
    if can_single_shot(base, instruction, model=model):
        feat_text = "\n".join(base)
        compressor = FeatureCompressor()
        result = compressor(instruction=instruction, features=feat_text)
        return result.compressed_features  # DSPy validator enforces exactly 100
    else:
        return compress_features_map_reduce(base, instruction, per_batch=250,
                                            use_semantic_dedupe=use_semantic_dedupe)


def _greedy_nn_order(embeddings: np.ndarray, seed_index: Optional[int] = None) -> np.ndarray:
    """Greedy nearest-neighbor TSP-style ordering of rows by cosine similarity.

    Assumes embeddings are L2-normalized; if not, normalizes first.
    Streams the argmax with a visited mask, so memory is O(N), not O(N^2).
    """
    n = embeddings.shape[0]
    if n <= 1:
        return np.arange(n)

    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        embeddings = embeddings / np.clip(norms[:, None], 1e-12, None)

    if seed_index is None:
        centroid = embeddings.mean(axis=0)
        centroid = centroid / max(np.linalg.norm(centroid), 1e-12)
        seed_index = int(np.argmax(embeddings @ centroid))

    order = np.empty(n, dtype=np.int64)
    visited = np.zeros(n, dtype=bool)
    order[0] = seed_index
    visited[seed_index] = True
    current = embeddings[seed_index]

    NEG_INF = np.float32(-1e30)
    for i in range(1, n):
        sims = embeddings @ current
        sims[visited] = NEG_INF
        nxt = int(np.argmax(sims))
        order[i] = nxt
        visited[nxt] = True
        current = embeddings[nxt]
    return order


def _load_embeddings_for_texts(embeddings_path: str, texts: List[str]) -> np.ndarray:
    """Load a precomputed embeddings parquet and align rows to `texts` by text equality.

    Parquet must have a `text` column plus `emb_0`, `emb_1`, ... columns.
    Texts not found are filled with zero vectors and a warning is printed.
    """
    emb_df = pd.read_parquet(embeddings_path)
    if "text" not in emb_df.columns:
        raise ValueError(f"Embeddings parquet {embeddings_path} missing 'text' column.")
    emb_cols = [c for c in emb_df.columns if c.startswith("emb_")]
    if not emb_cols:
        raise ValueError(f"Embeddings parquet {embeddings_path} has no emb_* columns.")
    emb_df = emb_df.drop_duplicates(subset=["text"], keep="first")
    lookup = dict(zip(emb_df["text"].astype(str).tolist(),
                      emb_df[emb_cols].to_numpy(dtype=np.float32)))
    out = np.empty((len(texts), len(emb_cols)), dtype=np.float32)
    missing = 0
    for i, t in enumerate(texts):
        v = lookup.get(t)
        if v is None:
            missing += 1
            out[i] = 0.0
        else:
            out[i] = v
    if missing:
        print(f"[reorder] WARNING: {missing}/{len(texts)} texts had no precomputed embedding (filled with zeros).")
    return out


def llm_feature_extraction_for_cluster_csv_dspy(
    text_file_loc,
    text_col_name,
    instruction,
    model="gpt-4o-mini",
    embeddings_path: Optional[str] = None,
    order_strategy: str = "original",
    max_chunk_tokens: Optional[int] = None,
):
    """Extract LLM features from a single CSV via the DSPy SubthemeExtractor.

    New optional kwargs (defaults preserve original behavior):
      embeddings_path  : parquet with `text` + `emb_*` cols; required when reordering.
      order_strategy   : "original" (default) or "nn_tsp" for embedding-greedy reorder.
      max_chunk_tokens : cap per-chunk text-token budget. Smaller value -> more, smaller chunks.
    """
    # Token limit set for gpt 4/o/o1/o-mini/o1-mini (including output)
    TOKEN_LIMIT_PER_PROMPT = 128_000  # Full model context window
    RESERVED_TOKENS = 8_000  # Reserved for internal model use, unknown factors
    OUTPUT_TOKEN_ESTIMATE = 2_500  # Increased estimate for safety margin for the JSON output with 25 subthemes

    df = pd.read_csv(text_file_loc)

    if text_col_name not in df.columns:
        raise ValueError(f"Column '{text_col_name}' not found in the input file: {text_file_loc}")

    instruction_tokens = _count_tokens(instruction, model)
    # Calculate available token space specifically for the text content of a chunk
    available_text_token_space = TOKEN_LIMIT_PER_PROMPT - instruction_tokens - RESERVED_TOKENS - OUTPUT_TOKEN_ESTIMATE

    if available_text_token_space <= 0:
        raise ValueError(
            f"Instruction tokens ({instruction_tokens}) + reserved ({RESERVED_TOKENS}) + output estimate ({OUTPUT_TOKEN_ESTIMATE}) "
            f"exceed or meet the token limit ({TOKEN_LIMIT_PER_PROMPT}). No space for text."
        )

    if max_chunk_tokens is not None and max_chunk_tokens > 0:
        if max_chunk_tokens < available_text_token_space:
            print(f"[chunk] capping per-chunk text budget: {available_text_token_space} -> {max_chunk_tokens} tokens")
            available_text_token_space = max_chunk_tokens

    all_texts_from_col = df[text_col_name].astype(str).tolist()

    if order_strategy == "nn_tsp":
        if not embeddings_path:
            raise ValueError("order_strategy='nn_tsp' requires embeddings_path to be set.")
        print(f"[reorder] loading embeddings from {embeddings_path}")
        emb = _load_embeddings_for_texts(embeddings_path, all_texts_from_col)
        print(f"[reorder] greedy NN ordering on {emb.shape[0]} rows, dim={emb.shape[1]}")
        t0 = time.time()
        perm = _greedy_nn_order(emb)
        all_texts_from_col = [all_texts_from_col[i] for i in perm.tolist()]
        print(f"[reorder] done in {time.time() - t0:.1f}s. seed_idx={int(perm[0])}, head_perm={perm[:5].tolist()}")
    elif order_strategy != "original":
        raise ValueError(f"Unknown order_strategy: {order_strategy!r}")
    all_results = []
    current_chunk_texts_list = []
    current_chunk_tokens_count = 0
    chunk_number = 0
    newline_token_count = _count_tokens("\n", model) # Usually 1, count it once

    for text_item_content in all_texts_from_col:
        text_item_tokens = _count_tokens(text_item_content, model)

        # Handle individual text items that are too large on their own
        if text_item_tokens > available_text_token_space:
            print(f"Warning: Text item in {text_file_loc} (length: {len(text_item_content)}) is too long ({text_item_tokens} tokens) "
                  f"to fit in any chunk with the current instruction and will be skipped. "
                  f"Available space for text: {available_text_token_space} tokens.")
            # Option: Truncate here if necessary, or log this specific item
            # For now, we skip it
            continue

        # Check if adding the current text item (plus a newline if it's not the first in chunk) would exceed the limit
        potential_new_tokens = text_item_tokens
        if current_chunk_texts_list: # If chunk is not empty, a newline will be added before this item
            potential_new_tokens += newline_token_count

        if current_chunk_tokens_count + potential_new_tokens <= available_text_token_space:
            current_chunk_texts_list.append(text_item_content)
            current_chunk_tokens_count += potential_new_tokens
        else:
            # Process the current chunk as it's full
            if current_chunk_texts_list:
                chunk_number += 1
                print(f"Processing chunk {chunk_number} for {text_file_loc} with {current_chunk_tokens_count} text tokens...")
                chunk_text_as_string = '\n'.join(current_chunk_texts_list)

                # Final check for this specific chunk's total tokens
                final_chunk_prompt_tokens = instruction_tokens + _count_tokens(chunk_text_as_string, model)
                if final_chunk_prompt_tokens + RESERVED_TOKENS + OUTPUT_TOKEN_ESTIMATE > TOKEN_LIMIT_PER_PROMPT:
                    print(f"CRITICAL: Chunk {chunk_number} for {text_file_loc} still calculated to exceed total token limit "
                          f"({final_chunk_prompt_tokens} + {RESERVED_TOKENS} + {OUTPUT_TOKEN_ESTIMATE} > {TOKEN_LIMIT_PER_PROMPT}). "
                          f"Skipping this chunk to prevent API error. This indicates an issue in token calculation or an extremely dense chunk.")
                else:
                    try:
                        extractor = SubthemeExtractor()
                        result = extractor(texts=chunk_text_as_string, instruction=instruction)
                        for key, value_list in result.themes.items():
                            all_results.extend(value_list)
                    except Exception as e:
                        print(f"Error processing chunk {chunk_number} for {text_file_loc} with DSPy: {e}")


            # Start a new chunk with the current text_item
            current_chunk_texts_list = [text_item_content]
            current_chunk_tokens_count = text_item_tokens # No newline token for the first item in a new chunk

    # Process the last remaining chunk, if any
    if current_chunk_texts_list:
        chunk_number += 1
        print(f"Processing final chunk {chunk_number} for {text_file_loc} with {current_chunk_tokens_count} text tokens...")
        chunk_text_as_string = '\n'.join(current_chunk_texts_list)

        final_chunk_prompt_tokens = instruction_tokens + _count_tokens(chunk_text_as_string, model)
        if final_chunk_prompt_tokens + RESERVED_TOKENS + OUTPUT_TOKEN_ESTIMATE > TOKEN_LIMIT_PER_PROMPT:
             print(f"CRITICAL: Final chunk {chunk_number} for {text_file_loc} still calculated to exceed total token limit "
                   f"({final_chunk_prompt_tokens} + {RESERVED_TOKENS} + {OUTPUT_TOKEN_ESTIMATE} > {TOKEN_LIMIT_PER_PROMPT}). "
                   f"Skipping this chunk.")
        else:
            try:
                extractor = SubthemeExtractor()
                result = extractor(texts=chunk_text_as_string, instruction=instruction)
                for key, value_list in result.themes.items():
                    all_results.extend(value_list)
            except Exception as e:
                print(f"Error processing final chunk {chunk_number} for {text_file_loc} with DSPy: {e}")


    if not all_results and df.empty:
        print(f"No texts found in {text_file_loc} to process.")
    elif not all_results and not df.empty:
        print(f"No results were generated from {text_file_loc}. This could be due to all texts being skipped or an LLM issue.")

    if chunk_number > 2:
        print(f"Cluster {text_file_loc} produced {len(all_results)} raw features across {chunk_number} chunks. "
              f"Deduplicating and compressing...")
        try:
            compressed = compress_features_to_100_single_shot(all_results, model=model, use_semantic_dedupe=True)
            print(f"[extract] Final feature count: {len(compressed)}")
            return compressed
        except Exception as e:
            print(f"Compression failed ({e}). Returning semantically de-duplicated features.")
            deduped = dedupe_features_hybrid(all_results)
            print(f"[extract] Final feature count (fallback): {len(deduped)}")
            return deduped
    else:
        # Few chunks - deduplicate but don't compress (can't expand 25-50 to 100)
        deduped = dedupe_features_hybrid(all_results)
        print(f"[extract] {chunk_number} chunks, {len(all_results)} raw -> {len(deduped)} after semantic dedupe")
        return deduped


def llm_feature_extraction_for_clusters_folder_dspy(clusters_files_loc: str, text_col_name: str, instruction: str,
                                               model: str = "gpt-4o-mini") -> pd.DataFrame:

    num_of_clusters = _count_cluster_files(clusters_files_loc)
    llm_features_pd = pd.DataFrame()

    # Loop through all clusters from 0_data.csv to (num_of_clusters - 1)_data.csv
    for i in range(num_of_clusters):
        cluster_file = os.path.join(clusters_files_loc, f"{i}_data.csv")  # Construct file name
        try:
            features = llm_feature_extraction_for_cluster_csv_dspy(cluster_file, text_col_name, instruction, model)
            # llm_features_pd[f"{i}"] = features
            temp_df = pd.DataFrame({f"{i}": features})
            # Concatenate with the main DataFrame, aligning indexes and allowing for NaN values
            llm_features_pd = pd.concat([llm_features_pd, temp_df], axis=1)

        except Exception as e:
            raise Exception(f"Error processing cluster {i}: {e}")

    if len(llm_features_pd.columns) == 0:
        raise Exception("No features were generated for all clusters.")
    elif num_of_clusters != len(llm_features_pd.columns):
        print(f"generated features for {len(llm_features_pd.columns)} clusters out of {num_of_clusters} clusters.")
    else:
        print(f"generated features successfully for {num_of_clusters} clusters.")
    return llm_features_pd