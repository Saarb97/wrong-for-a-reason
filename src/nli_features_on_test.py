import os
import time
import argparse
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple

# 1. CHANGE IMPORT: Import the class instead of the hidden function
from calc_gen_ai_features import NLIProcessor, _try_nli_cache_hit, _save_nli_cache, _collapse_nli_cache
from feature_extraction import generic_feature_extraction_parallel

def run_test_analysis_pipeline(
    experiment_dir: str,
    text_col: str = "text",
    feature_col: str = "Feature",
    hypothesis_chunk_size: int = 100,
    verbose: bool = True,
    cache_path: str = None
) -> Tuple[pd.DataFrame, Dict]:
    """
    Load test samples → Score against hypotheses → Save updated test.csv
    """
    start_time = time.time()
    
    if verbose:
        print(f"{'='*70}")
        print("NLI Analysis Pipeline")
        print(f"{'='*70}")
        print(f"Experiment: {experiment_dir}\n")

    # STEP 1: VALIDATE PATHS
    if verbose:
        print("[1/6] Validating paths...")
    
    exp_path = Path(experiment_dir)
    test_csv = exp_path / "test.csv"
    hypotheses_csv = exp_path / "clusters" / "results" / "0_shap_direction.csv"
    
    if not test_csv.exists():
        raise FileNotFoundError(f"test.csv not found at {test_csv}")
    if not hypotheses_csv.exists():
        raise FileNotFoundError(f"0_shap_direction.csv not found at {hypotheses_csv}")
    
    # STEP 2: LOAD TEST SAMPLES & HYPOTHESES
    test_df = pd.read_csv(test_csv)
    hypotheses_df = pd.read_csv(hypotheses_csv)
    ai_features = hypotheses_df[feature_col].dropna().astype(str).tolist()

    # ── Column-level skip logic ──────────────────────────────────────────
    hyps_to_compute = [h for h in ai_features if h not in test_df.columns]
    if not hyps_to_compute:
        if verbose:
            print(f"  All {len(ai_features)} NLI cols already present in test.csv - skipping\n")
        return test_df, {"status": "skipped_all_present"}

    sentences = test_df[text_col].fillna("").astype(str).tolist()

    # ── NLI Cache Partial Hit Logic ──────────────────────────────────────
    cache_df = None
    if cache_path and os.path.exists(cache_path):
        try:
            cache_df = _collapse_nli_cache(pd.read_csv(cache_path), text_col)
        except Exception as e:
            if verbose:
                print(f"  [Cache Error] Failed to read {cache_path}: {e}")

    cached_hyps_found = []
    missing_hyps = []

    if cache_df is not None and text_col in cache_df.columns:
        cached_texts = set(cache_df[text_col].dropna().astype(str))
        needed_texts = set(s for s in sentences if s.strip())

        if needed_texts.issubset(cached_texts):
            cache_indexed = cache_df.set_index(text_col)
            for h in hyps_to_compute:
                if h in cache_indexed.columns:
                    # Check if there are any NaN values in this column for our test sentences
                    if not cache_indexed.reindex([s for s in sentences if s.strip()])[h].isna().any():
                        cached_hyps_found.append(h)
                        continue
                missing_hyps.append(h)
        else:
            missing_hyps = list(hyps_to_compute)
    else:
        missing_hyps = list(hyps_to_compute)

    # Load cached columns if any are found
    if cached_hyps_found:
        if verbose:
            print(f"  Partial cache HIT: Found {len(cached_hyps_found)}/{len(hyps_to_compute)} columns.")
        cache_indexed = cache_df.set_index(text_col)
        scores_df = cache_indexed.reindex(sentences)[cached_hyps_found].fillna(0.0).reset_index(drop=True)  # only empty texts are absent; 0.0 as when computed
        test_df = pd.concat([test_df.reset_index(drop=True), scores_df], axis=1)
        test_df.to_csv(test_csv, index=False)

    # If there are no missing hypotheses, we are done
    if not missing_hyps:
        if verbose:
            print(f"  All required NLI columns loaded from cache!\n")
        return test_df, {"status": "full_cache_hit"}

    # Otherwise, redefine columns to compute to only target the missing ones
    hyps_to_compute = missing_hyps

    # 2. INITIALIZE MODEL (only if cache miss)
    if verbose:
        print("[2/6] Initializing NLI Model (Cache Miss)...")
    nli_processor = NLIProcessor() 

    # STEP 3: EXTRACT NLP FEATURES (if not already present)
    # Check if NLP features already exist by looking for indicator columns
    nlp_indicators = ['polarity', 'subjectivity', 'syntactic_complexity']
    has_nlp = all(col in test_df.columns for col in nlp_indicators)

    if not has_nlp:
        if verbose:
            print("[3/6] Extracting NLP features from test data...")
        test_with_nlp = generic_feature_extraction_parallel(test_df, text_col)
        nlp_cols = [c for c in test_with_nlp.columns if c not in test_df.columns]
        test_df = pd.concat([test_df, test_with_nlp[nlp_cols]], axis=1)
        if verbose:
            print(f"  Added {len(nlp_cols)} NLP features\n")
    else:
        if verbose:
            print("[3/6] NLP features already present, skipping extraction...\n")

    # Store original columns for final output
    original_cols = test_df.columns.tolist()

    # STEP 4: COMPUTE NLI SCORES (BATCHED)

    if verbose:
        print("[4/6] Computing NLI scores (batched)...")
        print(f"  Processing {len(sentences)} sentences × {len(hyps_to_compute)} hypotheses")

    # Batch parameters
    sentence_batch_size = 64
    max_pairs_per_batch = 512
    all_scores = []

    # Process sentences in batches
    for batch_start in range(0, len(sentences), sentence_batch_size):
        batch_end = min(batch_start + sentence_batch_size, len(sentences))
        batch_sentences = sentences[batch_start:batch_end]

        if verbose and batch_start % (sentence_batch_size * 5) == 0:
            print(f"  [{batch_start}/{len(sentences)}] samples processed...")

        # Filter empty sentences but track indices
        valid_indices = []
        valid_sentences = []
        for i, sent in enumerate(batch_sentences):
            if sent.strip():
                valid_indices.append(i)
                valid_sentences.append(sent)

        # Compute scores for valid sentences using batched method
        if valid_sentences:
            batch_results = nli_processor._compute_probabilities_batched(
                valid_sentences, hyps_to_compute, max_pairs_per_batch
            )
        else:
            batch_results = []

        # Reconstruct full batch
        result_idx = 0
        for i in range(len(batch_sentences)):
            if i in valid_indices:
                all_scores.append(batch_results[result_idx])
                result_idx += 1
            else:
                all_scores.append({h: 0.0 for h in hyps_to_compute})

    scores_df = pd.DataFrame(all_scores)
    
    # STEP 5: INTEGRATE & SAVE
    if verbose:
        print("[5/6] Integrating scores and saving test.csv...")

    out_df = pd.concat([test_df, scores_df], axis=1)
    out_df.to_csv(test_csv, index=False)
    
    if verbose:
        print(f"  Saved {len(out_df)} rows x {len(out_df.columns)} columns")
        print(f"  Output: {test_csv}\n")
    
    # Persist to cache
    _save_nli_cache(cache_path, sentences, all_scores, text_col, hyps_to_compute)
    
    elapsed = time.time() - start_time
    
    metadata = {
        "num_samples": len(sentences),
        "num_hypotheses": len(ai_features),
        "num_score_pairs": len(sentences) * len(ai_features),
        "elapsed_time": elapsed,
    }
    
    if verbose:
        print(f"{'='*70}")
        print("Pipeline Complete")
        print(f"{'='*70}")
        print(f"Time:        {metadata['elapsed_time']:.2f}s")
        print(f"{'='*70}\n")
    
    return out_df, metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run NLI analysis on test.csv")
    parser.add_argument("--dir", type=str, required=True)
    parser.add_argument("--text-col", type=str, default="text")
    parser.add_argument("--feature-col", type=str, default="Feature")
    parser.add_argument("--chunk-size", type=int, default=100)
    args = parser.parse_args()

    try:
        run_test_analysis_pipeline(
            experiment_dir=args.dir,
            text_col=args.text_col,
            feature_col=args.feature_col,
            hypothesis_chunk_size=args.chunk_size
        )
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()