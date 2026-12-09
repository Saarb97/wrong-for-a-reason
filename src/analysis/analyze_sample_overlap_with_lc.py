#!/usr/bin/env python3
"""
Analyze sample overlap between semantic methods and LC (Least Confidence).

Computes Jaccard similarity and overlap counts between:
- Full features (static)
- LLM-only features (only_llm)
- NLP-only features (only_nlp)
- LC (Least Confidence) baseline

Key question: Is LC capturing the same error-prone regions as semantic methods?
- If high overlap with LC: Confidence-based selection finds same samples → semantic targeting redundant
- If low overlap with LC: Semantic methods find DIFFERENT samples → complementary value
"""

import sys
from pathlib import Path
from typing import Dict, Set
import hashlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import get_cpu_cores


def hash_text(text: str) -> str:
    """Create a hash of the text for efficient comparison."""
    return hashlib.md5(text.encode('utf-8')).hexdigest()


def load_exemplars(run_dir: Path) -> Set[str]:
    """Load exemplar texts from a run directory and return as a set of text hashes."""
    exemplar_file = run_dir / "clusters" / "results" / "all_clusters_examples.csv"
    if not exemplar_file.exists():
        return set()

    df = pd.read_csv(exemplar_file)
    if 'text' not in df.columns:
        return set()

    return {hash_text(str(text)) for text in df['text'].dropna()}


def load_lc_samples(run_dir: Path, n: int = 1000) -> Set[str]:
    """Load LC-selected samples by recomputing from pool_predictions.csv."""
    pool_file = run_dir / "pool_predictions.csv"
    if not pool_file.exists():
        return set()

    df = pd.read_csv(pool_file)
    if 'prob_pos' not in df.columns or 'text' not in df.columns:
        return set()

    # LC scoring: higher = more uncertain
    p = df['prob_pos'].to_numpy()
    score = 1 - np.maximum(p, 1 - p)
    df = df.assign(score=score)

    # Select top n by uncertainty
    lc_samples = df.nlargest(n, 'score')

    return {hash_text(str(text)) for text in lc_samples['text'].dropna()}


def jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    """Compute Jaccard similarity between two sets."""
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


def analyze_seed(dataset: str, seed: int, runs_dir: Path) -> Dict:
    """Analyze overlap for a single dataset-seed combination."""
    # Build run directory names
    static_dir = runs_dir / f"{dataset}_{seed}_static"
    llm_dir = runs_dir / f"{dataset}_{seed}_only_llm"
    nlp_dir = runs_dir / f"{dataset}_{seed}_only_nlp"

    # Load exemplar sets (semantic methods)
    static_set = load_exemplars(static_dir)
    llm_set = load_exemplars(llm_dir)
    nlp_set = load_exemplars(nlp_dir)

    # Load LC samples from the static run (same pool)
    lc_set = load_lc_samples(static_dir)

    # Check if all exist
    if not static_set or not llm_set or not nlp_set or not lc_set:
        return None

    # Compute Jaccard similarities with LC
    jaccard_full_lc = jaccard_similarity(static_set, lc_set)
    jaccard_llm_lc = jaccard_similarity(llm_set, lc_set)
    jaccard_nlp_lc = jaccard_similarity(nlp_set, lc_set)

    # Also compute semantic method overlaps (from before)
    jaccard_full_llm = jaccard_similarity(static_set, llm_set)
    jaccard_full_nlp = jaccard_similarity(static_set, nlp_set)
    jaccard_llm_nlp = jaccard_similarity(llm_set, nlp_set)

    # Compute overlap counts with LC
    overlap_full_lc = len(static_set & lc_set)
    overlap_llm_lc = len(llm_set & lc_set)
    overlap_nlp_lc = len(nlp_set & lc_set)

    # Semantic method overlaps
    overlap_full_llm = len(static_set & llm_set)
    overlap_llm_nlp = len(llm_set & nlp_set)

    # Unique to semantic (not in LC)
    semantic_union = static_set | llm_set | nlp_set
    unique_semantic_not_lc = len(semantic_union - lc_set)
    unique_lc_not_semantic = len(lc_set - semantic_union)

    # All four intersection
    all_four_intersection = len(static_set & llm_set & nlp_set & lc_set)

    return {
        'dataset': dataset,
        'seed': seed,
        'n_full': len(static_set),
        'n_llm': len(llm_set),
        'n_nlp': len(nlp_set),
        'n_lc': len(lc_set),
        # Semantic vs LC
        'jaccard_full_lc': jaccard_full_lc,
        'jaccard_llm_lc': jaccard_llm_lc,
        'jaccard_nlp_lc': jaccard_nlp_lc,
        'overlap_full_lc': overlap_full_lc,
        'overlap_llm_lc': overlap_llm_lc,
        'overlap_nlp_lc': overlap_nlp_lc,
        # Semantic vs Semantic (for comparison)
        'jaccard_full_llm': jaccard_full_llm,
        'jaccard_llm_nlp': jaccard_llm_nlp,
        'overlap_full_llm': overlap_full_llm,
        'overlap_llm_nlp': overlap_llm_nlp,
        # Unique samples
        'unique_semantic_not_lc': unique_semantic_not_lc,
        'unique_lc_not_semantic': unique_lc_not_semantic,
        'all_four_intersection': all_four_intersection,
    }


def main():
    """Run sample overlap analysis including LC baseline."""
    runs_dir = Path(__file__).parent.parent.parent / "runs"

    # Datasets and seeds to analyze
    datasets = ['imdb', 'ade_corpus', 'amazon']
    seeds = list(range(1, 6))  # Seeds 1-5

    print("=" * 80)
    print("Sample Overlap Analysis: Semantic Methods vs LC (Least Confidence)")
    print("=" * 80)

    # Collect all dataset-seed combinations
    tasks = [(dataset, seed) for dataset in datasets for seed in seeds]

    # Run analysis in parallel
    n_jobs = min(get_cpu_cores(), len(tasks))
    results = Parallel(n_jobs=n_jobs)(
        delayed(analyze_seed)(dataset, seed, runs_dir)
        for dataset, seed in tasks
    )

    # Filter out None results
    results = [r for r in results if r is not None]

    if not results:
        print("No valid ablation experiments found!")
        return

    # Create DataFrame
    df = pd.DataFrame(results)

    # Save raw results
    output_path = runs_dir.parent / "sample_overlap_with_lc.csv"
    df.to_csv(output_path, index=False)
    print(f"\nRaw results saved to: {output_path}")

    # Aggregate by dataset
    print("\n" + "=" * 80)
    print("Results by Dataset (mean ± std across 5 seeds)")
    print("=" * 80)

    for dataset in datasets:
        subset = df[df['dataset'] == dataset]
        if len(subset) == 0:
            continue

        print(f"\n{'=' * 40}")
        print(f"  {dataset.upper()} (n={len(subset)} seeds)")
        print(f"{'=' * 40}")

        # Semantic methods vs each other
        print("\n  SEMANTIC METHOD OVERLAP (same as before):")
        print(f"    Full vs LLM:   Jaccard = {subset['jaccard_full_llm'].mean():.3f} ± {subset['jaccard_full_llm'].std():.3f}")
        print(f"    LLM vs NLP:    Jaccard = {subset['jaccard_llm_nlp'].mean():.3f} ± {subset['jaccard_llm_nlp'].std():.3f}")

        # Semantic methods vs LC
        print("\n  SEMANTIC METHODS vs LC:")
        print(f"    Full vs LC:    Jaccard = {subset['jaccard_full_lc'].mean():.3f} ± {subset['jaccard_full_lc'].std():.3f}, Overlap = {subset['overlap_full_lc'].mean():.0f}/1000")
        print(f"    LLM vs LC:     Jaccard = {subset['jaccard_llm_lc'].mean():.3f} ± {subset['jaccard_llm_lc'].std():.3f}, Overlap = {subset['overlap_llm_lc'].mean():.0f}/1000")
        print(f"    NLP vs LC:     Jaccard = {subset['jaccard_nlp_lc'].mean():.3f} ± {subset['jaccard_nlp_lc'].std():.3f}, Overlap = {subset['overlap_nlp_lc'].mean():.0f}/1000")

        # Unique samples
        print("\n  UNIQUE SAMPLES:")
        print(f"    Semantic only (not in LC): {subset['unique_semantic_not_lc'].mean():.0f}")
        print(f"    LC only (not in semantic): {subset['unique_lc_not_semantic'].mean():.0f}")
        print(f"    All four agree:            {subset['all_four_intersection'].mean():.0f}/1000")

    # Overall summary
    print("\n" + "=" * 80)
    print("OVERALL SUMMARY")
    print("=" * 80)

    # Compute means across all datasets
    mean_semantic = df['jaccard_llm_nlp'].mean()
    mean_vs_lc = df[['jaccard_full_lc', 'jaccard_llm_lc', 'jaccard_nlp_lc']].mean().mean()

    print(f"\n  Mean Jaccard (semantic methods with each other): {mean_semantic:.3f}")
    print(f"  Mean Jaccard (semantic methods vs LC):           {mean_vs_lc:.3f}")

    ratio = mean_semantic / mean_vs_lc if mean_vs_lc > 0 else float('inf')
    print(f"  Ratio (semantic/LC):                             {ratio:.2f}x")

    print("\n" + "=" * 80)
    print("INTERPRETATION")
    print("=" * 80)

    if mean_vs_lc > 0.6:
        print("\n  HIGH OVERLAP WITH LC (Jaccard > 0.6)")
        print("  → Semantic methods are largely selecting the same uncertain samples as LC")
        print("  → Confidence is a strong proxy for semantic error regions")
        print("  → This might explain why LC and semantic methods have similar accuracy")
    elif mean_vs_lc > 0.3:
        print("\n  MODERATE OVERLAP WITH LC (Jaccard 0.3-0.6)")
        print("  → Partial overlap between semantic and confidence-based selection")
        print("  → Semantic methods capture some unique error regions not found by LC")
        print("  → Both approaches have complementary value")
    else:
        print("\n  LOW OVERLAP WITH LC (Jaccard < 0.3)")
        print("  → Semantic methods find DIFFERENT samples than LC")
        print("  → Confidence-based selection is orthogonal to semantic targeting")
        print("  → This validates that semantic methods provide unique value")

    # Compare semantic overlap vs LC overlap
    print("\n  KEY COMPARISON:")
    print(f"    Semantic methods agree with each other: {mean_semantic:.3f} Jaccard")
    print(f"    Semantic methods agree with LC:         {mean_vs_lc:.3f} Jaccard")

    if mean_semantic > mean_vs_lc * 1.5:
        print(f"    → Semantic methods are {ratio:.1f}x more similar to each other than to LC")
        print("    → This suggests semantic targeting finds a DISTINCT signal from uncertainty")
    else:
        print("    → Semantic methods show similar overlap with LC as with each other")
        print("    → Uncertainty may be capturing similar underlying structure")

    # Per-dataset breakdown for paper
    print("\n" + "=" * 80)
    print("TABLE FOR PAPER")
    print("=" * 80)
    print("\n| Dataset | Semantic-Semantic | Semantic-LC | Ratio | Unique to Semantic |")
    print("|---------|-------------------|-------------|-------|-------------------|")
    for dataset in datasets:
        subset = df[df['dataset'] == dataset]
        sem_sem = subset['jaccard_llm_nlp'].mean()
        sem_lc = subset[['jaccard_full_lc', 'jaccard_llm_lc', 'jaccard_nlp_lc']].mean().mean()
        ratio = sem_sem / sem_lc if sem_lc > 0 else float('inf')
        unique = subset['unique_semantic_not_lc'].mean()
        print(f"| {dataset:9} | {sem_sem:.3f} | {sem_lc:.3f} | {ratio:.2f}x | {unique:.0f}/1000 |")


if __name__ == "__main__":
    main()
