"""
Compute quantitative slice coherence metrics:
1. Seed stability: Jaccard overlap of top-k SHAP features across 15 seeds
2. Embedding coherence: intra-slice cosine similarity vs random samples

Outputs: figures/slice_coherence_metrics.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path
from itertools import combinations
import sys
sys.path.insert(0, 'src')

try:
    from utils import get_cpu_cores
    N_JOBS = min(get_cpu_cores(), 8)
except ImportError:
    N_JOBS = 4

from sklearn.metrics.pairwise import cosine_similarity


def get_top_k_llm_features(fi_path, k=10):
    """Extract top-k LLM features by importance from feature_importances.csv."""
    try:
        df = pd.read_csv(fi_path)
        if len(df) == 0:
            return []
        row = df.iloc[0]

        # NLP feature columns to exclude
        nlp_prefixes = [
            'cluster', 'polarity', 'subjectivity', 'syntactic_complexity',
            'lexical_diversity', 'text_length', 'question_marks', 'exclamation_marks',
            'avg_word_length', 'unique_word_count', 'sentiment_score_range',
            'noun_phrase_count', 'verb_phrase_count', 'named_entity_count',
            'passive_voice_count', 'active_voice_count', 'modal_verbs_count',
            'conditional_sentences_count', 'sentence_count', 'average_sentence_length',
            'stop_words_count', 'punctuation_diversity',
        ]
        exclude = set(nlp_prefixes)
        exclude.update(c for c in df.columns if any(
            c.startswith(p) for p in ['readability', 'sentence info', 'word usage', 'sentence beginnings']
        ))

        llm_features = {c: row[c] for c in df.columns if c not in exclude}
        top_k = sorted(llm_features.items(), key=lambda x: x[1], reverse=True)[:k]
        return [name for name, _ in top_k]
    except Exception:
        return []


def compute_seed_stability(dataset_name, run_pattern, n_seeds=15, k=10):
    """Compute pairwise Jaccard overlap of top-k features across seeds."""
    base = Path('runs')
    all_top_k = []

    for seed in range(1, n_seeds + 1):
        fi_path = base / f'{dataset_name}_{seed}_static' / 'clusters' / 'xgboost_files' / 'feature_importances.csv'
        if not fi_path.exists():
            continue
        try:
            top_k = get_top_k_llm_features(fi_path, k=k)
            all_top_k.append(set(top_k))
        except Exception:
            continue

    if len(all_top_k) < 2:
        return None, None, None

    jaccards = []
    for a, b in combinations(range(len(all_top_k)), 2):
        intersection = len(all_top_k[a] & all_top_k[b])
        union = len(all_top_k[a] | all_top_k[b])
        jaccards.append(intersection / union if union > 0 else 0)

    # Also compute: how many features appear in majority of seeds
    from collections import Counter
    feature_counts = Counter()
    for s in all_top_k:
        feature_counts.update(s)
    majority_count = sum(1 for f, c in feature_counts.items() if c >= len(all_top_k) / 2)

    return np.mean(jaccards), np.std(jaccards), majority_count


def compute_embedding_coherence(dataset_name, n_seeds=15, k_features=5, n_bootstrap=50):
    """Compute intra-slice embedding similarity vs random for top features."""
    emb_path = Path(f'data/{dataset_name}_embeddings.parquet')
    if not emb_path.exists():
        return None, None, None

    # Load embeddings
    emb_df = pd.read_parquet(emb_path)
    emb_cols = [c for c in emb_df.columns if c.startswith('emb_')]
    texts = emb_df['text'].astype(str).str[:200].values
    embs = emb_df[emb_cols].to_numpy(dtype=np.float32)
    text_to_emb = dict(zip(texts, embs))

    slice_sims = []
    random_sims = []

    for seed in range(1, n_seeds + 1):
        data_path = Path(f'runs/{dataset_name}_{seed}_static/clusters/0_data.csv')
        fi_path = Path(f'runs/{dataset_name}_{seed}_static/clusters/xgboost_files/feature_importances.csv')
        if not data_path.exists() or not fi_path.exists():
            continue

        data = pd.read_csv(data_path)
        errors = data[data['performance'] == 0]
        if len(errors) < 20:
            continue

        top_features = get_top_k_llm_features(fi_path, k=k_features)

        for feat in top_features:
            if feat not in errors.columns:
                continue

            # Get top 50 errors by NLI score for this feature
            scores = errors[feat].values
            n_slice = min(50, len(scores))
            top_idx = np.argsort(scores)[-n_slice:]
            slice_texts = errors.iloc[top_idx]['text'].apply(lambda t: str(t)[:200]).tolist()

            # Get embeddings for slice
            slice_embs = []
            for t in slice_texts:
                if t in text_to_emb:
                    slice_embs.append(text_to_emb[t])
            if len(slice_embs) < 10:
                continue
            slice_embs = np.array(slice_embs)

            # Mean pairwise cosine similarity within slice
            sim_matrix = cosine_similarity(slice_embs)
            np.fill_diagonal(sim_matrix, 0)
            n = len(slice_embs)
            intra_sim = sim_matrix.sum() / (n * (n - 1))
            slice_sims.append(intra_sim)

            # Random baseline: sample same number of errors, compute similarity
            feat_rand_sims = []
            for _ in range(n_bootstrap):
                rand_idx = np.random.choice(len(errors), size=n, replace=False)
                rand_texts = errors.iloc[rand_idx]['text'].apply(lambda t: str(t)[:200]).tolist()
                rand_embs = [text_to_emb[t] for t in rand_texts if t in text_to_emb]
                if len(rand_embs) < 10:
                    continue
                rand_embs = np.array(rand_embs[:n])
                sim_r = cosine_similarity(rand_embs)
                np.fill_diagonal(sim_r, 0)
                nr = len(rand_embs)
                feat_rand_sims.append(sim_r.sum() / (nr * (nr - 1)))
            if feat_rand_sims:
                random_sims.append(np.mean(feat_rand_sims))

        # Only use first 3 seeds to keep compute reasonable
        if seed >= 3:
            break

    if not slice_sims or not random_sims:
        return None, None, None
    
    if len(slice_sims) < 2 or len(random_sims) < 2:
        return np.mean(slice_sims), np.mean(random_sims), 1.0

    from scipy.stats import ttest_rel
    min_len = min(len(slice_sims), len(random_sims))
    _, p_val = ttest_rel(slice_sims[:min_len], random_sims[:min_len])
    return np.mean(slice_sims), np.mean(random_sims), p_val


def main():
    datasets = {
        'IMDB': 'imdb',
        'ADE Corpus': 'ade_corpus',
        'Amazon': 'amazon',
        'AG News': 'agnews',
        'Civil Comm.': 'civil_comments',
        'Tweet Eval': 'tweet_eval',
    }

    results = []

    for display_name, ds_name in datasets.items():
        print(f'\n=== {display_name} ===')

        # Seed stability
        jaccard_mean, jaccard_std, majority_count = compute_seed_stability(ds_name, None)
        if jaccard_mean is not None:
            print(f'  Seed stability (Jaccard top-10): {jaccard_mean:.3f} +/- {jaccard_std:.3f}')
            print(f'  Features in majority of seeds: {majority_count}')
        else:
            print('  Seed stability: N/A')

        # Embedding coherence
        emb_path = Path(f'data/{ds_name}_embeddings.parquet')
        p_val = None
        if emb_path.exists():
            slice_sim, rand_sim, p_val = compute_embedding_coherence(ds_name)
            if slice_sim is not None:
                print(f'  Embedding coherence: slice={slice_sim:.4f}, random={rand_sim:.4f}, ratio={slice_sim/rand_sim:.2f}x, p={p_val:.2e}')
            else:
                print('  Embedding coherence: insufficient data')
                slice_sim, rand_sim = None, None
        else:
            print(f'  Embedding coherence: no embeddings at {emb_path}')
            slice_sim, rand_sim = None, None

        results.append({
            'Dataset': display_name,
            'Jaccard_mean': jaccard_mean,
            'Jaccard_std': jaccard_std,
            'Majority_features': majority_count,
            'Slice_sim': slice_sim,
            'Random_sim': rand_sim,
            'Sim_ratio': slice_sim / rand_sim if (slice_sim and rand_sim) else None,
            'Welch_p': p_val,
        })

    df = pd.DataFrame(results)
    out_path = 'figures/slice_coherence_metrics.csv'
    df.to_csv(out_path, index=False)
    print(f'\nSaved to {out_path}')
    print('\n' + df.to_string(index=False))


if __name__ == '__main__':
    main()
