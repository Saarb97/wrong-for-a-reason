import os
import time
import torch
import pandas as pd
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from tqdm import tqdm

# ── Global configuration ──────────────────────────────────────────────────────
MODEL_NAME = "tasksource/ModernBERT-large-nli"

class NLIProcessor:
    def __init__(self, model_name=MODEL_NAME):
        """
        Initialize the model, tokenizer, and device once.
        """
        print("Torch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading {model_name} on {self.device}...")

        # Load model & tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Use float16 for CUDA stability (matching original paper runs)
        self.nli_model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32
        )
        self.nli_model.to(self.device).eval()

        # Dynamic Label Mapping
        label2id = self.nli_model.config.label2id
        self.entail_id = label2id.get("entailment", label2id.get("Entailment"))
        self.contra_id = label2id.get("contradiction", label2id.get("Contradiction"))

        if self.entail_id is None or self.contra_id is None:
            raise ValueError(f"Model {model_name} missing explicit 'entailment'/'contradiction' labels.")

        print(f"Label Mapping: Entailment={self.entail_id}, Contradiction={self.contra_id}")

    def _compute_probabilities_batched(self, sentences, hypotheses, max_pairs_per_batch=512):
        """
        Compute NLI scores for multiple sentences against all hypotheses.

        Args:
            sentences: List of premise sentences
            hypotheses: List of hypothesis strings
            max_pairs_per_batch: Maximum premise-hypothesis pairs per GPU batch

        Returns:
            List of dicts, one per sentence, mapping hypothesis -> signed score
        """
        if not sentences or not hypotheses:
            return [{} for _ in sentences]

        n_sentences = len(sentences)
        n_hypotheses = len(hypotheses)

        # Pre-allocate results tensor
        all_scores = torch.zeros(n_sentences, n_hypotheses, device='cpu')

        # Create all premise-hypothesis pairs with indices
        # We'll process in chunks to avoid OOM
        pairs_per_sentence = n_hypotheses

        # Process sentences in sub-batches if needed
        # Each sentence generates n_hypotheses pairs
        sentences_per_batch = max(1, max_pairs_per_batch // n_hypotheses)

        for sent_start in range(0, n_sentences, sentences_per_batch):
            sent_end = min(sent_start + sentences_per_batch, n_sentences)
            batch_sentences = sentences[sent_start:sent_end]
            batch_size = len(batch_sentences)

            # Create pairs for this batch: each sentence paired with all hypotheses
            premises = []
            hypos = []
            for sent in batch_sentences:
                for hyp in hypotheses:
                    premises.append(sent)
                    hypos.append(hyp)

            # Tokenize
            inputs = self.tokenizer(
                premises,
                hypos,
                padding=True,
                truncation=True,
                max_length=512,  # Reduced from 8192 for efficiency
                return_tensors="pt"
            ).to(self.device)

            # Forward pass
            with torch.no_grad():
                logits = self.nli_model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)

                entail_probs = probs[:, self.entail_id]
                contra_probs = probs[:, self.contra_id]
                signed_scores = (entail_probs - contra_probs).cpu()

            # Reshape and store: (batch_size * n_hypotheses) -> (batch_size, n_hypotheses)
            signed_scores = signed_scores.view(batch_size, n_hypotheses)
            all_scores[sent_start:sent_end] = signed_scores

        # Convert to list of dicts
        return [dict(zip(hypotheses, row.tolist())) for row in all_scores]

    def process_file(self, file_index, ai_features, data_files_location, text_col_name,
                     sentence_batch_size=64, max_pairs_per_batch=512,
                     cache_path=None):
        """
        Process a data file and compute NLI scores for all sentences.
        """
        path = os.path.join(data_files_location, f"{file_index}_data.csv")
        try:
            data = pd.read_csv(path)
        except Exception as e:
            print(f"Skipping {path}: {e}")
            return

        if text_col_name not in data.columns:
            print(f"{path}: no '{text_col_name}' column")
            return

        # ── Column-level skip logic ──────────────────────────────────────────
        hyps_to_compute = [h for h in ai_features if h not in data.columns]
        if not hyps_to_compute:
            print(f"{file_index}: all {len(ai_features)} NLI cols already present in {path} — skipping")
            return

        sentences = data[text_col_name].fillna("").astype(str).tolist()
        n_sentences = len(sentences)
        
        # ── NLI cache fast-path (Full Hit Only) ───────────────────────────────
        # We only hit the cache if ALL missing hypotheses for ALL sentences are present.
        # This keeps the logic simple while still avoiding DeBERTa on repeats.
        cache_df = _try_nli_cache_hit(cache_path, sentences, hyps_to_compute, text_col_name)
        if cache_df is not None:
            print(f"{file_index}: NLI cache HIT at {cache_path} (for {len(hyps_to_compute)} missing cols)")
            cache_indexed = cache_df.set_index(text_col_name)  # already one row per text, no nulls for these texts
            scores_df = cache_indexed.reindex(sentences)[list(hyps_to_compute)].fillna(0.0).reset_index(drop=True)  # only empty texts are absent; they score 0.0 as when computed
            scores_df.columns = list(hyps_to_compute)
            out_df = pd.concat([data.reset_index(drop=True), scores_df], axis=1)
            out_df.to_csv(path, index=False)
            print(f"{file_index}: wrote {len(scores_df.columns)} missing cols to {path} (from cache)")
            return

        print(f"Processing {n_sentences} sentences × {len(hyps_to_compute)} hypotheses...")
        all_scores = []
        # Process in batches with progress bar
        for batch_start in tqdm(range(0, n_sentences, sentence_batch_size),
                                desc="NLI scoring", unit="batch"):
            batch_end = min(batch_start + sentence_batch_size, n_sentences)
            batch_sentences = sentences[batch_start:batch_end]

            # Filter empty sentences but track indices
            valid_indices = []
            valid_sentences = []
            for i, sent in enumerate(batch_sentences):
                if sent.strip():
                    valid_indices.append(i)
                    valid_sentences.append(sent)

            # Compute scores for valid sentences
            if valid_sentences:
                batch_results = self._compute_probabilities_batched(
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
        out_df = pd.concat([data, scores_df], axis=1)
        out_df.to_csv(path, index=False)
        print(f"{file_index}: wrote {len(scores_df.columns)} score cols to {path}")

        # Persist to cache
        _save_nli_cache(cache_path, sentences, all_scores, text_col_name, hyps_to_compute)

# ── NLI cache helpers ─────────────────────────────────────────────────────────
def _collapse_nli_cache(df, text_col_name):
    """One row per text: for each column keep the last non-null value (later rows are newer)."""
    df = df[df[text_col_name].notna()]
    return df.groupby(text_col_name, sort=False).last().reset_index()


def _try_nli_cache_hit(cache_path, sentences, ai_features, text_col_name):
    """Return a collapsed cache DataFrame if every needed text x hypothesis has a non-null score, else None."""
    if cache_path is None or not os.path.exists(cache_path):
        return None
    try:
        cache_df = pd.read_csv(cache_path)
    except Exception as e:
        print(f"NLI cache read failed at {cache_path}: {e}; falling back to recompute")
        return None
    if text_col_name not in cache_df.columns:
        return None
    needed_hyps = list(ai_features)
    if not set(needed_hyps).issubset(cache_df.columns):
        return None
    cache_df = _collapse_nli_cache(cache_df, text_col_name)
    needed_texts = [s for s in dict.fromkeys(sentences) if s.strip()]
    sub = cache_df.set_index(text_col_name).reindex(needed_texts)[needed_hyps]
    if sub.isna().any().any():  # a missing text or a missing score is a miss, never a silent NaN feature
        return None
    return cache_df

def _save_nli_cache(cache_path, sentences, all_scores, text_col_name, ai_features):
    """Merge fresh NLI scores into the cache CSV.

    Safe under concurrent runs: an exclusive lock serialises writers, the file is rewritten via a temp file and
    os.replace (readers never see a partial file), and the cache is kept at one row per text (a text-keyed outer merge
    on duplicated texts used to multiply rows).
    """
    if cache_path is None:
        return
    import fcntl
    try:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        rows = []
        for sent, score_dict in zip(sentences, all_scores):
            if not sent.strip() or not score_dict:
                continue
            row = {text_col_name: sent}
            row.update({h: score_dict.get(h, None) for h in ai_features})
            rows.append(row)
        if not rows:
            return
        new_df = pd.DataFrame(rows)
        with open(cache_path + ".lock", "w") as lock_fh:
            fcntl.lockf(lock_fh, fcntl.LOCK_EX)  # POSIX lock: works across nodes on NFS
            try:
                if os.path.exists(cache_path):
                    old_df = pd.read_csv(cache_path)
                    # new rows last, so collapse keeps the fresh value where both exist
                    merged = _collapse_nli_cache(pd.concat([old_df, new_df], ignore_index=True), text_col_name)
                else:
                    merged = _collapse_nli_cache(new_df, text_col_name)
                tmp_path = f"{cache_path}.tmp.{os.getpid()}"
                merged.to_csv(tmp_path, index=False)
                os.replace(tmp_path, cache_path)
            finally:
                fcntl.lockf(lock_fh, fcntl.LOCK_UN)
        print(f"NLI cache updated: {len(new_df)} rows affected -> {cache_path} (total {len(merged)})")
    except Exception as e:
        print(f"NLI cache save failed at {cache_path}: {e}; cache not updated")
        import traceback
        traceback.print_exc()

# ── Utility: read the hypotheses CSV ──────────────────────────────────────────
def _check_ai_features_file(ai_features_file_location):
    try:
        clustered = pd.read_csv(ai_features_file_location)
    except UnicodeDecodeError:
        clustered = pd.read_csv(ai_features_file_location, encoding='cp1252')
    return clustered, clustered.columns.tolist()

# ── PUBLIC API ──────────────────────────────────────────────────────────────
def deberta_for_llm_features(ai_features_file_location: str,
                             data_files_location: str,
                             text_col_name: str,
                             sentence_batch_size: int = 64,
                             max_pairs_per_batch: int = 512,
                             cache_path: str = None) -> None:
    """
    Compute NLI entailment scores for all texts against LLM-generated hypotheses.

    Args:
        ai_features_file_location: Path to CSV with LLM themes (hypotheses)
        data_files_location: Directory with cluster data files
        text_col_name: Column name containing text
        sentence_batch_size: Sentences to batch together (default 64)
        max_pairs_per_batch: Max pairs per GPU batch (default 512, reduce if OOM)
        cache_path: Optional CSV path. If hit (all current texts × hypotheses
            cached), skip DeBERTa load and join cached scores into cluster CSV.
            On miss, compute fresh and merge into cache for next time.
    """
    # 2. Prepare tasks
    clustered, cols = _check_ai_features_file(ai_features_file_location)

    # Pre-flight cache check: if every (cluster × hypothesis-set) is fully
    # cached OR already present in data files, skip the DeBERTa model load entirely.
    all_hits = True
    for col in cols:
        feats = clustered[str(col)].dropna().astype(str).tolist()
        if not feats:
            continue
        cluster_path = os.path.join(data_files_location, f"{col}_data.csv")
        if not os.path.exists(cluster_path):
            all_hits = False; break
        
        # Check if features are already in the cluster file
        cluster_data = pd.read_csv(cluster_path)
        missing_from_file = [h for h in feats if h not in cluster_data.columns]
        if not missing_from_file:
            continue # This cluster is already fully processed
        
        # If any missing from file, check if they are in cache
        if cache_path is not None and os.path.exists(cache_path):
            cache_df = pd.read_csv(cache_path)
            cached_texts = set(cache_df[text_col_name].astype(str))
            cached_hyps = set(c for c in cache_df.columns if c != text_col_name)
            
            cluster_texts = set(cluster_data[text_col_name].fillna("").astype(str))
            cluster_texts.discard("")
            
            if cluster_texts.issubset(cached_texts) and set(missing_from_file).issubset(cached_hyps):
                continue # This cluster will hit cache and not need DeBERTa
            else:
                all_hits = False; break
        else:
            all_hits = False; break

    processor = None
    if not all_hits:
        # Initialize the processor (Loads model once) only if any cluster will miss.
        processor = NLIProcessor(MODEL_NAME)

    for col in cols:
        feats = clustered[str(col)].dropna().astype(str).tolist()
        if not feats:
            continue

        if processor is None:
            # All-hit path: either already in file or in cache.
            cluster_path = os.path.join(data_files_location, f"{col}_data.csv")
            data = pd.read_csv(cluster_path)
            
            missing_from_file = [h for h in feats if h not in data.columns]
            if not missing_from_file:
                print(f"{col}: All NLI cols already present in {cluster_path}")
                continue

            # Load from cache
            sentences = data[text_col_name].fillna("").astype(str).tolist()
            cache_df = pd.read_csv(cache_path)
            cache_indexed = cache_df.drop_duplicates(subset=[text_col_name]).set_index(text_col_name)
            scores_df = cache_indexed.loc[sentences, missing_from_file].reset_index(drop=True)
            scores_df.columns = missing_from_file
            out_df = pd.concat([data.reset_index(drop=True), scores_df], axis=1)
            out_df.to_csv(cluster_path, index=False)
            print(f"{col}: NLI cache HIT (model not loaded) — wrote {len(missing_from_file)} cols to {cluster_path}")
            continue

        # 3. Process directly using the instance method
        processor.process_file(
            file_index=str(col),
            ai_features=feats,
            data_files_location=data_files_location,
            text_col_name=text_col_name,
            sentence_batch_size=sentence_batch_size,
            max_pairs_per_batch=max_pairs_per_batch,
            cache_path=cache_path,
        )

# ── Stand-alone execution ───────────────────────────────────────────────────
if __name__ == "__main__":
    AI_FEATURES_CSV = "clustered_ai_features.csv"
    DATA_DIR        = "clusters_csv"
    TEXT_COL        = "text"

    t0 = time.time()
    deberta_for_llm_features(AI_FEATURES_CSV, DATA_DIR, TEXT_COL,
                             sentence_batch_size=128, max_pairs_per_batch=2048)
    print(f"Done in {time.time()-t0:.1f}s")
