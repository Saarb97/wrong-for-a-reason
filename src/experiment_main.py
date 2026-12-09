import os
import re
import json
import time
import random
import argparse
import shutil
from dotenv import load_dotenv
load_dotenv()
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OPENBLAS_NUM_THREADS"] = "64"
os.environ["OMP_NUM_THREADS"] = "1"
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any
import numpy as np
import pandas as pd
import gc

import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, precision_recall_curve, auc
import dspy

import feature_extraction
import create_summarized_table
import llm_api_feature_extraction
import result_analysis
import xgboost_clusters
from calc_gen_ai_features import deberta_for_llm_features


def get_dataset_name(cfg) -> Optional[str]:
    """Extract dataset name from official_train_path or out_dir."""
    dataset_name = None
    if hasattr(cfg.exp, 'official_train_path') and cfg.exp.official_train_path:
        # Extract from path like "data/sst2_train.csv" -> "sst2"
        train_filename = os.path.basename(cfg.exp.official_train_path)
        dataset_name = train_filename.replace('_train.csv', '').replace('_polarity_50k', '')
    elif hasattr(cfg.exp, 'out_dir') and cfg.exp.out_dir:
        # Extract from out_dir like "runs/sst2_1_static" -> "sst2"
        out_dir_name = os.path.basename(cfg.exp.out_dir)
        parts = out_dir_name.split('_')
        if len(parts) >= 2:
            # Handle names like "ade_corpus" or "sst2"
            if parts[0] == 'ade' and len(parts) > 2:
                dataset_name = f"{parts[0]}_{parts[1]}"
            else:
                dataset_name = parts[0]
    return dataset_name


def _derive_nli_cache_path(cfg) -> str:
    """Cache key = static_llm_features_path basename; cross-backbone shareable for same LLM themes."""
    static_path = getattr(cfg.pipe, "static_llm_features_path", None)
    if not static_path:
        return None
    basename = os.path.splitext(os.path.basename(static_path))[0]
    return os.path.join("static_llm_features", "nli_cache", f"{basename}.csv")
from nli_features_on_test import run_test_analysis_pipeline
from embedding_backends import QwenSbertBackend
from embed_cluster_labels import (
    IOcfg, EmbedCfg, UmapCfg, KMeansCfg, compute_cluster_labels
)
from adapters import REGISTRY as MODEL_REGISTRY
from adapters.base import TestedModelAdapter
from augmentation_baselines import run_all_augmentations
from utils import check_gpu_occupancy
# ───────────── config ─────────────

@dataclass
class ModelCfg:
    adapter: str = "sklearn_logreg" # Fast logistic regression model
    name: str = "tabularisai/multilingual-sentiment-analysis"
    ckpt_path: str = "best_model.pth"
    freeze_encoder: bool = True
    max_len: int = 512
    batch_size: int = 128
    epochs: int = 8
    lr: float = 2e-5
    early_patience: int = 2
    seed: int = 42  # Seed for DataLoader shuffling (propagated from exp.seed)
    # external_cmd extras possible: train_cmd, predict_cmd, tmp_dir, etc.

@dataclass
class DataCfg:
    csv_path: str = ""
    text_col: str = "review"
    label_col: str = "label"

@dataclass
class PipelineCfg:
    do_clean: bool = True
    do_cluster_pipeline: bool = True
    k_min: int = 5
    k_max: int = 100
    llm_instruction: str = ""
    openai_model: str = "gpt-4o-mini"
    # embeddings / clustering params
    embeddings_parquet: str = "clusters/full_embeddings.parquet"
    diagnostics_json: str = "clusters/cluster_diagnostics.json"
    embed_recompute: bool = False
    max_workers: int = 50
    max_requests_per_minute: int = 3000
    time_window: int = 62
    delay_per_request: float = 0.03
    umap: Dict[str, Any] = None
    kmeans: Dict[str, Any] = None
    single_cluster_ablation: bool = True
    # Static LLM features: if set, skip LLM API calls and use this file instead
    static_llm_features_path: str = ""
    # NLI scoring batch sizes (for performance tuning)
    nli_sentence_batch_size: int = 128  # Sentences to batch together
    nli_max_pairs_per_batch: int = 2048  # Max premise-hypothesis pairs per GPU batch (reduce if OOM)
    # Beta (λ) parameter for boundary penalty in SHAP selection
    beta: float = 1.0  # Controls confident-wrong penalty strength (λ sensitivity analysis)
    # TARGET_N: number of exemplar samples to select via SHAP
    target_n: int = 1000

@dataclass
class ExpCfg:
    seed: int = 42
    out_dir: str = "runs/exp1"
    # official IMDB-style split support
    official_train_path: str = ""
    official_test_path: str = ""
    train_n: int = 2000
    val_n: int   = 1000
    # fallback 4-way split if official_* not provided
    frac_train: float = 0.20
    frac_val:   float = 0.10
    frac_pool:  float = 0.60
    frac_test:  float = 0.10
    reuse_saved_splits: bool = True
    # persisted split filenames (under out_dir)
    train_path: str = "train.csv"
    val_path:   str = "val.csv"
    pool_path:  str = "pool.csv"
    test_path:  str = "test.csv"
    # augmentation & outputs
    do_augmentation: bool = True
    initial_test_preds_csv: str = "baseline_test_predictions.csv"
    pool_preds_csv:          str = "pool_predictions.csv"
    exemplars_relpath: str   = "results/all_clusters_examples.csv"

@dataclass
class Config:
    data: DataCfg
    model: ModelCfg
    pipe: PipelineCfg
    exp: ExpCfg

# ───────────── utils ─────────────
def load_dataframe(path: str) -> pd.DataFrame:
    """Load DataFrame from CSV or Parquet based on file extension."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path)
    elif ext in [".parquet", ".pq"]:
        return pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")


def set_all_seeds(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def free_vram():
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass

def unload_adapter_from_vram(adapter):
    """
    Best-effort VRAM cleanup for torch/HF-based adapters.
    Moves known submodules to CPU, clears refs, runs GC + CUDA cache cleanup.
    Safe to call multiple times.
    """
    try:
        # Move common attrs to CPU and sever references
        for attr in ("model", "backbone", "encoder", "clf", "tokenizer",
                     "optimizer", "scheduler", "criterion"):
            obj = getattr(adapter, attr, None)
            if obj is not None:
                try:
                    if hasattr(obj, "to"):
                        obj.to("cpu")
                except Exception as e:
                    print(f"[WARN] while moving adapter.{attr} to CPU: {e}")
                try:
                    setattr(adapter, attr, None)
                except Exception:
                    pass

        # If the adapter itself is a nn.Module
        try:
            if hasattr(adapter, "to"):
                adapter.to("cpu")
        except Exception:
            pass
    finally:
        try:
            del adapter  # drop the last reference
        except Exception:
            pass
        free_vram()

def clean_text_column(df, text_col_name, is_test=False):
    start_len = len(df)
    
    # Pre-compile regex patterns (Faster than compiling inside the loop)
    # This pattern catches http/https and www. links anywhere in the text
    url_pattern = re.compile(r'https?://\S+|www\.\S+') 
    whitespace_pattern = re.compile(r'\s+')

    # --- 1. Pre-Processing ---
    if is_test:
        # Test mode: Handle NaNs gracefully without dropping
        df = df.copy()
        df[text_col_name] = df[text_col_name].fillna("")
    else:
        # Train mode: Drop initial NaNs/Empty rows immediately
        df = df[df[text_col_name].notnull()].copy()
        # Convert to string now to avoid errors later, then filter empty
        df[text_col_name] = df[text_col_name].astype(str)
        df = df[df[text_col_name].str.strip().astype(bool)]

    # --- 2. Text Transformation ---
    def clean_text(text):
        # 1. Remove URLs (Fixed regex logic)
        text = url_pattern.sub('', text)
        
        # 2. Filter non-printable (Keep emojis/punctuation)
        # Note: If this is too slow, consider removing it or using a strict regex whitelist
        if not text.isprintable():
            text = "".join(ch for ch in text if ch.isprintable())

        # 3. Normalize whitespace
        text = whitespace_pattern.sub(' ', text)
        
        return text.strip()

    # Apply the cleaning
    df[text_col_name] = df[text_col_name].apply(clean_text)

    # --- 3. Branching Logic ---
    if is_test:
        # Test Mode: Report only
        empty_rows = (df[text_col_name] == "").sum()
        print(f"Test Cleaning: Processed {len(df)} rows.")
        if empty_rows > 0:
            print(f"   - Warning: {empty_rows} rows result in empty strings (kept as '').")
            
    else:
        # Train Mode: Strict Filtering & Deduplication
        invalid_chars_pattern = re.compile(r'^[!?.,\s]*$')
        def has_valid(text):
            # Check if text is just punctuation/whitespace
            if invalid_chars_pattern.fullmatch(text): return False
            # Check minimum length
            if len(text) < 4: return False
            return True

        # Filter invalid content
        df = df[df[text_col_name].apply(has_valid)]
        len_after_validity = len(df)
        dropped_validity = start_len - len_after_validity

        # Remove duplicates
        df = df.drop_duplicates(subset=[text_col_name])
        len_final = len(df)
        dropped_dupes = len_after_validity - len_final

        print(f"Train Cleaning: {start_len} -> {len_final} rows")
        print(f"   - Dropped (Invalid/Short): {dropped_validity}")
        print(f"   - Dropped (Duplicates):    {dropped_dupes}")

    return df

def evaluate_metrics(labels, preds, probs) -> Dict[str, float]:
    acc = accuracy_score(labels, preds)
    num_classes = probs.shape[1] if len(probs.shape) > 1 else 2
    try:
        if num_classes == 2:
            roc = roc_auc_score(labels, probs[:, 1])
            prec, rec, _ = precision_recall_curve(labels, probs[:, 1])
            pr_auc = auc(rec, prec)
            return {"accuracy": acc, "roc_auc": roc, "pr_auc": pr_auc}
        else:
            roc = roc_auc_score(labels, probs, multi_class="ovr", average="macro")
            return {"accuracy": acc, "roc_auc": roc}
    except Exception:
        return {"accuracy": acc}

def _mask(s: str, keep_last: int = 4) -> str:
    return ("*" * max(0, len(s) - keep_last)) + s[-keep_last:] if s else ""

def resolve_openai_api_key(cli_key: Optional[str] = None, cfg_key: Optional[str] = None,
                           required: bool = True) -> str:
    """Resolve OpenAI API key (precedence: CLI > env > cfg).
    If required=False, returns empty string instead of raising when no key is found.
    """
    if cli_key and cli_key.strip():
        return cli_key.strip()
    env_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    if env_key and env_key.strip():
        return env_key.strip()
    if cfg_key and cfg_key.strip():
        return cfg_key.strip()
    if not required:
        return ""
    raise RuntimeError(
        "No OpenAI API key found. Provide --openai_api_key, set OPENAI_API_KEY (or OPENAI_API_KEY) "
        "in the environment/.env, or include it in cfg.pipe.openai_api_key (less preferred)."
    )
def _count_cluster_files(clusters_dir: str) -> int:
    # Match files with the pattern "<cluster>_data.csv"
    cluster_files = [
        f for f in os.listdir(clusters_dir)
        if os.path.isfile(os.path.join(clusters_dir, f)) and f.endswith("_data.csv")
    ]
    return len(cluster_files)

def _compute_metrics_from_preds_csv(path: str, label_col: str = "label") -> Optional[Dict[str, float]]:
    """Load predictions CSV and compute metrics."""
    if not os.path.exists(path):
        return None
    df = load_dataframe(path)
    needed = {label_col, "pred"}
    if not needed.issubset(df.columns):
        return None
        
    prob_cols = [c for c in df.columns if c.startswith('prob_') and c[5:].isdigit()]
    if prob_cols:
        prob_cols = sorted(prob_cols, key=lambda x: int(x[5:]))
        probs = df[prob_cols].to_numpy()
    elif "prob_pos" in df.columns and "prob_neg" in df.columns:
        probs = df[["prob_neg", "prob_pos"]].to_numpy()
    else:
        return None
        
    return evaluate_metrics(
        labels=df[label_col].values,
        preds=df["pred"].values,
        probs=probs
    )

def _compute_labels_or_single_cluster(
    *,
    single_cluster: bool,
    df_for_texts: pd.DataFrame,
    text_col: str,
    out_dir: str,
    embeddings_parquet: str,
    diagnostics_json: str,
    umap_cfg: UmapCfg,
    kmeans_cfg: KMeansCfg,
    embed_cfg: EmbedCfg,
    embedding_backend,
    backend_batch_size: int, ) -> Dict[str, Any]:

    """Compute cluster labels (single-cluster ablation or full clustering)."""
    diag_path = diagnostics_json if os.path.isabs(diagnostics_json) else os.path.join(out_dir, diagnostics_json)
    os.makedirs(os.path.dirname(diag_path), exist_ok=True)

    if single_cluster:
        n = len(df_for_texts)
        labels = np.zeros(n, dtype=np.int32)
        payload = {
            "rows": n,
            "parquet_path": None,
            "backend": "none",
            "mode": "none",
            "best_k": 1,
            "silhouette_best_k": float("nan"),
            "stability_ari_best_k": float("nan"),
            "calinski_harabasz_best_k": float("nan"),
            "davies_bouldin_best_k": float("nan"),
            "cluster_sizes": {"n_clusters": 1, "sizes": {0: n}, "min": n, "median": float(n), "mean": float(n), "max": n},
            "metrics": [{"k": 1, "silhouette": float("nan"), "calinski": float("nan"), "davies": float("nan")}],
        }
        with open(diag_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return {"best_k": 1, "labels": labels, "metrics": payload["metrics"]}

    # normal clustering path (exactly as before)
    cl = compute_cluster_labels(
        df_ordered_texts=df_for_texts,
        io=IOcfg(text_col=text_col, diagnostics_json=diag_path),
        embed=embed_cfg,
        umap_cfg=umap_cfg,
        kmeans_cfg=kmeans_cfg,
        embedding_backend=embedding_backend,
        backend_batch_size=backend_batch_size,
    )
    return cl


def _run_augmentation(cfg: Config, OUT: str, device: torch.device,
                      only_baselines: Optional[list] = None):
    clusters_dir = os.path.join(OUT, "clusters")
    exemplars_path = os.path.join(clusters_dir, cfg.exp.exemplars_relpath)

    if not os.path.exists(exemplars_path):
        print(f"[WARN] Exemplars file not found at {exemplars_path} – skipping augmentation.")
        return

    # Reload splits from disk
    train_df = load_dataframe(os.path.join(OUT, cfg.exp.train_path))
    val_df   = load_dataframe(os.path.join(OUT, cfg.exp.val_path))
    pool_df  = load_dataframe(os.path.join(OUT, cfg.exp.pool_path))
    test_df  = load_dataframe(os.path.join(OUT, cfg.exp.test_path))

    text_col = cfg.data.text_col
    label_col = cfg.data.label_col

    # Infer num_classes from train_df if not specified (crucial for resume)
    if not hasattr(cfg.model, "num_classes") or getattr(cfg.model, "num_classes") is None:
        cfg.model.num_classes = train_df[label_col].nunique()
        print(f"Inferred num_classes: {cfg.model.num_classes}")

    # Reload pool predictions (created earlier by the baseline/pool stage)
    pool_pred_path = os.path.join(OUT, cfg.exp.pool_preds_csv)
    if not os.path.exists(pool_pred_path):
        raise RuntimeError(f"Pool predictions CSV not found at {pool_pred_path}; run baseline at least once.")
    pool_pred = load_dataframe(pool_pred_path)

    # Load exemplars and reattach labels from pool
    ex_df = load_dataframe(exemplars_path)
    print(f"DEBUG: example dataframe length: {len(ex_df)}")

    # Make sure there are no duplicates in pool_pred - shouldn't be any.
    pool_lookup = pool_pred[[text_col, label_col]].drop_duplicates(subset=[text_col])

    ex_labeled = ex_df[[text_col]].merge(
        pool_lookup, on=text_col, how="left"
    ).dropna(subset=[label_col])
    print(f"DEBUG: example dataframe length after merge with pool_pred: {len(ex_labeled)}")
    results = run_all_augmentations(
        cfg=cfg,
        out_dir=OUT,
        text_col=cfg.data.text_col,
        label_col=cfg.data.label_col,
        deterministic_exemplars=ex_labeled,
        pool_pred=pool_pred,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        model_registry=MODEL_REGISTRY,
        device=device,
        pool_embeddings=None,        # or None
        train_embeddings=None,      # or None
        entail_col=None,          # or None if not present
        cluster_data_location=clusters_dir,
        num_clusters=_count_cluster_files(clusters_dir),
        only_baselines=only_baselines,
    )

    print("Augmentation baseline summary written to:")
    print(" -", results["summary_csv"])
    print(" -", results["summary_jsonl"])


def _resume_from_stage(resume_from: str, cfg: Config, only_baselines: Optional[list] = None):
    """Re-run only tail stages starting at `resume_from` and onward."""
    # Propagate experiment seed to model config for DataLoader reproducibility
    cfg.model.seed = cfg.exp.seed
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT = cfg.exp.out_dir
    clusters_dir = os.path.join(OUT, "clusters")
    os.makedirs(clusters_dir, exist_ok=True)

    if not cfg.model.ckpt_path.startswith(OUT):
        cfg.model.ckpt_path = os.path.join(OUT, cfg.model.ckpt_path)

    # Infer k_count from split cluster files:
    k_count = _count_cluster_files(clusters_dir)
    if k_count <= 0:
        raise RuntimeError("Could not infer k_count (no *_data.csv files). Make sure cluster split ran once.")

    # 0) (Re)run Entailment (for LLM Features)
    # This expects 'llm_features_per_cluster.csv' to already exist (output of the LLM extraction step)
    if resume_from == "entailment":
        print("[RESUME] Running entailment calculations for LLM features ...")
        ai_features_file = os.path.join(clusters_dir, 'llm_features_per_cluster.csv')
        
        if not os.path.exists(ai_features_file):
            raise FileNotFoundError(f"Cannot resume from entailment: {ai_features_file} not found. Did the LLM extraction finish?")

        deberta_for_llm_features(
            ai_features_file, clusters_dir, cfg.data.text_col,
            sentence_batch_size=cfg.pipe.nli_sentence_batch_size,
            max_pairs_per_batch=cfg.pipe.nli_max_pairs_per_batch,
            cache_path=_derive_nli_cache_path(cfg),
        )

    # 1) (Re)run XGBoost
    # Run if we started at 'entailment' OR 'cluster_xgb'
    if resume_from in ("entailment", "cluster_xgb"):
        if hasattr(cfg.exp, "silver_auditor_path") and cfg.exp.silver_auditor_path:
            print(f"[RESUME SILVER AUDITOR] Overriding performance in pool_predictions.csv using labels from {cfg.exp.silver_auditor_path}")
            pool_pred_path = os.path.join(OUT, cfg.exp.pool_preds_csv)
            pool_pred = pd.read_csv(pool_pred_path)
            silver_df = pd.read_csv(cfg.exp.silver_auditor_path)
            import re
            def clean_key(t):
                return re.sub(r'[^a-z0-9]', '', str(t).lower())
                
            silver_map = dict(zip(silver_df[cfg.data.text_col].apply(clean_key), silver_df["auditor_label"]))
            
            def get_silver_perf(row):
                text_key = clean_key(row[cfg.data.text_col])
                auditor_label = silver_map.get(text_key)
                if pd.isna(auditor_label) or auditor_label == -1:
                    # Realistic Fallback: If the auditor can't parse it, we cannot confidently
                    # call it a disagreement. To prevent injecting random noise into the proxy,
                    # we assume agreement (performance=1). We do NOT fall back to the gold label.
                    return 1
                return int(row["pred"] == auditor_label)
                
            match_rate = pool_pred[cfg.data.text_col].apply(clean_key).isin(silver_map).mean()
            print(f"[RESUME SILVER AUDITOR] Pool texts found in silver labels: {match_rate:.2%}")
            if match_rate < 0.90:
                raise RuntimeError(f"Only {match_rate:.2%} of pool texts match the silver labels; check text keys.")
            pool_pred["performance"] = pool_pred.apply(get_silver_perf, axis=1)
            disagreement_rate = 1.0 - pool_pred["performance"].mean()
            print(f"[RESUME SILVER AUDITOR] Disagreement rate: {disagreement_rate:.2%}")
            pool_pred.to_csv(pool_pred_path, index=False)

            # TRACKER P58: the proxy (xgboost_clusters.main_kfold) and the semantic selectors (result_analysis)
            # read `performance` from clusters/<c>_data.csv, not from pool_predictions.csv, so the silver
            # target must be written there as well; otherwise they train on gold errors.
            n_rows, n_disagree = 0, 0
            for c in range(k_count):
                cluster_path = os.path.join(clusters_dir, f"{c}_data.csv")
                if not os.path.exists(cluster_path):
                    continue
                cluster_df = pd.read_csv(cluster_path)
                cluster_df["performance"] = cluster_df.apply(get_silver_perf, axis=1)
                cluster_df.to_csv(cluster_path, index=False)
                n_rows += len(cluster_df)
                n_disagree += int((cluster_df["performance"] == 0).sum())
            n_pool_disagree = int((pool_pred["performance"] == 0).sum())
            if n_rows != len(pool_pred) or n_disagree != n_pool_disagree:
                raise RuntimeError(
                    f"Silver target mismatch: clusters {n_rows} rows / {n_disagree} disagreements, "
                    f"pool {len(pool_pred)} rows / {n_pool_disagree} disagreements."
                )
            print(f"[RESUME SILVER AUDITOR] Silver target written to {k_count} cluster file(s): {n_disagree} disagreements")

        print("[RESUME] Running xgboost_clusters.main_kfold() ...")
        xgboost_clusters.main_kfold(
            clusters_dir, k_count, os.path.join(clusters_dir, "xgboost_files"),
            cfg.data.text_col, "performance"
        )

    # 2) (Re)run result analysis
    # Run if we started at 'entailment', 'cluster_xgb', or 'result_analysis'
    if resume_from in ("entailment", "cluster_xgb", "result_analysis"):
        print("[RESUME] Running result_analysis.analyse_results() ...")
        _ = result_analysis.analyse_results(
            clusters_dir, k_count, os.path.join(clusters_dir, "results"),
            cfg.data.text_col, "performance",
            beta=cfg.pipe.beta,
            target_n=cfg.pipe.target_n,
            seed=cfg.exp.seed
        )

    # 3) (Re)run augmentation/evaluation
    # Run if we started at any valid resume point
    if resume_from in ("entailment", "cluster_xgb", "result_analysis", "augmentation"):
        print("[RESUME] Running augmentation/evaluation ...")
        _run_augmentation(cfg, OUT, device, only_baselines=only_baselines)
        _, _ = run_test_analysis_pipeline(
            experiment_dir=OUT, text_col=cfg.data.text_col,
            cache_path=_derive_nli_cache_path(cfg)
        )

    print("[RESUME] Done.")


# ───────────── splitting helpers ─────────────

def _ensure_numeric_labels(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    if not np.issubdtype(df[label_col].dtype, np.number):
        df[label_col] = pd.to_numeric(df[label_col], errors="coerce")
    if df[label_col].isna().any():
        raise ValueError(f"Found non-numeric labels after coercion in '{label_col}'.")
    return df

def make_minimal_train_splits_from_official(
    official_train_df: pd.DataFrame,
    text_col: str,
    label_col: str,
    train_n: int,
    val_n: int,
    seed: int, ):
    train_df, rest = train_test_split(
        official_train_df, train_size=train_n,
        stratify=official_train_df[label_col], random_state=seed
    )
    val_df, pool_df = train_test_split(
        rest, train_size=val_n,
        stratify=rest[label_col], random_state=seed
    )
    return (train_df.reset_index(drop=True), val_df.reset_index(drop=True),
            pool_df.reset_index(drop=True))

def make_four_way_splits(
    df: pd.DataFrame, label_col: str, seed: int,
    frac_train: float, frac_val: float, frac_pool: float, frac_test: float, ):

    assert abs((frac_train + frac_val + frac_pool + frac_test) - 1.0) < 1e-6
    rest, test = train_test_split(df, test_size=frac_test, stratify=df[label_col], random_state=seed)
    rest2, val = train_test_split(
        rest, test_size=frac_val/(1-frac_test), stratify=rest[label_col], random_state=seed
    )
    train, pool = train_test_split(
        rest2, test_size=frac_pool/(1-frac_test-frac_val), stratify=rest2[label_col], random_state=seed
    )
    return (train.reset_index(drop=True), val.reset_index(drop=True),
            pool.reset_index(drop=True), test.reset_index(drop=True))

# ───────────── runner ─────────────

def ensure_dirs(p): os.makedirs(p, exist_ok=True)

def save_json(d, path):
    with open(path, "w", encoding="utf-8") as f: json.dump(d, f, indent=2)


def run_experiment(cfg: Config, openai_api_key: str, only_baselines: Optional[list] = None):
    total_start = time.time()
    set_all_seeds(cfg.exp.seed)
    # Propagate experiment seed to model config for DataLoader reproducibility
    cfg.model.seed = cfg.exp.seed
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device} | cuda: {torch.cuda.is_available()}")

    OUT = cfg.exp.out_dir
    ensure_dirs(OUT)
    clusters_dir = os.path.join(OUT, "clusters")
    ensure_dirs(clusters_dir)
    ensure_dirs(os.path.join(clusters_dir, "xgboost_files"))
    ensure_dirs(os.path.join(clusters_dir, "results"))

    # reuse splits if present
    split_paths = [cfg.exp.train_path, cfg.exp.val_path, cfg.exp.pool_path, cfg.exp.test_path]
    if cfg.exp.reuse_saved_splits and all(os.path.exists(os.path.join(OUT, p)) for p in split_paths):
        print("Reusing saved splits from disk.")
        train_df = load_dataframe(os.path.join(OUT, cfg.exp.train_path))
        val_df   = load_dataframe(os.path.join(OUT, cfg.exp.val_path))
        pool_df  = load_dataframe(os.path.join(OUT, cfg.exp.pool_path))
        test_df  = load_dataframe(os.path.join(OUT, cfg.exp.test_path))
    else:
        # We will remove any coulmn that is not necessery for the experiment
        keep_cols = [cfg.data.text_col, cfg.data.label_col]
        if cfg.exp.official_train_path and cfg.exp.official_test_path:
            off_train = load_dataframe(cfg.exp.official_train_path)
            off_test  = load_dataframe(cfg.exp.official_test_path)

            off_train = off_train[keep_cols]
            off_test  = off_test[keep_cols]    

            if cfg.pipe.do_clean:
                off_train = clean_text_column(off_train, cfg.data.text_col)
                off_test  = clean_text_column(off_test,  cfg.data.text_col, is_test=True)
            _ensure_numeric_labels(off_train, cfg.data.label_col)
            _ensure_numeric_labels(off_test,  cfg.data.label_col)

            train_df, val_df, pool_df = make_minimal_train_splits_from_official(
                off_train, cfg.data.text_col, cfg.data.label_col,
                cfg.exp.train_n, cfg.exp.val_n, cfg.exp.seed
            )
            test_df = off_test
        else:
            df = load_dataframe(cfg.data.csv_path)
            # Dropping unnecessery columns
            df = df[keep_cols]
            if cfg.pipe.do_clean:
                df = clean_text_column(df, cfg.data.text_col)
            _ensure_numeric_labels(df, cfg.data.label_col)
            train_df, val_df, pool_df, test_df = make_four_way_splits(
                df, cfg.data.label_col, cfg.exp.seed,
                cfg.exp.frac_train, cfg.exp.frac_val, cfg.exp.frac_pool, cfg.exp.frac_test
            )
        # persist
        train_df.to_csv(os.path.join(OUT, cfg.exp.train_path), index=False)
        val_df.to_csv(  os.path.join(OUT, cfg.exp.val_path),   index=False)
        pool_df.to_csv( os.path.join(OUT, cfg.exp.pool_path),  index=False)
        test_df.to_csv( os.path.join(OUT, cfg.exp.test_path),  index=False)

    # Build adapter
    AdapterCls = MODEL_REGISTRY[cfg.model.adapter]
    print(f"Adapter used for tested model: {AdapterCls}")
    if not cfg.model.ckpt_path.startswith(OUT):
        cfg.model.ckpt_path = os.path.join(OUT, cfg.model.ckpt_path)
    
    # Infer num_classes from train_df if not specified
    if not hasattr(cfg.model, "num_classes") or getattr(cfg.model, "num_classes") is None:
        cfg.model.num_classes = train_df[cfg.data.label_col].nunique()
        
    adapter: TestedModelAdapter = AdapterCls(cfg.model, device)
    adapter.prepare()

    out_test = adapter.predict(test_df, cfg.data.text_col, cfg.data.label_col)
    base_metrics = evaluate_metrics(out_test["labels"], out_test["preds"], out_test["probs"])
    print("BASELINE UNTRAINED BASE MODEL (TEST):", base_metrics)
    # Train baseline on Train, early stop on Val
    start_base_train = time.time()
    adapter.train(train_df, val_df, cfg.data.text_col, cfg.data.label_col)
    base_train_time = time.time() - start_base_train
    print(f"BASE MODEL TRAINING TIME: {base_train_time:.2f} seconds")

    # Baseline on TEST
    out_test = adapter.predict(test_df, cfg.data.text_col, cfg.data.label_col)
    base_metrics = evaluate_metrics(out_test["labels"], out_test["preds"], out_test["probs"])
    print("BASELINE WITH TRAIN SAMPLES (TEST):", base_metrics)

    num_classes = out_test["probs"].shape[1]
    init_pred_dict = {
        cfg.data.text_col: test_df[cfg.data.text_col].tolist(),
        cfg.data.label_col: out_test["labels"],
        "pred": out_test["preds"],
    }
    # Multiclass columns
    for i in range(num_classes):
        init_pred_dict[f"prob_{i}"] = out_test["probs"][:, i]
    # Binary compatibility
    init_pred_dict["prob_neg"] = out_test["probs"][:, 0]
    init_pred_dict["prob_pos"] = out_test["probs"][:, 1] if num_classes > 1 else out_test["probs"][:, 0]
    
    init_pred_path = os.path.join(OUT, cfg.exp.initial_test_preds_csv)
    pd.DataFrame(init_pred_dict).to_csv(init_pred_path, index=False)

    # Performance on POOL (for mining)
    out_pool = adapter.predict(pool_df, cfg.data.text_col, cfg.data.label_col)
    pool_pred = pool_df.copy()
    pool_pred["pred"] = out_pool["preds"]
    
    probs_matrix = out_pool["probs"]
    num_classes = probs_matrix.shape[1]

    # Multiclass columns
    for i in range(num_classes):
        pool_pred[f"prob_{i}"] = probs_matrix[:, i]

    # Generic multiclass metrics
    sorted_probs = np.sort(probs_matrix, axis=1)
    pool_pred["confidence"] = sorted_probs[:, -1]
    if num_classes > 1:
        pool_pred["margin"] = (sorted_probs[:, -1] - sorted_probs[:, -2]) * 0.5
    else:
        pool_pred["margin"] = 0.0

    # Binary compatibility columns
    pool_pred["prob_neg"] = probs_matrix[:, 0]
    pool_pred["prob_pos"] = probs_matrix[:, 1] if num_classes > 1 else probs_matrix[:, 0]
    
    pool_pred["performance"] = (out_pool["preds"] == pool_df[cfg.data.label_col].values).astype(int)
    pool_pred_path = os.path.join(OUT, cfg.exp.pool_preds_csv)
    pool_pred.to_csv(pool_pred_path, index=False)

    # === Cluster pipeline on POOL (guarded by cfg.pipe.do_cluster_pipeline) ===
    if cfg.pipe.do_cluster_pipeline:
        unload_adapter_from_vram(adapter)
        print("DEBUG: entering cluster pipeline block")

        # Step 1: feature extraction on POOL
        feat_csv = os.path.join(clusters_dir, "pool_feature_extraction.csv")
        start = time.time()
        df_with_features = feature_extraction.generic_feature_extraction_parallel(
            pool_pred, cfg.data.text_col)
        df_with_features.to_csv(feat_csv, index=False)
        print(f"Feature extraction on POOL: {round(time.time()-start)} sec")
    
        # Step 2: embeddings → (optional UMAP) → KMeans (labels only)
        df_for_texts = df_with_features[[cfg.data.text_col]].reset_index(drop=True)

        _embeddings_parquet = cfg.pipe.embeddings_parquet
        if not os.path.isabs(_embeddings_parquet):
            _embeddings_parquet = os.path.join(OUT, _embeddings_parquet)
        _diagnostics_json = cfg.pipe.diagnostics_json
        if not os.path.isabs(_diagnostics_json):
            _diagnostics_json = os.path.join(OUT, _diagnostics_json)
            print(f"DEBUG: diagnostic json loc set to {_diagnostics_json}")

        umap_cfg = UmapCfg(**(cfg.pipe.umap or {
            "enabled": True, "n_components": 30, "n_neighbors": 30,
            "min_dist": 0.1, "metric": "cosine", "random_state": 42
        }))
        kmeans_cfg = KMeansCfg(**(cfg.pipe.kmeans or {
            "k_list": [10,20,30,40,50,60], "n_init": 10, "random_state": 42
        }))
        embed_cfg = EmbedCfg(
            parquet_path=_embeddings_parquet,
            recompute=cfg.pipe.embed_recompute,
            max_workers=cfg.pipe.max_workers,
            max_requests_per_minute=cfg.pipe.max_requests_per_minute,
            time_window=cfg.pipe.time_window,
            delay_per_request=cfg.pipe.delay_per_request,
        )

        # Build backend only if we intend to cluster
        qwen_backend = None
        if not getattr(cfg.pipe, "single_cluster_ablation", False):
            qwen_backend = QwenSbertBackend(
                model_name="Qwen/Qwen3-Embedding-4B",
                device_map="auto",
                use_flash_attn2=False,
                torch_dtype=torch.float16,
                padding_side="left",
                normalize=True,
            )

        cl = _compute_labels_or_single_cluster(
            single_cluster=getattr(cfg.pipe, "single_cluster_ablation", False),
            df_for_texts=df_for_texts,
            text_col=cfg.data.text_col,
            out_dir=OUT,
            embeddings_parquet=_embeddings_parquet,
            diagnostics_json=_diagnostics_json,
            umap_cfg=umap_cfg,
            kmeans_cfg=kmeans_cfg,
            embed_cfg=embed_cfg,
            embedding_backend=qwen_backend,
            backend_batch_size=16,
        )

        # Clean up backend if used
        try:
            del qwen_backend
        except Exception:
            pass
        free_vram()

        print(f"Best k: {cl['best_k']}")
        labels = cl["labels"]
        assert len(labels) == len(df_with_features), "Row mismatch before attaching clusters"

        df_with_clusters = df_with_features.assign(cluster=labels)
        k_count = create_summarized_table.split_clusters_data(df_with_clusters, clusters_dir)

        ai_features_file = os.path.join(clusters_dir, 'llm_features_per_cluster.csv')

        # Check if static LLM features should be used
        if cfg.pipe.static_llm_features_path and os.path.exists(cfg.pipe.static_llm_features_path):
            print(f"[STATIC LLM] Using static LLM features from: {cfg.pipe.static_llm_features_path}")
            shutil.copy(cfg.pipe.static_llm_features_path, ai_features_file)
        else:
            # Generate LLM features via API
            if cfg.pipe.static_llm_features_path:
                print(f"[WARNING] static_llm_features_path set but file not found: {cfg.pipe.static_llm_features_path}")
                print("[WARNING] Falling back to LLM API generation...")

            if not openai_api_key:
                raise RuntimeError(
                    "LLM API feature generation required but no OpenAI API key found. "
                    "Either provide static LLM features via pipe.static_llm_features_path, "
                    "or set OPENAI_API_KEY in your environment."
                )
            lm = dspy.LM(cfg.pipe.openai_model,
                         api_key=openai_api_key,
                         cache=False)
            dspy.configure(lm=lm)

            llm_df = llm_api_feature_extraction.llm_feature_extraction_for_clusters_folder_dspy(
                clusters_dir, cfg.data.text_col, cfg.pipe.llm_instruction, model=cfg.pipe.openai_model
            )
            llm_df.to_csv(ai_features_file, index=False)

            # Auto-save to static_llm_features/ for future reuse
            static_dir = os.path.join(os.path.dirname(OUT), "static_llm_features")
            os.makedirs(static_dir, exist_ok=True)

            # Determine dataset name from config
            dataset_name = get_dataset_name(cfg)

            if dataset_name:
                # Include model name in static path to ensure LLM-specific feature spaces
                model_tag = cfg.pipe.openai_model.replace("/", "_").replace(".", "_")
                static_llm_path = os.path.join(static_dir, f"{dataset_name}_{model_tag}_llm_features.csv")
                
                if not os.path.exists(static_llm_path):
                    shutil.copy(ai_features_file, static_llm_path)
                    print(f"[STATIC LLM] Saved generated LLM features to: {static_llm_path}")
                else:
                    print(f"[STATIC LLM] Static features already exist at: {static_llm_path}")

        deberta_for_llm_features(
            ai_features_file, clusters_dir, cfg.data.text_col,
            sentence_batch_size=cfg.pipe.nli_sentence_batch_size,
            max_pairs_per_batch=cfg.pipe.nli_max_pairs_per_batch,
            cache_path=_derive_nli_cache_path(cfg),
        )

        # create_summarized_table.create_summarized_tables(
        #     df_with_features, cfg.data.text_col, "performance", clusters_dir, k_count
        # )
        
        xgboost_clusters.main_kfold(
            clusters_dir, k_count, os.path.join(clusters_dir, "xgboost_files"),
            cfg.data.text_col, "performance"
        )
        _ = result_analysis.analyse_results(
            clusters_dir, k_count, os.path.join(clusters_dir, "results"),
            cfg.data.text_col, "performance",
            beta=cfg.pipe.beta,
            target_n=cfg.pipe.target_n,
            seed=cfg.exp.seed
        )
    else:
        print("Cluster pipeline disabled (pipe.do_cluster_pipeline = false).")
    

    # Augmentation from POOL exemplars; evaluation on TEST
    if cfg.exp.do_augmentation:
        exemplars_path = os.path.join(clusters_dir, cfg.exp.exemplars_relpath)
        if os.path.exists(exemplars_path):
            ex_df = load_dataframe(exemplars_path)
            text_col = cfg.data.text_col
            ex_labeled = ex_df[[text_col]].merge(
                pool_pred[[text_col, cfg.data.label_col]], on=text_col, how="left"
            ).dropna(subset=[cfg.data.label_col])

            def build_aug_train(base_train: pd.DataFrame, sampled: pd.DataFrame):
                return (pd.concat([base_train, sampled])
                        .sample(frac=1, random_state=cfg.exp.seed)
                        .reset_index(drop=True))

            results = run_all_augmentations(
                cfg=cfg,
                out_dir=OUT,
                text_col=cfg.data.text_col,
                label_col=cfg.data.label_col,
                deterministic_exemplars=ex_labeled,
                pool_pred=pool_pred,
                train_df=train_df,
                val_df=val_df,
                test_df=test_df,
                model_registry=MODEL_REGISTRY,
                device=device,
                pool_embeddings=None,                              # Optional
                train_embeddings=None,                             # Optional
                entail_col=None,                                   # Optional
                cluster_data_location=clusters_dir,               # Optional
                num_clusters=_count_cluster_files(clusters_dir),  # Optional
                only_baselines=only_baselines
            )
            _, _ = run_test_analysis_pipeline(
                experiment_dir=OUT, text_col=cfg.data.text_col,
                cache_path=_derive_nli_cache_path(cfg)
            )

            print("Augmentation baseline summary written to:")
            print(" -", results["summary_csv"])
            print(" -", results["summary_jsonl"])
        else:
            print(f"[WARN] Exemplars file not found at {exemplars_path} – skipping augmentation.")

    # Redact API key before writing
    cfg_dict = asdict(cfg)
    if "pipe" in cfg_dict and "pipe" in cfg_dict and "openai_api_key" in cfg_dict["pipe"]:
        cfg_dict["pipe"]["openai_api_key"] = _mask(cfg_dict["pipe"]["openai_api_key"])
    save_json(cfg_dict, os.path.join(OUT, "config_resolved.json"))
    
    total_runtime = time.time() - total_start
    print(f"TOTAL PIPELINE RUNTIME: {total_runtime:.2f} seconds")

# CLI
def load_config(path: str) -> Config:
    if path.endswith(".json"):
        raw = json.load(open(path, "r", encoding="utf-8"))
    else:
        import yaml
        raw = yaml.safe_load(open(path, "r", encoding="utf-8"))
    return Config(
        data = DataCfg(**raw["data"]),
        model= ModelCfg(**raw.get("model", {})),
        pipe = PipelineCfg(**raw.get("pipe", {})),
        exp  = ExpCfg(**raw.get("exp", {})),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to YAML/JSON experiment config")
    ap.add_argument("--openai_api_key", default=None, help="OpenAI API key (overrides env/config)")
    
    ap.add_argument("--resume_from", default=None,
                    choices=["entailment", "cluster_xgb", "result_analysis", "augmentation"],
                    help="Skip directly to a stage and run it (and anything after it).")
    ap.add_argument("--only_baselines", default=None, nargs="+",
                    help="Only run these augmentation baselines (e.g. deterministic det_basic_shap mix50). "
                         "Merges results with existing summary instead of overwriting.")
    ap.add_argument("--silver_auditor_path", default=None, help="Path to CSV with silver auditor labels")
    ap.add_argument("--out_dir_override", default=None, help="Override the output directory (useful for isolated reruns)")

    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.silver_auditor_path:
        cfg.exp.silver_auditor_path = args.silver_auditor_path
        
    if args.out_dir_override:
        orig_out_dir = cfg.exp.out_dir
        cfg.exp.out_dir = args.out_dir_override
        print(f"[OVERRIDE] Redirecting output from {orig_out_dir} to {cfg.exp.out_dir}")
        
        # If resuming, we must copy over the necessary files from the original directory
        if args.resume_from:
            os.makedirs(cfg.exp.out_dir, exist_ok=True)
            # Copy essential CSVs
            for fname in [cfg.exp.train_path, cfg.exp.val_path, cfg.exp.pool_path, cfg.exp.test_path, cfg.exp.pool_preds_csv, cfg.model.ckpt_path]:
                src = os.path.join(orig_out_dir, fname)
                dst = os.path.join(cfg.exp.out_dir, fname)
                if os.path.exists(src) and not os.path.exists(dst):
                    shutil.copy(src, dst)
            
            # Copy clusters directory structure and NLI features
            orig_clusters = os.path.join(orig_out_dir, "clusters")
            new_clusters = os.path.join(cfg.exp.out_dir, "clusters")
            if os.path.exists(orig_clusters):
                shutil.copytree(orig_clusters, new_clusters, dirs_exist_ok=True)

    # OPTIONAL: allow key inside config (but avoid committing it!)
    cfg.pipe.openai_api_key = getattr(cfg.pipe, "openai_api_key", None)

    # OpenAI key resolution is deferred — only needed if LLM API feature generation runs
    openai_api_key = resolve_openai_api_key(args.openai_api_key, cfg.pipe.openai_api_key,
                                            required=False)
    if openai_api_key:
        os.environ["OPENAI_API_KEY"] = openai_api_key

    # Hugging Face: We rely on the HF_TOKEN environment variable for authentication.
    # Explicit login() is avoided here to prevent race conditions when multiple jobs
    # start concurrently on the same node and compete for the shared token cache.
    if os.environ.get("HF_TOKEN"):
        print("Hugging Face: HF_TOKEN detected in environment.")
    else:
        print("Warning: HF_TOKEN not set. Access to gated models may fail.")

    # Check if GPU is used by other process, if it is, program might crash from insufficient VRAM.
    # This issue is specific to the expriment's experimentation phase.
    check_gpu_occupancy()

    if args.resume_from:
        print(f"[RESUME] requested: {args.resume_from}")
        _resume_from_stage(args.resume_from, cfg, only_baselines=args.only_baselines)
        # Save the resolved config (with key redacted) like in full run:
        cfg_dict = asdict(cfg)
        if "pipe" in cfg_dict and "openai_api_key" in cfg_dict["pipe"]:
            cfg_dict["pipe"]["openai_api_key"] = _mask(cfg_dict["pipe"]["openai_api_key"])
        os.makedirs(cfg.exp.out_dir, exist_ok=True)
        save_json(cfg_dict, os.path.join(cfg.exp.out_dir, "config_resolved.json"))
    else:
        run_experiment(cfg, openai_api_key=openai_api_key, only_baselines=args.only_baselines)
        
    best_model_path = os.path.join(cfg.exp.out_dir, "best_model.pth")
    if os.path.exists(best_model_path):
        os.remove(best_model_path)
        print(f"Deleted {best_model_path} to save space.")
 