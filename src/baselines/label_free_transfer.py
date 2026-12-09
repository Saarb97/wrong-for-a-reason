#!/usr/bin/env python3
"""
Label-Free Transfer Experiment

Tests whether semantic error patterns learned from validation set transfer to pool,
enabling realistic active learning without pool labels during selection.

Key difference from Oracle:
- Oracle: Trains XGBoost on pool features with pool labels -> uses TN filter
- Transfer: Trains XGBoost on val features with val labels -> applies to pool using
  predicted probabilities only (no pool labels needed for selection)
"""

import sys
import json
import argparse
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional, List, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import set_all_seeds, get_cpu_cores
from feature_extraction import generic_feature_extraction_parallel
from calc_gen_ai_features import NLIProcessor
from xgboost_clusters import (
    train_xgboost_with_SMOTE,
    ensure_proba_2d
)
from augmentation_baselines import (
    _build_aug_train,
    _retrain_and_eval,
    significance_mcnemar,
)

# Import adapters
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from adapters import REGISTRY as MODEL_REGISTRY


@dataclass
class TransferMetrics:
    """Metrics for evaluating transfer quality."""
    precision: float  # What % of selected samples are actual errors
    recall: float     # What % of total pool errors did we find
    n_selected: int
    n_actual_errors: int
    n_total_pool_errors: int
    oracle_overlap_jaccard: float
    pool_error_rate: float  # Base rate for comparison
    lift: float  # precision / pool_error_rate
    random_expected_errors: float  # Expected errors if random selection


def load_experiment_config(exp_dir: Path) -> Dict[str, Any]:
    """Load the resolved config from an experiment directory."""
    config_path = exp_dir / "config_resolved.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path) as f:
        return json.load(f)


def get_val_predictions(exp_dir: Path, val_df: pd.DataFrame,
                        config: Dict[str, Any]) -> pd.DataFrame:
    """
    Load baseline model and get predictions on validation set.

    Returns val_df with added columns: pred, prob_neg, prob_pos, performance
    """
    text_col = config["data"]["text_col"]
    label_col = config["data"]["label_col"]
    model_cfg = config["model"]

    # Create a model config object
    @dataclass
    class ModelCfg:
        adapter: str
        name: str
        ckpt_path: str
        freeze_encoder: bool
        max_len: int
        batch_size: int
        epochs: int
        lr: float
        early_patience: int
        seed: int = 42

    cfg = ModelCfg(
        adapter=model_cfg["adapter"],
        name=model_cfg["name"],
        ckpt_path=str(exp_dir / "best_model.pth"),
        freeze_encoder=model_cfg.get("freeze_encoder", False),
        max_len=model_cfg.get("max_len", 512),
        batch_size=model_cfg.get("batch_size", 32),
        epochs=model_cfg.get("epochs", 12),
        lr=model_cfg.get("lr", 2e-5),
        early_patience=model_cfg.get("early_patience", 4),
        seed=config["exp"].get("seed", 42)
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize adapter and load weights
    adapter_cls = MODEL_REGISTRY[cfg.adapter]
    adapter = adapter_cls(cfg, device)
    adapter.prepare()

    # Load the trained weights
    ckpt_path = exp_dir / "best_model.pth"
    if ckpt_path.exists():
        adapter.model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"Loaded baseline model from {ckpt_path}")
    else:
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")

    # Get predictions
    result = adapter.predict(val_df, text_col, label_col)

    val_df = val_df.copy()
    val_df["pred"] = result["preds"]
    val_df["prob_neg"] = result["probs"][:, 0]
    val_df["prob_pos"] = result["probs"][:, 1]
    val_df["performance"] = (val_df["pred"] == val_df[label_col]).astype(int)

    # Report error rate
    error_rate = 1.0 - val_df["performance"].mean()
    print(f"Validation error rate: {error_rate:.2%} ({val_df['performance'].sum()} correct, "
          f"{(~val_df['performance'].astype(bool)).sum()} errors)")

    return val_df


def extract_val_features(val_df: pd.DataFrame,
                         llm_themes_path: Path,
                         text_col: str,
                         cache_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Extract the same features for validation that exist for pool:
    1. NLP features (sentiment, readability, syntax)
    2. NLI scores (text vs LLM themes)

    Args:
        val_df: Validation DataFrame with text
        llm_themes_path: Path to LLM themes CSV
        text_col: Name of text column
        cache_path: Optional path to cache features

    Returns:
        DataFrame with all features added
    """
    if cache_path and cache_path.exists():
        print(f"Loading cached val features from {cache_path}")
        return pd.read_csv(cache_path)

    print("Extracting NLP features for validation set...")
    val_with_nlp = generic_feature_extraction_parallel(
        val_df.copy(),
        text_col,
        n_jobs=min(get_cpu_cores(), 8)
    )

    print("Loading LLM themes...")
    # LLM themes file has one column per cluster (we use single cluster mode)
    themes_df = pd.read_csv(llm_themes_path)
    # Get all themes as a flat list
    all_themes = []
    for col in themes_df.columns:
        all_themes.extend(themes_df[col].dropna().astype(str).tolist())

    print(f"Found {len(all_themes)} LLM themes")

    print("Computing NLI scores for validation set...")
    processor = NLIProcessor()

    # Process in batches
    texts = val_with_nlp[text_col].fillna("").astype(str).tolist()
    n_texts = len(texts)

    # Initialize score columns
    for theme in all_themes:
        val_with_nlp[theme] = 0.0

    batch_size = 64
    for batch_start in tqdm(range(0, n_texts, batch_size), desc="NLI scoring"):
        batch_end = min(batch_start + batch_size, n_texts)
        batch_texts = texts[batch_start:batch_end]

        # Filter empty texts
        valid_indices = []
        valid_texts = []
        for i, text in enumerate(batch_texts):
            if text.strip():
                valid_indices.append(i)
                valid_texts.append(text)

        if valid_texts:
            batch_scores = processor._compute_probabilities_batched(
                valid_texts, all_themes, max_pairs_per_batch=512
            )

            # Assign scores back
            for local_idx, scores_dict in zip(valid_indices, batch_scores):
                global_idx = batch_start + local_idx
                for theme, score in scores_dict.items():
                    val_with_nlp.loc[val_with_nlp.index[global_idx], theme] = score

    # Cache if path provided
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        val_with_nlp.to_csv(cache_path, index=False)
        print(f"Cached val features to {cache_path}")

    return val_with_nlp


def get_feature_columns(pool_data_path: Path) -> List[str]:
    """
    Get the list of feature columns used in pool data.
    Excludes metadata columns.
    """
    pool_data = pd.read_csv(pool_data_path, nrows=5)

    # Columns to exclude (metadata, not features)
    exclude_cols = {
        'text', 'label', 'pred', 'prob_neg', 'prob_pos', 'performance',
        'cluster', 'named_entities', 'Unnamed: 0', 'label_text'
    }

    feature_cols = [c for c in pool_data.columns if c not in exclude_cols]
    return feature_cols


def train_xgb_on_val(val_features_df: pd.DataFrame,
                     feature_cols: List[str],
                     label_col: str) -> Tuple[Any, Dict[str, float], List[str]]:
    """
    Train XGBoost to predict: will baseline be wrong on this sample?
    Label: 1 = error (performance==0), 0 = correct (performance==1)

    Returns:
        model: Trained XGBoost model
        metrics: Training metrics (AUC, etc.)
        used_feature_cols: List of feature columns actually used
    """
    # Filter to only columns that exist and have valid data
    available_cols = [c for c in feature_cols if c in val_features_df.columns]
    missing_cols = set(feature_cols) - set(available_cols)
    if missing_cols:
        print(f"Warning: {len(missing_cols)} feature columns not found in val features")
        if len(missing_cols) <= 5:
            print(f"  Missing: {list(missing_cols)}")

    # Check for NaN columns and remove them
    X_df = val_features_df[available_cols].copy()
    nan_cols = X_df.columns[X_df.isna().all()].tolist()
    if nan_cols:
        print(f"Warning: Removing {len(nan_cols)} columns with all NaN values")
        available_cols = [c for c in available_cols if c not in nan_cols]
        X_df = X_df[available_cols]

    # Fill remaining NaNs with 0 (conservative default)
    X_df = X_df.fillna(0)

    # Error label: 1 if wrong (performance==0), 0 if correct (performance==1)
    y = (val_features_df["performance"] == 0).astype(int)

    print(f"Training XGBoost on {len(y)} val samples with {len(available_cols)} features")
    print(f"Error rate in val: {y.mean():.2%} ({y.sum()} errors out of {len(y)})")

    # Use the existing XGBoost training function

    y_series = pd.Series(y.values)

    model = train_xgboost_with_SMOTE(X_df, y_series)

    if model is None:
        raise RuntimeError("XGBoost training failed - check if there are enough samples per class")

    # Only track basic info - the real test is pool performance (lift, precision)
    metrics = {
        "n_samples": len(y),
        "error_rate": float(y.mean()),
        "n_errors": int(y.sum()),
        "n_correct": int((1 - y).sum()),
    }

    print("XGBoost trained. Real test is pool performance (lift, precision).")

    return model, metrics, available_cols


def generate_pseudo_labels(pool_features_df: pd.DataFrame,
                            xgb_model: Any,
                            feature_cols: List[str],
                            xgb_threshold: float = 0.7,
                            confidence_threshold: float = 0.8,
                            max_pseudo_samples: int = 2000) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Generate pseudo-labels for pool samples using XGBoost predictions + baseline confidence.

    Pseudo-error: XGBoost says high error prob AND baseline was confident
    Pseudo-correct: XGBoost says low error prob AND baseline was confident

    The intuition: baseline confidence tells us "how wrong" an error would be.
    High-confidence + high XGBoost error prob = likely confident-wrong (real error)
    High-confidence + low XGBoost error prob = likely confident-correct

    Args:
        pool_features_df: Pool data with features and baseline predictions (prob_pos, prob_neg)
        xgb_model: Trained XGBoost model
        feature_cols: Feature columns
        xgb_threshold: Threshold for XGBoost error probability (default 0.7)
        confidence_threshold: Threshold for baseline confidence (default 0.8)
        max_pseudo_samples: Maximum number of pseudo-labeled samples to return

    Returns:
        pseudo_df: DataFrame with pseudo-labeled samples (column 'pseudo_error': 0 or 1)
        stats: Dict with pseudo-labeling statistics
    """
    import xgboost as xgb

    # Get XGBoost predictions
    available_cols = [c for c in feature_cols if c in pool_features_df.columns]
    X_pool_df = pool_features_df[available_cols].fillna(0)

    booster = xgb_model.get_booster()
    dmat = xgb.DMatrix(X_pool_df)
    xgb_error_prob = ensure_proba_2d(booster.predict(dmat))[:, 1]

    # Get baseline confidence (max of prob_pos, prob_neg)
    baseline_confidence = np.maximum(
        pool_features_df["prob_pos"].values,
        pool_features_df["prob_neg"].values
    )

    # Identify pseudo-errors: high XGBoost prob AND high baseline confidence
    pseudo_error_mask = (xgb_error_prob > xgb_threshold) & (baseline_confidence > confidence_threshold)

    # Identify pseudo-correct: low XGBoost prob AND high baseline confidence
    pseudo_correct_mask = (xgb_error_prob < (1 - xgb_threshold)) & (baseline_confidence > confidence_threshold)

    # Get indices
    pseudo_error_idx = np.where(pseudo_error_mask)[0]
    pseudo_correct_idx = np.where(pseudo_correct_mask)[0]

    print(f"Pseudo-labeling with XGBoost threshold={xgb_threshold}, confidence threshold={confidence_threshold}")
    print(f"  Candidates for pseudo-error: {len(pseudo_error_idx)}")
    print(f"  Candidates for pseudo-correct: {len(pseudo_correct_idx)}")

    # Balance: take equal number from each class, up to max_pseudo_samples/2
    n_each = min(len(pseudo_error_idx), len(pseudo_correct_idx), max_pseudo_samples // 2)

    # Sort by confidence and take top n_each
    if n_each > 0:
        # For errors: sort by combined score (xgb_prob * confidence)
        error_scores = xgb_error_prob[pseudo_error_idx] * baseline_confidence[pseudo_error_idx]
        top_error_idx = pseudo_error_idx[np.argsort(error_scores)[-n_each:]]

        # For correct: sort by combined score ((1-xgb_prob) * confidence)
        correct_scores = (1 - xgb_error_prob[pseudo_correct_idx]) * baseline_confidence[pseudo_correct_idx]
        top_correct_idx = pseudo_correct_idx[np.argsort(correct_scores)[-n_each:]]

        # Combine
        all_pseudo_idx = np.concatenate([top_error_idx, top_correct_idx])
        pseudo_labels = np.concatenate([np.ones(n_each), np.zeros(n_each)])

        pseudo_df = pool_features_df.iloc[all_pseudo_idx].copy()
        pseudo_df["pseudo_error"] = pseudo_labels.astype(int)
        pseudo_df["xgb_error_prob"] = xgb_error_prob[all_pseudo_idx]
        pseudo_df["baseline_confidence"] = baseline_confidence[all_pseudo_idx]
    else:
        pseudo_df = pd.DataFrame()

    stats = {
        "n_pseudo_errors": n_each,
        "n_pseudo_correct": n_each,
        "total_pseudo_samples": len(pseudo_df),
        "xgb_threshold": xgb_threshold,
        "confidence_threshold": confidence_threshold,
    }

    # If we have ground truth, report pseudo-label accuracy
    if "performance" in pool_features_df.columns and len(pseudo_df) > 0:
        # True errors have performance == 0
        true_errors = (pseudo_df["performance"] == 0).astype(int)
        pseudo_accuracy = (pseudo_df["pseudo_error"] == true_errors).mean()
        stats["pseudo_label_accuracy"] = float(pseudo_accuracy)
        print(f"  Pseudo-label accuracy (vs ground truth): {pseudo_accuracy:.2%}")

    print(f"  Final pseudo-labeled samples: {len(pseudo_df)} ({n_each} errors, {n_each} correct)")

    return pseudo_df, stats


def train_xgb_with_pseudo_labels(val_features_df: pd.DataFrame,
                                  pseudo_df: pd.DataFrame,
                                  feature_cols: List[str],
                                  label_col: str) -> Tuple[Any, Dict[str, float], List[str]]:
    """
    Retrain XGBoost on validation + pseudo-labeled pool samples.

    Args:
        val_features_df: Validation features with 'performance' column
        pseudo_df: Pseudo-labeled pool samples with 'pseudo_error' column
        feature_cols: Feature columns
        label_col: Label column name

    Returns:
        model: Retrained XGBoost model
        metrics: Training metrics
        used_feature_cols: Feature columns used
    """

    # Prepare validation data
    available_cols = [c for c in feature_cols if c in val_features_df.columns]
    X_val = val_features_df[available_cols].fillna(0)
    y_val = (val_features_df["performance"] == 0).astype(int)  # 1 = error

    # Prepare pseudo-labeled data
    X_pseudo = pseudo_df[available_cols].fillna(0)
    y_pseudo = pseudo_df["pseudo_error"].astype(int)

    # Combine
    X_combined = pd.concat([X_val, X_pseudo], ignore_index=True)
    y_combined = pd.concat([y_val, y_pseudo], ignore_index=True)

    print(f"Retraining XGBoost on {len(y_val)} val + {len(y_pseudo)} pseudo = {len(y_combined)} samples")
    print(f"Combined error rate: {y_combined.mean():.2%} ({y_combined.sum()} errors)")

    # Train
    y_series = pd.Series(y_combined.values)
    model = train_xgboost_with_SMOTE(X_combined, y_series)

    if model is None:
        raise RuntimeError("XGBoost retraining failed")

    metrics = {
        "n_val_samples": len(y_val),
        "n_pseudo_samples": len(y_pseudo),
        "n_total_samples": len(y_combined),
        "error_rate": float(y_combined.mean()),
        "n_errors": int(y_combined.sum()),
    }

    print("XGBoost retrained with pseudo-labels.")

    return model, metrics, available_cols


def select_from_pool_with_pseudo_labels(val_features_df: pd.DataFrame,
                                         pool_features_df: pd.DataFrame,
                                         feature_cols: List[str],
                                         label_col: str,
                                         target_n: int = 1000,
                                         xgb_threshold: float = 0.7,
                                         confidence_threshold: float = 0.8,
                                         use_shap: bool = False,
                                         top_n_features: int = 20) -> Tuple[pd.DataFrame, Dict]:
    """
    Full pseudo-labeling pipeline:
    1. Train initial XGBoost on val errors
    2. Generate pseudo-labels on pool using XGBoost + baseline confidence
    3. Retrain XGBoost on val + pseudo-labeled samples
    4. Select from pool using improved model

    Args:
        val_features_df: Validation data with features and 'performance' column
        pool_features_df: Pool data with features and baseline predictions
        feature_cols: Feature columns
        label_col: Label column name
        target_n: Number of samples to select
        xgb_threshold: Threshold for XGBoost error probability
        confidence_threshold: Threshold for baseline confidence
        use_shap: If True, use SHAP-guided selection with improved model
        top_n_features: Number of top SHAP features (if use_shap=True)

    Returns:
        selected_df: Selected pool samples
        info: Dict with pseudo-labeling and selection details
    """

    print("\n--- Pseudo-Labeling Pipeline ---")

    # Step 1: Train initial XGBoost on val
    print("\nStep PL-1: Training initial XGBoost on validation errors...")
    initial_model, initial_metrics, used_cols = train_xgb_on_val(
        val_features_df, feature_cols, label_col
    )

    # Step 2: Generate pseudo-labels
    print("\nStep PL-2: Generating pseudo-labels on pool...")
    pseudo_df, pseudo_stats = generate_pseudo_labels(
        pool_features_df,
        initial_model,
        used_cols,
        xgb_threshold=xgb_threshold,
        confidence_threshold=confidence_threshold
    )

    if len(pseudo_df) == 0:
        print("Warning: No pseudo-labels generated. Falling back to initial model.")
        improved_model = initial_model
        improved_metrics = initial_metrics
    else:
        # Step 3: Retrain with pseudo-labels
        print("\nStep PL-3: Retraining XGBoost with pseudo-labels...")
        improved_model, improved_metrics, used_cols = train_xgb_with_pseudo_labels(
            val_features_df, pseudo_df, used_cols, label_col
        )

    # Step 4: Select from pool
    print("\nStep PL-4: Selecting samples from pool with improved model...")
    if use_shap:
        selected_df, shap_info = select_from_pool_with_shap(
            val_features_df, pool_features_df, improved_model, used_cols, target_n, top_n_features
        )
        selection_info = shap_info
    else:
        selected_df, pred_probs = select_from_pool_label_free(
            pool_features_df, improved_model, used_cols, target_n
        )
        selection_info = {}

    info = {
        "initial_xgb_metrics": initial_metrics,
        "pseudo_label_stats": pseudo_stats,
        "improved_xgb_metrics": improved_metrics if len(pseudo_df) > 0 else None,
        "selection_info": selection_info,
    }

    return selected_df, info


def select_from_pool_knn(exp_dir: Path,
                          val_df: pd.DataFrame,
                          pool_df: pd.DataFrame,
                          target_n: int = 1000,
                          k: int = 20,
                          distance_weighted: bool = True) -> Tuple[pd.DataFrame, Dict]:
    """
    K-NN error propagation: Select pool samples based on error rate of nearest val samples.

    Uses NLP/NLI features (already computed in pool data) for similarity.
    This is more interpretable than raw embeddings and directly tests whether
    semantic features capture error patterns.

    For each pool sample:
    1. Find K nearest validation samples (by feature distance)
    2. Compute error rate among those K neighbors
    3. Score = neighbor error rate (optionally weighted by distance)
    4. Select top N pool samples by score

    Args:
        exp_dir: Experiment directory
        val_df: Validation DataFrame with 'performance' column (0=error, 1=correct)
        pool_df: Pool DataFrame with 'performance' column
        target_n: Number of samples to select
        k: Number of nearest neighbors to consider
        distance_weighted: If True, weight neighbor errors by inverse distance

    Returns:
        selected_df: Selected pool samples
        info: Dict with K-NN analysis details
    """
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    print(f"\n--- K-NN Error Propagation (k={k}, feature-based) ---")

    text_col = "text"

    # Load pool data with features
    pool_data_path = exp_dir / "clusters" / "0_data.csv"
    pool_features = pd.read_csv(pool_data_path)

    # Get feature columns (exclude metadata)
    exclude_cols = {
        'text', 'label', 'pred', 'prob_neg', 'prob_pos', 'performance',
        'cluster', 'named_entities', 'Unnamed: 0', 'label_text'
    }
    feature_cols = [c for c in pool_features.columns if c not in exclude_cols
                    and pool_features[c].dtype in ['float64', 'float32', 'int64', 'int32']]

    print(f"Using {len(feature_cols)} feature columns")

    # We need val features too - extract them or load from cache
    val_features_path = exp_dir / "label_free_transfer_knn_k20" / "val_features.csv"
    if not val_features_path.exists():
        # Try other possible paths
        for suffix in ["_shap", "_pseudo", ""]:
            alt_path = exp_dir / f"label_free_transfer{suffix}" / "val_features.csv"
            if alt_path.exists():
                val_features_path = alt_path
                break

    if val_features_path.exists():
        print(f"Loading val features from {val_features_path}")
        val_features = pd.read_csv(val_features_path)
    else:
        # Need to extract val features - this is expensive
        print("Val features not found, extracting...")
        llm_themes_path = exp_dir / "clusters" / "llm_features_per_cluster.csv"
        val_features = extract_val_features(
            val_df,
            llm_themes_path,
            text_col,
            cache_path=exp_dir / "label_free_transfer_knn_k20" / "val_features.csv"
        )

    # Align feature columns between val and pool
    available_cols = [c for c in feature_cols if c in val_features.columns]
    if len(available_cols) < len(feature_cols):
        missing = set(feature_cols) - set(available_cols)
        print(f"Warning: {len(missing)} features not in val, using {len(available_cols)} features")
    feature_cols = available_cols

    # Match val_features to val_df by text to get performance labels
    val_features = val_features.merge(
        val_df[[text_col, 'performance']],
        on=text_col,
        how='left',
        suffixes=('', '_df')
    )
    # Use performance from merge if available
    if 'performance_df' in val_features.columns:
        val_features['performance'] = val_features['performance_df']

    # Match pool_features to pool_df by text to get performance labels
    pool_features = pool_features.merge(
        pool_df[[text_col, 'performance']],
        on=text_col,
        how='left',
        suffixes=('', '_df')
    )
    if 'performance_df' in pool_features.columns:
        pool_features['performance'] = pool_features['performance_df']

    # Extract feature matrices
    X_val = val_features[feature_cols].fillna(0).values.astype(np.float32)
    X_pool = pool_features[feature_cols].fillna(0).values.astype(np.float32)

    print(f"Val samples: {len(X_val)}, Pool samples: {len(X_pool)}")

    # Standardize features for fair distance computation
    scaler = StandardScaler()
    X_val_scaled = scaler.fit_transform(X_val)
    X_pool_scaled = scaler.transform(X_pool)

    # Build K-NN index on validation features
    print(f"Building K-NN index on {len(X_val_scaled)} val samples...")
    knn = NearestNeighbors(n_neighbors=min(k, len(X_val_scaled)), metric='euclidean', n_jobs=-1)
    knn.fit(X_val_scaled)

    # Find K nearest val neighbors for each pool sample
    print(f"Finding {k} nearest neighbors for {len(X_pool_scaled)} pool samples...")
    distances, indices = knn.kneighbors(X_pool_scaled)

    # Get val error labels
    val_errors = (val_features['performance'] == 0).values.astype(float)

    # Compute error rate for each pool sample's neighbors
    print("Computing neighbor error rates...")
    pool_scores = np.zeros(len(X_pool_scaled))

    for i in range(len(X_pool_scaled)):
        neighbor_indices = indices[i]
        neighbor_distances = distances[i]
        neighbor_errors = val_errors[neighbor_indices]

        if distance_weighted:
            # Weight by inverse distance (add small epsilon to avoid div by zero)
            weights = 1.0 / (neighbor_distances + 1e-6)
            weights = weights / weights.sum()  # Normalize
            pool_scores[i] = np.dot(weights, neighbor_errors)
        else:
            pool_scores[i] = neighbor_errors.mean()

    # Add scores to pool_features
    pool_features = pool_features.copy()
    pool_features['knn_error_score'] = pool_scores

    # Select top N by score
    top_indices = np.argsort(pool_scores)[-target_n:]

    # Get selected rows
    selected_df = pool_features.iloc[top_indices].copy()

    # Compute metrics
    selected_error_rate = (selected_df['performance'] == 0).mean()
    pool_error_rate = (pool_features['performance'] == 0).mean()
    lift = selected_error_rate / pool_error_rate if pool_error_rate > 0 else 0

    print("\nK-NN Selection Results:")
    print(f"  Selected {len(selected_df)} samples")
    print(f"  Mean K-NN score in selection: {pool_scores[top_indices].mean():.3f}")
    print(f"  Mean K-NN score in pool: {pool_scores.mean():.3f}")
    print(f"  Selection error rate: {selected_error_rate:.2%} vs pool: {pool_error_rate:.2%} (lift: {lift:.2f}x)")

    # Analyze neighbor error rates
    val_error_rate = val_errors.mean()
    print(f"  Val error rate: {val_error_rate:.2%}")

    info = {
        "k": k,
        "distance_weighted": distance_weighted,
        "n_val_samples": len(X_val_scaled),
        "n_pool_samples": len(X_pool_scaled),
        "n_features": len(feature_cols),
        "val_error_rate": float(val_error_rate),
        "mean_knn_score_selected": float(pool_scores[top_indices].mean()),
        "mean_knn_score_pool": float(pool_scores.mean()),
    }

    return selected_df, info


def run_data_scaling_experiment(exp_dir: Path,
                                  target_n: int = 1000,
                                  pool_additions: List[int] = [0, 100, 250, 500, 1000, 2000],
                                  seed: int = 42) -> Dict[str, Any]:
    """
    Test if adding labeled pool samples improves XGBoost transfer quality.

    This tests the hypothesis: "Transfer is weak because val has too few errors,
    not because semantic features are fundamentally useless."

    Args:
        exp_dir: Experiment directory
        target_n: Number of samples to select for evaluation
        pool_additions: List of pool sample counts to add to val
        seed: Random seed

    Returns:
        Dict with results at each data level
    """

    exp_dir = Path(exp_dir)
    set_all_seeds(seed)

    print(f"\n{'='*60}")
    print(f"Data Scaling Experiment: {exp_dir.name}")
    print(f"{'='*60}\n")

    # Load config
    config = load_experiment_config(exp_dir)
    text_col = config["data"]["text_col"]
    label_col = config["data"]["label_col"]

    # Load data
    val_df = pd.read_csv(exp_dir / "val.csv")
    pool_pred = pd.read_csv(exp_dir / "pool_predictions.csv")

    # Load features
    pool_data_path = exp_dir / "clusters" / "0_data.csv"
    pool_features = pd.read_csv(pool_data_path)

    # Get feature columns
    exclude_cols = {
        'text', 'label', 'pred', 'prob_neg', 'prob_pos', 'performance',
        'cluster', 'named_entities', 'Unnamed: 0', 'label_text'
    }
    feature_cols = [c for c in pool_features.columns if c not in exclude_cols
                    and pool_features[c].dtype in ['float64', 'float32', 'int64', 'int32']]

    # Load val features (from any existing transfer run)
    val_features_path = None
    for suffix in ["_shap", "_knn_k20", "_pseudo", ""]:
        alt_path = exp_dir / f"label_free_transfer{suffix}" / "val_features.csv"
        if alt_path.exists():
            val_features_path = alt_path
            break

    if val_features_path is None:
        raise FileNotFoundError("Val features not found - run another transfer method first")

    val_features = pd.read_csv(val_features_path)

    # Get baseline predictions for val
    val_pred_path = None
    for suffix in ["_shap", "_knn_k20", "_pseudo", ""]:
        alt_path = exp_dir / f"label_free_transfer{suffix}" / "val_with_predictions.csv"
        if alt_path.exists():
            val_pred_path = alt_path
            break

    if val_pred_path:
        val_with_pred = pd.read_csv(val_pred_path)
    else:
        val_with_pred = val_features.copy()

    # Merge to get performance column
    if 'performance' not in val_features.columns:
        val_features = val_features.merge(
            val_with_pred[[text_col, 'performance']],
            on=text_col,
            how='left'
        )

    # Merge pool features with predictions
    pool_features = pool_features.merge(
        pool_pred[[text_col, 'pred', 'prob_neg', 'prob_pos', 'performance']],
        on=text_col,
        how='left',
        suffixes=('', '_pred')
    )
    if 'performance_pred' in pool_features.columns:
        pool_features['performance'] = pool_features['performance_pred']

    # Align feature columns
    available_cols = [c for c in feature_cols if c in val_features.columns]
    feature_cols = available_cols

    print(f"Val samples: {len(val_features)}, Pool samples: {len(pool_features)}")
    print(f"Val errors: {(val_features['performance'] == 0).sum()}")
    print(f"Pool errors: {(pool_features['performance'] == 0).sum()}")
    print(f"Features: {len(feature_cols)}")

    # Split pool into "added" and "remaining" for each experiment
    # We'll add samples to training, then evaluate on the rest
    results = []

    for n_add in pool_additions:
        print(f"\n--- Adding {n_add} pool samples to training ---")

        if n_add == 0:
            # Pure val baseline
            train_features = val_features.copy()
            eval_pool = pool_features.copy()
        else:
            # Randomly select n_add pool samples to add
            if n_add >= len(pool_features):
                print(f"Warning: n_add ({n_add}) >= pool size ({len(pool_features)}), using all")
                added_pool = pool_features.copy()
                eval_pool = pool_features.copy()  # Can't really evaluate, but compute anyway
            else:
                added_idx = np.random.choice(len(pool_features), n_add, replace=False)
                remaining_idx = np.array([i for i in range(len(pool_features)) if i not in added_idx])

                added_pool = pool_features.iloc[added_idx].copy()
                eval_pool = pool_features.iloc[remaining_idx].copy()

            # Combine val + added pool
            train_features = pd.concat([val_features, added_pool], ignore_index=True)

        # Train XGBoost
        X_train = train_features[feature_cols].fillna(0)
        y_train = (train_features['performance'] == 0).astype(int)

        n_errors_train = y_train.sum()
        print(f"Training samples: {len(y_train)}, Errors: {n_errors_train} ({y_train.mean():.1%})")

        if n_errors_train < 5:
            print("Too few errors to train, skipping")
            continue

        # Train XGBoost
        model = train_xgboost_with_SMOTE(X_train, pd.Series(y_train.values))

        if model is None:
            print("XGBoost training failed, skipping")
            continue

        # Predict on remaining pool
        import xgboost as xgb
        X_eval = eval_pool[feature_cols].fillna(0)
        booster = model.get_booster()
        dmat = xgb.DMatrix(X_eval)
        pred_probs = ensure_proba_2d(booster.predict(dmat))[:, 1]

        # Select top target_n by predicted error probability
        n_select = min(target_n, len(eval_pool))
        top_indices = np.argsort(pred_probs)[-n_select:]

        # Compute metrics
        selected_errors = (eval_pool.iloc[top_indices]['performance'] == 0).sum()
        selected_error_rate = selected_errors / n_select
        pool_error_rate = (eval_pool['performance'] == 0).mean()
        lift = selected_error_rate / pool_error_rate if pool_error_rate > 0 else 0

        print(f"Selection: {selected_errors}/{n_select} errors ({selected_error_rate:.1%})")
        print(f"Pool error rate: {pool_error_rate:.1%}")
        print(f"Lift: {lift:.2f}x")

        results.append({
            "n_pool_added": n_add,
            "n_train_samples": len(y_train),
            "n_train_errors": int(n_errors_train),
            "n_eval_pool": len(eval_pool),
            "precision": float(selected_error_rate),
            "lift": float(lift),
            "pool_error_rate": float(pool_error_rate),
        })

    # Print summary
    print(f"\n{'='*60}")
    print("SCALING EXPERIMENT SUMMARY")
    print(f"{'='*60}")
    print(f"{'Pool Added':>12} | {'Train Errors':>12} | {'Lift':>8} | {'Precision':>10}")
    print("-" * 50)
    for r in results:
        print(f"{r['n_pool_added']:>12} | {r['n_train_errors']:>12} | {r['lift']:>8.2f}x | {r['precision']:>10.1%}")

    return {"scaling_results": results}


def select_from_pool_lc_semantic(exp_dir: Path,
                                   val_df: pd.DataFrame,
                                   pool_df: pd.DataFrame,
                                   target_n: int = 1000,
                                   k: int = 20,
                                   alpha: float = 0.5) -> Tuple[pd.DataFrame, Dict]:
    """
    LC + Semantic Hybrid: Combine uncertainty (LC) with semantic similarity to val errors.

    The idea:
    - LC identifies samples where baseline is uncertain (may be wrong)
    - Semantic (K-NN) identifies samples similar to known val errors
    - Combined: select samples that are BOTH uncertain AND error-like

    Score = alpha * LC_score + (1-alpha) * KNN_error_score

    Args:
        exp_dir: Experiment directory
        val_df: Validation DataFrame with 'performance', 'prob_pos', 'prob_neg'
        pool_df: Pool DataFrame with 'performance', 'prob_pos', 'prob_neg'
        target_n: Number of samples to select
        k: Number of neighbors for K-NN
        alpha: Weight for LC score (0=pure semantic, 1=pure LC, 0.5=equal)

    Returns:
        selected_df: Selected pool samples
        info: Dict with analysis details
    """
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    print(f"\n--- LC + Semantic Hybrid (alpha={alpha}, k={k}) ---")

    text_col = "text"

    # Step 1: Compute LC scores for pool
    # LC = 1 - max(prob_pos, prob_neg)  -> higher = more uncertain
    pool_confidence = np.maximum(pool_df['prob_pos'].values, pool_df['prob_neg'].values)
    pool_lc_scores = 1 - pool_confidence  # Higher = more uncertain

    print(f"LC scores: min={pool_lc_scores.min():.3f}, max={pool_lc_scores.max():.3f}, mean={pool_lc_scores.mean():.3f}")

    # Step 2: Compute K-NN semantic scores (similar to select_from_pool_knn)
    pool_data_path = exp_dir / "clusters" / "0_data.csv"
    pool_features = pd.read_csv(pool_data_path)

    # Get feature columns
    exclude_cols = {
        'text', 'label', 'pred', 'prob_neg', 'prob_pos', 'performance',
        'cluster', 'named_entities', 'Unnamed: 0', 'label_text'
    }
    feature_cols = [c for c in pool_features.columns if c not in exclude_cols
                    and pool_features[c].dtype in ['float64', 'float32', 'int64', 'int32']]

    print(f"Using {len(feature_cols)} feature columns for K-NN")

    # Load val features
    val_features_path = None
    for suffix in ["_knn_k20", "_shap", "_pseudo", ""]:
        alt_path = exp_dir / f"label_free_transfer{suffix}" / "val_features.csv"
        if alt_path.exists():
            val_features_path = alt_path
            break

    if val_features_path and val_features_path.exists():
        print(f"Loading val features from {val_features_path}")
        val_features = pd.read_csv(val_features_path)
    else:
        print("Val features not found, extracting...")
        llm_themes_path = exp_dir / "clusters" / "llm_features_per_cluster.csv"
        output_dir = exp_dir / "label_free_transfer_lc_semantic"
        output_dir.mkdir(parents=True, exist_ok=True)
        val_features = extract_val_features(
            val_df,
            llm_themes_path,
            text_col,
            cache_path=output_dir / "val_features.csv"
        )

    # Align feature columns
    available_cols = [c for c in feature_cols if c in val_features.columns]
    feature_cols = available_cols

    # Match val_features to val_df to get performance labels
    val_features = val_features.merge(
        val_df[[text_col, 'performance']],
        on=text_col,
        how='left',
        suffixes=('', '_df')
    )
    if 'performance_df' in val_features.columns:
        val_features['performance'] = val_features['performance_df']

    # Match pool_features to pool_df
    pool_features = pool_features.merge(
        pool_df[[text_col, 'performance', 'prob_pos', 'prob_neg']],
        on=text_col,
        how='left',
        suffixes=('', '_df')
    )
    if 'performance_df' in pool_features.columns:
        pool_features['performance'] = pool_features['performance_df']

    # Extract and scale feature matrices
    X_val = val_features[feature_cols].fillna(0).values.astype(np.float32)
    X_pool = pool_features[feature_cols].fillna(0).values.astype(np.float32)

    scaler = StandardScaler()
    X_val_scaled = scaler.fit_transform(X_val)
    X_pool_scaled = scaler.transform(X_pool)

    # Build K-NN on val
    print(f"Building K-NN index on {len(X_val_scaled)} val samples...")
    knn = NearestNeighbors(n_neighbors=min(k, len(X_val_scaled)), metric='euclidean', n_jobs=-1)
    knn.fit(X_val_scaled)

    # Find neighbors
    print(f"Finding {k} nearest neighbors for {len(X_pool_scaled)} pool samples...")
    distances, indices = knn.kneighbors(X_pool_scaled)

    # Get val error labels
    val_errors = (val_features['performance'] == 0).values.astype(float)

    # Compute K-NN error scores (distance-weighted)
    knn_scores = np.zeros(len(X_pool_scaled))
    for i in range(len(X_pool_scaled)):
        neighbor_indices = indices[i]
        neighbor_distances = distances[i]
        neighbor_errors = val_errors[neighbor_indices]

        weights = 1.0 / (neighbor_distances + 1e-6)
        weights = weights / weights.sum()
        knn_scores[i] = np.dot(weights, neighbor_errors)

    print(f"K-NN scores: min={knn_scores.min():.3f}, max={knn_scores.max():.3f}, mean={knn_scores.mean():.3f}")

    # Step 3: Combine scores
    # Normalize both to [0,1] for fair combination
    lc_norm = (pool_lc_scores - pool_lc_scores.min()) / (pool_lc_scores.max() - pool_lc_scores.min() + 1e-8)
    knn_norm = (knn_scores - knn_scores.min()) / (knn_scores.max() - knn_scores.min() + 1e-8)

    # Combined score
    combined_scores = alpha * lc_norm + (1 - alpha) * knn_norm

    print(f"Combined scores: min={combined_scores.min():.3f}, max={combined_scores.max():.3f}, mean={combined_scores.mean():.3f}")

    # Step 4: Select top N
    top_indices = np.argsort(combined_scores)[-target_n:]

    # Get selected samples
    pool_features = pool_features.copy()
    pool_features['lc_score'] = pool_lc_scores
    pool_features['knn_score'] = knn_scores
    pool_features['combined_score'] = combined_scores

    selected_df = pool_features.iloc[top_indices].copy()

    # Compute metrics
    selected_error_rate = (selected_df['performance'] == 0).mean()
    pool_error_rate = (pool_features['performance'] == 0).mean()
    lift = selected_error_rate / pool_error_rate if pool_error_rate > 0 else 0

    # Compare to pure LC and pure K-NN
    pure_lc_indices = np.argsort(pool_lc_scores)[-target_n:]
    pure_knn_indices = np.argsort(knn_scores)[-target_n:]

    pure_lc_error_rate = (pool_features.iloc[pure_lc_indices]['performance'] == 0).mean()
    pure_knn_error_rate = (pool_features.iloc[pure_knn_indices]['performance'] == 0).mean()

    print("\nLC + Semantic Hybrid Results:")
    print(f"  Selected {len(selected_df)} samples")
    print(f"  Selection error rate: {selected_error_rate:.2%} vs pool: {pool_error_rate:.2%} (lift: {lift:.2f}x)")
    print("  Comparison:")
    print(f"    Pure LC would get: {pure_lc_error_rate:.2%} error rate ({pure_lc_error_rate/pool_error_rate:.2f}x lift)")
    print(f"    Pure K-NN would get: {pure_knn_error_rate:.2%} error rate ({pure_knn_error_rate/pool_error_rate:.2f}x lift)")
    print(f"    Hybrid (alpha={alpha}): {selected_error_rate:.2%} error rate ({lift:.2f}x lift)")

    info = {
        "alpha": alpha,
        "k": k,
        "n_features": len(feature_cols),
        "hybrid_lift": float(lift),
        "hybrid_precision": float(selected_error_rate),
        "pure_lc_lift": float(pure_lc_error_rate / pool_error_rate) if pool_error_rate > 0 else 0,
        "pure_lc_precision": float(pure_lc_error_rate),
        "pure_knn_lift": float(pure_knn_error_rate / pool_error_rate) if pool_error_rate > 0 else 0,
        "pure_knn_precision": float(pure_knn_error_rate),
        "mean_lc_score_selected": float(pool_lc_scores[top_indices].mean()),
        "mean_knn_score_selected": float(knn_scores[top_indices].mean()),
    }

    return selected_df, info


def select_from_pool_label_free(pool_features_df: pd.DataFrame,
                                 xgb_model: Any,
                                 feature_cols: List[str],
                                 target_n: int = 1000) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Select samples based PURELY on XGBoost's predicted error probability.
    NO TN filter - we don't know which samples are actually errors.

    Args:
        pool_features_df: Pool data with features
        xgb_model: Trained XGBoost model
        feature_cols: Feature columns to use (must match training columns)
        target_n: Number of samples to select

    Returns:
        selected_df: Selected samples
        pred_error_probs: Predicted error probabilities for all pool samples
    """
    import xgboost as xgb

    # Filter to available columns (must use same columns as training)
    available_cols = [c for c in feature_cols if c in pool_features_df.columns]
    if len(available_cols) != len(feature_cols):
        missing = set(feature_cols) - set(available_cols)
        print(f"Warning: {len(missing)} training features not in pool data")

    # Extract features and handle NaNs consistently with training
    # Keep as DataFrame to preserve feature names for XGBoost
    X_pool_df = pool_features_df[available_cols].fillna(0)

    # Get predicted error probabilities
    booster = xgb_model.get_booster()
    dmat = xgb.DMatrix(X_pool_df)
    pred_error_prob = ensure_proba_2d(booster.predict(dmat))[:, 1]  # Prob of error

    # Select top N by predicted probability
    top_indices = np.argsort(pred_error_prob)[-target_n:]

    selected_df = pool_features_df.iloc[top_indices].copy()
    selected_df["predicted_error_prob"] = pred_error_prob[top_indices]

    print(f"Selected {len(selected_df)} samples by predicted error probability")
    print(f"Mean predicted error prob in selection: {pred_error_prob[top_indices].mean():.3f}")
    print(f"Mean predicted error prob in pool: {pred_error_prob.mean():.3f}")

    # Compute lift: how much more likely are selected samples to be errors?
    if "performance" in selected_df.columns:
        selected_error_rate = (selected_df["performance"] == 0).mean()
        pool_error_rate = (pool_features_df["performance"] == 0).mean()
        lift = selected_error_rate / pool_error_rate if pool_error_rate > 0 else 0
        print(f"Selection error rate: {selected_error_rate:.2%} vs pool: {pool_error_rate:.2%} (lift: {lift:.2f}x)")

    return selected_df, pred_error_prob


def select_from_pool_with_shap(val_features_df: pd.DataFrame,
                                pool_features_df: pd.DataFrame,
                                xgb_model: Any,
                                feature_cols: List[str],
                                target_n: int = 1000,
                                top_n_features: int = 20) -> Tuple[pd.DataFrame, Dict]:
    """
    SHAP-based selection: Use SHAP values computed on validation to guide pool selection.

    This mirrors the oracle approach but trains on val instead of pool:
    1. Compute SHAP on val samples (where we know errors)
    2. Identify top features driving error predictions
    3. Select pool samples with high SHAP values for those features

    Args:
        val_features_df: Validation data with features and 'performance' column
        pool_features_df: Pool data with features
        xgb_model: Trained XGBoost model
        feature_cols: Feature columns to use
        target_n: Number of samples to select
        top_n_features: Number of top SHAP features to use

    Returns:
        selected_df: Selected pool samples
        shap_info: Dict with SHAP analysis details
    """
    import xgboost as xgb
    import shap

    print("Computing SHAP values on validation set...")

    # Get validation features
    X_val = val_features_df[feature_cols].fillna(0)

    # Compute SHAP values on validation
    booster = xgb_model.get_booster()
    explainer = shap.TreeExplainer(booster)
    shap_values = explainer.shap_values(X_val)

    # Focus on samples where baseline model was wrong (performance == 0)
    error_mask = val_features_df["performance"] == 0
    shap_errors = shap_values[error_mask]

    if len(shap_errors) == 0:
        print("Warning: No errors in validation set, falling back to probability selection")
        return select_from_pool_label_free(pool_features_df, xgb_model, feature_cols, target_n)

    # Find top features by mean |SHAP| on error samples
    mean_abs_shap = np.abs(shap_errors).mean(axis=0)
    top_feature_indices = np.argsort(mean_abs_shap)[-top_n_features:]
    top_features = [feature_cols[i] for i in top_feature_indices]

    print(f"Top {top_n_features} SHAP features: {top_features[:5]}...")

    # Now apply to pool: compute SHAP on pool
    X_pool = pool_features_df[feature_cols].fillna(0)
    pool_shap = explainer.shap_values(X_pool)

    # Score pool samples by sum of |SHAP| for top features
    # Higher score = more influenced by the error-driving features
    pool_scores = np.abs(pool_shap[:, top_feature_indices]).sum(axis=1)

    # Also get predicted error probability for hybrid scoring
    dmat = xgb.DMatrix(X_pool)
    pred_error_prob = ensure_proba_2d(booster.predict(dmat))[:, 1]

    # Combine: samples with high SHAP influence AND high error probability
    # Normalize both to [0,1] and average
    pool_scores_norm = (pool_scores - pool_scores.min()) / (pool_scores.max() - pool_scores.min() + 1e-8)
    pred_prob_norm = pred_error_prob  # already in [0,1]

    combined_score = 0.5 * pool_scores_norm + 0.5 * pred_prob_norm

    # Select top N by combined score
    top_indices = np.argsort(combined_score)[-target_n:]

    selected_df = pool_features_df.iloc[top_indices].copy()
    selected_df["shap_score"] = pool_scores[top_indices]
    selected_df["predicted_error_prob"] = pred_error_prob[top_indices]
    selected_df["combined_score"] = combined_score[top_indices]

    print(f"Selected {len(selected_df)} samples by SHAP-guided selection")
    print(f"Mean SHAP score in selection: {pool_scores[top_indices].mean():.3f}")
    print(f"Mean SHAP score in pool: {pool_scores.mean():.3f}")

    # Compute lift
    if "performance" in selected_df.columns:
        selected_error_rate = (selected_df["performance"] == 0).mean()
        pool_error_rate = (pool_features_df["performance"] == 0).mean()
        lift = selected_error_rate / pool_error_rate if pool_error_rate > 0 else 0
        print(f"Selection error rate: {selected_error_rate:.2%} vs pool: {pool_error_rate:.2%} (lift: {lift:.2f}x)")

    shap_info = {
        "top_features": top_features,
        "n_val_errors": int(error_mask.sum()),
        "mean_shap_score_selected": float(pool_scores[top_indices].mean()),
        "mean_shap_score_pool": float(pool_scores.mean()),
    }

    return selected_df, shap_info


def evaluate_transfer(selected_df: pd.DataFrame,
                      pool_pred: pd.DataFrame,
                      oracle_selected_path: Optional[Path],
                      text_col: str,
                      label_col: str) -> TransferMetrics:
    """
    Evaluate how well XGBoost predictions transfer from val to pool.
    """
    # How many selected samples are actual errors?
    actual_errors = (selected_df["pred"] != selected_df[label_col])
    precision = actual_errors.mean()

    # How many total errors exist in pool?
    all_pool_errors = pool_pred[pool_pred["pred"] != pool_pred[label_col]]
    n_total_errors = len(all_pool_errors)

    # Pool error rate (baseline for comparison)
    pool_error_rate = n_total_errors / len(pool_pred) if len(pool_pred) > 0 else 0.0

    # Recall: what % of pool errors did we find?
    recall = actual_errors.sum() / n_total_errors if n_total_errors > 0 else 0.0

    # Lift: how much better than random?
    lift = precision / pool_error_rate if pool_error_rate > 0 else 0.0

    # Expected errors if we selected randomly
    random_expected_errors = len(selected_df) * pool_error_rate

    # Overlap with oracle selection
    jaccard = 0.0
    if oracle_selected_path and oracle_selected_path.exists():
        oracle_selected = pd.read_csv(oracle_selected_path)
        oracle_texts = set(oracle_selected[text_col].astype(str))
        transfer_texts = set(selected_df[text_col].astype(str))
        intersection = len(oracle_texts & transfer_texts)
        union = len(oracle_texts | transfer_texts)
        jaccard = intersection / union if union > 0 else 0.0

    return TransferMetrics(
        precision=float(precision),
        recall=float(recall),
        n_selected=len(selected_df),
        n_actual_errors=int(actual_errors.sum()),
        n_total_pool_errors=n_total_errors,
        oracle_overlap_jaccard=jaccard,
        pool_error_rate=float(pool_error_rate),
        lift=float(lift),
        random_expected_errors=float(random_expected_errors),
    )


def run_augmentation_comparison(exp_dir: Path,
                                 transfer_selected: pd.DataFrame,
                                 config: Dict[str, Any],
                                 output_dir: Path,
                                 seed: int = 42) -> Dict[str, Any]:
    """
    Augment with transfer-selected samples and compare to oracle/LC/baseline.
    """
    text_col = config["data"]["text_col"]
    label_col = config["data"]["label_col"]

    # Load data
    train_df = pd.read_csv(exp_dir / "train.csv")
    val_df = pd.read_csv(exp_dir / "val.csv")
    test_df = pd.read_csv(exp_dir / "test.csv")
    pool_pred = pd.read_csv(exp_dir / "pool_predictions.csv")

    # Prepare model config
    @dataclass
    class ModelCfg:
        adapter: str
        name: str
        ckpt_path: str
        freeze_encoder: bool
        max_len: int
        batch_size: int
        epochs: int
        lr: float
        early_patience: int
        seed: int

    model_cfg = config["model"]
    cfg = ModelCfg(
        adapter=model_cfg["adapter"],
        name=model_cfg["name"],
        ckpt_path=str(output_dir / "transfer_model.pth"),
        freeze_encoder=model_cfg.get("freeze_encoder", False),
        max_len=model_cfg.get("max_len", 512),
        batch_size=model_cfg.get("batch_size", 32),
        epochs=model_cfg.get("epochs", 12),
        lr=model_cfg.get("lr", 2e-5),
        early_patience=model_cfg.get("early_patience", 4),
        seed=seed
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter_cls = MODEL_REGISTRY[cfg.adapter]

    # Build augmented training set
    transfer_samples = transfer_selected[[text_col, label_col]].copy()
    aug_train = _build_aug_train(train_df, transfer_samples, seed)

    print(f"Augmented training set: {len(train_df)} + {len(transfer_samples)} = {len(aug_train)}")

    # Train and evaluate
    set_all_seeds(seed)
    result = _retrain_and_eval(
        tag="aug_transfer",
        adapter_cls=adapter_cls,
        model_cfg=cfg,
        device=device,
        train_df=aug_train,
        val_df=val_df,
        test_df=test_df,
        text_col=text_col,
        label_col=label_col,
        out_dir=str(output_dir)
    )

    result.pop("trained_adapter", None)

    # Load comparison predictions
    comparisons = {}

    # Oracle (deterministic)
    oracle_path = exp_dir / "preds_aug_deterministic.csv"
    if oracle_path.exists():
        comparisons["oracle"] = pd.read_csv(oracle_path)

    # LC
    lc_path = exp_dir / "preds_aug_lc.csv"
    if lc_path.exists():
        comparisons["lc"] = pd.read_csv(lc_path)

    # Random
    random_path = exp_dir / "preds_aug_random.csv"
    if random_path.exists():
        comparisons["random"] = pd.read_csv(random_path)

    # Baseline (no aug)
    baseline_path = exp_dir / "preds_baseline_no_aug.csv"
    if baseline_path.exists():
        comparisons["baseline"] = pd.read_csv(baseline_path)

    # Load transfer predictions
    transfer_preds = pd.read_csv(output_dir / "preds_aug_transfer.csv")

    # Compute comparison metrics
    comparison_results = {
        "transfer_accuracy": result["metrics"]["accuracy"],
        "transfer_roc_auc": result["metrics"]["roc_auc"],
    }

    y_true = transfer_preds[label_col].values
    transfer_pred_vals = transfer_preds["pred"].values

    for name, comp_df in comparisons.items():
        comp_pred_vals = comp_df["pred"].values

        # Accuracy
        comparison_results[f"{name}_accuracy"] = float((comp_pred_vals == y_true).mean())

        # McNemar comparison
        mcnemar = significance_mcnemar(y_true, transfer_pred_vals, comp_pred_vals)
        comparison_results[f"vs_{name}_mcnemar_p"] = mcnemar["p_value"]
        comparison_results[f"vs_{name}_n10"] = mcnemar["n10"]  # Transfer wins
        comparison_results[f"vs_{name}_n01"] = mcnemar["n01"]  # Comparison wins

    return comparison_results


def run_label_free_transfer(exp_dir: Path,
                            target_n: int = 1000,
                            skip_augmentation: bool = False,
                            use_shap: bool = False,
                            use_pseudo_labels: bool = False,
                            use_knn: bool = False,
                            use_lc_semantic: bool = False,
                            lc_alpha: float = 0.5,
                            knn_k: int = 20,
                            xgb_threshold: float = 0.7,
                            confidence_threshold: float = 0.8,
                            seed: int = 42) -> Dict[str, Any]:
    """
    Run the complete label-free transfer experiment.

    Args:
        exp_dir: Path to experiment directory (e.g., runs/imdb_1_static)
        target_n: Number of samples to select
        skip_augmentation: If True, only compute transfer metrics
        use_shap: If True, use SHAP-guided selection instead of raw probability
        use_pseudo_labels: If True, use pseudo-labeling to improve XGBoost
        use_knn: If True, use K-NN error propagation (feature-based)
        use_lc_semantic: If True, use LC + Semantic hybrid
        lc_alpha: Weight for LC in hybrid (0=pure semantic, 1=pure LC)
        knn_k: Number of neighbors for K-NN
        xgb_threshold: XGBoost probability threshold for pseudo-labeling
        confidence_threshold: Baseline confidence threshold for pseudo-labeling
        seed: Random seed

    Returns:
        Dictionary with all results
    """
    exp_dir = Path(exp_dir)
    method_suffix = ""
    if use_lc_semantic:
        method_suffix = f"_lc_semantic_a{lc_alpha}"
    elif use_knn:
        method_suffix = f"_knn_k{knn_k}"
    elif use_pseudo_labels:
        # Include thresholds in dir name if non-default
        if xgb_threshold != 0.7 or confidence_threshold != 0.8:
            method_suffix = f"_pseudo_x{xgb_threshold}_c{confidence_threshold}"
        else:
            method_suffix = "_pseudo"
        if use_shap:
            method_suffix += "_shap"
    elif use_shap:
        method_suffix = "_shap"
    output_dir = exp_dir / f"label_free_transfer{method_suffix}"
    output_dir.mkdir(parents=True, exist_ok=True)

    set_all_seeds(seed)

    # Load config
    config = load_experiment_config(exp_dir)
    text_col = config["data"]["text_col"]
    label_col = config["data"]["label_col"]

    print(f"\n{'='*60}")
    print(f"Label-Free Transfer Experiment: {exp_dir.name}")
    print(f"{'='*60}\n")

    # Step 1: Load validation data
    print("Step 1: Loading validation data...")
    val_df = pd.read_csv(exp_dir / "val.csv")
    print(f"Validation set: {len(val_df)} samples")

    # Step 2: Get baseline predictions on validation
    print("\nStep 2: Getting baseline predictions on validation...")
    val_pred_path = output_dir / "val_with_predictions.csv"
    if val_pred_path.exists():
        print(f"Loading cached val predictions from {val_pred_path}")
        val_with_pred = pd.read_csv(val_pred_path)
    else:
        val_with_pred = get_val_predictions(exp_dir, val_df, config)
        val_with_pred.to_csv(val_pred_path, index=False)

    # Steps 3-5: Feature extraction and XGBoost (skip for K-NN and LC+semantic)
    if not use_knn and not use_lc_semantic:
        # Step 3: Extract features for validation
        print("\nStep 3: Extracting features for validation...")
        llm_themes_path = exp_dir / "clusters" / "llm_features_per_cluster.csv"
        val_features_path = output_dir / "val_features.csv"

        val_features = extract_val_features(
            val_with_pred,
            llm_themes_path,
            text_col,
            cache_path=val_features_path
        )

        # Step 4: Get feature columns from pool data
        print("\nStep 4: Determining feature columns...")
        pool_data_path = exp_dir / "clusters" / "0_data.csv"
        feature_cols = get_feature_columns(pool_data_path)
        print(f"Using {len(feature_cols)} feature columns")

        # Step 5: Train XGBoost on validation errors
        print("\nStep 5: Training XGBoost on validation errors...")
        xgb_model, xgb_metrics, used_feature_cols = train_xgb_on_val(
            val_features, feature_cols, label_col
        )

        # Save XGBoost metrics
        with open(output_dir / "val_xgb_metrics.json", "w") as f:
            json.dump(xgb_metrics, f, indent=2)
    else:
        print("\nSteps 3-5: Skipped (K-NN/LC+semantic use features directly)")
        val_features = None
        xgb_model = None
        xgb_metrics = None
        used_feature_cols = None

    # Step 6: Load pool data
    print("\nStep 6: Loading pool data...")
    pool_data_path = exp_dir / "clusters" / "0_data.csv"
    pool_pred = pd.read_csv(exp_dir / "pool_predictions.csv")

    # Merge pool data with features if needed
    if not use_knn and not use_lc_semantic:
        pool_data = pd.read_csv(pool_data_path)
        # Merge pool predictions with pool features
        # Pool data has features, pool_pred has predictions
        pool_combined = pool_data.merge(
            pool_pred[[text_col, "pred", "prob_neg", "prob_pos", "performance"]],
            on=text_col,
            how="left",
            suffixes=('', '_pred')
        )
    else:
        pool_combined = None  # Not needed for K-NN or LC+semantic

    # Step 7: Apply selection method to pool
    if use_lc_semantic:
        print("\nStep 7: Selecting samples from pool (LC + Semantic hybrid)...")
        transfer_selected, hybrid_info = select_from_pool_lc_semantic(
            exp_dir,
            val_with_pred,
            pool_pred,
            target_n=target_n,
            k=knn_k,
            alpha=lc_alpha
        )
        # Save hybrid info
        with open(output_dir / "lc_semantic_info.json", "w") as f:
            json.dump(hybrid_info, f, indent=2)
    elif use_knn:
        print("\nStep 7: Selecting samples from pool (K-NN error propagation)...")
        transfer_selected, knn_info = select_from_pool_knn(
            exp_dir,
            val_with_pred,
            pool_pred,
            target_n=target_n,
            k=knn_k,
            distance_weighted=True
        )
        # Save K-NN info
        with open(output_dir / "knn_info.json", "w") as f:
            json.dump(knn_info, f, indent=2)
    elif use_pseudo_labels:
        print("\nStep 7: Selecting samples from pool (pseudo-labeling pipeline)...")
        transfer_selected, pseudo_info = select_from_pool_with_pseudo_labels(
            val_features,
            pool_combined,
            used_feature_cols,
            label_col,
            target_n=target_n,
            xgb_threshold=xgb_threshold,
            confidence_threshold=confidence_threshold,
            use_shap=use_shap,
            top_n_features=20
        )
        # Save pseudo-labeling info
        with open(output_dir / "pseudo_label_info.json", "w") as f:
            json.dump(pseudo_info, f, indent=2, default=str)
    elif use_shap:
        print("\nStep 7: Selecting samples from pool (SHAP-guided)...")
        transfer_selected, shap_info = select_from_pool_with_shap(
            val_features, pool_combined, xgb_model, used_feature_cols, target_n
        )
        # Save SHAP info
        with open(output_dir / "shap_info.json", "w") as f:
            json.dump(shap_info, f, indent=2)
    else:
        print("\nStep 7: Selecting samples from pool (probability-based)...")
        transfer_selected, pred_probs = select_from_pool_label_free(
            pool_combined, xgb_model, used_feature_cols, target_n
        )

    # Save selection
    transfer_selected.to_csv(output_dir / "selected_samples_transfer.csv", index=False)

    # Step 8: Evaluate transfer quality
    print("\nStep 8: Evaluating transfer quality...")
    oracle_selected_path = exp_dir / "selected_samples_deterministic.csv"

    metrics = evaluate_transfer(
        transfer_selected,
        pool_pred,
        oracle_selected_path,
        text_col,
        label_col
    )

    print("\nTransfer Metrics:")
    print(f"  Precision (% selected that are errors): {metrics.precision:.2%}")
    print(f"  Pool error rate (random baseline): {metrics.pool_error_rate:.2%}")
    print(f"  Lift over random: {metrics.lift:.2f}x")
    print(f"  Recall (% of pool errors found): {metrics.recall:.2%}")
    print(f"  Selected: {metrics.n_selected}, Actual errors: {metrics.n_actual_errors}")
    print(f"  Random would find: {metrics.random_expected_errors:.0f} errors (expected)")
    print(f"  Oracle overlap (Jaccard): {metrics.oracle_overlap_jaccard:.3f}")

    # Save transfer metrics
    with open(output_dir / "transfer_metrics.json", "w") as f:
        json.dump(asdict(metrics), f, indent=2)

    results = {
        "transfer_metrics": asdict(metrics),
    }

    # Add method-specific info
    if use_lc_semantic:
        results["lc_semantic_info"] = hybrid_info
    elif use_knn:
        results["knn_info"] = knn_info
    else:
        results["val_xgb_metrics"] = xgb_metrics
        if use_pseudo_labels:
            results["pseudo_label_info"] = pseudo_info

    # Step 9: Run augmentation comparison (optional)
    if not skip_augmentation:
        print("\nStep 9: Running augmentation comparison...")
        aug_results = run_augmentation_comparison(
            exp_dir, transfer_selected, config, output_dir, seed
        )
        results["augmentation_comparison"] = aug_results

        # Save comparison
        with open(output_dir / "comparison_summary.json", "w") as f:
            json.dump(aug_results, f, indent=2)

        print("\nAugmentation Results:")
        print(f"  Transfer accuracy: {aug_results['transfer_accuracy']:.4f}")
        if "oracle_accuracy" in aug_results:
            print(f"  Oracle accuracy: {aug_results['oracle_accuracy']:.4f}")
            print(f"  Gap: {aug_results['oracle_accuracy'] - aug_results['transfer_accuracy']:.4f}")
        if "lc_accuracy" in aug_results:
            print(f"  LC accuracy: {aug_results['lc_accuracy']:.4f}")
        if "baseline_accuracy" in aug_results:
            print(f"  Baseline accuracy: {aug_results['baseline_accuracy']:.4f}")

    print(f"\nResults saved to {output_dir}")

    return results


def aggregate_results(pattern: str = "runs/*_static/label_free_transfer") -> pd.DataFrame:
    """
    Aggregate results from multiple transfer experiments.
    """
    from glob import glob

    results_dirs = glob(pattern)
    if not results_dirs:
        print(f"No results found matching pattern: {pattern}")
        return pd.DataFrame()

    rows = []
    for results_dir in sorted(results_dirs):
        results_dir = Path(results_dir)
        exp_name = results_dir.parent.name

        # Load transfer metrics
        metrics_path = results_dir / "transfer_metrics.json"
        if not metrics_path.exists():
            continue

        with open(metrics_path) as f:
            metrics = json.load(f)

        # Load comparison if exists
        comparison_path = results_dir / "comparison_summary.json"
        comparison = {}
        if comparison_path.exists():
            with open(comparison_path) as f:
                comparison = json.load(f)

        row = {
            "experiment": exp_name,
            **metrics,
            **comparison
        }
        rows.append(row)

    df = pd.DataFrame(rows)

    # Save aggregated results
    output_path = Path("label_free_transfer_summary.csv")
    df.to_csv(output_path, index=False)
    print(f"Aggregated results saved to {output_path}")

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Label-Free Transfer Experiment"
    )
    parser.add_argument(
        "--exp_dir",
        type=str,
        help="Path to experiment directory (e.g., runs/imdb_1_static)"
    )
    parser.add_argument(
        "--target_n",
        type=int,
        default=1000,
        help="Number of samples to select"
    )
    parser.add_argument(
        "--skip_augmentation",
        action="store_true",
        help="Skip augmentation, only compute transfer metrics"
    )
    parser.add_argument(
        "--use_shap",
        action="store_true",
        help="Use SHAP-guided selection instead of raw probability"
    )
    parser.add_argument(
        "--use_pseudo_labels",
        action="store_true",
        help="Use pseudo-labeling to improve XGBoost (combines XGBoost + baseline confidence)"
    )
    parser.add_argument(
        "--use_knn",
        action="store_true",
        help="Use K-NN error propagation (feature-based, no XGBoost)"
    )
    parser.add_argument(
        "--use_lc_semantic",
        action="store_true",
        help="Use LC + Semantic hybrid (combines uncertainty with K-NN error similarity)"
    )
    parser.add_argument(
        "--lc_alpha",
        type=float,
        default=0.5,
        help="Weight for LC in hybrid: 0=pure semantic, 1=pure LC (default: 0.5)"
    )
    parser.add_argument(
        "--knn_k",
        type=int,
        default=20,
        help="Number of neighbors for K-NN (default: 20)"
    )
    parser.add_argument(
        "--xgb_threshold",
        type=float,
        default=0.7,
        help="XGBoost probability threshold for pseudo-labeling (default: 0.7)"
    )
    parser.add_argument(
        "--confidence_threshold",
        type=float,
        default=0.8,
        help="Baseline confidence threshold for pseudo-labeling (default: 0.8)"
    )
    parser.add_argument(
        "--scaling_experiment",
        action="store_true",
        help="Run data scaling experiment to test if more labeled data improves transfer"
    )
    parser.add_argument(
        "--aggregate",
        action="store_true",
        help="Aggregate results from multiple experiments"
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="runs/*_static/label_free_transfer",
        help="Glob pattern for aggregation"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )

    args = parser.parse_args()

    if args.scaling_experiment and args.exp_dir:
        results = run_data_scaling_experiment(
            exp_dir=args.exp_dir,
            target_n=args.target_n,
            seed=args.seed
        )
        print("\nFinal Results:")
        print(json.dumps(results, indent=2))
    elif args.aggregate:
        df = aggregate_results(args.pattern)
        print("\nAggregated Results:")
        print(df.to_string())
    elif args.exp_dir:
        results = run_label_free_transfer(
            exp_dir=args.exp_dir,
            target_n=args.target_n,
            skip_augmentation=args.skip_augmentation,
            use_shap=args.use_shap,
            use_pseudo_labels=args.use_pseudo_labels,
            use_knn=args.use_knn,
            use_lc_semantic=args.use_lc_semantic,
            lc_alpha=args.lc_alpha,
            knn_k=args.knn_k,
            xgb_threshold=args.xgb_threshold,
            confidence_threshold=args.confidence_threshold,
            seed=args.seed
        )
        print("\nFinal Results:")
        print(json.dumps(results, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
