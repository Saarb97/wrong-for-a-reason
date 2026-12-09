#!/usr/bin/env python3
"""
Adaptive Iterative Label-Free Active Learning

Runs iterative AL where ALL methods adaptively update each round:
- Pure LC: re-scores pool with retrained model
- XGBoost Transfer: retrains XGBoost on updated val errors, re-scores pool
- KNN: updates val error labels, recomputes KNN scores on pool
- LC + Semantic: updates both LC and KNN components

Each round:
1. Select batch_size samples using the method
2. Add to training set, remove from remaining pool
3. Retrain classifier
4. Re-predict on val → updated val errors (for XGBoost/KNN)
5. Re-predict on remaining pool (for LC methods)
6. Delete model checkpoint to save storage

Usage:
    python src/baselines/iterative_label_free.py \
        --exp_dir runs/imdb_1_static \
        --method pure_lc \
        --batch_size 50 \
        --n_rounds 20
"""

import sys
import json
import argparse
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import set_all_seeds
from augmentation_baselines import (
    _retrain_and_eval,
)
from xgboost_clusters import train_xgboost_with_SMOTE, ensure_proba_2d

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from adapters import REGISTRY as MODEL_REGISTRY


METHODS = ["pure_lc", "xgb_transfer", "knn", "lc_semantic", "lc_semantic_adaptive"]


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


def load_config(exp_dir: Path) -> Dict[str, Any]:
    config_path = exp_dir / "config_resolved.json"
    if config_path.exists():
        with open(config_path) as f:
            return json.load(f)
    raise FileNotFoundError(f"Config not found: {config_path}")


def get_feature_cols(df: pd.DataFrame) -> List[str]:
    skip = {"text", "label", "pred", "prob_neg", "prob_pos", "performance",
            "Unnamed: 0", "index", "cluster", "named_entities", "label_text"}
    return [c for c in df.columns if c not in skip
            and df[c].dtype in [np.float64, np.float32, np.int64, np.int32]]


def predict_with_adapter(adapter, df: pd.DataFrame, text_col: str,
                         label_col: str) -> pd.DataFrame:
    """Run inference and return df with pred/prob columns."""
    result = adapter.predict(df, text_col=text_col, label_col=label_col)
    out = df.copy()
    out["pred"] = result["preds"]
    out["prob_neg"] = result["probs"][:, 0]
    out["prob_pos"] = result["probs"][:, 1]
    out["performance"] = (out["pred"] == out[label_col]).astype(int)
    return out


# ---------------------------------------------------------------------------
# Selection methods
# ---------------------------------------------------------------------------

def select_by_lc(pool_df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Select top-n most uncertain samples by Least Confidence."""
    confidence = pool_df[["prob_neg", "prob_pos"]].max(axis=1)
    lc_scores = 1.0 - confidence
    top_idx = lc_scores.nlargest(n).index
    return pool_df.loc[top_idx].copy()


def select_by_xgb(val_df: pd.DataFrame, pool_df: pd.DataFrame,
                   feature_cols: List[str], n: int) -> pd.DataFrame:
    """Train XGBoost on val errors, select top-n from pool by predicted error prob."""
    import xgboost as xgb

    available = [c for c in feature_cols if c in val_df.columns and c in pool_df.columns]

    X_val = val_df[available].fillna(0)
    y_val = (val_df["performance"] == 0).astype(int)

    if y_val.sum() < 3:
        print(f"    WARNING: Only {y_val.sum()} val errors, falling back to LC")
        return select_by_lc(pool_df, n)

    model = train_xgboost_with_SMOTE(X_val, pd.Series(y_val.values))
    if model is None:
        print("    WARNING: XGBoost training failed, falling back to LC")
        return select_by_lc(pool_df, n)

    X_pool = pool_df[available].fillna(0)
    booster = model.get_booster()
    dmat = xgb.DMatrix(X_pool)
    pred_probs = ensure_proba_2d(booster.predict(dmat))[:, 1]

    top_idx = pool_df.index[np.argsort(pred_probs)[-n:]]
    return pool_df.loc[top_idx].copy()


def select_by_knn(val_df: pd.DataFrame, pool_df: pd.DataFrame,
                  feature_cols: List[str], n: int, k: int = 20) -> pd.DataFrame:
    """Select top-n pool samples by KNN error propagation from val."""
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    available = [c for c in feature_cols if c in val_df.columns and c in pool_df.columns]

    X_val = val_df[available].fillna(0).values.astype(np.float32)
    X_pool = pool_df[available].fillna(0).values.astype(np.float32)
    val_errors = (val_df["performance"] == 0).values.astype(float)

    scaler = StandardScaler()
    X_val_s = scaler.fit_transform(X_val)
    X_pool_s = scaler.transform(X_pool)

    knn = NearestNeighbors(n_neighbors=min(k, len(X_val_s)),
                           metric="euclidean", n_jobs=-1)
    knn.fit(X_val_s)
    distances, indices = knn.kneighbors(X_pool_s)

    scores = np.zeros(len(X_pool_s))
    for i in range(len(X_pool_s)):
        w = 1.0 / (distances[i] + 1e-6)
        w /= w.sum()
        scores[i] = np.dot(w, val_errors[indices[i]])

    top_idx = pool_df.index[np.argsort(scores)[-n:]]
    return pool_df.loc[top_idx].copy()


def select_by_lc_semantic(val_df: pd.DataFrame, pool_df: pd.DataFrame,
                          feature_cols: List[str], n: int, k: int = 20,
                          alpha: float = 0.5) -> pd.DataFrame:
    """Select by hybrid LC + KNN semantic score."""
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    # LC component
    confidence = pool_df[["prob_neg", "prob_pos"]].max(axis=1).values
    lc_scores = 1.0 - confidence

    # KNN component
    available = [c for c in feature_cols if c in val_df.columns and c in pool_df.columns]
    X_val = val_df[available].fillna(0).values.astype(np.float32)
    X_pool = pool_df[available].fillna(0).values.astype(np.float32)
    val_errors = (val_df["performance"] == 0).values.astype(float)

    scaler = StandardScaler()
    X_val_s = scaler.fit_transform(X_val)
    X_pool_s = scaler.transform(X_pool)

    knn = NearestNeighbors(n_neighbors=min(k, len(X_val_s)),
                           metric="euclidean", n_jobs=-1)
    knn.fit(X_val_s)
    distances, indices = knn.kneighbors(X_pool_s)

    knn_scores = np.zeros(len(X_pool_s))
    for i in range(len(X_pool_s)):
        w = 1.0 / (distances[i] + 1e-6)
        w /= w.sum()
        knn_scores[i] = np.dot(w, val_errors[indices[i]])

    # Normalize to [0,1] and combine
    def _norm(x):
        r = x.max() - x.min()
        return (x - x.min()) / (r + 1e-8) if r > 0 else np.zeros_like(x)

    combined = alpha * _norm(lc_scores) + (1 - alpha) * _norm(knn_scores)
    top_idx = pool_df.index[np.argsort(combined)[-n:]]
    return pool_df.loc[top_idx].copy()


def select_by_lc_semantic_adaptive(val_df: pd.DataFrame, pool_df: pd.DataFrame,
                                    feature_cols: List[str], n: int,
                                    k: int = 20) -> pd.DataFrame:
    """Select by hybrid LC + KNN with adaptive alpha = XGBoost val balanced accuracy.

    When XGBoost can predict val errors well (high bal-acc), lean toward semantic;
    when it can't, fall back toward pure LC.
    """
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import balanced_accuracy_score
    import xgboost as xgb

    available = [c for c in feature_cols if c in val_df.columns and c in pool_df.columns]

    # Compute adaptive alpha from XGBoost OOF balanced accuracy on val
    X_val = val_df[available].fillna(0)
    y_val = (val_df["performance"] == 0).astype(int)

    alpha = 0.5  # default fallback
    if y_val.sum() >= 3:
        model = train_xgboost_with_SMOTE(X_val, pd.Series(y_val.values))
        if model is not None:
            booster = model.get_booster()
            dmat = xgb.DMatrix(X_val)
            oof_probs = ensure_proba_2d(booster.predict(dmat))[:, 1]
            oof_preds = (oof_probs > 0.5).astype(int)
            bal_acc = balanced_accuracy_score(y_val, oof_preds)
            # alpha = bal_acc: high bal_acc -> trust semantic more
            # Clamp to [0.2, 0.8] to avoid extremes
            alpha = max(0.2, min(0.8, bal_acc))
            print(f"    Adaptive alpha = {alpha:.3f} (XGB val bal-acc = {bal_acc:.3f})")

    # LC component
    confidence = pool_df[["prob_neg", "prob_pos"]].max(axis=1).values
    lc_scores = 1.0 - confidence

    # KNN component
    X_val_arr = val_df[available].fillna(0).values.astype(np.float32)
    X_pool = pool_df[available].fillna(0).values.astype(np.float32)
    val_errors = (val_df["performance"] == 0).values.astype(float)

    scaler = StandardScaler()
    X_val_s = scaler.fit_transform(X_val_arr)
    X_pool_s = scaler.transform(X_pool)

    knn = NearestNeighbors(n_neighbors=min(k, len(X_val_s)),
                           metric="euclidean", n_jobs=-1)
    knn.fit(X_val_s)
    distances, indices = knn.kneighbors(X_pool_s)

    knn_scores = np.zeros(len(X_pool_s))
    for i in range(len(X_pool_s)):
        w = 1.0 / (distances[i] + 1e-6)
        w /= w.sum()
        knn_scores[i] = np.dot(w, val_errors[indices[i]])

    # Normalize and combine with adaptive alpha
    def _norm(x):
        r = x.max() - x.min()
        return (x - x.min()) / (r + 1e-8) if r > 0 else np.zeros_like(x)

    # alpha weights semantic (KNN), (1-alpha) weights LC (uncertainty)
    # High XGB bal-acc -> high alpha -> trust semantic more
    combined = (1 - alpha) * _norm(lc_scores) + alpha * _norm(knn_scores)
    top_idx = pool_df.index[np.argsort(combined)[-n:]]
    return pool_df.loc[top_idx].copy()


# ---------------------------------------------------------------------------
# Main iterative loop
# ---------------------------------------------------------------------------

def run_adaptive_iterative(exp_dir: str, method: str, batch_size: int = 50,
                           n_rounds: int = 20, seed: int = 42,
                           weight_interp_alpha: float = 0.0):
    exp_dir = Path(exp_dir)
    set_all_seeds(seed)

    print(f"\n{'='*60}")
    print(f"Adaptive Iterative AL: {exp_dir.name}")
    print(f"Method: {method}, Batch: {batch_size}, Rounds: {n_rounds}")
    if weight_interp_alpha > 0:
        print(f"Weight interpolation alpha: {weight_interp_alpha}")
    print(f"Total budget: {batch_size * n_rounds}")
    print(f"{'='*60}")

    # Load config
    config = load_config(exp_dir)
    text_col = config["data"]["text_col"]
    label_col = config["data"]["label_col"]
    model_cfg_dict = config["model"]
    exp_seed = config["exp"].get("seed", seed)

    # Load data
    train_df = pd.read_csv(exp_dir / "train.csv")
    val_df = pd.read_csv(exp_dir / "val.csv")
    test_df = pd.read_csv(exp_dir / "test.csv")
    pool_pred = pd.read_csv(exp_dir / "pool_predictions.csv")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, "
          f"Test: {len(test_df)}, Pool: {len(pool_pred)}")

    # Load pool features for semantic methods
    feature_cols = []
    pool_with_features = pool_pred.copy()
    val_with_features = None
    seed_test_predictions = []

    if method in ("xgb_transfer", "knn", "lc_semantic", "lc_semantic_adaptive"):
        pool_data_path = exp_dir / "clusters" / "0_data.csv"
        if not pool_data_path.exists():
            raise FileNotFoundError(f"Pool features not found: {pool_data_path}")

        pool_features = pd.read_csv(pool_data_path)
        feature_cols = get_feature_cols(pool_features)
        print(f"Features: {len(feature_cols)}")

        # Merge pool predictions with features (same row order)
        feat_data = pool_features[[c for c in feature_cols if c in pool_features.columns]]
        pool_with_features = pd.concat(
            [pool_pred.reset_index(drop=True), feat_data.reset_index(drop=True)],
            axis=1
        )

        # Load val features (try cached locations)
        val_features_loaded = False
        for subdir in ["label_free_transfer_shap", "label_free_transfer_knn_k20",
                       "label_free_transfer_lc_semantic_a0.5", "label_free_transfer",
                       "label_free_transfer_cache"]:
            vf_path = exp_dir / subdir / "val_features.csv"
            if vf_path.exists():
                val_feat_df = pd.read_csv(vf_path)
                print(f"Loaded val features from {vf_path}")
                val_features_loaded = True
                break

        if not val_features_loaded:
            raise FileNotFoundError(
                "Val features not found. Run label_free_transfer.py first for this exp_dir."
            )

        # Always compute fresh val predictions from seed_model.pth
        # (never trust cached predictions - best_model.pth may have been overwritten)
        print("Computing baseline predictions on val from seed_model.pth...")
        cfg_tmp = ModelCfg(
            adapter=model_cfg_dict["adapter"],
            name=model_cfg_dict["name"],
            ckpt_path=str(exp_dir / "seed_model.pth"),
            freeze_encoder=model_cfg_dict.get("freeze_encoder", False),
            max_len=model_cfg_dict.get("max_len", 512),
            batch_size=model_cfg_dict.get("batch_size", 32),
            epochs=1, lr=1e-5, early_patience=1, seed=exp_seed,
        )
        seed_model_path = exp_dir / "seed_model.pth"
        if not seed_model_path.exists():
            raise FileNotFoundError(
                f"seed_model.pth not found at {seed_model_path}. "
                "Run retrain_seed_baseline.py first."
            )
        adapter_cls = MODEL_REGISTRY[cfg_tmp.adapter]
        adapter = adapter_cls(cfg_tmp, device)
        adapter.prepare()
        adapter.model.load_state_dict(
            torch.load(seed_model_path, map_location=device)
        )
        adapter.model.eval()
        val_pred_out = predict_with_adapter(adapter, val_df, text_col, label_col)

        # Collect seed test predictions while model is loaded
        print("Collecting seed model test predictions...")
        seed_test_result = adapter.predict(test_df, text_col=text_col, label_col=label_col)
        seed_test_predictions = []
        for i in range(len(test_df)):
            seed_test_predictions.append({
                "index": int(i),
                "pred": int(seed_test_result["preds"][i]),
                "true_label": int(test_df[label_col].iloc[i]),
                "correct": int(seed_test_result["preds"][i] == test_df[label_col].iloc[i]),
            })

        # Save seed weights for weight interpolation (R1: mini-BCWI)
        if weight_interp_alpha > 0:
            prev_state_dict = {k: v.clone() for k, v in adapter.model.state_dict().items()}
            print(f"Saved seed model weights for interpolation (alpha={weight_interp_alpha})")

        del adapter
        torch.cuda.empty_cache()

        val_with_features = val_feat_df.copy()
        val_with_features["pred"] = val_pred_out["pred"].values
        val_with_features["prob_neg"] = val_pred_out["prob_neg"].values
        val_with_features["prob_pos"] = val_pred_out["prob_pos"].values
        val_with_features["performance"] = val_pred_out["performance"].values

    # Collect seed model test predictions for pure_lc (semantic methods handled above)
    seed_model_path = exp_dir / "seed_model.pth"
    if not seed_test_predictions and seed_model_path.exists():
        print("Collecting seed model test predictions...")
        cfg_seed = ModelCfg(
            adapter=model_cfg_dict["adapter"],
            name=model_cfg_dict["name"],
            ckpt_path=str(seed_model_path),
            freeze_encoder=model_cfg_dict.get("freeze_encoder", False),
            max_len=model_cfg_dict.get("max_len", 512),
            batch_size=model_cfg_dict.get("batch_size", 32),
            epochs=1, lr=1e-5, early_patience=1, seed=exp_seed,
        )
        adapter_cls_seed = MODEL_REGISTRY[cfg_seed.adapter]
        adapter_seed = adapter_cls_seed(cfg_seed, device)
        adapter_seed.prepare()
        adapter_seed.model.load_state_dict(
            torch.load(seed_model_path, map_location=device)
        )
        adapter_seed.model.eval()
        seed_test_result = adapter_seed.predict(test_df, text_col=text_col, label_col=label_col)
        for i in range(len(test_df)):
            seed_test_predictions.append({
                "index": int(i),
                "pred": int(seed_test_result["preds"][i]),
                "true_label": int(test_df[label_col].iloc[i]),
                "correct": int(seed_test_result["preds"][i] == test_df[label_col].iloc[i]),
            })
        # Save seed weights for weight interpolation (R1: mini-BCWI)
        if weight_interp_alpha > 0:
            prev_state_dict = {k: v.clone() for k, v in adapter_seed.model.state_dict().items()}
            print(f"Saved seed model weights for interpolation (alpha={weight_interp_alpha})")

        del adapter_seed
        torch.cuda.empty_cache()

    # Output directory (append alpha suffix to avoid overwriting non-interpolated results)
    method_dir = method
    if weight_interp_alpha > 0:
        method_dir = f"{method}_wi{weight_interp_alpha:.2f}"
    output_base = exp_dir / "adaptive_iterative_al" / method_dir
    output_base.mkdir(parents=True, exist_ok=True)

    # Track state
    current_train = train_df.copy()
    remaining_pool = pool_with_features.copy()
    round_results = []
    final_test_predictions = []

    # Reference baselines
    ref_accs = {}
    for name, fname in [("seed", "preds_baseline_no_aug.csv"),
                        ("oracle_lc", "preds_aug_lc.csv"),
                        ("oracle_det", "preds_aug_deterministic.csv")]:
        p = exp_dir / fname
        if p.exists():
            df = pd.read_csv(p)
            ref_accs[name] = float((df["pred"] == df[label_col]).mean())

    print(f"\nReference accuracies: {ref_accs}")
    val_error_rate = None
    if val_with_features is not None and "performance" in val_with_features.columns:
        val_error_rate = (val_with_features["performance"] == 0).mean()
        print(f"Initial val error rate: {val_error_rate:.2%}")
    print()

    for round_idx in range(n_rounds):
        round_start = time.time()
        n_remaining = len(remaining_pool)

        if n_remaining < batch_size:
            print(f"Round {round_idx+1}: Only {n_remaining} samples left, stopping.")
            break

        # --- Step 1: Select batch ---
        if method == "pure_lc":
            batch = select_by_lc(remaining_pool, batch_size)
        elif method == "xgb_transfer":
            batch = select_by_xgb(val_with_features, remaining_pool,
                                  feature_cols, batch_size)
        elif method == "knn":
            batch = select_by_knn(val_with_features, remaining_pool,
                                  feature_cols, batch_size)
        elif method == "lc_semantic":
            batch = select_by_lc_semantic(val_with_features, remaining_pool,
                                          feature_cols, batch_size)
        elif method == "lc_semantic_adaptive":
            batch = select_by_lc_semantic_adaptive(val_with_features, remaining_pool,
                                                    feature_cols, batch_size)
        else:
            raise ValueError(f"Unknown method: {method}")

        # Save selected indices for complementarity analysis
        selected_indices = [int(i) for i in batch.index.tolist()]

        # Count actual errors in batch
        batch_errors = 0
        if "performance" in batch.columns:
            batch_errors = int((batch["performance"] == 0).sum())

        # --- Step 2: Update training set ---
        aug_samples = batch[[text_col, label_col]].copy()
        current_train = pd.concat([current_train, aug_samples], ignore_index=True)

        # --- Step 3: Remove from remaining pool ---
        remaining_pool = remaining_pool.drop(batch.index)

        # --- Step 4: Retrain classifier ---
        tag = f"adaptive_{method}_r{round_idx+1}"
        model_path = output_base / f"{tag}_model.pth"

        cfg = ModelCfg(
            adapter=model_cfg_dict["adapter"],
            name=model_cfg_dict["name"],
            ckpt_path=str(model_path),
            freeze_encoder=model_cfg_dict.get("freeze_encoder", False),
            max_len=model_cfg_dict.get("max_len", 512),
            batch_size=model_cfg_dict.get("batch_size", 32),
            epochs=model_cfg_dict.get("epochs", 12),
            lr=model_cfg_dict.get("lr", 2e-5),
            early_patience=model_cfg_dict.get("early_patience", 4),
            seed=exp_seed,
        )

        set_all_seeds(exp_seed)
        result = _retrain_and_eval(
            tag=tag,
            adapter_cls=MODEL_REGISTRY[cfg.adapter],
            model_cfg=cfg,
            device=device,
            train_df=current_train,
            val_df=val_df,
            test_df=test_df,
            text_col=text_col,
            label_col=label_col,
            out_dir=str(output_base),
        )

        acc = result["metrics"]["accuracy"]
        adapter = result.get("trained_adapter")

        # --- Step 4b: Weight interpolation (R1: mini-BCWI) ---
        if weight_interp_alpha > 0 and adapter is not None:
            new_sd = adapter.model.state_dict()
            interpolated_sd = {}
            for k in new_sd:
                interpolated_sd[k] = (
                    weight_interp_alpha * prev_state_dict[k]
                    + (1 - weight_interp_alpha) * new_sd[k]
                )
            adapter.model.load_state_dict(interpolated_sd)
            adapter.model.eval()

            # Re-evaluate test accuracy after interpolation
            test_result_wi = adapter.predict(test_df, text_col=text_col, label_col=label_col)
            acc_interp = float((test_result_wi["preds"] == test_df[label_col].values).mean())
            print(f"  Round {round_idx+1}: acc before interp={acc:.4f}, after={acc_interp:.4f}")
            acc = acc_interp

            # Update prev_state_dict to interpolated weights for next round
            prev_state_dict = {k: v.clone() for k, v in interpolated_sd.items()}

        # --- Step 5: Update val predictions (all methods need this) ---
        if adapter is not None and val_with_features is not None:
            val_result = adapter.predict(val_df, text_col=text_col, label_col=label_col)
            val_with_features["pred"] = val_result["preds"]
            val_with_features["prob_neg"] = val_result["probs"][:, 0]
            val_with_features["prob_pos"] = val_result["probs"][:, 1]
            val_with_features["performance"] = (
                val_with_features["pred"] == val_with_features[label_col]
            ).astype(int)
            val_error_rate = (val_with_features["performance"] == 0).mean()

        # --- Step 6: Update pool predictions (LC methods) ---
        if adapter is not None and method in ("pure_lc", "lc_semantic", "lc_semantic_adaptive"):
            if len(remaining_pool) > 0:
                pool_for_pred = remaining_pool[[text_col, label_col]].copy()
                pool_result = adapter.predict(pool_for_pred, text_col=text_col,
                                              label_col=label_col)
                remaining_pool = remaining_pool.copy()
                remaining_pool["pred"] = pool_result["preds"]
                remaining_pool["prob_neg"] = pool_result["probs"][:, 0]
                remaining_pool["prob_pos"] = pool_result["probs"][:, 1]
                remaining_pool["performance"] = (
                    remaining_pool["pred"] == remaining_pool[label_col]
                ).astype(int)

        # --- Step 7a: Save test predictions on final round ---
        if round_idx == n_rounds - 1 and adapter is not None:
            print("\nCollecting test predictions from final model...")
            test_result = adapter.predict(test_df, text_col=text_col, label_col=label_col)
            final_test_predictions = []
            for i in range(len(test_df)):
                final_test_predictions.append({
                    "index": int(i),
                    "pred": int(test_result["preds"][i]),
                    "true_label": int(test_df[label_col].iloc[i]),
                    "correct": int(test_result["preds"][i] == test_df[label_col].iloc[i]),
                })

        # --- Step 7: Cleanup GPU and disk ---
        del adapter
        torch.cuda.empty_cache()

        # Delete model checkpoint
        if model_path.exists():
            model_path.unlink()

        # Delete prediction CSV
        preds_path = output_base / f"preds_{tag}.csv"
        if preds_path.exists():
            preds_path.unlink()

        round_time = time.time() - round_start

        # Record
        round_info = {
            "round": round_idx + 1,
            "accuracy": acc,
            "train_size": len(current_train),
            "n_added_cumulative": (round_idx + 1) * batch_size,
            "batch_errors": batch_errors,
            "batch_precision": batch_errors / batch_size if batch_size > 0 else 0,
            "remaining_pool": len(remaining_pool),
            "val_error_rate": float(val_error_rate) if val_error_rate is not None else None,
            "round_time_sec": round(round_time, 1),
            "selected_indices": selected_indices,
        }
        round_results.append(round_info)

        print(f"  Round {round_idx+1}/{n_rounds}: acc={acc:.4f}, "
              f"batch_errors={batch_errors}/{batch_size}, "
              f"val_err={val_error_rate:.2%}" if val_error_rate else "",
              f"  ({round_time:.0f}s)")

    # --- Save results ---
    output = {
        "config": {
            "method": method,
            "batch_size": batch_size,
            "n_rounds": n_rounds,
            "total_budget": batch_size * n_rounds,
            "seed": seed,
            "exp_seed": exp_seed,
            "exp_dir": str(exp_dir),
            "dataset": exp_dir.name,
            "weight_interp_alpha": weight_interp_alpha,
        },
        "reference_accuracies": ref_accs,
        "rounds": round_results,
        "seed_test_predictions": seed_test_predictions,
        "test_predictions": final_test_predictions,
    }

    results_path = output_base / "results.json"
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # --- Print summary ---
    print(f"\n{'='*60}")
    print(f"SUMMARY: {exp_dir.name} / {method}")
    print(f"{'='*60}")
    print(f"{'Round':>6} | {'Added':>6} | {'Acc':>8} | {'Batch Err':>10} | {'Val Err':>8}")
    print(f"{'-'*6}-+-{'-'*6}-+-{'-'*8}-+-{'-'*10}-+-{'-'*8}")
    for r in round_results:
        val_err_str = f"{r['val_error_rate']:.2%}" if r["val_error_rate"] else "N/A"
        print(f"{r['round']:>6} | {r['n_added_cumulative']:>6} | {r['accuracy']:>8.4f} | "
              f"{r['batch_errors']:>4}/{batch_size:<4} | {val_err_str:>8}")

    if ref_accs:
        print("\nReferences:")
        for name, acc in ref_accs.items():
            print(f"  {name}: {acc:.4f}")
        final_acc = round_results[-1]["accuracy"] if round_results else 0
        if "seed" in ref_accs:
            gain = final_acc - ref_accs["seed"]
            print(f"  Practical gain (final - seed): {gain:+.4f}")
        if "oracle_lc" in ref_accs:
            gap = ref_accs["oracle_lc"] - final_acc
            print(f"  Transfer gap (oracle_lc - final): {gap:+.4f}")

    return output


def main():
    parser = argparse.ArgumentParser(
        description="Adaptive Iterative Label-Free Active Learning"
    )
    parser.add_argument("--exp_dir", type=str, required=True,
                        help="Experiment directory (e.g., runs/imdb_1_static)")
    parser.add_argument("--method", type=str, required=True, choices=METHODS,
                        help="Selection method")
    parser.add_argument("--batch_size", type=int, default=50)
    parser.add_argument("--n_rounds", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weight_interp_alpha", type=float, default=0.0,
                        help="Weight interpolation alpha (0=disabled, 0.3=30%% prev weights)")

    args = parser.parse_args()
    run_adaptive_iterative(
        exp_dir=args.exp_dir,
        method=args.method,
        batch_size=args.batch_size,
        n_rounds=args.n_rounds,
        seed=args.seed,
        weight_interp_alpha=args.weight_interp_alpha,
    )


if __name__ == "__main__":
    main()
