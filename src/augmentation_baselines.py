from __future__ import annotations
import os
import json
import warnings
from typing import Dict, Any, Optional, List
from datetime import datetime
import time

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import pairwise_distances, accuracy_score
try:
    from scipy.stats import binomtest as binom_test
except Exception:
    binom_test = None

import traceback
from result_analysis import generate_basic_shap_exemplars
from utils import set_all_seeds


# ─────────────────────────────
# Small utilities
# ─────────────────────────────

def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def _logloss_binary(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    eps = 1e-12
    p = np.clip(p, eps, 1 - eps)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))

def evaluate_metrics(labels: np.ndarray, preds: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, roc_auc_score, precision_recall_curve, auc, f1_score
    out: Dict[str, float] = {}
    out["accuracy"] = float(accuracy_score(labels, preds))
    num_classes = probs.shape[1] if len(probs.shape) > 1 else 2
    
    try:
        if num_classes == 2:
            out["roc_auc"] = float(roc_auc_score(labels, probs[:, 1]))
            prec, rec, _ = precision_recall_curve(labels, probs[:, 1])
            out["pr_auc"] = float(auc(rec, prec))
        else:
            out["roc_auc"] = float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))
            out["pr_auc"] = float("nan") # PR-AUC less standard for multiclass
    except Exception:
        out["roc_auc"] = float("nan")
        out["pr_auc"] = float("nan")
        
    out["macro_f1"] = float(f1_score(labels, preds, average="macro"))
    return out

def evaluate_binary(labels: np.ndarray, preds: np.ndarray, pos_probs: np.ndarray) -> Dict[str, float]:
    """Legacy wrapper for binary evaluation."""
    # Ensure pos_probs is 2D [N, 2] for evaluate_metrics if it's currently 1D
    if pos_probs.ndim == 1:
        probs = np.column_stack([1 - pos_probs, pos_probs])
    else:
        probs = pos_probs
    return evaluate_metrics(labels, preds, probs)

def significance_mcnemar(y_true: np.ndarray, a_pred: np.ndarray, b_pred: np.ndarray) -> Dict[str, Any]:
    n01 = int(((a_pred != y_true) & (b_pred == y_true)).sum())
    n10 = int(((a_pred == y_true) & (b_pred != y_true)).sum())
    out = {"n01": n01, "n10": n10, "p_value": None}
    if binom_test is not None and (n01 + n10) > 0:
        k = min(n01, n10)
        n = n01 + n10
        out["p_value"] = float(binom_test(k, n, p=0.5, alternative="two-sided").pvalue)
    return out

def _select_top_n(df: pd.DataFrame, score_col: str, n: int, ascending: bool,
                  label_col: str, seed: int, class_balance: bool = False) -> pd.DataFrame:
    if n <= 0:
        return df.iloc[0:0]
    if not class_balance:
        return df.sort_values(score_col, ascending=ascending).head(n)
    
    # Stratified selection to maintain label distribution
    total_samples = len(df)
    counts = df[label_col].value_counts()
    ratios = counts / total_samples
    
    parts = []
    remaining_budget = n
    
    # Sort labels to be deterministic
    labels = sorted(ratios.index.tolist())
    for i, label in enumerate(labels):
        if i == len(labels) - 1:
            n_label = remaining_budget
        else:
            n_label = min(int(round(n * ratios[label])), remaining_budget)
            n_label = min(n_label, counts[label])
        
        remaining_budget -= n_label
        part = df[df[label_col] == label].sort_values(score_col, ascending=ascending).head(n_label)
        parts.append(part)
        
    out = pd.concat(parts).sample(frac=1, random_state=seed)
    return out

def _ensure_columns(df: pd.DataFrame, cols: List[str]):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in DataFrame: {missing}")

def _compute_and_save_overlaps_safe(selectors: Dict[str, pd.DataFrame],
                                    out_dir: str,
                                    text_col: str):
    """Compute and save overlap matrices for selected samples (never crashes)."""
    try:
        print("--- Computing sample overlaps... ---")
        # 1. Get method names (keys) sorted
        # We assume full_pool_train is already popped/removed, but we filter just in case
        keys = sorted([k for k in selectors.keys() if k != 'full_pool_train'])
        n_methods = len(keys)
        
        if n_methods < 2:
            print("Not enough selectors to compare overlaps.")
            return

        # 2. Pre-compute sets for O(1) lookup
        # We cast to string to ensure matching types
        sets = {}
        valid_keys = []
        for k in keys:
            df = selectors[k]
            if text_col in df.columns:
                sets[k] = set(df[text_col].astype(str))
                valid_keys.append(k)
        
        keys = valid_keys
        n = len(keys)
        
        # 3. Initialize matrices
        count_matrix = np.zeros((n, n), dtype=int)
        percent_matrix = np.zeros((n, n), dtype=float)
        
        # 4. Compute Intersections
        for i, k1 in enumerate(keys):
            len_a = len(sets[k1])
            
            for j, k2 in enumerate(keys):
                if i == j:
                    overlap = len_a
                elif j < i:
                    # Symmetric optimization
                    overlap = count_matrix[j, i]
                else:
                    overlap = len(sets[k1].intersection(sets[k2]))
                
                count_matrix[i, j] = overlap
                
                # Percent of A that is also in B
                if len_a > 0:
                    percent_matrix[i, j] = (overlap / len_a) * 100
                else:
                    percent_matrix[i, j] = 0.0

        # 5. Save Results
        df_counts = pd.DataFrame(count_matrix, index=keys, columns=keys)
        df_percents = pd.DataFrame(percent_matrix, index=keys, columns=keys)
        
        df_counts.to_csv(os.path.join(out_dir, 'overlap_comparison_counts.csv'))
        df_percents.to_csv(os.path.join(out_dir, 'overlap_comparison_percentages.csv'))
        
        print(f"Overlap tables saved to {out_dir}")

    except Exception as e:
        # Catch ALL errors (KeyError, IOError, MemoryError) so the run continues
        print(f"!! WARNING: Overlap comparison failed. Continuing experiment. Error: {e}")
        traceback.print_exc() 

# ─────────────────────────────
# Baselines: selectors returning a DataFrame subset of pool_pred
# ─────────────────────────────

def bl_random(pool_pred: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    return pool_pred.sample(n=min(n, len(pool_pred)), random_state=seed)

def _extract_probs(df):
    prob_cols = sorted([c for c in df.columns if c.startswith('prob_') and c[5:].isdigit()], key=lambda x: int(x[5:]))
    if prob_cols:
        return df[prob_cols].to_numpy()
    return df[["prob_neg", "prob_pos"]].to_numpy()

def bl_least_confidence(pool_pred: pd.DataFrame, n: int, label_col: str, seed: int) -> pd.DataFrame:
    if "confidence" in pool_pred.columns:
        score = 1 - pool_pred["confidence"].to_numpy()
    else:
        probs = _extract_probs(pool_pred)
        score = 1 - probs.max(axis=1)  # higher = more uncertain
    df = pool_pred.assign(score=score)
    return _select_top_n(df, "score", n, ascending=False, label_col=label_col, seed=seed)

def bl_smallest_margin(pool_pred: pd.DataFrame, n: int, label_col: str, seed: int) -> pd.DataFrame:
    if "margin" in pool_pred.columns:
        margin = pool_pred["margin"].to_numpy()
    else:
        probs = _extract_probs(pool_pred)
        sorted_probs = np.sort(probs, axis=1)
        margin = (sorted_probs[:, -1] - sorted_probs[:, -2]) if probs.shape[1] > 1 else np.zeros(len(probs))
    df = pool_pred.assign(score=margin)
    return _select_top_n(df, "score", n, ascending=True, label_col=label_col, seed=seed)

def bl_entropy(pool_pred: pd.DataFrame, n: int, label_col: str, seed: int) -> pd.DataFrame:
    probs = _extract_probs(pool_pred)
    ent = -(probs * np.log(probs + 1e-12)).sum(axis=1)
    df = pool_pred.assign(score=ent)
    return _select_top_n(df, "score", n, ascending=False, label_col=label_col, seed=seed)

def bl_confident_wrong(pool_pred: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    df = pool_pred[pool_pred["performance"] == 0].copy()
    if len(df) == 0:
        return pool_pred.iloc[0:0]
    if "confidence" in df.columns:
        conf = df["confidence"].to_numpy()
    else:
        probs = _extract_probs(df)
        conf = probs.max(axis=1)
    df = df.assign(score=conf)
    return df.sort_values("score", ascending=False).head(min(n, len(df)))


def bl_anchor_moderate(pool_pred: pd.DataFrame, n: int, label_col: str, seed: int,
                       conf_low: float = 0.75, conf_high: float = 0.90) -> pd.DataFrame:
    """Select anchor samples: correct predictions with moderate confidence (0.75-0.90)."""
    # Filter for correct predictions only
    df = pool_pred[pool_pred["performance"] == 1].copy()
    if len(df) == 0:
        warnings.warn("[ANCHOR] No correct predictions found; returning empty.")
        return pool_pred.iloc[0:0]

    # Calculate confidence
    if "confidence" in df.columns:
        conf = df["confidence"].to_numpy()
    else:
        probs = _extract_probs(df)
        conf = probs.max(axis=1)
    df = df.assign(confidence=conf)

    # Filter by moderate confidence range
    df_moderate = df[(df["confidence"] >= conf_low) & (df["confidence"] <= conf_high)].copy()

    if len(df_moderate) < n:
        warnings.warn(f"[ANCHOR] Only {len(df_moderate)} samples in range [{conf_low}, {conf_high}]. "
                     f"Using all available + filling from nearby confidence.")
        # Expand range if needed - prioritize samples closest to the target range
        df_sorted = df.copy()
        # Score by distance from target range midpoint
        target_mid = (conf_low + conf_high) / 2
        df_sorted["dist_from_target"] = np.abs(df_sorted["confidence"] - target_mid)
        df_moderate = df_sorted.sort_values("dist_from_target").head(n)

    # Select top N (prefer higher confidence within range for stability)
    return df_moderate.sort_values("confidence", ascending=False).head(min(n, len(df_moderate)))


def bl_anchor_repair_moderate(pool_pred: pd.DataFrame,
                              deterministic_exemplars: pd.DataFrame,
                              text_col: str,
                              label_col: str,
                              n: int,
                              seed: int,
                              anchor_ratio: float = 0.5,
                              conf_low: float = 0.75,
                              conf_high: float = 0.90) -> pd.DataFrame:
    """Combine semantic error samples with moderate-confidence correct samples."""
    # Calculate budget split
    n_anchor = int(n * anchor_ratio)
    n_hard = n - n_anchor

    # 1. Select semantic error samples (hard samples from deterministic)
    hard_samples = deterministic_exemplars[[text_col, label_col]].head(n_hard)

    # 2. Select anchor samples (moderate-confidence correct)
    # Exclude samples already in hard_samples to avoid duplicates
    remaining_pool = pool_pred[~pool_pred[text_col].isin(hard_samples[text_col])]
    anchor_samples = bl_anchor_moderate(remaining_pool, n_anchor, label_col, seed, conf_low, conf_high)
    anchor_samples = anchor_samples[[text_col, label_col]]

    # 3. Combine
    combined = pd.concat([hard_samples, anchor_samples], ignore_index=True)

    # 4. Handle deficit if not enough anchors
    if len(combined) < n:
        deficit = n - len(combined)
        warnings.warn(f"[ANCHOR_REPAIR] Deficit of {deficit} samples. Filling with more deterministic samples.")
        extra_hard = deterministic_exemplars[~deterministic_exemplars[text_col].isin(combined[text_col])]
        extra_hard = extra_hard[[text_col, label_col]].head(deficit)
        combined = pd.concat([combined, extra_hard], ignore_index=True)

    # Shuffle and return
    return combined.sample(frac=1, random_state=seed).head(n)



def bl_high_loss(pool_pred: pd.DataFrame, n: int, label_col: str, seed: int) -> pd.DataFrame:
    y = pool_pred[label_col].to_numpy()
    probs = _extract_probs(pool_pred)
    
    # Calculate per-sample log loss
    # log_loss usually returns average loss. We need to do it manually or via a trick
    # P is N x K, Y is N. We want -log(P[i, Y[i]])
    N = len(y)
    K = probs.shape[1]
    y_clipped = np.clip(y, 0, K - 1).astype(int) # safeguard
    pred_probs_for_true_class = probs[np.arange(N), y_clipped]
    ll = -np.log(np.clip(pred_probs_for_true_class, 1e-15, 1.0))

    df = pool_pred.assign(score=ll)
    return _select_top_n(df, "score", n, ascending=False, label_col=label_col, seed=seed)

def bl_density_outliers(pool_pred: pd.DataFrame, n: int, label_col: str, seed: int,
                        pool_embeddings: Optional[np.ndarray], knn_k: int = 10) -> pd.DataFrame:
    if pool_embeddings is None:
        warnings.warn("[DENS] pool_embeddings=None; skipping density outliers.")
        return pool_pred.iloc[0:0]
    nn = NearestNeighbors(n_neighbors=min(knn_k, len(pool_embeddings)), metric="cosine").fit(pool_embeddings)
    dists, _ = nn.kneighbors(pool_embeddings)
    score = dists.mean(axis=1)  # higher = sparser region
    df = pool_pred.assign(score=score)
    return _select_top_n(df, "score", n, ascending=False, label_col=label_col, seed=seed)

def _kcenter_greedy(train_emb: np.ndarray, pool_emb: np.ndarray, budget: int, seed: int) -> np.ndarray:
    """Greedy farthest-first selection maximizing coverage."""
    rng = np.random.default_rng(seed)
    if pool_emb.shape[0] == 0 or budget <= 0:
        return np.array([], dtype=int)

    # initial coverage: distance to TRAIN (if present)
    if train_emb is not None and len(train_emb) > 0:
        dmin = pairwise_distances(pool_emb, train_emb, metric="cosine").min(axis=1)
    else:
        # no train coverage known; start fresh
        ridx = int(rng.integers(len(pool_emb)))
        dmin = pairwise_distances(pool_emb, pool_emb[ridx:ridx+1], metric="cosine").ravel()

    centers = []
    for _ in range(min(budget, len(pool_emb))):
        idx = int(np.argmax(dmin))
        centers.append(idx)
        # update coverage
        dnew = pairwise_distances(pool_emb, pool_emb[idx:idx+1], metric="cosine").ravel()
        dmin = np.minimum(dmin, dnew)
        # set chosen index to -inf so we don't pick it again
        dmin[idx] = -np.inf
    return np.array(centers, dtype=int)

def bl_kcenter(pool_pred: pd.DataFrame, n: int, label_col: str, seed: int,
               train_embeddings: Optional[np.ndarray], pool_embeddings: Optional[np.ndarray]) -> pd.DataFrame:
    if pool_embeddings is None:
        warnings.warn("[KCTR] pool_embeddings=None; skipping k-center.")
        return pool_pred.iloc[0:0]
    idxs = _kcenter_greedy(train_embeddings, pool_embeddings, n, seed)
    return pool_pred.iloc[idxs]


def bl_miscalibration_bins(pool_pred: pd.DataFrame, n: int, label_col: str, seed: int, nbins: int = 10) -> pd.DataFrame:
    df = pool_pred.copy()
    if len(df) == 0 or n <= 0:
        return df.iloc[0:0]
    if "confidence" in df.columns:
        conf = df["confidence"].to_numpy()
    else:
        probs = _extract_probs(df)
        conf = probs.max(axis=1)
        
    bins = np.minimum((conf * nbins).astype(int), nbins - 1)
    df["__bin"] = bins
    df["__conf"] = conf
    # bin stats
    stats = df.groupby("__bin").apply(
        lambda g: pd.Series({
            "acc": float((g["pred"].to_numpy() == g[label_col].to_numpy()).mean()) if len(g) else 0.0,
            "conf": float(g["__conf"].mean()) if len(g) else 0.0,
            "n": len(g)
        })
    )
    stats["gap"] = (stats["acc"] - stats["conf"]).abs()
    mass = stats["gap"] * stats["n"]
    if mass.sum() <= 0:
        return df.sample(n=min(n, len(df)), random_state=seed)
    alloc = (mass / mass.sum() * n).round().astype(int)
    picked = []
    
    if "margin" not in df.columns:
        probs = _extract_probs(df)
        sorted_probs = np.sort(probs, axis=1)
        df["margin"] = (sorted_probs[:, -1] - sorted_probs[:, -2]) * 0.5 if probs.shape[1] > 1 else 0.0
        
    for b, m in alloc.items():
        g = df[df["__bin"] == b].copy()
        if len(g) == 0 or m <= 0:
            continue
        picked.append(g.sort_values("margin", ascending=True).head(int(m)))
    if picked:
        out = pd.concat(picked).sample(frac=1, random_state=seed)
        return out.head(n)
    return df.sample(n=min(n, len(df)), random_state=seed)

def bl_cluster_failure_rate(pool_pred: pd.DataFrame, n: int, label_col: str, seed: int) -> pd.DataFrame:
    """Allocate budget by cluster failure rate, pick lowest-margin points."""
    if "cluster" not in pool_pred.columns:
        warnings.warn("[CFAIL] 'cluster' not in pool_pred; skipping.")
        return pool_pred.iloc[0:0]
    df = pool_pred.copy()
    # failure=1-performance
    df["__fail"] = 1 - df["performance"]
    grp = df.groupby("cluster")["__fail"].agg(["mean", "count"]).rename(columns={"mean": "fail_rate", "count": "n"})
    mass = grp["fail_rate"] * grp["n"]
    if mass.sum() <= 0:
        return df.sample(n=min(n, len(df)), random_state=seed)
    alloc = (mass / mass.sum() * n).round().astype(int)
    out_parts = []
    
    if "margin" not in df.columns:
        probs = _extract_probs(df)
        sorted_probs = np.sort(probs, axis=1)
        df["margin"] = (sorted_probs[:, -1] - sorted_probs[:, -2]) * 0.5 if probs.shape[1] > 1 else 0.0
        
    for cid, m in alloc.items():
        g = df[df["cluster"] == cid].copy()
        if len(g) == 0 or m <= 0:
            continue
        out_parts.append(g.sort_values("margin", ascending=True).head(int(m)))
    if out_parts:
        out = pd.concat(out_parts).sample(frac=1, random_state=seed)
        return out.head(n)
    return df.sample(n=min(n, len(df)), random_state=seed)

def bl_knn_label_purity(pool_pred: pd.DataFrame, n: int, label_col: str, seed: int,
                        pool_embeddings: Optional[np.ndarray], knn_k: int = 10) -> pd.DataFrame:
    """Select points with low kNN label purity (ambiguous/borderline)."""
    if pool_embeddings is None:
        warnings.warn("[KPUR] pool_embeddings=None; skipping.")
        return pool_pred.iloc[0:0]
    nn = NearestNeighbors(n_neighbors=min(knn_k, len(pool_embeddings)), metric="cosine").fit(pool_embeddings)
    _, idxs = nn.kneighbors(pool_embeddings)
    labels = pool_pred[label_col].to_numpy()
    purity = []
    for row in idxs:
        neigh = labels[row]
        purity.append((neigh == neigh[0]).mean())  # share label with anchor (simple variant)
    df = pool_pred.assign(score=np.array(purity))
    return _select_top_n(df, "score", n, ascending=True, label_col=label_col, seed=seed)  # lower purity first

def bl_cfail_margin(pool_pred, n, label_col, seed):
    import numpy as np
    import pandas as pd
    if "cluster" not in pool_pred.columns:
        return pool_pred.iloc[0:0]
    df = pool_pred.copy()
    df["__fail"] = 1 - df["performance"]
    grp = df.groupby("cluster")["__fail"].agg(["mean","count"])
    mass = grp["mean"] * grp["count"]
    if mass.sum() <= 0:  # fallback
        return df.sample(n=min(n, len(df)), random_state=seed)
    alloc = (mass / mass.sum() * n).round().astype(int)
    parts=[]
    
    if "margin" not in df.columns:
        probs = _extract_probs(df)
        sorted_probs = np.sort(probs, axis=1)
        df["margin"] = (sorted_probs[:, -1] - sorted_probs[:, -2]) * 0.5 if probs.shape[1] > 1 else 0.0
        
    for cid, m in alloc.items():
        g = df[df["cluster"]==cid].copy()
        if len(g)==0 or m<=0: continue
        parts.append(g.sort_values("margin", ascending=True).head(int(m)))
    return (pd.concat(parts).sample(frac=1, random_state=seed).head(n)) if parts else df.sample(n=min(n,len(df)), random_state=seed)

def gate_by_mid_margin(df, low=0.15, high=0.35):
    if "margin" in df.columns:
        m = df["margin"].to_numpy()
    else:
        probs = _extract_probs(df)
        sorted_probs = np.sort(probs, axis=1)
        m = (sorted_probs[:, -1] - sorted_probs[:, -2]) * 0.5 if probs.shape[1] > 1 else np.zeros(len(df))
    return df[(m >= low) & (m <= high)]


# Unused
def bl_det_midmargin(deterministic_exemplars, pool_pred, text_col, label_col, n, seed):
    df = deterministic_exemplars[[text_col, label_col]].merge(
        pool_pred[[text_col,"prob_pos"]], on=text_col, how="left"
    )
    df = gate_by_mid_margin(df, 0.15, 0.35)
    if len(df) < n:
        # top up with nearest (by margin) from the remaining det set
        rest = deterministic_exemplars[[text_col, label_col]].merge(
            pool_pred[[text_col,"prob_pos"]], on=text_col, how="left"
        )
        rest["__dist"] = (rest["prob_pos"]-0.5).abs()
        need = n - len(df)
        df = pd.concat([df, rest.sort_values("__dist").head(need)], ignore_index=True)
    return df.sample(frac=1, random_state=seed)[[text_col,label_col]].head(n)


def bl_mix50_random_lc(pool_pred, text_col, label_col, n, seed):
    """Select 50% random + 50% LC (no overlap). Control for Protocol III."""
    n_lc_target = n // 2
    n_rand_target = n - n_lc_target

    # 1. Random half
    rand_part = bl_random(pool_pred, n_rand_target, seed)[[text_col, label_col]]

    # 2. LC half from remaining pool (no overlap)
    remaining_pool = pool_pred[~pool_pred.index.isin(rand_part.index)]
    lc_part = bl_least_confidence(remaining_pool, n_lc_target, label_col, seed)[[text_col, label_col]]

    mix = pd.concat([rand_part, lc_part])
    return mix.sample(frac=1, random_state=seed).head(n)


def bl_mix50_lc_det(pool_pred, deterministic_exemplars, text_col, label_col, n, seed):
    """Select 50% deterministic + 50% LC (no overlap)."""
    # 1. Define targets
    n_lc_target = n // 2
    n_det_target = n - n_lc_target

    # 2. Select Deterministic Exemplars (Top available up to target)
    # We take as many as possible up to n_det_target
    limit = min(n_det_target, len(deterministic_exemplars))
    b = deterministic_exemplars[[text_col, label_col]].head(limit)
    
    # 3. Prepare pool for LC selection
    # We MUST exclude the samples we just picked for 'b' to avoid duplicates
    # and preserve the count.
    remaining_pool = pool_pred[~pool_pred[text_col].isin(b[text_col])]
    
    # 4. Select Least Confidence from the REMAINING pool
    # We strictly take n_lc_target. 
    a = bl_least_confidence(remaining_pool, n_lc_target, label_col, seed)[[text_col, label_col]]
    
    # 5. Combine
    mix = pd.concat([a, b])
    
    # 6. Final Top-up (Only needed if deterministic_exemplars ran out)
    # If len(b) was smaller than n_det_target, we are short on samples.
    # We fill the deficit with more Least Confidence samples.
    if len(mix) < n:
        deficit = n - len(mix)
        print(f"mix50 had a deficit of {deficit} samples and topped up from lc")
        # Exclude what we have already selected in 'mix'
        pool_for_topup = pool_pred[~pool_pred[text_col].isin(mix[text_col])]
        
        extra = bl_least_confidence(pool_for_topup, deficit, label_col, seed)
        mix = pd.concat([mix, extra[[text_col, label_col]]])

    # Return shuffled final set
    return mix.sample(frac=1, random_state=seed).head(n)


def adaptive_weight_from_lift(lift: float, min_weight: float = 0.2, max_weight: float = 0.8) -> float:
    """Compute adaptive weight from lift: weight = clip(lift/2, min_weight, max_weight)."""
    weight = lift / 2.0
    return np.clip(weight, min_weight, max_weight)


def bl_adaptive_hybrid(pool_pred: pd.DataFrame,
                       deterministic_exemplars: pd.DataFrame,
                       text_col: str,
                       label_col: str,
                       n: int,
                       seed: int,
                       lift: float = 1.0) -> pd.DataFrame:
    """Adaptive hybrid selection: weight semantic more when lift is higher."""
    semantic_weight = adaptive_weight_from_lift(lift)

    n_semantic = int(n * semantic_weight)
    n_lc = n - n_semantic

    print(f"[ADAPTIVE] Lift={lift:.2f}x → semantic_weight={semantic_weight:.1%} "
          f"(n_semantic={n_semantic}, n_lc={n_lc})")

    # Select top semantic samples
    semantic_picked = deterministic_exemplars[[text_col, label_col]].head(n_semantic)

    # Select LC samples that don't overlap with semantic
    remaining_pool = pool_pred[~pool_pred[text_col].isin(semantic_picked[text_col])]
    lc_samples = bl_least_confidence(remaining_pool, n_lc, label_col, seed)
    lc_picked = lc_samples[[text_col, label_col]]

    # Combine
    combined = pd.concat([semantic_picked, lc_picked], ignore_index=True)

    # Fill deficit if needed
    if len(combined) < n:
        deficit = n - len(combined)
        print(f"[ADAPTIVE] Filling deficit of {deficit} samples from semantic")
        extra = deterministic_exemplars[~deterministic_exemplars[text_col].isin(combined[text_col])]
        extra = extra[[text_col, label_col]].head(deficit)
        combined = pd.concat([combined, extra], ignore_index=True)

    # Shuffle and return
    return combined.sample(frac=1, random_state=seed).head(n)


def bl_el2n(pool_pred: pd.DataFrame, n: int, label_col: str, seed: int) -> pd.DataFrame:
    """EL2N selection: L2-norm of prediction error, filtering top 3% as noise."""
    # Ensure required columns are present
    _ensure_columns(pool_pred, ["prob_pos", label_col])
    
    p = pool_pred["prob_pos"].to_numpy()
    y = pool_pred[label_col].to_numpy()

    # 1. Create the predicted probability vector: [prob_neg, prob_pos]
    # Shape: (N, 2)
    pred_probs = np.stack([1 - p, p], axis=-1)
    
    # 2. Create the one-hot true label vector: [1-y, y]
    # Shape: (N, 2)
    true_onehot = np.stack([1 - y, y], axis=-1)
    
    # 3. Calculate the squared L2-norm (sum of squared differences)
    # This computes ||f(x; theta) - y_onehot||^2
    # Shape: (N,)
    el2n_scores = np.sqrt(np.sum((pred_probs - true_onehot)**2, axis=-1))
    
    df = pool_pred.assign(score=el2n_scores)

    # Sort by score descending so the highest errors are at the top
    df = df.sort_values(by="score", ascending=False)
    
    # Calculate the number of samples to drop (3% of the pool)
    n_drop = int(len(df) * 0.03)
    
    # Filter away the top 3% (possible noise)
    # We take the slice starting from n_drop to the end
    df_filtered = df.iloc[n_drop:].copy()
    
    # Select top N from the *filtered* pool
    # Since df_filtered is already sorted, _select_top_n will grab the 
    # highest remaining scores (the "hard" samples that aren't noise).
    return _select_top_n(df_filtered, "score", n, ascending=False, label_col=label_col, seed=seed)

def audit_selection_sets(selectors, text_col, label_col):
    for name, df in selectors.items():
        n = len(df)
        pos = float(df[label_col].mean()) if label_col in df else float("nan")
        dups = int(df[text_col].duplicated().sum())
        print(f"{name:18s} | N={n:5d} | pos_ratio={pos:5.3f} | dup_texts={dups}")


def compute_churn_metrics(y_true: np.ndarray,
                          baseline_preds: np.ndarray,
                          method_preds: np.ndarray) -> Dict[str, Any]:
    """Compute churn metrics: fixed, broken, net improvement, churn rate, stability ratio."""
    # Correctness arrays
    baseline_correct = (baseline_preds == y_true)
    method_correct = (method_preds == y_true)

    # Core metrics
    fixed = int((~baseline_correct & method_correct).sum())  # Was wrong, now correct
    broken = int((baseline_correct & ~method_correct).sum())  # Was correct, now wrong
    both_correct = int((baseline_correct & method_correct).sum())
    both_wrong = int((~baseline_correct & ~method_correct).sum())

    total = len(y_true)
    net_improvement = fixed - broken
    churn_rate = (fixed + broken) / total if total > 0 else 0.0

    # Stability ratio: How well does the method preserve correct predictions?
    # Higher is better (less forgetting)
    baseline_correct_total = int(baseline_correct.sum())
    if baseline_correct_total > 0:
        stability_ratio = both_correct / baseline_correct_total
    else:
        stability_ratio = 1.0

    return {
        "fixed": fixed,
        "broken": broken,
        "net_improvement": net_improvement,
        "churn_rate": churn_rate,
        "stability_ratio": stability_ratio,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "total": total,
        "baseline_accuracy": float(baseline_correct.mean()),
        "method_accuracy": float(method_correct.mean()),
    }


# ─────────────────────────────
# Runner: build aug-train, retrain tested model, evaluate on TEST
# ─────────────────────────────

def _build_aug_train(base_train: pd.DataFrame, sampled: pd.DataFrame, seed: int) -> pd.DataFrame:
    return (pd.concat([base_train, sampled])
            .sample(frac=1, random_state=seed)
            .reset_index(drop=True))

def _retrain_and_eval(tag: str,
                      adapter_cls,
                      model_cfg,
                      device,
                      train_df: pd.DataFrame,
                      val_df: pd.DataFrame,
                      test_df: pd.DataFrame,
                      text_col: str,
                      label_col: str,
                      out_dir: str) -> Dict[str, Any]:
    Adapter = adapter_cls(model_cfg, device)
    Adapter.prepare()

    print(f"Training {tag} started")
    start_train_time = time.time()
    Adapter.train(train_df, val_df, text_col, label_col)
    end_train_time = time.time()
    train_run_time = end_train_time - start_train_time
    print(f"Training {tag} ended in {train_run_time:.2f} seconds and predicting started.")
    
    start_pred_time = time.time()
    out = Adapter.predict(test_df, text_col, label_col)
    end_pred_time = time.time()
    pred_run_time = end_pred_time - start_pred_time
    print(f"Predicting {tag} ended in {pred_run_time:.2f} seconds.") 
    
    metrics = evaluate_metrics(out["labels"], out["preds"], out["probs"])
    # persist predictions
    preds_path = os.path.join(out_dir, f"preds_{tag}.csv")
    
    num_classes = out["probs"].shape[1]
    res_dict = {
        text_col: test_df[text_col].tolist(),
        label_col: out["labels"],
        "pred": out["preds"],
    }
    # Multiclass
    for i in range(num_classes):
        res_dict[f"prob_{i}"] = out["probs"][:, i]
    # Binary compatibility
    res_dict["prob_neg"] = out["probs"][:, 0]
    res_dict["prob_pos"] = out["probs"][:, 1] if num_classes > 1 else out["probs"][:, 0]
    
    pd.DataFrame(res_dict).to_csv(preds_path, index=False)
    return {
        "metrics": metrics, 
        "labels": out["labels"], 
        "preds": out["preds"], 
        "preds_path": preds_path,
        "trained_adapter": Adapter 
    }

# --- Replace your run_all_augmentations function with this ---

def run_all_augmentations(
    cfg,
    out_dir: str,
    text_col: str,
    label_col: str,
    deterministic_exemplars: pd.DataFrame,
    pool_pred: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_registry: Dict[str, Any],
    device,
    # Optional:
    pool_embeddings: Optional[np.ndarray] = None,
    train_embeddings: Optional[np.ndarray] = None,
    entail_col: Optional[str] = "max_entail",
    include_random_baseline: bool = True,
    cluster_data_location: Optional[str] = None,
    num_clusters: Optional[int] = None,
    only_baselines: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run all augmentation baselines and evaluate on test set."""
    _ensure_columns(pool_pred, [text_col, label_col, "pred", "prob_pos", "performance"])
    _ensure_columns(deterministic_exemplars, [text_col, label_col])
    _ensure_dir(out_dir)

    seed = getattr(cfg.exp, "seed", 42)
    set_all_seeds(seed)
    N = int(len(deterministic_exemplars))
    if N == 0:
        raise ValueError("deterministic_exemplars is empty; cannot set selection budget.")

    # Helper: check if a baseline should be included
    def _want(tag):
        return only_baselines is None or tag in only_baselines

    # --- INITIAL BASELINE SELECTORS ---
    pool_hard = pool_pred.loc[pool_pred["performance"].eq(0)]
    random_all_df = pool_pred.sample(n=min(N, len(pool_pred)), random_state=seed)[[text_col, label_col]]
    full_train_df = pool_pred[[text_col, label_col]]

    selectors = {}
    if _want("deterministic"):
        selectors["deterministic"] = deterministic_exemplars[[text_col, label_col]]
    if _want("random"):
        selectors["random"] = random_all_df

    # full_pool_train is needed if hl or el2n are wanted
    need_full_pool = _want("hl") or _want("el2n") or _want("full_pool_train")
    if need_full_pool:
        selectors["full_pool_train"] = full_train_df

    # Pure SHAP baseline (Strategy I) - demonstrates the "Hardness Trap"
    if _want("det_basic_shap") and cluster_data_location is not None and num_clusters is not None:
        try:
            print(f"Generating Basic SHAP exemplars from clusters at {cluster_data_location}...")
            basic_shap_exemplars_df = generate_basic_shap_exemplars(
                results_folder_location=cluster_data_location,
                num_of_clusters=num_clusters,
                text_col_name=text_col,
                target_col_name=label_col,
                pool_pred=pool_pred,
                target_n=N,
                seed=seed
            )
            if basic_shap_exemplars_df is not None and not basic_shap_exemplars_df.empty:
                if len(basic_shap_exemplars_df) != N:
                       warnings.warn(f"det_basic_shap generated set has {len(basic_shap_exemplars_df)} rows, but N={N}. Using as-is.")
                selectors["det_basic_shap"] = basic_shap_exemplars_df[[text_col, label_col]]
            else:
                warnings.warn("Basic SHAP generation failed or returned empty.")
        except Exception as e:
            warnings.warn(f"det_basic_shap baseline failed to generate: {e}")
            traceback.print_exc()

    # Uncertainty / loss baselines
    if _want("lc"):
        selectors["lc"] = bl_least_confidence(pool_pred, N, label_col, seed)[[text_col, label_col]]
    if _want("cw"):
        selectors["cw"] = bl_confident_wrong(pool_pred, N, seed)[[text_col, label_col]]

    # Hybrid baseline: 50% deterministic + 50% LC (fixed ratio)
    if _want("mix50"):
        selectors["mix50"] = bl_mix50_lc_det(pool_pred, deterministic_exemplars, text_col, label_col, N, seed)

    # Control baseline: 50% random + 50% LC (tests whether blending anything with LC achieves parity)
    if _want("mix50_random_lc"):
        selectors["mix50_random_lc"] = bl_mix50_random_lc(pool_pred, text_col, label_col, N, seed)

    # Remove empty selections
    selectors = {k: v for k, v in selectors.items() if len(v) > 0}

    # Sanity check:
    audit_selection_sets(selectors, text_col=cfg.data.text_col, label_col=cfg.data.label_col)

    # Prepare adapter class
    AdapterCls = model_registry[cfg.model.adapter]
    model_cfg = cfg.model

    # Evaluate the BASELINE (no augmentation) once, for reference
    set_all_seeds(seed)
    base_tag = "baseline_no_aug"
    baseline_eval = _retrain_and_eval(
        tag=base_tag, adapter_cls=AdapterCls, model_cfg=model_cfg, device=device,
        train_df=train_df, val_df=val_df, test_df=test_df,
        text_col=text_col, label_col=label_col, out_dir=out_dir
    )
    # We don't need the adapter from this run, so pop it
    baseline_eval.pop("trained_adapter", None)

    # --- MODIFIED TRAIN/EVAL LOOP ---
    
    results: Dict[str, Any] = {"_baseline": baseline_eval}
    
    # --- STEP 1: Run full_pool_train FIRST ---
    full_pool_tag = "full_pool_train"
    
    if full_pool_tag in selectors:
        print(f"--- Running {full_pool_tag} to generate error scores ---")
        picked = selectors.pop(full_pool_tag) 
        aug_train = _build_aug_train(train_df, sampled=picked, seed=seed)
        set_all_seeds(seed)
        res = _retrain_and_eval(
            tag=f"aug_{full_pool_tag}", adapter_cls=AdapterCls, model_cfg=model_cfg, device=device,
            train_df=aug_train, val_df=val_df, test_df=test_df,
            text_col=text_col, label_col=label_col, out_dir=out_dir
        )
        
        full_pool_adapter = res.pop("trained_adapter")
        results[full_pool_tag] = res 
        
        # --- STEP 2: Use adapter to generate error predictions ---
        print(f"--- Generating error-based scores using {full_pool_tag} model ---")
        out_err_preds = full_pool_adapter.predict(pool_pred, text_col, label_col)
        
        pool_pred_for_error = pool_pred.copy()
        pool_pred_for_error["prob_pos"] = out_err_preds["probs"][:, 1]
        pool_pred_for_error["pred"] = out_err_preds["preds"]
        pool_pred_for_error["performance"] = (
            pool_pred_for_error["pred"] == pool_pred_for_error[label_col]
        ).astype(int)

        # --- STEP 3: Add new error-based baselines to selectors dict ---
        if _want("hl"):
            selectors["hl"] = bl_high_loss(pool_pred_for_error, N, label_col, seed)[[text_col, label_col]]
        if _want("el2n"):
            selectors["el2n"] = bl_el2n(pool_pred_for_error, N, label_col, seed)[[text_col, label_col]]
        print("--- Error-based baselines (hl, el2n) added. ---")
        del full_pool_adapter
    
    else:
        warnings.warn(f"[HL/EL2N] '{full_pool_tag}' baseline not found. Skipping error-based baselines.")

    # Compute overlap
    _compute_and_save_overlaps_safe(selectors, out_dir, text_col)

    # --- STEP 4: Train/eval all REMAINING selectors ---
    for tag, picked in selectors.items():
        selection_save_path = os.path.join(out_dir, f"selected_samples_{tag}.csv")
        try:
            picked[[text_col]].to_csv(selection_save_path, index=False)
        except KeyError:
            picked.to_csv(selection_save_path, index=False)

        aug_train = _build_aug_train(train_df, sampled=picked, seed=seed)
        set_all_seeds(seed)
        res = _retrain_and_eval(
            tag=f"aug_{tag}", adapter_cls=AdapterCls, model_cfg=model_cfg, device=device,
            train_df=aug_train, val_df=val_df, test_df=test_df,
            text_col=text_col, label_col=label_col, out_dir=out_dir
        )
        
        res.pop("trained_adapter", None) 
        results[tag] = res

    # 1. Gather all tags including baseline
    all_tags = [k for k in results.keys() if not k.startswith('_')]
    
    # Add baseline to results dict temporarily for uniform processing if not there
    if "_baseline" in results:
        results["baseline_no_aug"] = results["_baseline"]
        if "baseline_no_aug" not in all_tags:
            all_tags.append("baseline_no_aug")

    # 2. Load and ALIGN all prediction files by row_id
    aligned_dfs = {}
    ref_row_ids = None
    y_true_sorted = None
    
    for tag in all_tags:
        path = results[tag]["preds_path"]
        
        # Load from disk
        df = pd.read_csv(path)
        
        # Ensure row_id
        if "row_id" not in df.columns:
            df["row_id"] = df.index
            
        # FORCE SORT
        df = df.sort_values("row_id").reset_index(drop=True)
        aligned_dfs[tag] = df
        
        # Set Global Reference from the first valid file
        if ref_row_ids is None:
            ref_row_ids = df["row_id"].values
            # Assuming the 'label_col' or 'true' col exists in the preds file
            # In _retrain_and_eval you saved it as label_col
            if label_col in df.columns:
                y_true_sorted = df[label_col].values
            elif "true" in df.columns:
                y_true_sorted = df["true"].values
            else:
                # Fallback: grab from results dict and hope it matches sorted index
                y_true_sorted = results[tag]["labels"] 

    # 3. Calculate Stats using ALIGNED arrays
    summaries = []
    
    for tag_a in all_tags:
        df_a = aligned_dfs[tag_a]
        
        # Paranoia Check: Row Alignment
        if not np.array_equal(df_a["row_id"].values, ref_row_ids):
            warnings.warn(f"CRITICAL: Row mismatch in {tag_a}! Skipping stats.")
            continue
            
        # Recalculate Acc on sorted arrays (just to be safe)
        acc_a = accuracy_score(y_true_sorted, df_a["pred"])
        
        row = {
            "tag": tag_a,
            "acc": acc_a,
            "preds_path": results[tag_a]["preds_path"],
            "roc_auc": results[tag_a]["metrics"].get("roc_auc", 0),
            "pr_auc": results[tag_a]["metrics"].get("pr_auc", 0),
        }
        
        # Pairwise McNemar
        for tag_b in all_tags:
            col_p    = f"{tag_b}_mcnemar_p"
            col_wins = f"wins_against_{tag_b}"
            col_loss = f"losses_to_{tag_b}"
            
            if tag_a == tag_b:
                row[col_p], row[col_wins], row[col_loss] = None, None, None
            else:
                df_b = aligned_dfs[tag_b]
                
                # Stats on SORTED arrays
                stats = significance_mcnemar(
                    y_true_sorted, 
                    df_a["pred"].values, 
                    df_b["pred"].values
                )
                
                row[col_p]    = stats["p_value"]
                row[col_wins] = stats["n10"] # A right, B wrong (A Wins)
                row[col_loss] = stats["n01"] # A wrong, B right (A Loses)
        
        summaries.append(row)

    # 4. Save Summary (merge with existing if only_baselines is set)
    summ_df = pd.DataFrame(summaries)
    summ_csv = os.path.join(out_dir, "aug_baselines_summary.csv")

    if only_baselines is not None and os.path.exists(summ_csv):
        # Merge: keep old rows for baselines not in this run, replace rows for baselines we re-ran
        existing_df = pd.read_csv(summ_csv)
        new_tags = set(summ_df["tag"].values)
        # Keep old rows whose tag is NOT in the new set
        kept = existing_df[~existing_df["tag"].isin(new_tags)]
        summ_df = pd.concat([kept, summ_df], ignore_index=True)

    summ_df.to_csv(summ_csv, index=False)

    summ_jsonl = os.path.join(out_dir, "aug_baselines_summary.jsonl")
    with open(summ_jsonl, "w", encoding="utf-8") as f:
        for _, row in summ_df.iterrows():
            f.write(json.dumps(row.to_dict()) + "\n")

    # Compress baseline predictions into a single file to save space
    try:
        if all_tags:
            first_tag = all_tags[0]
            first_df = aligned_dfs[first_tag]
            
            combined_df = first_df[[text_col, label_col]].copy()
            
            # Add predictions and probs for all tags
            for tag in all_tags:
                df_tag = aligned_dfs[tag]
                method = tag
                
                combined_df[f"pred_{method}"] = df_tag["pred"]
                
                # Extract prob columns
                prob_cols = [c for c in df_tag.columns if c.startswith("prob_") or c in ["prob_neg", "prob_pos"]]
                for col in prob_cols:
                    combined_df[f"{col}_{method}"] = df_tag[col]
                    
            combined_path = os.path.join(out_dir, "test_predictions_combined.csv")
            combined_df.to_csv(combined_path, index=False)
            
            # Delete individual prediction files
            for tag in all_tags:
                file_path = results[tag]["preds_path"]
                if os.path.exists(file_path):
                    try:
                        os.remove(file_path)
                    except Exception:
                        pass
    except Exception as e:
        print(f"Error compressing baseline predictions: {e}")

    # 5. Append to Unified Summary (Thread-safe-ish)
    timestamp = datetime.now().strftime("%Y-%m-%dT%H-%M")
    run_id = f"{os.path.basename(out_dir)}_{timestamp}"
    summ_df.insert(0, "run", run_id) 

    unified_path = "all_experiments_summary.csv"
    for attempt in range(5):
        try:
            if os.path.exists(unified_path):
                existing = pd.read_csv(unified_path)
                combined = pd.concat([existing, summ_df], ignore_index=True)
            else:
                combined = summ_df
            
            tmp_path = unified_path + ".tmp"
            combined.to_csv(tmp_path, index=False)
            os.replace(tmp_path, unified_path)
            break
        except Exception:
            time.sleep(1.0)
    
    return {
        "results": results,
        "summary_csv": summ_csv,
        "summary_jsonl": summ_jsonl,
        "baseline": baseline_eval
    }
