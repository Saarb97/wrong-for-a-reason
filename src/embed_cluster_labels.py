# embed_cluster_labels.py
from __future__ import annotations
import os
import orjson
from dataclasses import dataclass, asdict
from typing import List, Optional, Dict, Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.metrics import adjusted_rand_score

try:
    import umap
except Exception:
    umap = None

from openai_embedding import process_dataframe_with_embeddings_v2 
from embedding_backends import EmbeddingBackend

# Limiting Thread counts to not exceed max thread count for OpenBLAS of 128.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "32")  
os.environ.setdefault("OMP_NUM_THREADS", "32")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "32")
os.environ.setdefault("MKL_NUM_THREADS", "32")     

@dataclass
class UmapCfg:
    enabled: bool = False
    n_components: int = 30
    n_neighbors: int = 30
    min_dist: float = 0.1
    metric: str = "cosine"
    random_state: Optional[int] = 42

@dataclass
class KMeansCfg:
    k: int = 50             # used if k_list is empty
    k_list: Optional[List[int]] = None  # e.g., [30,40,50,60]
    n_init: int = 10
    random_state: int = 10

@dataclass
class EmbedCfg:
    parquet_path: str                 # where to cache embeddings
    recompute: bool = False
    max_workers: int = 50
    max_requests_per_minute: int = 3000
    time_window: int = 62
    delay_per_request: float = 0.03

@dataclass
class IOcfg:
    text_col: str = "review"
    diagnostics_json: Optional[str] = None  # if set, will write metrics there

def _write_parquet_from_embeddings(
    df_src: pd.DataFrame,
    text_col: str,
    embeddings: List[List[float]],
    parquet_path: str
) -> None:
    """
    Writes a parquet with the same schema your pipeline expects:
    index preserved, and a column named 'embedding' containing list[float].
    """
    if len(embeddings) != len(df_src):
        raise ValueError(f"Embeddings length {len(embeddings)} != df rows {len(df_src)}")
    out = pd.DataFrame(index=df_src.index.copy())
    out["embedding"] = embeddings  # list[float] per row, aligned to current order
    os.makedirs(os.path.dirname(parquet_path) or ".", exist_ok=True)
    out.to_parquet(parquet_path, index=True)


def _compute_and_cache_with_backend(
    df: pd.DataFrame,
    text_col: str,
    parquet_path: str,
    backend: EmbeddingBackend,
    batch_size: int = 16
) -> None:
    texts = df[text_col].astype(str).tolist()
    vectors = backend.embed_texts(texts, batch_size=batch_size)
    _write_parquet_from_embeddings(df, text_col, vectors, parquet_path)    

def _cluster_size_summary(labels: np.ndarray) -> dict:
    # size stats + full histogram
    vc = pd.Series(labels).value_counts().sort_index()
    return {
        "n_clusters": int(vc.shape[0]),
        "sizes": {str(k): int(v) for k, v in vc.to_dict().items()},  # {cluster_id: size}
        "min": int(vc.min()),
        "median": float(vc.median()),
        "mean": float(vc.mean()),
        "max": int(vc.max()),
    }

def _stability_ari(
    X: np.ndarray,
    k: int,
    *,
    seeds=(1, 2, 3, 4, 5),
    kmeans_cfg: KMeansCfg | None = None,
    max_iter: int = 300,
    tol: float = 1e-4,
) -> float:
    """
    Cluster multiple times with different seeds and average the pairwise ARI.
    Uses the same KMeans hyperparams you use elsewhere (k-means++ init, n_init, etc.).
    """
    if k <= 1 or k >= X.shape[0]:
        return float("nan")

    # Defaults if no cfg provided
    n_init = 10
    init = "k-means++"
    algorithm = "lloyd"  # scikit-learn's dense KMeans default
    if kmeans_cfg is not None:
        n_init = kmeans_cfg.n_init

    labelings = []
    for s in seeds:
        km = KMeans(
            n_clusters=k,
            init=init,              
            n_init=n_init,          
            random_state=s,
            max_iter=max_iter,
            tol=tol,
            algorithm=algorithm,
        )
        labelings.append(km.fit_predict(X))

    if len(labelings) < 2:
        return float("nan")

    pairwise = []
    for i in range(len(labelings)):
        for j in range(i + 1, len(labelings)):
            pairwise.append(adjusted_rand_score(labelings[i], labelings[j]))

    return float(np.mean(pairwise)) if pairwise else float("nan")

def _expand_embeddings_matrix(parquet_path: str) -> np.ndarray:
    df = pd.read_parquet(parquet_path)
    if "embedding" not in df.columns:
        raise ValueError(f"'embedding' column missing in {parquet_path}")
    M = pd.DataFrame(df["embedding"].tolist(), index=df.index)
    M = M.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return M.values  # shape [N, D]

def _reduce_umap(X: np.ndarray, cfg: UmapCfg) -> np.ndarray:
    if not cfg.enabled:
        return X
    if umap is None:
        raise ImportError("umap-learn is not installed but UMAP is enabled. Use pip install umap-learn")
    reducer = umap.UMAP(
        n_components=cfg.n_components,
        n_neighbors=cfg.n_neighbors,
        min_dist=cfg.min_dist,
        metric=cfg.metric,
        random_state=cfg.random_state,
    )
    return reducer.fit_transform(X)

def _fit_kmeans_best(X: np.ndarray, cfg: KMeansCfg) -> Dict[str, Any]:
    def fit_one(k: int):
        km = KMeans(n_clusters=k, init="k-means++", n_init=cfg.n_init, random_state=cfg.random_state)
        labels = km.fit_predict(X)
        return {
            "k": k,
            "labels": labels,
            "silhouette": silhouette_score(X, labels),
            "calinski": calinski_harabasz_score(X, labels),
            "davies": davies_bouldin_score(X, labels),
        }
    tried = []
    if cfg.k_list:
        for k in cfg.k_list:
            tried.append(fit_one(k))
        best = max(tried, key=lambda r: r["silhouette"])
    else:
        res = fit_one(cfg.k); tried = [res]; best = res
    return {"best_k": best["k"], "labels": best["labels"], "metrics": tried}

def compute_cluster_labels(
    df_ordered_texts: pd.DataFrame,
    io: IOcfg,
    embed: EmbedCfg,
    umap_cfg: UmapCfg,
    kmeans_cfg: KMeansCfg,
    *,
    embedding_backend: Optional[EmbeddingBackend] = None,  
    backend_batch_size: int = 16,                          
) -> Dict[str, Any]:
    """
    Returns: {"labels": np.ndarray[int], "best_k": int, "metrics": [...]}.
    IMPORTANT: df_ordered_texts MUST be in the exact row order you want clusters for.

    If `embedding_backend` is provided, embeddings will be computed locally and cached to `embed.parquet_path`.
    Otherwise, falls back to OpenAI via process_dataframe_with_embeddings_v2.
    """
    parq = embed.parquet_path

    # 1) Compute or reuse embeddings aligned to these rows
    if embed.recompute or (not os.path.exists(parq)):
        if embedding_backend is not None:
            _compute_and_cache_with_backend(
                df_ordered_texts, io.text_col, parq, embedding_backend, batch_size=backend_batch_size
            )
        else:
            # original OpenAI path
            process_dataframe_with_embeddings_v2(
                df_ordered_texts, io.text_col, parq,
                max_workers=embed.max_workers,
                max_requests_per_minute=embed.max_requests_per_minute,
                time_window=embed.time_window,
                delay_per_request=embed.delay_per_request,
            )

    # 2) Expand to matrix
    X = _expand_embeddings_matrix(parq).astype(np.float32, copy=False)

    # 3) Optional UMAP
    Xc = _reduce_umap(X, umap_cfg) if umap_cfg.enabled else X

    # 3.5) Normalize row-wise (L2 norm) before clustering
    Xc = Xc / np.linalg.norm(Xc, axis=1, keepdims=True).clip(min=1e-12)

    # 4) K-Means (pick best by silhouette if k_list provided)
    res = _fit_kmeans_best(Xc, kmeans_cfg)

    # --- NEW: stability & size summary on the chosen k ---
    best_labels = res["labels"]
    best_k = res["best_k"]

    # Size distribution (counts + min/median/mean/max)
    size_summary = _cluster_size_summary(best_labels)

    # Stability via ARI across seeds (avg pairwise ARI of multiple KMeans runs)
    stability_ari = _stability_ari(Xc, best_k, seeds=(1,2,3,4,5), kmeans_cfg=kmeans_cfg)

    # You can also compute the silhouette/CH/DB of the selected solution from res["metrics"]
    # (already included per k), but we’ll surface the chosen k’s row for convenience:
    chosen_row = None
    for m in res["metrics"]:
        if m["k"] == best_k:
            chosen_row = m
            break

    if io.diagnostics_json:
        os.makedirs(os.path.dirname(io.diagnostics_json) or ".", exist_ok=True)
        # Extract primary + secondary metrics for the chosen k
        if chosen_row is None:
            chosen_sil, chosen_ch, chosen_db = (float("nan"), float("nan"), float("nan"))
        else:
            chosen_sil = float(chosen_row.get("silhouette", float("nan")))
            chosen_ch  = float(chosen_row.get("calinski",  float("nan")))
            chosen_db  = float(chosen_row.get("davies",    float("nan")))

        payload = {
            "rows": int(X.shape[0]),
            "parquet_path": parq,
            "backend": ("custom" if embedding_backend is not None else "openai"),
            "umap": asdict(umap_cfg),
            "kmeans": asdict(kmeans_cfg),

            # --- decisions ---
            "best_k": best_k,

            # --- primary quality metrics ---
            "silhouette_best_k": chosen_sil,        # primary
            "stability_ari_best_k": stability_ari,  # robustness

            # --- secondary sanity checks ---
            "calinski_harabasz_best_k": chosen_ch,
            "davies_bouldin_best_k": chosen_db,

            # --- cluster structure ---
            "cluster_sizes": size_summary,          # histogram + stats

            # --- full sweep (per-k metrics) for traceability ---
            "metrics": res["metrics"],
        }
        with open(io.diagnostics_json, "wb") as f:
            f.write(orjson.dumps(payload, option=orjson.OPT_SERIALIZE_NUMPY))
    return res
