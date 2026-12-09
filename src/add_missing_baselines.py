#!/usr/bin/env python3
"""
Add missing baselines to existing experiment runs without re-running existing ones.

This script:
1. Detects which baselines already exist (checks for `preds_aug_{tag}.csv`)
2. Only trains/evaluates missing baselines
3. Handles dependencies (hl/el2n require full_pool_train first)
4. Regenerates the summary from all prediction files

Usage:
    python src/add_missing_baselines.py --run runs/civil_comments_1_static
    python src/add_missing_baselines.py --run runs/civil_comments_1_static --baselines random,cw,hl
    python src/add_missing_baselines.py --pattern "runs/civil_comments_*_static"
    python src/add_missing_baselines.py --pattern "runs/*_static" --dry-run
"""

import sys
import json
import argparse
import glob
import warnings
import time
import traceback
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Any, Set, List

import numpy as np
import pandas as pd
import torch

# Add project root and src to path for imports
_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))  # For adapters module
sys.path.insert(0, str(_THIS_DIR))  # For src modules

from adapters import REGISTRY as MODEL_REGISTRY
from augmentation_baselines import (
    bl_random,
    bl_confident_wrong,
    bl_high_loss,
    bl_el2n,
    bl_mix50_random_lc,
    significance_mcnemar,
    _build_aug_train,
)
from result_analysis import generate_basic_shap_exemplars
from utils import set_all_seeds


# Critical baselines that should exist in all runs
CRITICAL_BASELINES = {
    "random",
    "cw",
    "hl",
    "el2n",
    "det_basic_shap",
    "full_pool_train",
}

# Baselines that require full_pool_train to be computed first
BASELINES_NEEDING_FULL_POOL = {"hl", "el2n"}


def bl_uherding(run_dir: Path, train_df: pd.DataFrame, pool_pred: pd.DataFrame, n: int, seed: int,
                text_col: str, label_col: str) -> pd.DataFrame:
    """Uncertainty Herding (Bae et al., ICLR 2025); see src/baselines/run_uherding_baseline.py."""
    import re
    from baselines.run_uherding_baseline import (
        fit_temperature, margin_uncertainty, uherding_select, MAX_CANDIDATES)
    from augmentation_baselines import _extract_probs

    pool = pool_pred.drop_duplicates(subset=[text_col]).reset_index(drop=True)
    dataset_name = re.sub(r"_\d+_static$", "", run_dir.name)
    # Same embeddings as the CoreSet baseline: cache lookup, missing texts encoded on the fly
    # with the same model (Qwen3-Embedding-4B, normalized).
    import precompute_embeddings as pe
    lab_emb = pe.load_cached_embeddings(dataset_name, train_df[text_col].tolist(), text_col)
    pool_emb = pe.load_cached_embeddings(dataset_name, pool[text_col].tolist(), text_col)
    if hasattr(pe.get_embedding_model, "_model"):  # free the encoder before building the kernel
        del pe.get_embedding_model._model
        torch.cuda.empty_cache()
    lab_found = np.ones(len(lab_emb), dtype=bool)
    pool_found = np.ones(len(pool_emb), dtype=bool)

    probs = _extract_probs(pool)
    temp = fit_temperature(probs, pool[label_col].to_numpy().astype(int))
    unc = margin_uncertainty(probs, temp)

    cand = np.flatnonzero(pool_found)
    if len(cand) > MAX_CANDIDATES:
        cand = np.sort(np.random.default_rng(seed).permutation(cand)[:MAX_CANDIDATES])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    idx, delta = uherding_select(lab_emb[lab_found], pool_emb[cand], unc[cand], n, None, device)
    print(f"  [UHerding] seed emb {lab_found.sum()}/{len(lab_found)}, candidates {len(cand)}, "
          f"delta={delta:.3f}, T={temp:.2f}")
    return pool.iloc[cand[idx]][[text_col, label_col]]


def bl_matched_error(run_dir: Path, pool_pred: pd.DataFrame, seed: int, text_col: str, label_col: str,
                     n_bins: int = 20) -> pd.DataFrame:
    """Matched true-error control (Oracle setting; reviewer R5).

    Randomly samples true pool errors whose base-model confidence distribution matches the
    S_bound selection: S_bound's confidences are cut into `n_bins` equal-frequency bins, and for
    each bin the same number of true errors is drawn at random from that confidence range.
    Any shortfall in a bin is filled with the remaining true errors closest in confidence.
    Overlap with S_bound's own picks is allowed (they are true errors in the same range).
    """
    from augmentation_baselines import _extract_probs
    rng = np.random.default_rng(seed)
    pool = pool_pred.drop_duplicates(subset=[text_col]).reset_index(drop=True)
    pool["_conf"] = _extract_probs(pool).max(axis=1)

    sb_texts = pd.read_csv(run_dir / "selected_samples_deterministic.csv")[text_col]
    sb = sb_texts.to_frame().merge(pool[[text_col, "_conf", "performance"]], on=text_col, how="left")
    n = len(sb)
    errors = pool[pool["performance"] == 0]

    edges = np.quantile(sb["_conf"], np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    sb_bin = np.clip(np.searchsorted(edges, sb["_conf"], side="right") - 1, 0, n_bins - 1)
    err_bin = np.clip(np.searchsorted(edges, errors["_conf"], side="right") - 1, 0, n_bins - 1)

    picked, shortfall = [], 0
    for b in range(n_bins):
        need = int((sb_bin == b).sum())
        cand = errors.index[err_bin == b].to_numpy()
        take = rng.choice(cand, size=min(need, len(cand)), replace=False) if len(cand) else np.array([], int)
        picked.extend(take.tolist())
        shortfall += need - len(take)
    if shortfall:  # fill with the unpicked true errors nearest to S_bound's median confidence
        rest = errors.drop(index=picked)
        order = (rest["_conf"] - sb["_conf"].median()).abs().sort_values().index[:shortfall]
        picked.extend(order.tolist())

    sel = pool.loc[picked]
    from scipy.stats import ks_2samp
    overlap = len(set(sel[text_col]) & set(sb_texts)) / n
    print(f"  [matched_err] n={len(sel)} (S_bound {n}, S_bound true-error frac {(sb['performance'] == 0).mean():.3f}) | "
          f"pool errors {len(errors)} | shortfall filled {shortfall} | KS vs S_bound conf p={ks_2samp(sel['_conf'], sb['_conf']).pvalue:.3f} | "
          f"overlap with S_bound {overlap:.2%}")
    return sel[[text_col, label_col]]


@dataclass
class SimpleModelCfg:
    """Minimal model config for adapter instantiation."""
    adapter: str = "hf_bert"
    name: str = "distilbert/distilroberta-base"
    ckpt_path: str = ""
    freeze_encoder: bool = False
    max_len: int = 512
    batch_size: int = 32
    epochs: int = 12
    lr: float = 2e-5
    early_patience: int = 4
    seed: int = 42


def detect_existing_baselines(run_dir: Path) -> Set[str]:
    """Detect which baselines already have prediction files."""
    existing = set()
    for f in run_dir.glob("preds_aug_*.csv"):
        # Extract tag from preds_aug_{tag}.csv
        tag = f.stem.replace("preds_aug_", "")
        existing.add(tag)

    # Also check for baseline_no_aug
    if (run_dir / "preds_baseline_no_aug.csv").exists():
        existing.add("baseline_no_aug")

    # Also check consolidated file
    combined_path = run_dir / "test_predictions_combined.csv"
    if combined_path.exists():
        try:
            df = pd.read_csv(combined_path, nrows=0)
            for col in df.columns:
                if col.startswith("pred_"):
                    tag = col.replace("pred_", "")
                    existing.add(tag)
        except Exception:
            pass

    return existing


def detect_missing_baselines(run_dir: Path, required: Set[str] = None) -> Set[str]:
    """Detect which critical baselines are missing."""
    if required is None:
        required = CRITICAL_BASELINES

    existing = detect_existing_baselines(run_dir)
    return required - existing


def load_config(run_dir: Path) -> Dict[str, Any]:
    """Load config from run directory or configs/ directory."""
    import yaml

    # First try config_resolved.json in run dir
    config_path = run_dir / "config_resolved.json"
    if config_path.exists():
        with open(config_path, "r") as f:
            return json.load(f)

    # Try loading YAML config from configs/ directory based on run name
    run_name = run_dir.name
    yaml_path = _PROJECT_ROOT / "configs" / f"{run_name}.yaml"
    if yaml_path.exists():
        with open(yaml_path, "r") as f:
            config = yaml.safe_load(f)
        return config

    # If still not found, try to infer config from data files
    # This is a fallback for runs without config files
    print(f"  Warning: No config file found, using defaults for {run_dir}")
    return _infer_config_from_run(run_dir)


def _infer_config_from_run(run_dir: Path) -> Dict[str, Any]:
    """Infer configuration from existing data files when no config is available."""
    # Check what columns exist in pool_predictions.csv
    pool_df = pd.read_csv(run_dir / "pool_predictions.csv", nrows=5)

    # Infer text and label columns
    text_col = "text" if "text" in pool_df.columns else "review"
    label_col = "label" if "label" in pool_df.columns else "target"

    # Default config matching most experiments
    return {
        "data": {
            "text_col": text_col,
            "label_col": label_col,
        },
        "model": {
            "adapter": "hf_bert",
            "name": "distilbert/distilroberta-base",
            "freeze_encoder": False,
            "max_len": 512,
            "batch_size": 32,
            "epochs": 12,
            "lr": 2e-5,
            "early_patience": 4,
        },
        "exp": {
            "seed": 42,
            "out_dir": str(run_dir),
        },
    }


def _retrain_and_eval_simple(
    tag: str,
    adapter_cls,
    model_cfg: SimpleModelCfg,
    device,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    text_col: str,
    label_col: str,
    out_dir: Path,
) -> Dict[str, Any]:
    """Train a model and evaluate on test set, saving predictions."""
    adapter = adapter_cls(model_cfg, device)
    adapter.prepare()

    print(f"  Training {tag}...")
    start = time.time()
    adapter.train(train_df, val_df, text_col, label_col)
    train_time = time.time() - start
    print(f"  Training {tag} completed in {train_time:.1f}s")

    print(f"  Evaluating {tag}...")
    out = adapter.predict(test_df, text_col, label_col)

    from augmentation_baselines import evaluate_metrics
    metrics = evaluate_metrics(out["labels"], out["preds"], out["probs"])

    # Save predictions
    preds_path = out_dir / f"preds_aug_{tag}.csv"
    
    num_classes = out["probs"].shape[1]
    res_dict = {
        text_col: test_df[text_col].tolist(),
        label_col: out["labels"],
        "pred": out["preds"],
    }
    for i in range(num_classes):
        res_dict[f"prob_{i}"] = out["probs"][:, i]
    
    # Backward compatibility
    res_dict["prob_neg"] = out["probs"][:, 0]
    res_dict["prob_pos"] = out["probs"][:, 1] if num_classes > 1 else out["probs"][:, 0]
    
    pd.DataFrame(res_dict).to_csv(preds_path, index=False)

    return {
        "metrics": metrics,
        "labels": out["labels"],
        "preds": out["preds"],
        "probs": out["probs"],
        "preds_path": str(preds_path),
        "adapter": adapter,
    }


def regenerate_summary(run_dir: Path, text_col: str, label_col: str) -> pd.DataFrame:
    """Regenerate aug_baselines_summary.csv from all prediction files."""
    print(f"\n  Regenerating summary for {run_dir}...")

    # Find all individual prediction files
    pred_files = list(run_dir.glob("preds_*.csv"))
    combined_path = run_dir / "test_predictions_combined.csv"

    # Load all predictions and align by index
    aligned_dfs = {}
    ref_indices = None
    y_true = None

    # Load from individual files
    for pf in pred_files:
        df = pd.read_csv(pf)

        if pf.stem == "preds_baseline_no_aug":
            tag = "baseline_no_aug"
        else:
            tag = pf.stem.replace("preds_aug_", "")

        if "row_id" not in df.columns:
            df["row_id"] = df.index

        df = df.sort_values("row_id").reset_index(drop=True)
        aligned_dfs[tag] = df

    # Load from combined file
    if combined_path.exists():
        try:
            combined_df = pd.read_csv(combined_path)
            pred_cols = [c for c in combined_df.columns if c.startswith("pred_")]
            
            # Detect label column
            temp_label = label_col
            if temp_label not in combined_df.columns:
                for col in ['label', 'labels', 'true']:
                    if col in combined_df.columns:
                        temp_label = col
                        break
            if temp_label not in combined_df.columns:
                temp_label = combined_df.columns[1]
                
            text_col_in_file = "text" if "text" in combined_df.columns else combined_df.columns[0]
            
            for col in pred_cols:
                tag = col.replace("pred_", "")
                if tag in aligned_dfs:
                    continue # Already loaded from individual file
                    
                df = combined_df[[text_col_in_file, temp_label]].copy()
                df["pred"] = combined_df[col]
                
                # Extract probs
                suffix = f"_{tag}"
                prob_cols = [c for c in combined_df.columns if c.endswith(suffix) and c != col]
                for pcol in prob_cols:
                    original_pcol = pcol[:-len(suffix)]
                    df[original_pcol] = combined_df[pcol]
                    
                if "row_id" not in df.columns:
                    df["row_id"] = df.index
                df = df.sort_values("row_id").reset_index(drop=True)
                aligned_dfs[tag] = df
        except Exception as e:
            print(f"  [WARN] Failed to load combined predictions in {run_dir.name}: {e}")

    if not aligned_dfs:
        raise ValueError(f"No prediction data found in {run_dir}")

    # Set reference from first loaded method
    first_tag = list(aligned_dfs.keys())[0]
    first_df = aligned_dfs[first_tag]
    ref_indices = first_df["row_id"].values
    
    if label_col in first_df.columns:
        y_true = first_df[label_col].values
    elif "true" in first_df.columns:
        y_true = first_df["true"].values
    else:
        y_true = first_df.iloc[:, 1].values

    if y_true is None:
        raise ValueError("Could not find true labels in prediction files")

    # Calculate stats
    all_tags = sorted(aligned_dfs.keys())
    summaries = []

    for tag_a in all_tags:
        df_a = aligned_dfs[tag_a]

        # Verify alignment
        if not np.array_equal(df_a["row_id"].values, ref_indices):
            warnings.warn(f"Row mismatch in {tag_a}! Skipping.")
            continue

        acc_a = (df_a["pred"].values == y_true).mean()

        # Get other metrics if available
        roc_auc = 0.0
        pr_auc = 0.0
        if "prob_pos" in df_a.columns:
            try:
                from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
                roc_auc = roc_auc_score(y_true, df_a["prob_pos"].values)
                prec, rec, _ = precision_recall_curve(y_true, df_a["prob_pos"].values)
                pr_auc = auc(rec, prec)
            except Exception:
                pass

        row = {
            "tag": tag_a,
            "acc": acc_a,
            "preds_path": str(run_dir / f"preds_aug_{tag_a}.csv" if tag_a != "baseline_no_aug"
                              else run_dir / "preds_baseline_no_aug.csv"),
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
        }

        # Pairwise McNemar
        for tag_b in all_tags:
            col_p = f"{tag_b}_mcnemar_p"
            col_wins = f"wins_against_{tag_b}"
            col_loss = f"losses_to_{tag_b}"

            if tag_a == tag_b:
                row[col_p], row[col_wins], row[col_loss] = None, None, None
            else:
                df_b = aligned_dfs[tag_b]
                stats = significance_mcnemar(
                    y_true,
                    df_a["pred"].values,
                    df_b["pred"].values,
                )
                row[col_p] = stats["p_value"]
                row[col_wins] = stats["n10"]
                row[col_loss] = stats["n01"]

        summaries.append(row)

    # Save summary
    summ_df = pd.DataFrame(summaries)
    summ_csv = run_dir / "aug_baselines_summary.csv"
    summ_df.to_csv(summ_csv, index=False)
    print(f"  Summary saved to {summ_csv} ({len(summaries)} baselines)")

    # Compress baseline predictions into a single file to save space
    try:
        if all_tags:
            first_tag_key = all_tags[0]
            first_df_val = aligned_dfs[first_tag_key]
            
            # Reconstruct using actual columns in the file
            text_col_name = "text" if "text" in first_df_val.columns else first_df_val.columns[0]
            label_col_name = label_col if label_col in first_df_val.columns else first_df_val.columns[1]
            
            combined_df = first_df_val[[text_col_name, label_col_name]].copy()
            
            # Add predictions and probs for all tags
            for tag in all_tags:
                df_tag = aligned_dfs[tag]
                combined_df[f"pred_{tag}"] = df_tag["pred"]
                
                # Extract prob columns
                prob_cols = [c for c in df_tag.columns if c.startswith("prob_") or c in ["prob_neg", "prob_pos"]]
                for col in prob_cols:
                    combined_df[f"{col}_{tag}"] = df_tag[col]
                    
            combined_path_new = run_dir / "test_predictions_combined.csv"
            combined_df.to_csv(combined_path_new, index=False)
            
            # Delete individual prediction files
            for tag in all_tags:
                ipath = run_dir / (f"preds_aug_{tag}.csv" if tag != "baseline_no_aug" else "preds_baseline_no_aug.csv")
                if ipath.exists():
                    try:
                        ipath.unlink()
                    except Exception:
                        pass
    except Exception as e:
        print(f"  [WARN] Failed to compress predictions in regenerate_summary: {e}")

    return summ_df


def add_baselines_to_run(
    run_dir: Path,
    baselines_to_add: Set[str],
    device: str = "cuda",
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Add missing baselines to a single run."""
    print(f"\n{'='*60}")
    print(f"Processing: {run_dir}")
    print(f"{'='*60}")

    # Load config
    config = load_config(run_dir)
    text_col = config["data"]["text_col"]
    label_col = config["data"]["label_col"]
    seed = config["exp"]["seed"]

    # Load data files
    train_df = pd.read_csv(run_dir / "train.csv")
    val_df = pd.read_csv(run_dir / "val.csv")
    test_df = pd.read_csv(run_dir / "test.csv")
    pool_pred = pd.read_csv(run_dir / "pool_predictions.csv")

    # Load deterministic exemplars (for det_basic_shap generation)
    exemplars_path = run_dir / "clusters" / "results" / "all_clusters_examples.csv"
    deterministic_exemplars = pd.read_csv(exemplars_path) if exemplars_path.exists() else None

    # Cluster info for det_basic_shap
    cluster_data_location = run_dir / "clusters"
    num_clusters = 1  # Single cluster mode

    # Determine N (selection budget) from existing exemplars or pool
    if deterministic_exemplars is not None and len(deterministic_exemplars) > 0:
        N = len(deterministic_exemplars)
    else:
        N = min(1000, len(pool_pred))

    print(f"  Selection budget N={N}")
    print(f"  Baselines to add: {sorted(baselines_to_add)}")

    if dry_run:
        print("  [DRY RUN] Would add baselines - skipping actual training")
        return {"status": "dry_run", "baselines": baselines_to_add}

    # Create model config - auto-generate ckpt_path if not set
    ckpt_path = config["model"].get("ckpt_path", "")
    if not ckpt_path:
        ckpt_path = str(run_dir / "best_model_addbl.pt")

    model_cfg = SimpleModelCfg(
        adapter=config["model"]["adapter"],
        name=config["model"]["name"],
        ckpt_path=ckpt_path,
        freeze_encoder=config["model"].get("freeze_encoder", False),
        max_len=config["model"].get("max_len", 512),
        batch_size=config["model"].get("batch_size", 32),
        epochs=config["model"].get("epochs", 12),
        lr=config["model"].get("lr", 2e-5),
        early_patience=config["model"].get("early_patience", 4),
        seed=seed,
    )

    AdapterCls = MODEL_REGISTRY[model_cfg.adapter]
    set_all_seeds(seed)

    results = {}
    selectors = {}

    # ---- Step 1: Generate selections for non-error-based baselines ----
    if "random" in baselines_to_add:
        selectors["random"] = bl_random(pool_pred, N, seed)[[text_col, label_col]]

    if "cw" in baselines_to_add:
        selectors["cw"] = bl_confident_wrong(pool_pred, N, seed)[[text_col, label_col]]

    if "mix50_random_lc" in baselines_to_add:
        selectors["mix50_random_lc"] = bl_mix50_random_lc(pool_pred, text_col, label_col, N, seed)

    if "matched_err" in baselines_to_add:
        selectors["matched_err"] = bl_matched_error(run_dir, pool_pred, seed, text_col, label_col)

    if "uherding" in baselines_to_add:
        # Budget = the main pipeline's (LC / S_bound) budget. all_clusters_examples.csv can be stale:
        # later sweeps (e.g. budget sensitivity, 2026-07-13) overwrote it in some runs.
        lc_sel = run_dir / "selected_samples_lc.csv"
        n_uh = len(pd.read_csv(lc_sel)) if lc_sel.exists() else N
        print(f"  [UHerding] budget {n_uh} (main-pipeline LC selection size; tool N={N})")
        selectors["uherding"] = bl_uherding(run_dir, train_df, pool_pred, n_uh, seed, text_col, label_col)

    if "det_basic_shap" in baselines_to_add:
        try:
            print("  Generating det_basic_shap exemplars...")
            basic_shap_df = generate_basic_shap_exemplars(
                results_folder_location=str(cluster_data_location),
                num_of_clusters=num_clusters,
                text_col_name=text_col,
                target_col_name=label_col,
                pool_pred=pool_pred,
                target_n=N,
                seed=seed,
            )
            if basic_shap_df is not None and not basic_shap_df.empty:
                selectors["det_basic_shap"] = basic_shap_df[[text_col, label_col]]
            else:
                warnings.warn("det_basic_shap generation returned empty")
        except Exception as e:
            warnings.warn(f"det_basic_shap generation failed: {e}")
            traceback.print_exc()

    # ---- Step 2: Handle full_pool_train first if needed ----
    full_pool_adapter = None
    pool_pred_for_error = None

    needs_error_baselines = bool(baselines_to_add & BASELINES_NEEDING_FULL_POOL)

    if "full_pool_train" in baselines_to_add or needs_error_baselines:
        # Check if full_pool_train predictions exist
        full_pool_preds_path = run_dir / "preds_aug_full_pool_train.csv"

        if full_pool_preds_path.exists() and "full_pool_train" not in baselines_to_add:
            # Use existing full_pool_train predictions
            print("  Loading existing full_pool_train predictions...")
            full_pool_preds = pd.read_csv(full_pool_preds_path)
            # Need to train adapter to get predictions on pool
            # Actually, for hl/el2n we need predictions on POOL, not test
            # We need to retrain to get pool predictions

        if "full_pool_train" in baselines_to_add or needs_error_baselines:
            print("\n  Training full_pool_train model...")
            full_train_df = pool_pred[[text_col, label_col]]
            aug_train = _build_aug_train(train_df, full_train_df, seed)

            set_all_seeds(seed)
            res = _retrain_and_eval_simple(
                tag="full_pool_train",
                adapter_cls=AdapterCls,
                model_cfg=model_cfg,
                device=device,
                train_df=aug_train,
                val_df=val_df,
                test_df=test_df,
                text_col=text_col,
                label_col=label_col,
                out_dir=run_dir,
            )
            full_pool_adapter = res.pop("adapter")
            results["full_pool_train"] = res

            # Generate error predictions on pool for hl/el2n
            if needs_error_baselines:
                print("  Generating error scores on pool...")
                pool_out = full_pool_adapter.predict(pool_pred, text_col, label_col)
                pool_pred_for_error = pool_pred.copy()
                pool_pred_for_error["prob_pos"] = pool_out["probs"][:, 1]
                pool_pred_for_error["pred"] = pool_out["preds"]
                pool_pred_for_error["performance"] = (
                    pool_pred_for_error["pred"] == pool_pred_for_error[label_col]
                ).astype(int)

            del full_pool_adapter
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # ---- Step 3: Generate error-based selections ----
    if pool_pred_for_error is not None:
        if "hl" in baselines_to_add:
            selectors["hl"] = bl_high_loss(pool_pred_for_error, N, label_col, seed)[[text_col, label_col]]

        if "el2n" in baselines_to_add:
            selectors["el2n"] = bl_el2n(pool_pred_for_error, N, label_col, seed)[[text_col, label_col]]

    # ---- Step 4: Train and evaluate each selector ----
    for tag, selection_df in selectors.items():
        if len(selection_df) == 0:
            warnings.warn(f"Selector {tag} is empty, skipping")
            continue

        print(f"\n  Training augmented model for: {tag} (n={len(selection_df)})")

        # Save selection
        selection_df.to_csv(run_dir / f"selected_samples_{tag}.csv", index=False)

        # Build augmented training set
        aug_train = _build_aug_train(train_df, selection_df, seed)

        set_all_seeds(seed)
        res = _retrain_and_eval_simple(
            tag=tag,
            adapter_cls=AdapterCls,
            model_cfg=model_cfg,
            device=device,
            train_df=aug_train,
            val_df=val_df,
            test_df=test_df,
            text_col=text_col,
            label_col=label_col,
            out_dir=run_dir,
        )
        del res["adapter"]
        results[tag] = res

        # Free GPU memory
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # ---- Step 5: Regenerate summary ----
    regenerate_summary(run_dir, text_col, label_col)

    return {"status": "success", "results": results}


def _has_config_available(run_dir: Path) -> bool:
    """Check if config is available (either in run dir or configs/ dir)."""
    if (run_dir / "config_resolved.json").exists():
        return True

    # Check if yaml config exists in configs/ directory
    yaml_path = _PROJECT_ROOT / "configs" / f"{run_dir.name}.yaml"
    if yaml_path.exists():
        return True

    # Can infer from pool_predictions if needed
    return (run_dir / "pool_predictions.csv").exists()


def find_runs_needing_baselines(
    pattern: str,
    required_baselines: Set[str] = None,
) -> List[Path]:
    """Find all runs matching pattern that are missing critical baselines."""
    if required_baselines is None:
        required_baselines = CRITICAL_BASELINES

    runs_to_process = []

    for run_path in sorted(glob.glob(pattern)):
        run_dir = Path(run_path)
        if not run_dir.is_dir():
            continue

        # Check if it's a valid run (needs pool_predictions and some config source)
        if not (run_dir / "pool_predictions.csv").exists():
            continue
        if not _has_config_available(run_dir):
            continue

        missing = detect_missing_baselines(run_dir, required_baselines)
        if missing:
            runs_to_process.append(run_dir)

    return runs_to_process


def main():
    parser = argparse.ArgumentParser(
        description="Add missing baselines to existing experiment runs"
    )
    parser.add_argument(
        "--run",
        type=str,
        help="Path to a single run directory",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        help="Glob pattern to match multiple runs (e.g., 'runs/*_static')",
    )
    parser.add_argument(
        "--baselines",
        type=str,
        default=None,
        help="Comma-separated list of baselines to add (default: all critical)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use (cuda or cpu)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only show what would be done, don't train models",
    )

    args = parser.parse_args()

    if not args.run and not args.pattern:
        parser.error("Must specify either --run or --pattern")

    # Parse baselines
    if args.baselines:
        required_baselines = set(args.baselines.split(","))
    else:
        required_baselines = CRITICAL_BASELINES

    # Find runs to process
    if args.run:
        run_dir = Path(args.run)
        if not run_dir.exists():
            print(f"Run directory not found: {run_dir}")
            sys.exit(1)
        runs = [run_dir]
    else:
        runs = find_runs_needing_baselines(args.pattern, required_baselines)

    if not runs:
        print("No runs found needing baseline updates")
        sys.exit(0)

    print(f"Found {len(runs)} runs to process:")
    for run in runs:
        missing = detect_missing_baselines(run, required_baselines)
        print(f"  {run}: missing {sorted(missing)}")

    if args.dry_run:
        print("\n[DRY RUN MODE] No models will be trained")

    # Process each run
    total_start = time.time()
    successes = 0
    failures = 0

    for run_dir in runs:
        try:
            missing = detect_missing_baselines(run_dir, required_baselines)
            result = add_baselines_to_run(
                run_dir,
                missing,
                device=args.device,
                dry_run=args.dry_run,
            )
            if result["status"] in ("success", "dry_run"):
                successes += 1
            else:
                failures += 1
        except Exception as e:
            print(f"\nERROR processing {run_dir}: {e}")
            traceback.print_exc()
            failures += 1

    # Summary
    total_time = time.time() - total_start
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"  Total runs processed: {len(runs)}")
    print(f"  Successes: {successes}")
    print(f"  Failures: {failures}")
    print(f"  Total time: {total_time/60:.1f} minutes")


if __name__ == "__main__":
    main()
