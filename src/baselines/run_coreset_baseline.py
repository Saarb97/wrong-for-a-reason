"""CoreSet (k-center greedy) diversity-aware baseline."""

import sys
import os
import json
import warnings
import argparse
import re
from pathlib import Path
from typing import Optional, Dict, Any, List
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

# Add src and project root to path (adapters package lives at project root)
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from utils import set_all_seeds
from augmentation_baselines import evaluate_binary, _kcenter_greedy


def load_experiment(exp_dir: Path) -> Dict[str, Any]:
    """Load all required data from an existing experiment run."""
    data = {}

    # Load config
    config_path = exp_dir / "config_resolved.json"
    if config_path.exists():
        with open(config_path) as f:
            data["config"] = json.load(f)
    else:
        raise FileNotFoundError(f"No config found: {config_path}")

    # Load data splits
    for split in ["train", "val", "test", "pool"]:
        path = exp_dir / f"{split}.csv"
        if path.exists():
            data[split] = pd.read_csv(path)

    # Load pool predictions
    pool_pred_path = exp_dir / "pool_predictions.csv"
    if pool_pred_path.exists():
        data["pool_pred"] = pd.read_csv(pool_pred_path)

    return data


def get_embedding_model():
    """Load the sentence-transformer embedding model (cached across calls)."""
    if not hasattr(get_embedding_model, "_model"):
        from sentence_transformers import SentenceTransformer
        print("Loading embedding model (Qwen/Qwen3-Embedding-4B)...")
        get_embedding_model._model = SentenceTransformer(
            "Qwen/Qwen3-Embedding-4B",
            trust_remote_code=True
        )
        print("Embedding model loaded.")
    return get_embedding_model._model


def compute_embeddings(texts: List[str], batch_size: int = 64) -> np.ndarray:
    """Compute text embeddings (raw text only, no oracle/SHAP/NLI)."""
    model = get_embedding_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True
    )
    return embeddings


def run_coreset_for_experiment(exp_dir: Path, n_select: Optional[int] = None,
                                seed: Optional[int] = None) -> Dict[str, Any]:
    """Run CoreSet baseline for a single experiment."""
    print(f"\n{'='*60}")
    print(f"Running CoreSet baseline for: {exp_dir.name}")
    print(f"{'='*60}")

    # Load experiment data
    data = load_experiment(exp_dir)
    config = data["config"]
    text_col = config["data"]["text_col"]
    label_col = config["data"]["label_col"]

    if seed is None:
        seed = config.get("exp", {}).get("seed", 42)
    set_all_seeds(seed)

    # Determine selection budget from Protocol 2 if not specified
    if n_select is None:
        det_path = exp_dir / "selected_samples_deterministic.csv"
        if det_path.exists():
            det_samples = pd.read_csv(det_path)
            n_select = len(det_samples)
            print(f"Using Protocol 2 budget: N={n_select} (from {det_path.name})")
        else:
            n_select = 1000
            warnings.warn(f"Protocol 2 selection not found at {det_path}, using default N=1000")

    train_df = data["train"]
    val_df = data["val"]
    test_df = data["test"]
    pool_pred = data["pool_pred"]

    # Check if CoreSet already ran
    from utils import load_predictions
    try:
        preds = load_predictions(exp_dir, "coreset")
        print(f"CoreSet already ran for {exp_dir.name}, skipping.")
        acc = accuracy_score(preds[label_col], preds["pred"])
        return {"accuracy": acc, "already_exists": True}
    except Exception:
        pass

    # Check if selection already done (embeddings computed, k-center ran)
    selected_path = exp_dir / "selected_samples_coreset.csv"
    if selected_path.exists():
        print(f"Found cached selection at {selected_path}, skipping embedding + k-center.")
        selected = pd.read_csv(selected_path)
    else:
        # Try precomputed embeddings cache first, fall back to on-the-fly
        from precompute_embeddings import load_cached_embeddings
        # Infer dataset name from experiment directory (e.g. "ag_mc_1_static" -> "ag_mc", "imdb_1_static" -> "imdb")
        dataset_name = re.sub(r"_\d+_static$", "", exp_dir.name)

        pool_texts = pool_pred[text_col].tolist()
        train_texts = train_df[text_col].tolist()

        pool_emb = None
        if dataset_name:
            print(f"Looking for cached embeddings for dataset '{dataset_name}'...")
            pool_emb = load_cached_embeddings(dataset_name, pool_texts, text_col)

        if pool_emb is not None:
            print("Loading train embeddings from cache...")
            train_emb = load_cached_embeddings(dataset_name, train_texts, text_col)
        else:
            # Compute text embeddings (raw text only — no oracle information)
            print(f"Computing pool embeddings ({len(pool_pred)} samples)...")
            pool_emb = compute_embeddings(pool_texts)
            print(f"Computing train embeddings ({len(train_df)} samples)...")
            train_emb = compute_embeddings(train_texts)

            # Auto-save computed embeddings to parquet cache so future seeds load instantly
            if dataset_name and pool_emb is not None:
                try:
                    parquet_cache_path = Path("data") / f"{dataset_name}_embeddings.parquet"
                    if not parquet_cache_path.exists():
                        emb_cols = [f"emb_{i}" for i in range(pool_emb.shape[1])]
                        emb_df = pd.DataFrame(pool_emb, columns=emb_cols)
                        cache_df = pd.concat([pool_pred[[text_col]].reset_index(drop=True), emb_df], axis=1)
                        cache_df.to_parquet(parquet_cache_path, index=False)
                        print(f"Saved dataset embeddings cache to {parquet_cache_path}")
                except Exception as e:
                    print(f"Warning: Failed to save embedding cache: {e}")

        # Run CoreSet selection: k-center greedy starting from train embeddings
        # Selects pool samples maximally distant from existing training data
        print(f"Running k-center greedy (n={n_select})...")
        selected_indices = _kcenter_greedy(train_emb, pool_emb, n_select, seed)
        selected = pool_pred.iloc[selected_indices][[text_col, label_col]]
        print(f"Selected {len(selected)} samples via CoreSet")

        # Save selected samples
        selected.to_csv(selected_path, index=False)

    # Build augmented training set
    aug_train = pd.concat([train_df, selected], ignore_index=True)
    aug_train = aug_train.sample(frac=1, random_state=seed).reset_index(drop=True)

    # Retrain model
    print("Retraining model with CoreSet-selected samples...")
    from adapters import REGISTRY as MODEL_REGISTRY
    adapter_name = config["model"]["adapter"]
    AdapterCls = MODEL_REGISTRY[adapter_name]

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build model config as a SimpleNamespace so all fields (including ckpt_path) are present
    from types import SimpleNamespace
    model_dict = dict(config["model"])
    # Infer num_classes from train_df if not specified
    if "num_classes" not in model_dict or model_dict["num_classes"] is None:
        model_dict["num_classes"] = int(train_df[label_col].nunique())
        print(f"Inferred num_classes: {model_dict['num_classes']}")
    # Propagate exp.seed to model.seed if missing (older configs don't have it)
    if "seed" not in model_dict:
        model_dict["seed"] = config.get("exp", {}).get("seed", seed)
    model_cfg = SimpleNamespace(**model_dict)
    # Override ckpt_path to a coreset-specific path to avoid overwriting the original checkpoint
    model_cfg.ckpt_path = str(exp_dir / "best_model_coreset.pth")
    adapter = AdapterCls(model_cfg, device)
    adapter.prepare()
    adapter.train(aug_train, val_df, text_col, label_col)

    # Evaluate
    preds_dict = adapter.predict(test_df, text_col, label_col)
    probs = preds_dict["probs"]
    from augmentation_baselines import evaluate_metrics
    test_results = evaluate_metrics(preds_dict["labels"], preds_dict["preds"], probs)

    # Save predictions
    coreset_preds_path = exp_dir / "preds_aug_coreset.csv"
    preds_df = test_df.copy()
    preds_df["pred"] = preds_dict["preds"]
    
    num_classes = probs.shape[1] if len(probs.shape) > 1 else 2
    if num_classes == 2:
        preds_df["prob_pos"] = probs[:, 1]
    else:
        for c in range(num_classes):
            preds_df[f"prob_{c}"] = probs[:, c]
        preds_df["confidence"] = probs.max(axis=1)

    preds_df.to_csv(coreset_preds_path, index=False)

    # Update aug_baselines_summary.csv if present
    summary_path = exp_dir / "aug_baselines_summary.csv"
    if summary_path.exists():
        try:
            summary_df = pd.read_csv(summary_path)
            new_row = {
                'tag': 'coreset',
                'acc': test_results.get('accuracy', np.nan),
                'macro_f1': test_results.get('macro_f1', np.nan),
                'roc_auc': test_results.get('roc_auc', np.nan),
                'pr_auc': test_results.get('pr_auc', np.nan),
                'preds_path': str(coreset_preds_path.name)
            }
            summary_df = summary_df[summary_df['tag'] != 'coreset']
            summary_df = pd.concat([summary_df, pd.DataFrame([new_row])], ignore_index=True)
            summary_df.to_csv(summary_path, index=False)
            print(f"Updated {summary_path.name} with coreset metrics.")
        except Exception as e:
            print(f"Warning: Failed to update summary CSV: {e}")

    # Try to merge into the combined prediction file if it exists
    combined_path = exp_dir / "test_predictions_combined.csv"
    if combined_path.exists():
        try:
            combined_df = pd.read_csv(combined_path)
            
            # Align by row_id if present
            if "row_id" in preds_df.columns:
                preds_df_sorted = preds_df.sort_values("row_id")
                combined_df = combined_df.sort_values("row_id")
            else:
                preds_df_sorted = preds_df
                
            combined_df["pred_coreset"] = preds_df_sorted["pred"].values
            if num_classes == 2 and "prob_pos" in preds_df_sorted.columns:
                combined_df["prob_pos_coreset"] = preds_df_sorted["prob_pos"].values
            combined_df.to_csv(combined_path, index=False)
            
            print("Successfully merged coreset predictions into combined file.")
        except Exception as e:
            print(f"Failed to merge coreset predictions into combined file: {e}")

    print(f"CoreSet accuracy: {test_results['accuracy']:.4f}")
    if "roc_auc" in test_results and not np.isnan(test_results["roc_auc"]):
        print(f"CoreSet ROC-AUC: {test_results['roc_auc']:.4f}")
    if "macro_f1" in test_results:
        print(f"CoreSet Macro-F1: {test_results['macro_f1']:.4f}")

    return test_results


def _numeric_sort_key(p: Path) -> tuple:
    """Sort paths so that e.g. imdb_1_static < imdb_2_static < imdb_10_static."""
    name = p.name
    m = re.search(r'_(\d+)_', name)
    seed_num = int(m.group(1)) if m else 0
    return (name.split('_')[0], seed_num)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", type=str, help="Single experiment directory")
    parser.add_argument("--pattern", type=str, help="Glob pattern for multiple experiments")
    parser.add_argument("--datasets", nargs="+", default=["imdb", "ade_corpus", "civil_comments"],
                        help="Dataset prefixes to include")
    parser.add_argument("--n_select", type=int, default=None,
                        help="Number of samples to select (default: match Protocol 2 budget)")
    parser.add_argument("--max_seeds", type=int, default=5,
                        help="Max seeds per dataset")
    args = parser.parse_args()

    if args.exp_dir:
        # Single experiment mode: skip dataset filtering, use explicit path
        exp_dirs = [Path(args.exp_dir)]
        # Just verify config exists
        if not (exp_dirs[0] / "config_resolved.json").exists():
            print(f"ERROR: No config found at {exp_dirs[0] / 'config_resolved.json'}")
            sys.exit(1)
        final_dirs = exp_dirs
    elif args.pattern:
        import glob
        exp_dirs = sorted(
            (Path(p) for p in glob.glob(args.pattern) if Path(p).is_dir()),
            key=_numeric_sort_key
        )
        # Filter by dataset — only plain *_{seed}_static dirs (no beta, target, filtered variants)
        filtered = []
        for d in exp_dirs:
            for ds in args.datasets:
                if d.name.startswith(ds) and d.name.endswith("_static"):
                    middle = d.name[len(ds)+1:-len("_static")]
                    if middle.isdigit():
                        filtered.append(d)
                        break

        # Filter out dirs without config_resolved.json
        filtered = [d for d in filtered if (d / "config_resolved.json").exists()]

        # Limit seeds per dataset
        from collections import defaultdict
        ds_counts = defaultdict(int)
        final_dirs = []
        for d in filtered:
            ds = next(ds for ds in args.datasets if d.name.startswith(ds))
            if ds_counts[ds] < args.max_seeds:
                final_dirs.append(d)
                ds_counts[ds] += 1
    else:
        print("Must specify --exp_dir or --pattern")
        sys.exit(1)

    print(f"Running CoreSet on {len(final_dirs)} experiments:")
    for d in final_dirs:
        print(f"  {d.name}")

    results = []
    for exp_dir in final_dirs:
        try:
            res = run_coreset_for_experiment(exp_dir, args.n_select)
            res["exp_dir"] = exp_dir.name
            results.append(res)
        except Exception as e:
            print(f"ERROR on {exp_dir.name}: {e}")
            import traceback
            traceback.print_exc()

    if results:
        df = pd.DataFrame(results)
        print("\n=== CoreSet Results Summary ===")
        print(df.to_string(index=False))
        os.makedirs("figures", exist_ok=True)
        df.to_csv("figures/coreset_baseline_results.csv", index=False)


if __name__ == "__main__":
    main()
