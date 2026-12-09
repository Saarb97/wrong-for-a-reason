import os
import re
import random
from dotenv import load_dotenv
load_dotenv()
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OPENBLAS_NUM_THREADS"] = "64"
os.environ["OMP_NUM_THREADS"] = "1"
# Required for deterministic CUDA operations (cuBLAS) with PyTorch
# MUST be set before importing torch
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from dataclasses import dataclass
from typing import Optional, Dict, Any
import numpy as np
import pandas as pd
import gc
import torch
import subprocess
import os
import csv
from io import StringIO
from sklearn.metrics import accuracy_score, roc_auc_score, precision_recall_curve, auc

# ───────────── config ─────────────


def check_gpu_occupancy(threshold_mb=300, strict_mode=False):
    """Check if GPU has significant VRAM in use by other processes."""
    try:
        # 1. Get the list of processes running on GPUs via nvidia-smi
        # We query: GPU Index, Process ID, Used Memory
        cmd = [
            "nvidia-smi", 
            "--query-compute-apps=gpu_uuid,pid,used_memory", 
            "--format=csv,noheader,nounits"
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except FileNotFoundError:
        print("Warning: nvidia-smi not found. Cannot check GPU exclusivity.")
        return
    except subprocess.CalledProcessError:
        print("Warning: nvidia-smi failed to run.")
        return

    # If output is empty, the GPU is clean
    if not result.stdout.strip():
        print("GPU is clean. No other compute processes detected.")
        return

    current_pid = os.getpid()
    foreign_processes = []
    
    # Parse the CSV output
    reader = csv.reader(StringIO(result.stdout))
    for row in reader:
        if not row: continue
        
        gpu_uuid, pid_str, used_mem_str = [x.strip() for x in row]
        pid = int(pid_str)
        used_mem = int(used_mem_str)

        if pid == current_pid:
            continue

        if used_mem > threshold_mb:
            # 2. Find out WHO owns this process
            try:
                # 'ps -o user= -p PID' returns just the username
                user_cmd = ["ps", "-o", "user=", "-p", str(pid)]
                user_res = subprocess.run(user_cmd, capture_output=True, text=True)
                username = user_res.stdout.strip()
            except Exception:
                username = "Unknown"

            foreign_processes.append({
                "pid": pid,
                "user": username,
                "memory": used_mem,
                "uuid": gpu_uuid
            })

    # 3. Report findings
    if foreign_processes:
        print("\n" + "!" * 60)
        print("GPU CONTENTION DETECTED!")
        print("The following processes are already consuming VRAM on your assigned GPU:")
        print(f"{'PID':<10} {'USER':<15} {'VRAM (MB)':<10}")
        print("-" * 40)
        
        for p in foreign_processes:
            print(f"{p['pid']:<10} {p['user']:<15} {p['memory']:<10}")
            
        print("!" * 60 + "\n")

        if strict_mode:
            raise EnvironmentError(f"Aborting: GPU is shared with user {foreign_processes[0]['user']}.")
    else:
        print("GPU seems clear (usage below threshold).")

def get_cpu_cores():
    try:
        # os.sched_getaffinity(0) returns the set of CPUs accessible 
        # to the current process (PID 0).
        return len(os.sched_getaffinity(0))
    except AttributeError:
        # Fallback for non-Linux systems
        return os.cpu_count()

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
    single_cluster_ablation: bool = False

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
    """Set all random seeds for reproducibility."""
    # Python random
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch
    torch.manual_seed(seed)

    # CUDA
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # cuDNN: disable benchmark for determinism (slower but reproducible)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    # Enforce deterministic algorithms (will error on non-deterministic ops)
    # Note: CUBLAS_WORKSPACE_CONFIG is set at module import time (top of file)
    # See: https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility
    torch.use_deterministic_algorithms(True)


def seed_worker(worker_id):
    """Worker init function for DataLoader reproducibility."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_dataloader_generator(seed: int) -> torch.Generator:
    """Return a seeded generator for DataLoader shuffling."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g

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

def clean_text_column(df, text_col_name):
    start_len = len(df)
    df = df[df[text_col_name].notnull()]
    df = df[df[text_col_name].str.strip().astype(bool)]
    def clean_text(text):
        text = text.lower()
        text = re.sub(r"^[-a-zA-Z0-9@:%._\\+~#=]{1,256}\\.[a-zA-Z0-9()]{1,6}\\b(?:[-a-zA-Z0-9()@:%_\\+.~#?&\\/=]*)$", '', text, flags=re.MULTILINE)
        text = re.sub(r'[^a-zA-Z0-9\s!?.,]', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    df[text_col_name] = df[text_col_name].apply(clean_text)
    def has_valid(text):
        if re.fullmatch(r'[!?.,\s]*', text): return False
        if len(text.strip()) < 4: return False
        return True
    df = df[df[text_col_name].apply(has_valid)]
    print(f"Cleaned: {start_len} → {len(df)}")
    return df

def evaluate_binary(labels, preds, pos_probs) -> Dict[str, float]:
    acc = accuracy_score(labels, preds)
    roc = roc_auc_score(labels, pos_probs)
    prec, rec, _ = precision_recall_curve(labels, pos_probs)
    pr_auc = auc(rec, prec)
    return {"accuracy": acc, "roc_auc": roc, "pr_auc": pr_auc}

def _mask(s: str, keep_last: int = 4) -> str:
    return ("*" * max(0, len(s) - keep_last)) + s[-keep_last:] if s else ""

def resolve_openai_api_key(cli_key: Optional[str] = None, cfg_key: Optional[str] = None) -> str:
    """
    Precedence: CLI > env > cfg > error.
    Supports both OPENAI_API_KEY and OPENAI_API_KEY in env.
    """
    if cli_key and cli_key.strip():
        return cli_key.strip()
    env_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    if env_key and env_key.strip():
        return env_key.strip()
    if cfg_key and cfg_key.strip():
        return cfg_key.strip()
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

def load_predictions(run_dir, method: str) -> pd.DataFrame:
    """
    Helper function to load baseline predictions for a given method from a run directory.
    Supports both individual preds files (preds_aug_<method>.csv or preds_baseline_no_aug.csv)
    and the consolidated test_predictions_combined.csv file.
    """
    # 1. Try to find the individual file first
    if method == "baseline_no_aug":
        filename = "preds_baseline_no_aug.csv"
    else:
        filename = f"preds_aug_{method}.csv"
        
    path = os.path.join(run_dir, filename)
    if os.path.exists(path):
        return pd.read_csv(path)
        
    # 2. Try the consolidated file
    combined_path = os.path.join(run_dir, "test_predictions_combined.csv")
    if os.path.exists(combined_path):
        combined_df = pd.read_csv(combined_path)
        
        # Check if the method exists in the combined columns
        pred_col = f"pred_{method}"
        if pred_col in combined_df.columns:
            # Reconstruct the original DataFrame format
            text_col = "text" if "text" in combined_df.columns else combined_df.columns[0]
            label_col = "label" if "label" in combined_df.columns else combined_df.columns[1]
            
            res_df = combined_df[[text_col, label_col]].copy()
            res_df["pred"] = combined_df[pred_col]
            
            # Find and rename probability columns
            suffix = f"_{method}"
            prob_cols = [c for c in combined_df.columns if c.endswith(suffix) and c != pred_col]
            for col in prob_cols:
                original_name = col[:-len(suffix)]
                res_df[original_name] = combined_df[col]
                
            return res_df
            
    raise FileNotFoundError(f"Could not find predictions for method '{method}' in {run_dir} (neither individual file nor combined predictions found).")