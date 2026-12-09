# adapters/hf_generic.py
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from typing import Dict, Any, Optional

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
)

from .base import TestedModelAdapter


def _ensure_binary_labels(df: pd.DataFrame, label_col: str) -> None:
    pass

class _TextClsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len: int):
        self.texts = list(map(str, texts))
        self.labels = list(map(int, labels))
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        enc = self.tok(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


class HFGenericAdapter(TestedModelAdapter):
    """
    Generic Hugging Face sequence classification adapter.
    Returns:
      - probs: np.ndarray [N, K]
      - preds: np.ndarray [N]
      - labels: np.ndarray [N]
    """

    def prepare(self) -> None:
        # tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.name)

        num_labels = getattr(self.cfg, "num_classes", 2)
        
        config = AutoConfig.from_pretrained(self.cfg.name)
        config.num_labels = num_labels
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.cfg.name, config=config
        ).to(self.device)

        # training knobs with sensible defaults
        self.max_len: int = getattr(self.cfg, "max_len", 256)
        self.batch_size: int = getattr(self.cfg, "batch_size", 32)
        self.epochs: int = getattr(self.cfg, "epochs", 4)
        self.lr: float = getattr(self.cfg, "lr", 2e-5)
        self.early_patience: int = getattr(self.cfg, "early_patience", 2)
        self.ckpt_path: str = getattr(self.cfg, "ckpt_path", "best_hf_generic.pth")

        self.loss_fn = nn.CrossEntropyLoss()
        self.collate = DataCollatorWithPadding(self.tokenizer)

    # ---------- internal helpers ----------

    def _loader(self, df: pd.DataFrame, text_col: str, label_col: str, shuffle: bool) -> DataLoader:
        import sys
        sys.path.insert(0, 'src')
        from utils import seed_worker, get_dataloader_generator
        ds = _TextClsDataset(df[text_col], df[label_col], self.tokenizer, self.max_len)
        seed = getattr(self.cfg, 'seed', 42)
        return DataLoader(
            ds,
            batch_size=self.batch_size,
            shuffle=shuffle,
            collate_fn=self.collate,
            worker_init_fn=seed_worker,
            generator=get_dataloader_generator(seed) if shuffle else None
        )

    def _run_epoch(self, loader: DataLoader, train: bool) -> float:
        if train:
            self.model.train()
        else:
            self.model.eval()

        total_loss = 0.0
        for batch in loader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            if train:
                self.model.zero_grad()

            out = self.model(**batch)  # returns .loss and .logits when labels provided
            loss = out.loss if out.loss is not None else self.loss_fn(out.logits, batch["labels"])
            total_loss += float(loss.item())

            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                # AdamW with weight decay is default in HF Trainer; keep it simple here
                self.optimizer.step()

        return total_loss / max(1, len(loader))

    # ---------- public API ----------

    def train(self, train_df: pd.DataFrame, val_df: pd.DataFrame,
              text_col: str, label_col: str) -> None:
        _ensure_binary_labels(train_df, label_col)
        _ensure_binary_labels(val_df, label_col)

        train_loader = self._loader(train_df, text_col, label_col, shuffle=True)
        val_loader   = self._loader(val_df,   text_col, label_col, shuffle=False)

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)

        best_val = float("inf")
        bad = 0
        for ep in range(1, self.epochs + 1):
            tr_loss = self._run_epoch(train_loader, train=True)
            with torch.no_grad():
                val_loss = self._run_epoch(val_loader, train=False)

            print(f"[hf_generic] epoch {ep}/{self.epochs}  train {tr_loss:.4f}  val {val_loss:.4f}")

            if val_loss < best_val - 1e-4:
                best_val = val_loss
                bad = 0
                torch.save(self.model.state_dict(), self.ckpt_path)
            else:
                bad += 1
                if bad >= self.early_patience:
                    print("[hf_generic] early stopping")
                    break

        # reload best
        if self.ckpt_path and torch.cuda.is_available() or True:
            self.model.load_state_dict(torch.load(self.ckpt_path, map_location=self.device))

    def predict(self, df: pd.DataFrame, text_col: str, label_col: str) -> Dict[str, Any]:
        _ensure_binary_labels(df, label_col)

        loader = self._loader(df, text_col, label_col, shuffle=False)
        self.model.eval()
        softmax = nn.Softmax(dim=1)

        probs, preds, labels = [], [], []
        with torch.no_grad():
            for batch in loader:
                labels.append(batch["labels"].cpu().numpy())
                batch = {k: v.to(self.device) for k, v in batch.items()}
                logits = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
                p = softmax(logits).cpu().numpy()
                yhat = p.argmax(axis=1)
                probs.append(p)
                preds.append(yhat)

        P = np.vstack(probs)
        Y = np.concatenate(labels)
        Yhat = np.concatenate(preds)

        return {"probs": P, "preds": Yhat, "labels": Y}

    # optional - match base interface
    def save(self, path: Optional[str] = None) -> None:
        torch.save(self.model.state_dict(), path or self.ckpt_path)

    def load(self, path: Optional[str] = None) -> None:
        self.model.load_state_dict(torch.load(path or self.ckpt_path, map_location=self.device))
