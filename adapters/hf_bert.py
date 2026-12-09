import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd
from typing import Dict, Any

# Assuming .base is available in your environment
from .base import TestedModelAdapter

class _SentimentDS(Dataset):
    def __init__(self, texts, labels, tok, max_len: int):
        self.texts = list(map(str, texts))
        self.labels = list(labels)
        self.tok = tok
        self.max_len = max_len

    def __len__(self): 
        return len(self.texts)

    def __getitem__(self, i):
        enc = self.tok(
            self.texts[i], 
            truncation=True, 
            padding="max_length",
            max_length=self.max_len, 
            return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(int(self.labels[i]), dtype=torch.long)
        }

class HFBertAdapter(TestedModelAdapter):
    def prepare(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.name)
        
        # Load model with classification head automatically attached
        num_labels = getattr(self.cfg, "num_classes", 2)
        print(f"DEBUG: HFBertAdapter preparing with num_labels={num_labels}")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.cfg.name, 
            num_labels=num_labels
        ).to(self.device)
        print(f"DEBUG: Model config num_labels: {self.model.config.num_labels}")

        # Freeze logic
        if getattr(self.cfg, "freeze_encoder", False):
            # Dynamically find the base model (e.g., .roberta or .bert) and freeze it
            base_model = getattr(self.model, self.model.base_model_prefix)
            for p in base_model.parameters():
                p.requires_grad = False
            print("Encoder frozen. Training only the classification head.")
        
        self.loss_fn = nn.CrossEntropyLoss()

    def _loader(self, df, text_col, label_col, shuffle=True):
        import sys
        sys.path.insert(0, 'src')
        from utils import seed_worker, get_dataloader_generator
        ds = _SentimentDS(df[text_col], df[label_col], self.tokenizer, self.cfg.max_len)
        if not hasattr(self.cfg, 'seed') or self.cfg.seed is None:
            raise ValueError("ModelCfg.seed must be set. Ensure exp.seed is propagated to model.seed before training.")
        seed = self.cfg.seed
        return DataLoader(
            ds,
            batch_size=self.cfg.batch_size,
            shuffle=shuffle,
            worker_init_fn=seed_worker,
            generator=get_dataloader_generator(seed) if shuffle else None
        )

    def train(self, train_df: pd.DataFrame, val_df: pd.DataFrame,
              text_col: str, label_col: str) -> None:
        
        # Use a higher learning rate if the encoder is frozen
        lr = self.cfg.lr
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr)
        
        best, bad = float("inf"), 0
        if not hasattr(self.cfg, "ckpt_path") or not self.cfg.ckpt_path:
            raise ValueError("HFBertAdapter: cfg.ckpt_path not set.")
        
        ckpt_path = self.cfg.ckpt_path

        for ep in range(1, self.cfg.epochs + 1):
            # --- Train Phase ---
            self.model.train()
            tr_loss = 0.0
            for b in self._loader(train_df, text_col, label_col, True):
                ids = b["input_ids"].to(self.device)
                m = b["attention_mask"].to(self.device)
                y = b["labels"].to(self.device)

                opt.zero_grad()
                # HF models return an object; access .logits
                outputs = self.model(ids, attention_mask=m)
                loss = self.loss_fn(outputs.logits, y)
                
                loss.backward()
                opt.step()
                tr_loss += loss.item()

            # Save the first epoch as insurance (outside batch loop).
            if ep == 1:
                torch.save(self.model.state_dict(), ckpt_path)

            # --- Validation Phase ---
            self.model.eval()
            v_loss, n_batches = 0.0, 0
            with torch.no_grad():
                for b in self._loader(val_df, text_col, label_col, False):
                    ids = b["input_ids"].to(self.device)
                    m = b["attention_mask"].to(self.device)
                    y = b["labels"].to(self.device)
                    
                    val_outputs = self.model(ids, attention_mask=m)
                    v_loss += self.loss_fn(val_outputs.logits, y).item()
                    n_batches += 1
            
            avg_v = v_loss / max(1, n_batches)
            print(f"Epoch {ep} | val_loss {avg_v:.4f}")

            # Early Stopping & Checkpointing
            if avg_v < best - 1e-4:
                best = avg_v
                bad = 0
                torch.save(self.model.state_dict(), ckpt_path)
            else:
                bad += 1
                if bad >= self.cfg.early_patience:
                    print("Early stopping triggered.")
                    break

        # Load best model after training
        try:
            self.model.load_state_dict(torch.load(ckpt_path, map_location=self.device))
            print(f"Loaded best checkpoint from {ckpt_path}")
        except Exception as e:
            print(f"Warning: Could not load checkpoint ({e}).")

    def predict(self, df: pd.DataFrame, text_col: str, label_col: str) -> Dict[str, Any]:
        sm = nn.Softmax(dim=1)
        self.model.eval()
        probs, preds, labels = [], [], []
        
        with torch.no_grad():
            for b in self._loader(df, text_col, label_col, False):
                ids = b["input_ids"].to(self.device)
                m = b["attention_mask"].to(self.device)
                y = b["labels"].cpu().numpy()
                
                # Use .logits for prediction
                logits = self.model(ids, attention_mask=m).logits
                p = sm(logits).cpu().numpy()
                
                probs.append(p)
                preds.append(p.argmax(1))
                labels.append(y)
        
        import numpy as np
        return {
            "probs": np.vstack(probs),
            "preds": np.concatenate(preds),
            "labels": np.concatenate(labels)
        }