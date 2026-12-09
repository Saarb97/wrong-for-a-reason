"""
Adapter for decoder-only models (Llama, GPT-2, Mistral, etc.) with full fine-tuning.
Inherits from HFBertAdapter; only overrides prepare() to handle:
  1. Missing pad token (decoders use EOS)
  2. Left-side padding (classification head reads last token)
  3. BF16 precision (practical for 1B+ models)
"""
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import Dict, Any

from .hf_bert import HFBertAdapter


class HFDecoderAdapter(HFBertAdapter):
    def prepare(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.name)

        # Decoder models have no pad token by default; use EOS
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        # Classification head reads the last non-padding token.
        # Left-padding ensures that token is always the final text token.
        self.tokenizer.padding_side = "left"

        num_labels = getattr(self.cfg, "num_classes", 2)
        # Load in BF16 for memory efficiency on 1B+ models
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.cfg.name,
            num_labels=num_labels,
            torch_dtype=torch.bfloat16,
        ).to(self.device)

        # Sync pad token so the model ignores padding positions
        self.model.config.pad_token_id = self.tokenizer.pad_token_id

        # Freeze logic (inherited behavior)
        if getattr(self.cfg, "freeze_encoder", False):
            base_model = getattr(self.model, self.model.base_model_prefix)
            for p in base_model.parameters():
                p.requires_grad = False
            print("Encoder frozen. Training only the classification head.")

        self.loss_fn = nn.CrossEntropyLoss()

    def predict(self, df: pd.DataFrame, text_col: str, label_col: str) -> Dict[str, Any]:
        sm = nn.Softmax(dim=1)
        self.model.eval()
        probs, preds, labels = [], [], []

        with torch.no_grad():
            for b in self._loader(df, text_col, label_col, False):
                ids = b["input_ids"].to(self.device)
                m = b["attention_mask"].to(self.device)
                y = b["labels"].cpu().numpy()

                logits = self.model(ids, attention_mask=m).logits
                # Cast to float32 before softmax/numpy (BF16 not supported by numpy)
                p = sm(logits.float()).cpu().numpy()

                probs.append(p)
                preds.append(p.argmax(1))
                labels.append(y)

        return {
            "probs": np.vstack(probs),
            "preds": np.concatenate(preds),
            "labels": np.concatenate(labels),
        }
