import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import get_peft_model, LoraConfig, TaskType, get_peft_model_state_dict, set_peft_model_state_dict
import pandas as pd
from typing import Dict, Any

# Assuming .base and .sentiment_ds are available or defined in the same file
from .base import TestedModelAdapter
# Reuse the dataset class from hf_bert
from .hf_bert import _SentimentDS

class HFLlamaAdapter(TestedModelAdapter):
    def prepare(self) -> None:
        """
        Loads Llama 3 in BF16 precision and injects LoRA adapters.
        """
        print(f"Loading Llama 3 backbone: {self.cfg.name}")
        
        # 1. Tokenizer Setup
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.name)
        
        # Llama 3 has no default pad token. We use EOS.
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # CRITICAL: Decoder models must pad on the LEFT for classification
        # so the last token seen by the head is the actual text, not padding.
        self.tokenizer.padding_side = "left"

        # 2. Model Loading (BF16)
        num_labels = getattr(self.cfg, "num_classes", 2)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.cfg.name,
            num_labels=num_labels,
            torch_dtype=torch.bfloat16,  # Load weights in BF16 to save memory
            device_map=str(self.device)  # device_map expects string, not torch.device
        )

        # Sync model pad token id so it ignores padding in calculations
        self.model.config.pad_token_id = self.tokenizer.pad_token_id
        self.model.config.use_cache = False # Gradient checkpointing works better with this off
        
        # FIX: Hugging Face sometimes initializes the classification head with NaNs in bfloat16.
        # This occurs randomly based on the seed. We check for NaNs and re-initialize in float32.
        if hasattr(self.model, "score"):
            with torch.no_grad():
                if torch.isnan(self.model.score.weight).any():
                    print("WARNING: HF initialized score.weight with NaNs. Re-initializing in float32.")
                    std = getattr(self.model.config, "initializer_range", 0.02)
                    new_weight = torch.empty_like(self.model.score.weight, dtype=torch.float32)
                    new_weight.normal_(mean=0.0, std=std)
                    self.model.score.weight.copy_(new_weight.to(torch.bfloat16))
        
        # 3. LoRA Configuration
        # Target all linear layers to maximize learning capacity
        peft_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            inference_mode=False,
            r=16,                  # Rank
            lora_alpha=32,         # Scaling factor
            lora_dropout=0.1,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"] 
        )
        
        # 4. Wrap model
        self.model = get_peft_model(self.model, peft_config)
        self.model.print_trainable_parameters()
        
        # We need the loss function. 
        # Note: HF models return loss automatically, but we can stick to your manual pattern.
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
        
        lr = self.cfg.lr
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr)

        best, bad = float("inf"), 0
        if not hasattr(self.cfg, "ckpt_path") or not self.cfg.ckpt_path:
            raise ValueError("HFLlamaAdapter: cfg.ckpt_path not set.")
        ckpt_path = self.cfg.ckpt_path

        # Enable gradient checkpointing for memory efficiency
        # (Allows training 8B on smaller VRAM by trading compute for memory)
        if hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()

        for ep in range(1, self.cfg.epochs + 1):
            # --- Train Phase ---
            self.model.train()
            tr_loss = 0.0
            
            loader = self._loader(train_df, text_col, label_col, True)
            
            for i, b in enumerate(loader):
                ids = b["input_ids"].to(self.device)
                m = b["attention_mask"].to(self.device)
                y = b["labels"].to(self.device)

                opt.zero_grad()
                
                # USE AUTOCAST for BF16/Mixed Precision Stability
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    outputs = self.model(input_ids=ids, attention_mask=m)
                    # LlamaForSequenceClassification returns logits directly
                    loss = self.loss_fn(outputs.logits.float(), y)
                
                loss.backward()
                
                # Actually clip gradients to prevent explosions during bf16 training
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                opt.step()
                tr_loss += loss.item()

                # Save first epoch as insurance
                if ep == 1 and i == 0:
                    torch.save(get_peft_model_state_dict(self.model), ckpt_path)
                    
            avg_tr = tr_loss / max(1, len(loader))
            print(f"Epoch {ep} | train_loss {avg_tr:.4f}")

            # --- Validation Phase ---
            self.model.eval()
            v_loss, n_batches = 0.0, 0
            with torch.no_grad():
                for b in self._loader(val_df, text_col, label_col, False):
                    ids = b["input_ids"].to(self.device)
                    m = b["attention_mask"].to(self.device)
                    y = b["labels"].to(self.device)
                    
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        val_outputs = self.model(input_ids=ids, attention_mask=m)
                        v_loss += self.loss_fn(val_outputs.logits.float(), y).item()
                    
                    n_batches += 1
            
            avg_v = v_loss / max(1, n_batches)
            print(f"Epoch {ep} | val_loss {avg_v:.4f}")

            # Early Stopping
            if avg_v < best - 1e-4:
                best = avg_v
                bad = 0
                # For PEFT, we save only the adapter weights, not the full 8B model!
                torch.save(get_peft_model_state_dict(self.model), ckpt_path) 
            else:
                bad += 1
                if bad >= self.cfg.early_patience:
                    print("Early stopping triggered.")
                    break

        # Load best adapter
        try:
            state_dict = torch.load(ckpt_path)
            set_peft_model_state_dict(self.model, state_dict)
            print(f"Loaded best adapter from {ckpt_path}")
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
                
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = self.model(ids, attention_mask=m).logits
                    # Move to float32 for softmax calculation to avoid underflow
                    p = sm(logits.float()).cpu().numpy()
                
                probs.append(p)
                preds.append(p.argmax(1))
                labels.append(y)
        
        import numpy as np
        return {
            "probs": np.vstack(probs),
            "preds": np.concatenate(preds),
            "labels": np.concatenate(labels)
        }