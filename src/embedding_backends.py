# embedding_backends.py
from __future__ import annotations
from typing import List, Protocol, Optional
import torch
import numpy as np

class EmbeddingBackend(Protocol):
    """Return one vector per input text, same order."""
    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        ...

class QwenSbertBackend:
    """
    Local embedding backend using sentence-transformers wrapper for
    Qwen/Qwen3-Embedding-4B.
    """
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Embedding-4B",
        device_map: Optional[str] = "auto",
        use_flash_attn2: bool = False,
        torch_dtype: Optional[torch.dtype] = torch.bfloat16,
        padding_side: str = "left",
        normalize: bool = True,        # L2 normalize like many SBERT-style models
        prompt_name_for_queries: Optional[str] = None,
    ):
        from sentence_transformers import SentenceTransformer

        model_kwargs = {}
        if use_flash_attn2:
            model_kwargs["attn_implementation"] = "flash_attention_2"
        if device_map is not None:
            model_kwargs["device_map"] = device_map
        if torch_dtype is not None:
            model_kwargs["torch_dtype"] = torch_dtype

        tokenizer_kwargs = {"padding_side": padding_side}

        self.model = SentenceTransformer(
            model_name,
            model_kwargs=model_kwargs,
            tokenizer_kwargs=tokenizer_kwargs,
        )
        self.normalize = normalize
        self.prompt_name = prompt_name_for_queries

    @torch.inference_mode()
    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        # sentence-transformers returns np.ndarray
        # We’ll use the “document” path (no query prompt) by default.
        vecs = self.model.encode(
            texts,
            batch_size=batch_size,
            prompt_name=None,  # for documents; caller can pass a separate backend for queries if needed
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        # Ensure float32 for downstream metric stability and parquet size/compat
        if vecs.dtype != np.float32:
            vecs = vecs.astype(np.float32, copy=False)
        return vecs.tolist()
