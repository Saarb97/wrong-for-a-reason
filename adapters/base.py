from abc import ABC, abstractmethod
from typing import Dict, Any
import pandas as pd

class TestedModelAdapter(ABC):
    """Uniform interface the runner uses for any 'tested model'."""
    def __init__(self, cfg_model: Any, device: Any) -> None:
        self.cfg = cfg_model
        self.device = device

    def prepare(self) -> None:
        """Optional: lazy downloads, tokenizer init, etc."""
        return

    @abstractmethod
    def train(self, train_df: pd.DataFrame, val_df: pd.DataFrame,
              text_col: str, label_col: str) -> None:
        ...

    @abstractmethod
    def predict(self, df: pd.DataFrame, text_col: str, label_col: str) -> Dict[str, Any]:
        """
        Returns dict with keys:
          - 'probs': np.ndarray shape [N, 2] (neg,pos)
          - 'preds': np.ndarray shape [N]
          - 'labels': np.ndarray shape [N]  (pulled from df[label_col])
        """
        ...

    def load(self, path: str) -> None:
        return

    def save(self, path: str) -> None:
        return
