import pandas as pd
from typing import Dict, Any
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from .base import TestedModelAdapter

class SklearnLogRegAdapter(TestedModelAdapter):
    def prepare(self) -> None:
        C = getattr(self.cfg, "C", 4.0)
        max_feats = getattr(self.cfg, "max_features", 100000)
        self.pipe = make_pipeline(
            TfidfVectorizer(max_features=max_feats, ngram_range=(1,2)),
            LogisticRegression(max_iter=1000, C=C, n_jobs=None)
        )

    def train(self, train_df: pd.DataFrame, val_df: pd.DataFrame,
              text_col: str, label_col: str) -> None:
        X = train_df[text_col].astype(str).tolist()
        y = train_df[label_col].astype(int).values
        self.pipe.fit(X, y)

    def predict(self, df: pd.DataFrame, text_col: str, label_col: str) -> Dict[str, Any]:
        X = df[text_col].astype(str).tolist()
        proba = self.pipe.predict_proba(X)
        preds = proba.argmax(1)
        labels = df[label_col].astype(int).values
        return {"probs": proba, "preds": preds, "labels": labels}