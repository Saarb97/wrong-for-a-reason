import subprocess
import pandas as pd
import os
from .base import TestedModelAdapter

class ExternalCmdAdapter(TestedModelAdapter):
    """
    Train/predict by shelling out to your own scripts.
    Config fields expected:
      - train_cmd: e.g. "python train.py --train {train} --val {val} --out {ckpt}"
      - predict_cmd: e.g. "python infer.py --ckpt {ckpt} --in {data} --out {preds}"
      - tmp_dir: "runs/tmp"
    The predict CSV must contain columns: prob_neg, prob_pos, pred.
    """
    def prepare(self) -> None:
        self.tmp_dir = getattr(self.cfg, "tmp_dir", "runs/tmp")
        os.makedirs(self.tmp_dir, exist_ok=True)
        self.ckpt = os.path.join(self.tmp_dir, "best.ckpt")

    def train(self, train_df, val_df, text_col, label_col):
        tr = os.path.join(self.tmp_dir, "train.csv")
        va = os.path.join(self.tmp_dir, "val.csv")
        train_df.to_csv(tr, index=False); val_df.to_csv(va, index=False)
        cmd = self.cfg.train_cmd.format(train=tr, val=va, ckpt=self.ckpt)
        subprocess.check_call(cmd, shell=True)

    def predict(self, df, text_col, label_col):
        data = os.path.join(self.tmp_dir, "pred_in.csv")
        out  = os.path.join(self.tmp_dir, "pred_out.csv")
        df.to_csv(data, index=False)
        cmd = self.cfg.predict_cmd.format(ckpt=self.ckpt, data=data, preds=out)
        subprocess.check_call(cmd, shell=True)
        pred_df = pd.read_csv(out)
        probs = pred_df[["prob_neg","prob_pos"]].values.astype(float)
        preds = pred_df["pred"].values.astype(int)
        labels = df[label_col].values.astype(int)
        return {"probs": probs, "preds": preds, "labels": labels}