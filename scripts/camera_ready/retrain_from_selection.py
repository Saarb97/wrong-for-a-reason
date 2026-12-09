"""Camera-ready (TRACKER P66): retrain the classifier on train + a STORED selection and evaluate on the
fixed test set, exactly as src/add_missing_baselines.py does for its baselines (same config loading,
model config, augmented-train builder, seeding and retrain/eval helper). Nothing in src/ is changed.

Differences from add_missing_baselines.py, on purpose:
- the selection is read from runs/<run>/selected_samples_<tag>.csv (not recomputed);
- outputs go to NEW files: preds_aug_<tag>_cr.csv and camera_ready_retrains.jsonl (one JSON line per
  retrain); aug_baselines_summary.csv is NOT regenerated (regenerating drops columns, TRACKER P32).
Usage: python -u scripts/camera_ready/retrain_from_selection.py --tag coreset --run runs/<ds>_<s>_static [...]"""
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
import pandas as pd, torch
import add_missing_baselines as amb  # noqa: E402  (reuses its helpers and imports)

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--run", nargs="+", required=True)
ap.add_argument("--device", default="cuda")
args = ap.parse_args()

for r in args.run:
    run_dir = Path(r)
    out_tag = f"{args.tag}_cr"
    if (run_dir / f"preds_aug_{out_tag}.csv").exists():
        print(f"SKIP {run_dir}: preds_aug_{out_tag}.csv exists"); continue
    cfg = amb.load_config(run_dir)
    text_col, label_col, seed = cfg["data"]["text_col"], cfg["data"]["label_col"], cfg["exp"]["seed"]
    train_df = pd.read_csv(run_dir / "train.csv"); val_df = pd.read_csv(run_dir / "val.csv")
    test_df = pd.read_csv(run_dir / "test.csv")
    sel = pd.read_csv(run_dir / f"selected_samples_{args.tag}.csv")[[text_col, label_col]]
    ckpt = cfg["model"].get("ckpt_path", "") or str(run_dir / "best_model_addbl.pt")
    m = cfg["model"]
    model_cfg = amb.SimpleModelCfg(adapter=m["adapter"], name=m["name"], ckpt_path=ckpt,
        freeze_encoder=m.get("freeze_encoder", False), max_len=m.get("max_len", 512),
        batch_size=m.get("batch_size", 32), epochs=m.get("epochs", 12), lr=m.get("lr", 2e-5),
        early_patience=m.get("early_patience", 4), seed=seed)
    AdapterCls = amb.MODEL_REGISTRY[model_cfg.adapter]
    amb.set_all_seeds(seed)
    aug_train = amb._build_aug_train(train_df, sel, seed)
    amb.set_all_seeds(seed)
    t0 = time.time()
    res = amb._retrain_and_eval_simple(tag=out_tag, adapter_cls=AdapterCls, model_cfg=model_cfg,
        device=args.device, train_df=aug_train, val_df=val_df, test_df=test_df,
        text_col=text_col, label_col=label_col, out_dir=run_dir)
    res.pop("adapter", None)
    rec = {"run": str(run_dir), "tag": args.tag, "n_selected": len(sel), "seed": seed,
           "seconds": round(time.time() - t0, 1),
           "preds_path": res["preds_path"],
           **{k: float(v) for k, v in res["metrics"].items() if isinstance(v, (int, float))}}
    with open(run_dir / "camera_ready_retrains.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("DONE", json.dumps(rec))
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
