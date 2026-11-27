"""Stage 05: train YOLO-OBB detectors on train, early-stop on val, evaluate once on test,
then select the final detector on val.

Each run writes runs/<name>/: weights/best.pt, results.csv, Ultralytics plots, test_metrics.json.
select() picks the run with the highest val fitness and the confidence that maximises F1 on val.
"""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO

from .config import repo_path
from .log import get_logger

log = get_logger("train")


def _device() -> str:
    return "0" if torch.cuda.is_available() else "cpu"


def dataset_yaml(cfg: dict, run_dir) -> str:
    """data.yaml pointing at this machine's copy of the dataset."""
    from .splits import dataset_dir
    root = dataset_dir(cfg)
    p = run_dir / "data.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump({"path": str(root), "train": "train/images", "val": "val/images",
                                 "test": "test/images", "names": {0: "tennis_court"}}))
    return str(p)


def train_run(cfg: dict, name: str) -> dict:
    t = cfg["train"]
    spec = {**{k: t[k] for k in ("imgsz", "epochs", "batch")}, **cfg["experiments"][name]}
    run_dir = repo_path(t["project"], name, "x").parent
    data = dataset_yaml(cfg, run_dir)
    log.info("run %s | %s | augment %s", name, spec, t["augment"])
    YOLO(spec["model"]).train(
        data=data, imgsz=spec["imgsz"], epochs=spec["epochs"], batch=spec["batch"], patience=t["patience"],
        workers=t["workers"], cache=t["cache"], device=_device(), seed=t["seed"], deterministic=True, cos_lr=True,
        project=str(run_dir.parent), name=name, exist_ok=True, plots=True, **t["augment"])
    r = YOLO(run_dir / "weights" / "best.pt").val(data=data, split="test", imgsz=spec["imgsz"], batch=8,
                                                 device=_device(), plots=False, verbose=False)
    m = {"precision": float(r.box.mp), "recall": float(r.box.mr), "mAP50": float(r.box.map50), "mAP50_95": float(r.box.map)}
    (run_dir / "test_metrics.json").write_text(json.dumps(m, indent=2))
    log.info("TEST %s: %s", name, m)
    return m


def val_fitness(results_csv) -> dict:
    """Best epoch on val by the Ultralytics fitness 0.1 * mAP50 + 0.9 * mAP50-95."""
    r = pd.read_csv(results_csv)
    r["fitness"] = 0.1 * r["metrics/mAP50(B)"] + 0.9 * r["metrics/mAP50-95(B)"]
    b = r.loc[r.fitness.idxmax()]
    return {"fitness": float(b.fitness), "val_mAP50": float(b["metrics/mAP50(B)"]),
            "val_mAP50_95": float(b["metrics/mAP50-95(B)"]), "best_epoch": int(b.epoch)}


def summary(cfg: dict) -> pd.DataFrame:
    """One row per experiment: best val epoch and fitness, and the test metrics."""
    rows = []
    for name in cfg["experiments"]:
        d = repo_path(cfg["train"]["project"], name, "x").parent
        if (d / "test_metrics.json").exists():
            a = yaml.safe_load((d / "args.yaml").read_text())
            rows.append({"run": name, "model": a["model"], "imgsz": a["imgsz"], **val_fitness(d / "results.csv"),
                         **{f"test_{k}": v for k, v in json.loads((d / "test_metrics.json").read_text()).items()}})
    return pd.DataFrame(rows)


def select(cfg: dict) -> dict:
    """Copy the run with the highest val fitness to models/court_detector.pt and write
    models/selected.yaml with its image size and the confidence that maximises F1 on val."""
    s = summary(cfg)
    s.to_csv(repo_path(cfg["train"]["project"], "summary.csv"), index=False)
    best = s.loc[s.fitness.idxmax()]
    run_dir = repo_path(cfg["train"]["project"], best.run, "x").parent
    weights = repo_path("models", "court_detector.pt")
    shutil.copy(run_dir / "weights" / "best.pt", weights)
    r = YOLO(weights).val(data=dataset_yaml(cfg, run_dir), split="val", imgsz=int(best.imgsz), batch=8,
                          device=_device(), plots=False, verbose=False)
    px, f1 = np.asarray(r.box.px), np.asarray(r.box.f1_curve).mean(0)
    sel = {"run": best.run, "model": best.model, "imgsz": int(best.imgsz), "weights": "models/court_detector.pt",
           "val_fitness": round(float(best.fitness), 4), "best_epoch": int(best.best_epoch),
           "conf": round(float(px[f1.argmax()]), 3), "val_f1_at_conf": round(float(f1.max()), 4),
           "test": {k[5:]: round(float(best[k]), 4) for k in s.columns if k.startswith("test_")}}
    repo_path("models", "selected.yaml").write_text(yaml.safe_dump(sel, sort_keys=False))
    log.info("selected %s (val fitness %.4f), conf %.3f (val F1 %.3f)", best.run, best.fitness, sel["conf"],
             sel["val_f1_at_conf"])
    return sel
