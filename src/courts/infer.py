"""Stage 06, city-wide inference: run a detector on every chip and keep georeferenced oriented boxes.

Output (parquet): one row per raw detection with chip_id, conf, and the 4 corners in global
pixel coordinates at the imagery zoom. Duplicates from overlapping chips are removed later
by courts.evaluate.dedupe.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import torch
from tqdm import tqdm
from ultralytics import YOLO

from .config import repo_path
from .imagery import TileStore
from .log import get_logger

log = get_logger("infer")


def run_inference(cfg: dict, weights: str, imgsz: int) -> pd.DataFrame:
    chips = pd.read_parquet(repo_path(cfg["paths"]["interim"], "chips.parquet"))
    conf, batch, size = cfg["infer"]["conf"], cfg["infer"]["batch"], cfg["chips"]["size"]
    out_path = repo_path(cfg["paths"]["output"], "detections_raw.parquet")
    store, model = TileStore(cfg), YOLO(weights)
    device = "0" if torch.cuda.is_available() else "cpu"
    log.info("inference: %d chips | %s | imgsz=%d conf>=%.2f | device=%s", len(chips), weights, imgsz, conf, device)
    recs = list(chips[["chip_id", "px", "py"]].itertuples(index=False))
    rows = []
    bar = tqdm(total=len(recs), desc="infer", mininterval=15)
    with ThreadPoolExecutor(8) as pool:
        # read tiles in bounded chunks: mapping all chips at once would hold every image in RAM
        for s0 in range(0, len(recs), batch * 8):
            chunk = recs[s0:s0 + batch * 8]
            imgs = list(pool.map(lambda r: store.window(r.px, r.py, size)[:, :, ::-1], chunk))  # RGB -> BGR
            for b0 in range(0, len(chunk), batch):
                res = model.predict(imgs[b0:b0 + batch], imgsz=imgsz, conf=conf, device=device, verbose=False)
                for rr, out in zip(chunk[b0:b0 + batch], res):
                    if out.obb is None or not len(out.obb):
                        continue
                    for p, c in zip(out.obb.xyxyxyxy.cpu().numpy(), out.obb.conf.cpu().numpy()):
                        g = p + [rr.px, rr.py]
                        rows.append({"chip_id": rr.chip_id, "conf": float(c), "poly": g.ravel().tolist()})
            bar.update(len(chunk))
    bar.close()
    df = pd.DataFrame(rows)
    df.to_parquet(out_path)
    log.info("raw detections: %d -> %s", len(df), out_path)
    return df
