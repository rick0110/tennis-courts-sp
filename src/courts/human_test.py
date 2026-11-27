"""Stage 04 test-human: cells in which every outdoor tennis court is annotated.

Unit: one 512 px chip-grid cell (~280 x 280 m). Every visible outdoor tennis court whose
centre is inside the cell gets a point, so this set measures precision and recall of any
method, including courts that OSM and all models miss.

Eligible cells: inside the city and not overlapping any train/val crop.

Two-phase stratified sampling (inclusion probabilities known -> unbiased weighting):
  stratum A  every eligible cell containing an OSM tennis feature (enumerated)
  phase 1    `phase1_n` cells drawn at random from all eligible cells; the A cells among
             them are dropped; the rest are scored by the stratifier detector
  strata     B: max confidence >= 0.25   C: 0.05-0.25   D: no detection
  phase 2    per stratum, independent draws for the groups shared, claude, richard
             weight = (estimated stratum population) / (cells drawn for that group)
Annotators see neither the stratum nor any model output (blind).
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from shapely.geometry import box
from shapely.strtree import STRtree
from tqdm import tqdm

from .config import repo_path
from .geo import load_boundary, lonlat_to_px, px_to_lonlat
from .imagery import TileStore
from .log import get_logger

log = get_logger("humantest")


def train_val_crops(cfg: dict) -> STRtree:
    from .splits import dataset_dir
    crops = pd.read_csv(dataset_dir(cfg) / "crops.csv")
    crops = crops[crops.split.isin(["train", "val"])]
    return STRtree([box(r.ox, r.oy, r.ox + r.size, r.oy + r.size) for r in crops.itertuples()])


def eligible_cells(cfg: dict, chips: pd.DataFrame) -> pd.DataFrame:
    cell = cfg["human_test"]["cell"]
    tree = train_val_crops(cfg)
    lon, lat = px_to_lonlat((chips.px + cell / 2).values, (chips.py + cell / 2).values, cfg["imagery"]["zoom"])
    inside = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs=4326).within(load_boundary(cfg).geometry.iloc[0]).values
    seen = np.array([len(tree.query(box(x, y, x + cell, y + cell))) > 0 for x, y in zip(chips.px, chips.py)])
    ok = inside & ~seen
    df = chips.loc[ok, ["chip_id", "px", "py"]].reset_index(drop=True)
    df["lon"], df["lat"] = lon[ok], lat[ok]
    df["cell_id"] = "c" + df.chip_id
    log.info("cells: %d in grid, %d inside city, %d overlap train/val crops, %d eligible",
             len(chips), int(inside.sum()), int((inside & seen).sum()), len(df))
    return df


def has_osm(cells: pd.DataFrame, osm: gpd.GeoDataFrame, cfg) -> np.ndarray:
    cell = cfg["human_test"]["cell"]
    c = osm.to_crs(cfg["city"]["metric_crs"]).geometry.centroid.to_crs(4326)
    ox, oy = lonlat_to_px(c.x.values, c.y.values, cfg["imagery"]["zoom"])
    return np.array([((ox >= px) & (ox < px + cell) & (oy >= py) & (oy < py + cell)).any()
                     for px, py in zip(cells.px.values, cells.py.values)])


def stratifier_scores(cells: pd.DataFrame, cfg) -> np.ndarray:
    """Max detector confidence among detections centred inside each cell."""
    from ultralytics import YOLO
    hc = cfg["human_test"]
    model = YOLO(repo_path(hc["stratifier_weights"]))
    store, cell, ctx = TileStore(cfg), hc["cell"], hc["context"]
    out = np.zeros(len(cells))
    for k, r in enumerate(tqdm(cells.itertuples(), total=len(cells), desc="stratifier", mininterval=10)):
        img = store.window(r.px - ctx, r.py - ctx, cell + 2 * ctx)
        res = model.predict(img[:, :, ::-1], imgsz=640, conf=hc["stratifier_conf"], verbose=False, device="cpu")[0]
        if res.obb is not None and len(res.obb):
            c = res.obb.xywhr.numpy()[:, :2] - ctx
            ok = (c >= 0).all(1) & (c < cell).all(1)
            out[k] = float(res.obb.conf.numpy()[ok].max()) if ok.any() else 0.0
    return out


def sample_cells(cfg: dict, el: pd.DataFrame, out_dir) -> tuple[pd.DataFrame, dict]:
    hc = cfg["human_test"]
    rng = np.random.default_rng(hc["seed"])
    A = el[el.osm].copy()
    A["det_max"], A["stratum"] = np.nan, "A"
    non = el[~el.osm]

    ph1 = el.sample(min(hc["phase1_n"], len(el)), random_state=hc["seed"]).reset_index(drop=True)
    ph1 = ph1[~ph1.osm].copy()
    scores_path = out_dir / "phase1_scores.csv"
    if scores_path.exists():
        cached = pd.read_csv(scores_path).set_index("cell_id").det_max
        ph1["det_max"] = ph1.cell_id.map(cached)
        if ph1.det_max.isna().any():
            raise RuntimeError(f"{scores_path} does not match the phase-1 sample; delete it to re-score")
        log.info("phase 1: %d cells, stratifier scores read from %s", len(ph1), scores_path.name)
    else:
        ph1["det_max"] = stratifier_scores(ph1, cfg)
        ph1[["cell_id", "det_max"]].to_csv(scores_path, index=False)
    ph1["stratum"] = np.select([ph1.det_max >= 0.25, ph1.det_max >= 0.05], ["B", "C"], "D")

    f1 = len(non) / len(ph1)                       # each phase-1 cell stands for f1 non-OSM cells
    pop = {"A": len(A), **{k: v * f1 for k, v in ph1.stratum.value_counts().to_dict().items()}}
    pool = pd.concat([A, ph1], ignore_index=True)
    picks = []
    for group, alloc in (("shared", hc["shared"]), ("claude", hc["per_annotator"]), ("richard", hc["per_annotator"])):
        for s, n in alloc.items():
            cand = pool[pool.stratum == s]
            take = cand.sample(min(n, len(cand)), random_state=int(rng.integers(1e9)))
            picks.append(take.assign(group=group))
            pool = pool.drop(take.index)
    sel = pd.concat(picks).reset_index(drop=True)
    for g in sel.group.unique():
        for s in sel.stratum.unique():
            m = (sel.group == g) & (sel.stratum == s)
            sel.loc[m, "weight"] = pop.get(s, 0) / max(m.sum(), 1)
    sel = sel.sample(frac=1, random_state=hc["seed"]).reset_index(drop=True)
    design = {"eligible_cells": len(el), "osm_cells": len(A), "phase1_n": len(ph1),
              "population_per_stratum": {k: round(v, 1) for k, v in pop.items()},
              "selected": sel.groupby(["group", "stratum"]).size().unstack(fill_value=0).to_dict(orient="index"),
              "cell_px": hc["cell"], "context_px": hc["context"], "zoom": cfg["imagery"]["zoom"]}
    return sel, design


def render_cells(cells: pd.DataFrame, cfg, img_dir):
    """Cell image with `context` px of dimmed surroundings and a white frame."""
    hc = cfg["human_test"]
    store, cell, ctx = TileStore(cfg), hc["cell"], hc["context"]
    img_dir.mkdir(parents=True, exist_ok=True)
    for r in tqdm(cells.itertuples(), total=len(cells), desc="render cells", mininterval=5):
        im = Image.fromarray(store.window(r.px - ctx, r.py - ctx, cell + 2 * ctx))
        ov = Image.new("RGBA", im.size, (0, 0, 0, 110))
        ImageDraw.Draw(ov).rectangle([ctx, ctx, ctx + cell - 1, ctx + cell - 1], fill=(0, 0, 0, 0))
        im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
        ImageDraw.Draw(im).rectangle([ctx - 1, ctx - 1, ctx + cell, ctx + cell], outline=(255, 255, 255), width=2)
        im.save(img_dir / f"{r.cell_id}.jpg", quality=90)


def check_unseen(cfg: dict, sel: pd.DataFrame) -> int:
    """Number of test-human cells overlapped by any train/val crop (must be 0)."""
    cell, tree = cfg["human_test"]["cell"], train_val_crops(cfg)
    return sum(len(tree.query(box(x, y, x + cell, y + cell))) > 0 for x, y in zip(sel.px, sel.py))


def build_human_test(cfg: dict, chips: pd.DataFrame, osm: gpd.GeoDataFrame):
    out_dir = repo_path(cfg["paths"]["human_test"], "x").parent
    img_dir = out_dir / "images"
    if cfg["human_test"].get("frozen") and (out_dir / "cells.csv").exists():
        sel = pd.read_csv(out_dir / "cells.csv")
        log.info("test-human is frozen: re-using %d cells from cells.csv", len(sel))
    else:
        sel = sample_human_test(cfg, chips, osm, out_dir)
    seen = check_unseen(cfg, sel)
    if seen:
        raise RuntimeError(f"{seen} test-human cells overlap train/val crops")
    log.info("check: no test-human cell overlaps a train/val crop")
    if not img_dir.exists() or len(list(img_dir.glob("*.jpg"))) != len(sel):
        render_cells(sel, cfg, img_dir)


def sample_human_test(cfg: dict, chips: pd.DataFrame, osm: gpd.GeoDataFrame, out_dir) -> pd.DataFrame:
    el = eligible_cells(cfg, chips)
    el["osm"] = has_osm(el, osm, cfg)
    sel, design = sample_cells(cfg, el, out_dir)
    sel.to_csv(out_dir / "cells.csv", index=False)
    (out_dir / "design.json").write_text(json.dumps(design, indent=2))
    log.info("test-human: %d cells | population per stratum %s | selected %s",
             len(sel), design["population_per_stratum"], design["selected"])
    return sel
