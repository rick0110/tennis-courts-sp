"""Stage 03: train / val / test splits labelled from OSM, written as YOLO-OBB datasets.

Spatial split: the city is cut into `block_m` square blocks (metric CRS). Of the blocks
that contain OSM courts, a random `test_block_frac` become `test` and, of the rest, a
random `val_block_frac` become `val`; all other blocks are `train`. Blocks without OSM
courts (only negatives can come from them) go to `val` with probability `val_frac`.
A crop is kept only if its four corners lie in blocks of one split, and train/val crops
are dropped if they overlap a frozen test-human cell.

Crops (`splits.crop` px):
  pos_<i>   one jittered crop per OSM single court; labels = all single courts inside.
            Skipped when an ignore region (multi/point/small OSM feature) is near.
  hneg_<j>  crops centred on OSM non-tennis pitches and pools far from any tennis feature.
  neg_<k>   random crops from the chip grid far from any tennis feature.
crops.csv records every crop's footprint (used to prove test-human cells are unseen).
"""
from __future__ import annotations

import json
import random
import re
import shutil

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image
from shapely.geometry import Point, box
from shapely.strtree import STRtree
from tqdm import tqdm

from .config import repo_path
from .geo import load_boundary, lonlat_to_px, px_to_lonlat, to_metric
from .imagery import TileStore
from .labels import canonical_boxes_px
from .log import get_logger

log = get_logger("splits")


def dataset_dir(cfg: dict):
    """data/datasets/yolo<crop>: the YOLO-OBB dataset (train/val/test, crops.csv, data.yaml)."""
    return repo_path(cfg["paths"]["datasets"], f"yolo{cfg['splits']['crop']}", "x").parent


def assign_blocks(lon, lat, cfg) -> np.ndarray:
    x, y = to_metric(np.asarray(lon), np.asarray(lat), cfg["city"]["metric_crs"])
    bm = cfg["splits"]["block_m"]
    return np.floor(np.asarray(x) / bm).astype(int) * 100000 + np.floor(np.asarray(y) / bm).astype(int)


class BlockSplit:
    """train/val/test for every 3 km block, decided once from the blocks holding OSM courts."""

    def __init__(self, court_blocks, cfg):
        sp = cfg["splits"]
        self.cfg, self.seed, self.val_frac = cfg, sp["seed"], sp["val_frac"]
        ub = sorted(set(int(b) for b in court_blocks))
        self.test = set(random.Random(sp["seed"]).sample(ub, int(round(len(ub) * sp["test_block_frac"]))))
        rest = [b for b in ub if b not in self.test]
        self.val = set(random.Random(sp["seed"] + 1).sample(rest, int(round(len(rest) * sp["val_block_frac"]))))
        self.court_blocks = set(ub)

    def of_block(self, b: int) -> str:
        if b in self.test:
            return "test"
        if b in self.val:
            return "val"
        if b in self.court_blocks:
            return "train"
        # block without OSM courts: deterministic per block
        return "val" if np.random.default_rng([self.seed, b % 2**31, b // 2**31 + 7]).random() < self.val_frac else "train"

    def of_px(self, xs, ys) -> list[str]:
        lon, lat = px_to_lonlat(np.asarray(xs, float), np.asarray(ys, float), self.cfg["imagery"]["zoom"])
        return [self.of_block(int(b)) for b in np.atleast_1d(assign_blocks(lon, lat, self.cfg))]

    def of_crop(self, ox, oy, size) -> str | None:
        """Split of a crop, or None when its corners fall in blocks of different splits."""
        s = set(self.of_px([ox, ox + size, ox, ox + size], [oy, oy, oy + size, oy + size]))
        return s.pop() if len(s) == 1 else None


def split_courts(courts: gpd.GeoDataFrame, cfg):
    good = courts[(courts.kind == "single") & ~courts.roofed].reset_index(drop=True)
    c = good.to_crs(cfg["city"]["metric_crs"]).geometry.centroid.to_crs(4326)
    good["block"] = assign_blocks(c.x, c.y, cfg)
    bs = BlockSplit(good.block.values, cfg)
    good["split"] = [bs.of_block(int(b)) for b in good.block]
    return good, bs


def frozen_cells(cfg) -> list:
    """Squares (global px) of the frozen test-human cells, to keep train/val crops away from them."""
    p = repo_path(cfg["paths"]["human_test"], "cells.csv")
    if not cfg["human_test"].get("frozen") or not p.exists():
        return []
    c = pd.read_csv(p)
    cell = cfg["human_test"]["cell"]
    return [box(x, y, x + cell, y + cell) for x, y in zip(c.px, c.py)]


class _Writer:
    def __init__(self, root):
        self.root, self.rows = root, []

    def __call__(self, img, polys, ox, oy, size, stem, split) -> int:
        self.rows.append({"stem": stem, "split": split, "ox": ox, "oy": oy, "size": size})
        Image.fromarray(img).save(self.root / split / "images" / f"{stem}.jpg", quality=95)
        lines = []
        for p in polys:
            q = (p - [ox, oy]) / size
            if (q.mean(0) < 0).any() or (q.mean(0) > 1).any():
                continue                                  # centre outside the crop
            lines.append("0 " + " ".join(f"{v:.6f}" for v in q.clip(0, 1).ravel()))
        (self.root / split / "labels" / f"{stem}.txt").write_text("\n".join(lines))
        return len(lines)


def build_yolo_dataset(cfg: dict, courts: gpd.GeoDataFrame, chips: pd.DataFrame):
    sp, z = cfg["splits"], cfg["imagery"]["zoom"]
    crop = sp["crop"]
    rng = np.random.default_rng(sp["seed"])
    store = TileStore(cfg)
    good, bs = split_courts(courts, cfg)
    split_of = good.split.values
    human = STRtree(cells) if (cells := frozen_cells(cfg)) else None

    def touches_human(ox, oy):
        return human is not None and len(human.query(box(ox, oy, ox + crop, oy + crop))) > 0
    bad = courts[courts.kind != "single"]
    polys = canonical_boxes_px(good, cfg)
    centers = np.array([p.mean(0) for p in polys])
    bad_c = bad.to_crs(cfg["city"]["metric_crs"]).geometry.centroid.to_crs(4326)
    bad_px = np.array([lonlat_to_px(c.x, c.y, z) for c in bad_c]).reshape(-1, 2)
    all_tennis = np.vstack([centers, bad_px]) if len(bad_px) else centers

    root = dataset_dir(cfg)
    if root.exists():
        shutil.rmtree(root)
    for s in ("train", "val", "test"):
        (root / s / "images").mkdir(parents=True)
        (root / s / "labels").mkdir(parents=True)
    write = _Writer(root)

    def far_from_tennis(cx, cy):
        return (np.hypot(*(all_tennis - [cx, cy]).T) > crop * 1.2).all()

    def crop_split(ox, oy):
        """Split for a crop, or None if it straddles splits or (train/val) touches test-human."""
        s_ = bs.of_crop(ox, oy, crop)
        if s_ is None:
            stats["skipped_straddle"] += 1
            return None
        if s_ != "test" and touches_human(ox, oy):
            stats["skipped_human"] += 1
            return None
        return s_

    stats = dict(pos=0, hardneg=0, neg=0, skipped_ignore=0, skipped_straddle=0, skipped_human=0, skipped_mixed=0, boxes=0)

    # positives: one jittered crop per court
    for i, c in enumerate(tqdm(centers, desc=f"yolo{crop} positives", mininterval=5)):
        if len(bad_px) and (np.hypot(*(bad_px - c).T) < crop * 0.8).any():
            stats["skipped_ignore"] += 1
            continue
        jit = rng.integers(-crop // 3, crop // 3 + 1, 2)
        ox, oy = int(c[0] - crop / 2 + jit[0]), int(c[1] - crop / 2 + jit[1])
        split = crop_split(ox, oy)
        if split is None:
            continue
        inside = [k for k, cc in enumerate(centers) if ox <= cc[0] < ox + crop and oy <= cc[1] < oy + crop]
        if any(split_of[k] != split for k in inside):      # court labelled in another split (block-edge case)
            stats["skipped_mixed"] += 1
            continue
        stats["boxes"] += write(store.window(ox, oy, crop), [polys[k] for k in inside], ox, oy, crop, f"pos_{i}", split)
        stats["pos"] += 1

    # hard negatives: OSM non-tennis pitches, plus half as many pools
    hn = json.loads(repo_path(cfg["paths"]["raw"], "osm_hardneg.json").read_text())["elements"]
    sports = re.compile(sp["hard_negative_sports"])
    pitches = [e for e in hn if e["tags"].get("leisure") == "pitch" and sports.search(e["tags"].get("sport", ""))]
    pools = [e for e in hn if e["tags"].get("leisure") == "swimming_pool"]
    rng.shuffle(pools)
    boundary = load_boundary(cfg).geometry.iloc[0]
    for j, e in enumerate(tqdm(pitches + pools[: len(pitches) // 2], desc=f"yolo{crop} hard negatives", mininterval=5)):
        lon, lat = e["center"]["lon"], e["center"]["lat"]
        if not boundary.contains(Point(lon, lat)):
            continue
        cx, cy = (float(v) for v in lonlat_to_px(lon, lat, z))
        if not far_from_tennis(cx, cy):
            continue
        jit = rng.integers(-crop // 4, crop // 4 + 1, 2)
        ox, oy = int(cx - crop / 2 + jit[0]), int(cy - crop / 2 + jit[1])
        if (split := crop_split(ox, oy)) is None:
            continue
        write(store.window(ox, oy, crop), [], ox, oy, crop, f"hneg_{j}", split)
        stats["hardneg"] += 1

    # random negatives from the chip grid
    n_rand, k = int(stats["pos"] * sp["neg_per_pos"]), 0
    span = max(1, cfg["chips"]["size"] - crop)
    for _, ch in chips.sample(frac=1.0, random_state=sp["seed"]).iterrows():
        if k >= n_rand:
            break
        ox, oy = int(ch.px + rng.integers(0, span)), int(ch.py + rng.integers(0, span))
        cx, cy = ox + crop / 2, oy + crop / 2
        if not far_from_tennis(cx, cy) or (split := crop_split(ox, oy)) is None:
            continue
        img = store.window(ox, oy, crop)
        if img.mean() < 5:                                # outside the imagery
            continue
        write(img, [], ox, oy, crop, f"neg_{k}", split)
        stats["neg"] += 1
        k += 1

    (root / "data.yaml").write_text(
        f"path: {root}\ntrain: train/images\nval: val/images\ntest: test/images\nnames:\n  0: tennis_court\n")
    pd.DataFrame(write.rows).to_csv(root / "crops.csv", index=False)
    counts = {s: len(list((root / s / "images").glob("*.jpg"))) for s in ("train", "val", "test")}
    boxes = {s_: sum(1 for p in (root / s_ / "labels").glob("*.txt") for _ in p.read_text().splitlines())
             for s_ in ("train", "val", "test")}
    log.info("yolo%d: %s | images per split: %s | court boxes per split: %s", crop, stats, counts, boxes)
    return good, bs
