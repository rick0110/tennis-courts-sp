"""Imagery tile cache: download XYZ tiles once, then read any pixel window from disk."""
from __future__ import annotations

import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from tqdm import tqdm

from .config import repo_path
from .log import get_logger

log = get_logger("imagery")
_local = threading.local()


class TileStore:
    def __init__(self, cfg: dict):
        im = cfg["imagery"]
        self.url, self.z, self.ts, self.workers = im["url"], im["zoom"], im["tile_size"], im["workers"]
        self.root = repo_path(cfg["paths"]["tiles"], str(self.z), "x").parent
        self.ua = cfg["download"]["user_agent"]

    def path(self, tx: int, ty: int) -> Path:
        return self.root / str(tx) / f"{ty}.jpg"

    def _session(self) -> requests.Session:
        if not hasattr(_local, "s"):
            _local.s = requests.Session()
            _local.s.headers["User-Agent"] = self.ua
        return _local.s

    def fetch(self, tx: int, ty: int, retries: int = 4) -> bool:
        p = self.path(tx, ty)
        if p.exists() and p.stat().st_size > 0:
            return True
        for k in range(retries):
            try:
                r = self._session().get(self.url.format(z=self.z, x=tx, y=ty), timeout=30)
                if r.status_code == 200 and r.content:
                    p.parent.mkdir(parents=True, exist_ok=True)
                    tmp = p.with_suffix(".part")
                    tmp.write_bytes(r.content)
                    tmp.rename(p)
                    return True
                if r.status_code == 404:
                    return False
            except requests.RequestException:
                pass
            time.sleep(1.5 * (k + 1))
        return False

    def fetch_many(self, tiles: list[tuple[int, int]]) -> int:
        todo = [t for t in tiles if not self.path(*t).exists()]
        log.info("tiles: %d needed, %d cached, %d to download", len(tiles), len(tiles) - len(todo), len(todo))
        fails = 0
        with ThreadPoolExecutor(self.workers) as ex:
            futs = [ex.submit(self.fetch, *t) for t in todo]
            for f in tqdm(as_completed(futs), total=len(futs), desc="tiles", mininterval=5):
                fails += not f.result()
        if fails:
            log.warning("%d tiles failed; re-run to retry", fails)
        return fails

    def tile(self, tx: int, ty: int) -> np.ndarray:
        """Read a tile from disk. Processing never downloads: a missing tile is an error."""
        p = self.path(tx, ty)
        if not p.exists():
            raise FileNotFoundError(f"{p} is missing; run scripts/01_download.py (tile_margin_m may be too small)")
        return np.asarray(Image.open(io.BytesIO(p.read_bytes())).convert("RGB"))

    def window(self, px: int, py: int, w: int, h: int | None = None) -> np.ndarray:
        """RGB array of the global-pixel window [px, px+w) x [py, py+h)."""
        h = h or w
        ts = self.ts
        tx0, ty0, tx1, ty1 = px // ts, py // ts, (px + w - 1) // ts, (py + h - 1) // ts
        canvas = np.zeros(((ty1 - ty0 + 1) * ts, (tx1 - tx0 + 1) * ts, 3), np.uint8)
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                canvas[(ty - ty0) * ts:(ty - ty0 + 1) * ts, (tx - tx0) * ts:(tx - tx0 + 1) * ts] = self.tile(tx, ty)
        ox, oy = px - tx0 * ts, py - ty0 * ts
        return canvas[oy:oy + h, ox:ox + w]
