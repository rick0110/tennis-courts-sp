"""Stage 01, the only stage that uses the network: download every input into data/raw and data/tiles.

  data/raw/boundary_ibge_<code>.geojson  municipal boundary (IBGE)
  data/raw/osm_tennis.json               OSM features tagged sport~tennis (labels)
  data/raw/osm_hardneg.json              OSM non-tennis pitches + pools (hard negatives)
  data/raw/tiles_manifest.csv.gz         sha256 of every imagery tile
  data/raw/MANIFEST.json                 source, download date, size, sha256 of each file
  data/tiles/<z>/<x>/<y>.jpg             imagery: every tile touching the city + tile_margin_m

Downloads are snapshots: an existing file is never re-downloaded unless --refresh is
given, because OSM and the imagery change over time and the splits depend on them.
verify() re-hashes every file against the manifests.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from datetime import datetime, timezone

import requests

from .config import repo_path
from .geo import tiles_for_area
from .imagery import TileStore
from .log import get_logger

log = get_logger("download")

OSM_QUERIES = {
    "osm_tennis.json": '[out:json][timeout:180];nwr["sport"~"tennis"]({bbox});out geom tags;',
    "osm_hardneg.json": ('[out:json][timeout:180];(way["leisure"="pitch"]["sport"!~"tennis"]({bbox});'
                         'way["leisure"="swimming_pool"]({bbox}););out center tags;'),
}


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _record(manifest: dict, name: str, source: str, refreshed: bool):
    p = repo_path(manifest["_dir"], name)
    entry = manifest["files"].get(name, {})
    if refreshed or "downloaded_utc" not in entry:
        entry["downloaded_utc"] = datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
    entry.update(source=source, bytes=p.stat().st_size, sha256=_sha256(p.read_bytes()))
    manifest["files"][name] = entry


def download_boundary(cfg: dict, refresh: bool) -> tuple[str, str, bool]:
    url = cfg["download"]["boundary_url"].format(ibge_code=cfg["city"]["ibge_code"])
    name = f"boundary_ibge_{cfg['city']['ibge_code']}.geojson"
    p = repo_path(cfg["paths"]["raw"], name)
    if p.exists() and not refresh:
        log.info("boundary: using snapshot %s", p.name)
        return name, url, False
    r = requests.get(url, headers={"User-Agent": cfg["download"]["user_agent"]}, timeout=120)
    r.raise_for_status()
    p.write_bytes(r.content)
    log.info("boundary: downloaded %s (%d bytes)", p.name, len(r.content))
    return name, url, True


def download_osm(cfg: dict, name: str, refresh: bool) -> tuple[str, str, bool]:
    s, w, n, e = cfg["download"]["osm_bbox"]
    query = OSM_QUERIES[name].format(bbox=f"{s},{w},{n},{e}")
    p = repo_path(cfg["paths"]["raw"], name)
    source = "overpass: " + query
    if p.exists() and not refresh:
        log.info("osm: using snapshot %s", p.name)
        return name, source, False
    for url in cfg["download"]["overpass_urls"]:
        try:
            r = requests.post(url, data={"data": query}, headers={"User-Agent": cfg["download"]["user_agent"]}, timeout=300)
            if r.status_code == 200 and r.text.lstrip().startswith("{"):
                p.write_text(r.text)
                log.info("osm: %s from %s (%d elements)", p.name, url, len(json.loads(r.text)["elements"]))
                return name, source, True
            log.warning("osm: %s answered %d, trying next mirror", url, r.status_code)
        except requests.RequestException as ex:
            log.warning("osm: %s failed (%s), trying next mirror", url, ex)
    raise RuntimeError(f"all Overpass mirrors failed for {name}")


def download_tiles(cfg: dict) -> list[tuple[int, int]]:
    tiles = tiles_for_area(cfg)
    log.info("imagery: %d tiles at zoom %d cover the city + %d m", len(tiles), cfg["imagery"]["zoom"],
             cfg["download"]["tile_margin_m"])
    if TileStore(cfg).fetch_many(tiles):
        raise RuntimeError("some tiles failed to download; run the script again")
    return tiles


TILES_MANIFEST = "tiles_manifest.csv.gz"


def write_tiles_manifest(cfg: dict, tiles: list[tuple[int, int]]) -> str:
    store = TileStore(cfg)
    lines = ["x,y,sha256"] + [f"{x},{y},{_sha256(store.path(x, y).read_bytes())}" for x, y in tiles]
    repo_path(cfg["paths"]["raw"], TILES_MANIFEST).write_bytes(gzip.compress("\n".join(lines).encode(), mtime=0))
    return TILES_MANIFEST


def verify(cfg: dict) -> bool:
    """Re-hash the snapshots (MANIFEST.json) and every tile (tiles_manifest.csv.gz)."""
    ok = True
    manifest = json.loads(repo_path(cfg["paths"]["raw"], "MANIFEST.json").read_text())["files"]
    for name, e in manifest.items():
        p = repo_path(cfg["paths"]["raw"], name)
        good = p.exists() and _sha256(p.read_bytes()) == e["sha256"]
        ok &= good
        log.info("verify %-32s %s", name, "ok" if good else "MISMATCH")
    store = TileStore(cfg)
    rows = gzip.decompress(repo_path(cfg["paths"]["raw"], TILES_MANIFEST).read_bytes()).decode().splitlines()[1:]
    bad = 0
    for row in rows:
        x, y, h = row.split(",")
        p = store.path(int(x), int(y))
        bad += not (p.exists() and _sha256(p.read_bytes()) == h)
    log.info("verify tiles: %d listed, %d missing or changed", len(rows), bad)
    return ok and bad == 0


def run(cfg: dict, refresh: bool = False, skip_tiles: bool = False) -> None:
    mpath = repo_path(cfg["paths"]["raw"], "MANIFEST.json")
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {"files": {}}
    manifest["_dir"] = cfg["paths"]["raw"]
    for name, source, fresh in [download_boundary(cfg, refresh),
                                download_osm(cfg, "osm_tennis.json", refresh),
                                download_osm(cfg, "osm_hardneg.json", refresh)]:
        _record(manifest, name, source, fresh)
    if not skip_tiles:
        tiles = download_tiles(cfg)
        name = write_tiles_manifest(cfg, tiles)
        _record(manifest, name, cfg["imagery"]["url"] + f" (zoom {cfg['imagery']['zoom']}, {len(tiles)} tiles)", True)
    manifest.pop("_dir")
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    log.info("download complete; manifest at %s", mpath)
