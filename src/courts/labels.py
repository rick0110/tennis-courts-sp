"""OSM tennis features -> court table and canonical oriented boxes.

OSM is weak supervision: incomplete, and some polygons outline several courts. Each
feature is classified as
  single : plausible one-court footprint      -> becomes a training label
  multi  : polygon too large / wrong shape    -> ignore region
  small  : polygon too small                  -> ignore region
  point  : node, no footprint                 -> ignore region
and flagged `roofed` when tagged covered/indoor or as a hall.
"""
from __future__ import annotations

import json
import math
import re

import geopandas as gpd
import numpy as np
from shapely.geometry import Point, Polygon

from .config import repo_path
from .geo import gsd, load_boundary, lonlat_to_px
from .log import get_logger

log = get_logger("labels")

TENNIS = re.compile(r"(^|;)\s*tennis\s*(;|$)")   # excludes beach_tennis, table_tennis


def _geometry(e: dict):
    """Point for a node, polygon for a closed way. Relations come without members in the
    snapshot (the query uses `out geom tags`), so they are dropped and counted in the log."""
    if e["type"] == "node":
        return Point(e["lon"], e["lat"])
    if e["type"] == "way" and len(e.get("geometry", [])) >= 4:
        return Polygon([(g["lon"], g["lat"]) for g in e["geometry"]])
    return None


def _sides(rect) -> tuple[float, float]:
    if rect.geom_type != "Polygon":
        return (0.0, 0.0)
    xy = list(rect.exterior.coords)[:4]
    d = sorted([math.dist(xy[0], xy[1]), math.dist(xy[1], xy[2])])
    return (d[1], d[0])


def osm_courts(cfg: dict) -> gpd.GeoDataFrame:
    els = json.loads(repo_path(cfg["paths"]["raw"], "osm_tennis.json").read_text())["elements"]
    rows, dropped = [], {}
    for e in els:
        t = e.get("tags", {})
        if not TENNIS.search(t.get("sport", "")):
            continue
        g = _geometry(e)
        if g is None:
            dropped[e["type"]] = dropped.get(e["type"], 0) + 1
            continue
        rows.append({"osm_id": f'{e["type"]}/{e["id"]}', "leisure": t.get("leisure"), "sport": t.get("sport"),
                     "surface": t.get("surface"), "covered": t.get("covered"), "indoor": t.get("indoor"), "geometry": g})
    log.info("OSM tennis elements without usable geometry (dropped): %s", dropped)
    gdf = gpd.GeoDataFrame(rows, crs=4326)
    gdf = gpd.clip(gdf, load_boundary(cfg)).reset_index(drop=True)
    gdf["roofed"] = gdf.covered.eq("yes") | gdf.indoor.eq("yes") | gdf.leisure.isin(["sports_hall", "fitness_centre"])
    m = gdf.to_crs(cfg["city"]["metric_crs"])
    gdf["area_m2"] = m.area
    sides = m.geometry.minimum_rotated_rectangle().apply(_sides)
    gdf["long_m"] = [s[0] for s in sides]
    gdf["short_m"] = [s[1] for s in sides]
    (a0, a1), (r0, r1) = cfg["labels"]["single_area_m2"], cfg["labels"]["single_aspect"]
    aspect = gdf.long_m / gdf.short_m.clip(lower=1e-6)
    is_poly = gdf.geom_type.isin(["Polygon", "MultiPolygon"])
    gdf["kind"] = "multi"
    gdf.loc[~is_poly, "kind"] = "point"
    gdf.loc[is_poly & gdf.area_m2.between(a0, a1) & aspect.between(r0, r1), "kind"] = "single"
    gdf.loc[is_poly & (gdf.area_m2 < a0), "kind"] = "small"
    return gdf


def canonical_boxes_px(courts: gpd.GeoDataFrame, cfg: dict) -> list[np.ndarray]:
    """One canonical rotated rectangle (4 x 2 global-pixel corners) per court."""
    z = cfg["imagery"]["zoom"]
    length_m, width_m = cfg["labels"]["canonical_court_m"]
    m = courts.to_crs(cfg["city"]["metric_crs"])
    out = []
    for g_ll, g_m in zip(courts.geometry, m.geometry):
        xy = np.asarray(g_m.minimum_rotated_rectangle.exterior.coords)[:4]
        e1, e2 = xy[1] - xy[0], xy[2] - xy[1]
        ax = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
        ang = math.atan2(ax[1], ax[0])                 # long-axis angle in the metric (east, north) frame
        c_ll = g_ll.centroid
        res = gsd(c_ll.y, z)
        cx, cy = lonlat_to_px(c_ll.x, c_ll.y, z)
        u = np.array([math.cos(ang), -math.sin(ang)])  # metric north is pixel -y; Mercator preserves angles
        v = np.array([-u[1], u[0]])
        hl, hw = length_m / 2 / res, width_m / 2 / res
        c = np.array([float(cx), float(cy)])
        out.append(np.stack([c + hl * u + hw * v, c - hl * u + hw * v, c - hl * u - hw * v, c + hl * u - hw * v]))
    return out
