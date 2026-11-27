"""Geometry: Web-Mercator pixel math, the city boundary and the chip grid.

All imagery is addressed in global pixel coordinates at a fixed zoom z: pixel (X, Y)
lies in tile (X // 256, Y // 256). Pixels convert in closed form to lon/lat, and from
there to the metric CRS, where all distances and areas are measured.
"""
from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import box
from shapely.prepared import prep

from .config import repo_path


def lonlat_to_px(lon, lat, z: int, tile_size: int = 256):
    n = tile_size * 2**z
    lon, lat = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - np.arcsinh(np.tan(np.radians(lat))) / math.pi) / 2.0 * n
    return x, y


def px_to_lonlat(x, y, z: int, tile_size: int = 256):
    n = tile_size * 2**z
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    lon = x / n * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * y / n))))
    return lon, lat


def gsd(lat: float, z: int) -> float:
    """Ground sampling distance (m/px) of 256 px Web-Mercator tiles at latitude `lat`."""
    return 156543.03392 * math.cos(math.radians(lat)) / 2**z


_TRANSFORMERS: dict[str, Transformer] = {}


def to_metric(lon, lat, crs: str):
    if crs not in _TRANSFORMERS:
        _TRANSFORMERS[crs] = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    return _TRANSFORMERS[crs].transform(lon, lat)


def boundary_path(cfg: dict):
    return repo_path(cfg["paths"]["raw"], f"boundary_ibge_{cfg['city']['ibge_code']}.geojson")


def load_boundary(cfg: dict) -> gpd.GeoDataFrame:
    return gpd.read_file(boundary_path(cfg)).to_crs(4326).dissolve()


def chip_grid(cfg: dict) -> pd.DataFrame:
    """All chips (size x size px, every `stride` px) whose footprint touches the city."""
    z, size, stride = cfg["imagery"]["zoom"], cfg["chips"]["size"], cfg["chips"]["stride"]
    geom = load_boundary(cfg).geometry.iloc[0]
    minx, miny, maxx, maxy = geom.bounds
    x0, y0 = lonlat_to_px(minx, maxy, z)
    x1, y1 = lonlat_to_px(maxx, miny, z)
    pg = prep(geom)
    rows = []
    for py in np.arange(int(y0) // stride * stride, int(y1) + 1, stride):
        for px in np.arange(int(x0) // stride * stride, int(x1) + 1, stride):
            lon0, lat0 = px_to_lonlat(px, py, z)
            lon1, lat1 = px_to_lonlat(px + size, py + size, z)
            if pg.intersects(box(float(lon0), float(lat1), float(lon1), float(lat0))):
                rows.append((int(px), int(py), float(lon0), float(lat1), float(lon1), float(lat0)))
    df = pd.DataFrame(rows, columns=["px", "py", "lon0", "lat0", "lon1", "lat1"])
    df["chip_id"] = [f"{z}_{x}_{y}" for x, y in zip(df.px, df.py)]
    return df


def tiles_for_area(cfg: dict) -> list[tuple[int, int]]:
    """Every tile (x, y) at the imagery zoom that intersects the city buffered by `tile_margin_m`."""
    z, ts = cfg["imagery"]["zoom"], cfg["imagery"]["tile_size"]
    crs = cfg["city"]["metric_crs"]
    area = load_boundary(cfg).to_crs(crs).buffer(cfg["download"]["tile_margin_m"]).to_crs(4326).iloc[0]
    minx, miny, maxx, maxy = area.bounds
    x0, y0 = lonlat_to_px(minx, maxy, z, ts)
    x1, y1 = lonlat_to_px(maxx, miny, z, ts)
    pa, out = prep(area), []
    for ty in range(int(y0) // ts, int(y1) // ts + 1):
        lat_top, lat_bot = px_to_lonlat(0, ty * ts, z, ts)[1], px_to_lonlat(0, (ty + 1) * ts, z, ts)[1]
        for tx in range(int(x0) // ts, int(x1) // ts + 1):
            lon_l, lon_r = px_to_lonlat(tx * ts, 0, z, ts)[0], px_to_lonlat((tx + 1) * ts, 0, z, ts)[0]
            if pa.intersects(box(float(lon_l), float(lat_bot), float(lon_r), float(lat_top))):
                out.append((tx, ty))
    return out
