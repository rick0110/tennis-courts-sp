#!/usr/bin/env python
"""Stage 02: turn the raw snapshots into the two tables every later stage uses. Offline.

    uv run python scripts/02_prepare.py

Writes data/interim/:
  chips.parquet        the 640 px chip grid covering the city (chip_id, px, py, lon0, lat0, lon1, lat1)
  osm_courts.geojson   every OSM tennis feature, cleaned and classified (single/multi/small/point, roofed)
"""
import argparse

from courts.config import DEFAULT_CONFIG, load_config, repo_path
from courts.geo import chip_grid
from courts.labels import osm_courts
from courts.log import get_logger

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", default=DEFAULT_CONFIG)
cfg = load_config(ap.parse_args().config)
log = get_logger("prepare")

chips = chip_grid(cfg)
chips.to_parquet(repo_path(cfg["paths"]["interim"], "chips.parquet"))
log.info("chip grid: %d chips", len(chips))

osm = osm_courts(cfg)
osm.to_file(repo_path(cfg["paths"]["interim"], "osm_courts.geojson"), driver="GeoJSON")
log.info("OSM tennis features: %d | %s | roofed %d", len(osm), osm.kind.value_counts().to_dict(), int(osm.roofed.sum()))
