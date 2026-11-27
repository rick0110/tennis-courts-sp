#!/usr/bin/env python
"""Stage 03: spatial train/val/test split and the YOLO-OBB training dataset. Offline.

    uv run python scripts/03_build_dataset.py

Reads data/interim/ and data/tiles/; keeps train/val crops away from the frozen test-human
cells (data/human_test/cells.csv). Writes data/datasets/:
  yolo640/{train,val,test}/{images,labels}   JPEG 640x640 + one line per court "0 x1 y1 ... x4 y4" (0-1)
  yolo640/crops.csv                          position of every crop in the city (stem, split, ox, oy, size)
  yolo640/data.yaml                          Ultralytics dataset file
  courts_split.geojson                       each OSM single court with its 3 km block and split
"""
import argparse

import geopandas as gpd
import pandas as pd

from courts.config import DEFAULT_CONFIG, load_config, repo_path
from courts.log import get_logger
from courts.splits import build_yolo_dataset

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", default=DEFAULT_CONFIG)
cfg = load_config(ap.parse_args().config)
log = get_logger("dataset")

chips = pd.read_parquet(repo_path(cfg["paths"]["interim"], "chips.parquet"))
osm = gpd.read_file(repo_path(cfg["paths"]["interim"], "osm_courts.geojson"))
courts, blocks = build_yolo_dataset(cfg, osm, chips)
courts[["osm_id", "block", "split", "geometry"]].to_file(repo_path(cfg["paths"]["datasets"], "courts_split.geojson"),
                                                        driver="GeoJSON")
log.info("courts per split: %s | blocks with OSM courts: %d (test %d, val %d)", courts.split.value_counts().to_dict(),
         len(blocks.court_blocks), len(blocks.test), len(blocks.val))
