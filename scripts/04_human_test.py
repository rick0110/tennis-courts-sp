#!/usr/bin/env python
"""Stage 04: the test-human set. Offline.

    uv run python scripts/04_human_test.py

Reads data/interim/ and data/datasets/ (to check that no cell was seen in training). Writes:
  data/human_test/cells.csv, design.json, phase1_scores.csv   the sample (drawn once, then re-used)
  data/human_test/images/<cell>.jpg                           640x640: the 512 px cell + 64 px dimmed context
Annotations live in data/human_test/annotations/<annotator>.jsonl:
  {"cell_id": ..., "points": [[x, y, sure], ...]}   x, y in cell pixels (0-512), sure = 1 / 0
"""
import argparse

import geopandas as gpd
import pandas as pd

from courts.config import DEFAULT_CONFIG, load_config, repo_path
from courts.human_test import build_human_test

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", default=DEFAULT_CONFIG)
cfg = load_config(ap.parse_args().config)
chips = pd.read_parquet(repo_path(cfg["paths"]["interim"], "chips.parquet"))
osm = gpd.read_file(repo_path(cfg["paths"]["interim"], "osm_courts.geojson"))
build_human_test(cfg, chips, osm)
