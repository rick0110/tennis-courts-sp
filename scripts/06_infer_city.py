#!/usr/bin/env python
"""Stage 06: run the selected detector (models/selected.yaml) over every chip of the city.

    uv run python scripts/06_infer_city.py

Writes data/output/detections_raw.parquet: one row per detection with confidence >= infer.conf
(chip_id, conf, poly = the 4 corners in global pixels).
"""
import argparse

import yaml

from courts.config import DEFAULT_CONFIG, load_config, repo_path
from courts.infer import run_inference

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", default=DEFAULT_CONFIG)
cfg = load_config(ap.parse_args().config)
sel = yaml.safe_load(repo_path("models", "selected.yaml").read_text())
run_inference(cfg, str(repo_path(sel["weights"])), sel["imgsz"])
