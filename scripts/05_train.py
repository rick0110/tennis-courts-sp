#!/usr/bin/env python
"""Stage 05: train the detectors listed in configs/config.yaml and select the final one on val.

    uv run python scripts/05_train.py --exp y11s_1024 y11m_1024
    uv run python scripts/05_train.py --select

--select writes runs/summary.csv, models/court_detector.pt and models/selected.yaml.
"""
import argparse

from courts.config import DEFAULT_CONFIG, load_config
from courts.train import select, train_run

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", default=DEFAULT_CONFIG)
ap.add_argument("--exp", nargs="*", default=[], help="experiment names from the config")
ap.add_argument("--select", action="store_true")
a = ap.parse_args()
cfg = load_config(a.config)
for name in a.exp:
    train_run(cfg, name)
if a.select:
    select(cfg)
