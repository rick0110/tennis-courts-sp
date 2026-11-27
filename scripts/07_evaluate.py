#!/usr/bin/env python
"""Stage 07: benchmark the city detections on test-human and estimate the number of courts.

    uv run python scripts/07_evaluate.py

Reads data/output/detections_raw.parquet, models/selected.yaml and data/human_test/ (cells,
design, annotations). For each group of cells the first annotation file listed in
human_test.annotation_sources that labels a cell is used. Writes:
  data/output/detections_dedup.parquet   detections after duplicate removal (all confidences)
  data/output/courts.geojson             final map: detections at the operating confidence
  reports/evaluation.{md,json}           precision / recall / F1 and the count N_hat with its 95% CI
  reports/benchmark_<set>.csv, count_<set>.csv, by_stratum.csv
  reports/figures/*.png, reports/courts_map.html
"""
import argparse

from courts.config import DEFAULT_CONFIG, load_config
from courts.evaluate import run

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", default=DEFAULT_CONFIG)
run(load_config(ap.parse_args().config))
