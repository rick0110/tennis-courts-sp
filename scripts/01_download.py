#!/usr/bin/env python
"""Stage 01: download every input. The only stage that uses the network.

    uv run python scripts/01_download.py              # snapshots if missing + missing tiles
    uv run python scripts/01_download.py --refresh    # re-download boundary and OSM snapshots
    uv run python scripts/01_download.py --skip-tiles # only the small files
    uv run python scripts/01_download.py --verify     # re-hash everything against the manifests

Writes data/raw/ (boundary, OSM snapshots, tile checksums, MANIFEST.json) and data/tiles/.
"""
import argparse
import sys

from courts.config import DEFAULT_CONFIG, load_config
from courts.download import run, verify

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", default=DEFAULT_CONFIG)
ap.add_argument("--refresh", action="store_true", help="re-download the boundary and OSM snapshots")
ap.add_argument("--skip-tiles", action="store_true", help="skip the ~1.7 GB imagery download")
ap.add_argument("--verify", action="store_true", help="only check files against the manifests")
a = ap.parse_args()
cfg = load_config(a.config)
if a.verify:
    sys.exit(0 if verify(cfg) else 1)
run(cfg, refresh=a.refresh, skip_tiles=a.skip_tiles)
