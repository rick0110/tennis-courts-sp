"""Logging to stderr and logs/pipeline.log."""
from __future__ import annotations

import logging
import sys

from .config import ROOT


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(name)-10s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    (ROOT / "logs").mkdir(exist_ok=True)
    for h in (logging.StreamHandler(sys.stderr), logging.FileHandler(ROOT / "logs" / "pipeline.log")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    logger.propagate = False
    return logger
