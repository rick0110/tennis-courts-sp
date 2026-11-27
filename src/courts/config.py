"""Load configs/config.yaml and resolve repo-relative paths."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def repo_path(*parts: str | Path) -> Path:
    """Absolute path inside the repo; creates the parent directory."""
    p = ROOT.joinpath(*map(str, parts))
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
