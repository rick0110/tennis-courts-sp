"""Test-human annotations: one JSON-lines file per annotator in data/human_test/annotations/.

    {"cell_id": "c18_...", "points": [[x, y, sure], ...]}

x, y are cell pixels (0-512, origin at the cell's top-left corner) of the centre of every
visible outdoor tennis court whose centre lies inside the cell; sure = 1, or 0 when the
annotator is unsure (covered? tennis or another sport?). An empty list means "no court".

Annotators
  claude    the Claude vision-language model (groups claude + shared)
  richard   Richard (groups richard + shared)

`human_test.annotation_sources` in the config says which file is ground truth for each group.

adjudication.csv (cell_id, annotator, x, y, decision, note) records a second, zoomed look at the
unsure points: court -> the point becomes sure, not_court -> it is removed, unknown -> it stays
unsure. load() applies it; the annotation files are not edited.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import repo_path


def ann_path(cfg: dict, annotator: str) -> Path:
    return repo_path(cfg["paths"]["human_test"], "annotations", f"{annotator}.jsonl")


def adjudication(cfg: dict) -> pd.DataFrame:
    p = repo_path(cfg["paths"]["human_test"], "annotations", "adjudication.csv")
    return pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["cell_id", "annotator", "x", "y", "decision", "note"])


def load(cfg: dict, annotator: str) -> dict[str, np.ndarray]:
    """{cell_id: (n, 3) array of x, y, sure} after adjudication; empty when the file does not exist."""
    p = ann_path(cfg, annotator)
    if not p.exists():
        return {}
    adj = adjudication(cfg)
    adj = {(r.cell_id, r.x, r.y): r.decision for r in adj[adj.annotator == annotator].itertuples()}
    out = {}
    for line in p.read_text().splitlines():
        d = json.loads(line)
        pts = []
        for x, y, sure in d["points"]:
            decision = adj.get((d["cell_id"], x, y)) if sure == 0 else None
            if decision == "not_court":
                continue
            pts.append([x, y, 1 if decision == "court" else sure])
        out[d["cell_id"]] = np.array(pts, float).reshape(-1, 3)
    return out


def ground_truth(cfg: dict, cells: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Cells that have an annotation, the annotator used for each, and their points.
    For every group the first annotator in `annotation_sources` who labelled the cell wins."""
    sources = cfg["human_test"]["annotation_sources"]
    files = {a: load(cfg, a) for group in sources.values() for a in group}
    rows, truth = [], {}
    for r in cells.itertuples():
        for a in sources[r.group]:
            if r.cell_id in files[a]:
                rows.append({**r._asdict(), "annotator": a})
                truth[r.cell_id] = files[a][r.cell_id]
                break
    used = pd.DataFrame(rows).drop(columns="Index")
    return used, truth
