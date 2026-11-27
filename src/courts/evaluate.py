"""Stage 07: from raw city detections to the final map, the benchmark and the count.

1. dedupe()     georeference boxes, merge duplicates from overlapping chips (rotated NMS in
                metres), keep physically plausible court sizes, keep centres inside the city.
2. benchmark    on every test-human cell: precision / recall / F1 of the detections at each
                confidence threshold, design-weighted (each cell stands for its stratum) and
                unweighted. Matching: one-to-one, centre distance <= match_m. A detection that
                matches an "unsure" point is neutral (neither TP nor FP).
3. count        The city's 512 px cells fall in three groups; each is estimated from the part of the
                test-human sample that represents it (y = annotated courts in a sampled cell,
                d = its detections, w = its stratum weight):
                  eligible (never touched by a train/val crop; the sampling frame):
                      difference estimator  D_E + sum_i w_i (y_i - d_i)
                  seen, with an OSM tennis feature:
                      D_SO * sum_A y / sum_A d          courts per detection in stratum A
                  seen, without an OSM tennis feature:
                      n_SN * sum_BCD w y / sum_BCD w    court density of strata B-D
                N_hat = sum of the three; 95% CI from a stratified bootstrap of the sampled cells.
                tau is fixed on val (models/selected.yaml).
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from shapely.geometry import Polygon, box
from shapely.strtree import STRtree

from . import annotations
from .config import repo_path
from .geo import gsd, load_boundary, lonlat_to_px, px_to_lonlat
from .log import get_logger

log = get_logger("evaluate")


# ---------------------------------------------------------------- 1. dedupe
def dedupe(raw: pd.DataFrame, cfg: dict) -> gpd.GeoDataFrame:
    dc, z, crs = cfg["dedupe"], cfg["imagery"]["zoom"], cfg["city"]["metric_crs"]
    polys_px = [np.asarray(p).reshape(4, 2) for p in raw.poly]
    ll = [Polygon(zip(*px_to_lonlat(q[:, 0], q[:, 1], z))) for q in polys_px]
    g = gpd.GeoDataFrame({"conf": raw.conf.values, "gx": [q[:, 0].mean() for q in polys_px],
                          "gy": [q[:, 1].mean() for q in polys_px]}, geometry=ll, crs=4326)
    m = g.to_crs(crs).geometry.values
    order, dead, keep = np.argsort(-g.conf.values), np.zeros(len(g), bool), []
    tree = STRtree(m)
    for i in order:                                     # greedy NMS, strongest first
        if dead[i]:
            continue
        keep.append(i)
        for j in tree.query(m[i]):
            if j != i and not dead[j]:
                inter = m[i].intersection(m[j]).area
                if inter > 0 and (inter / (m[i].area + m[j].area - inter) > dc["iou"] or inter / m[j].area > dc["contained"]):
                    dead[j] = True
    g = g.iloc[keep].copy()
    sides = []
    for p in g.to_crs(crs).geometry:
        xy = np.asarray(p.exterior.coords)[:4]
        a, b = np.linalg.norm(xy[1] - xy[0]), np.linalg.norm(xy[2] - xy[1])
        sides.append((max(a, b), min(a, b)))
    g["long_m"], g["short_m"] = [round(s[0], 1) for s in sides], [round(s[1], 1) for s in sides]
    g = g[g.long_m.between(*dc["long_m"]) & g.short_m.between(*dc["short_m"])]
    inside = g.to_crs(crs).geometry.centroid.to_crs(4326).within(load_boundary(cfg).geometry.iloc[0]).values
    return g[inside].sort_values("conf", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- 2. benchmark
def cell_detections(dets: gpd.GeoDataFrame, cells: pd.DataFrame, cell_px: int) -> list[pd.DataFrame]:
    """Detections (cell-relative centre x, y and conf) whose centre is inside each cell."""
    out = []
    for px, py in zip(cells.px, cells.py):
        m = (dets.gx >= px) & (dets.gx < px + cell_px) & (dets.gy >= py) & (dets.gy < py + cell_px)
        out.append(pd.DataFrame({"x": dets.gx[m] - px, "y": dets.gy[m] - py, "conf": dets.conf[m]}))
    return out


def _greedy(pred: np.ndarray, truth: np.ndarray, tol: float) -> set:
    """Indices of predictions matched one-to-one to truth points within `tol`, closest pairs first."""
    if not len(pred) or not len(truth):
        return set()
    dist = np.hypot(pred[:, None, 0] - truth[None, :, 0], pred[:, None, 1] - truth[None, :, 1])
    up, ut = set(), set()
    for flat in np.argsort(dist, axis=None):
        i, j = divmod(int(flat), dist.shape[1])
        if dist[i, j] > tol:
            break
        if i not in up and j not in ut:
            up.add(i), ut.add(j)
    return up


def score_cell(pred: np.ndarray, pts: np.ndarray, tol: float) -> tuple[int, int, int]:
    """(tp, fp, fn) for one cell. Sure points are matched first; leftover detections that match
    unsure points are neither TP nor FP, and unsure points are never misses."""
    sure, unsure = pts[pts[:, 2] == 1, :2], pts[pts[:, 2] == 0, :2]
    mp = _greedy(pred, sure, tol)
    rest = pred[[i for i in range(len(pred)) if i not in mp]] if len(pred) else pred
    neutral = len(_greedy(rest, unsure, tol))
    return len(mp), len(pred) - len(mp) - neutral, len(sure) - len(mp)


def design_weights(cells: pd.DataFrame, cfg: dict) -> np.ndarray:
    """Weight of a sampled cell = estimated stratum population / cells of that stratum in this set."""
    pop = json.loads(repo_path(cfg["paths"]["human_test"], "design.json").read_text())["population_per_stratum"]
    n = cells.stratum.value_counts()
    return cells.stratum.map(lambda s: pop[s] / n[s]).values


def benchmark(per_cell: list[pd.DataFrame], truth: list[np.ndarray], w: np.ndarray, thresholds, tol: float) -> pd.DataFrame:
    rows = []
    for t in thresholds:
        s = np.array([score_cell(d.loc[d.conf >= t, ["x", "y"]].to_numpy(), y, tol) for d, y in zip(per_cell, truth)])
        tp, fp, fn = s[:, 0], s[:, 1], s[:, 2]
        wp = (w * tp).sum() / max((w * (tp + fp)).sum(), 1e-9)
        wr = (w * tp).sum() / max((w * (tp + fn)).sum(), 1e-9)
        p, r = tp.sum() / max(tp.sum() + fp.sum(), 1), tp.sum() / max(tp.sum() + fn.sum(), 1)
        rows.append({"conf": t, "tp": int(tp.sum()), "fp": int(fp.sum()), "fn": int(fn.sum()),
                     "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9),
                     "w_precision": wp, "w_recall": wr, "w_f1": 2 * wp * wr / max(wp + wr, 1e-9)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. count
def city_groups(cfg: dict, dets: gpd.GeoDataFrame) -> tuple[np.ndarray, np.ndarray, int]:
    """Per detection: is its 512 px cell seen (overlaps a train/val crop), does the cell hold an
    OSM tennis feature; and the number of seen cells inside the city without an OSM feature."""
    from .human_test import train_val_crops
    cell, z, tree = cfg["human_test"]["cell"], cfg["imagery"]["zoom"], train_val_crops(cfg)
    chips = pd.read_parquet(repo_path(cfg["paths"]["interim"], "chips.parquet"))
    osm = gpd.read_file(repo_path(cfg["paths"]["interim"], "osm_courts.geojson"))
    c = osm.to_crs(cfg["city"]["metric_crs"]).geometry.centroid.to_crs(4326)
    ox, oy = lonlat_to_px(c.x.values, c.y.values, z)
    osm_cells = set(zip((ox // cell * cell).astype(int), (oy // cell * cell).astype(int)))
    lon, lat = px_to_lonlat((chips.px + cell / 2).values, (chips.py + cell / 2).values, z)
    inside = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs=4326).within(load_boundary(cfg).geometry.iloc[0]).values
    seen = {(x, y): len(tree.query(box(x, y, x + cell, y + cell))) > 0 for x, y in zip(chips.px, chips.py)}
    n_seen_other = sum(1 for k, i in zip(zip(chips.px, chips.py), inside) if i and seen[k] and k not in osm_cells)
    keys = list(zip((dets.gx // cell * cell).astype(int), (dets.gy // cell * cell).astype(int)))
    return np.array([seen.get(k, False) for k in keys]), np.array([k in osm_cells for k in keys]), n_seen_other


def estimate(D_E: int, D_SO: int, n_SN: int, d: np.ndarray, y: np.ndarray, w: np.ndarray, strata: np.ndarray,
             n_boot: int, seed: int) -> dict:
    """N_hat (module docstring, step 3) with its parts and a stratified-bootstrap 95% CI."""
    A = strata == "A"

    def parts(idx):
        dd, yy, ww, aa = d[idx], y[idx], w[idx], A[idx]
        eligible = D_E + (ww * (yy - dd)).sum()
        seen_osm = D_SO * yy[aa].sum() / dd[aa].sum() if dd[aa].sum() > 0 else np.nan
        seen_other = n_SN * (ww[~aa] * yy[~aa]).sum() / ww[~aa].sum()
        return eligible + seen_osm + seen_other, eligible, seen_osm, seen_other

    pt = parts(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == s) for s in sorted(set(strata))]
    boots = np.array([parts(np.concatenate([rng.choice(g, len(g)) for g in groups]))[0] for _ in range(n_boot)])
    boots = boots[np.isfinite(boots)]
    ci = [int(round(v)) for v in np.percentile(boots, [2.5, 97.5])] if len(boots) else [None, None]
    num = [None if not np.isfinite(v) else int(round(v)) for v in pt]
    return {"N_hat": num[0], "CI95": ci, "N_eligible": num[1], "N_seen_osm": num[2], "N_seen_other": num[3],
            "D_eligible": int(D_E), "D_seen_osm": int(D_SO), "seen_other_cells": int(n_SN)}


def count_table(dets, per_cell, cells, truth, w, thresholds, cfg, groups) -> pd.DataFrame:
    ec, (seen, osm, n_so) = cfg["evaluate"], groups
    y = np.array([int((p[:, 2] == 1).sum()) for p in truth], float)
    rows = []
    for t in thresholds:
        d = np.array([(c.conf >= t).sum() for c in per_cell], float)
        on = dets.conf.values >= t
        rows.append({"conf": t, "detections_city": int(on.sum()),
                     **estimate(int((on & ~seen).sum()), int((on & seen & osm).sum()), n_so, d, y, w,
                                cells.stratum.values, ec["n_boot"], ec["seed"])})
    return pd.DataFrame(rows)


def agreement(cfg: dict, cells: pd.DataFrame, tol: float) -> dict | None:
    """Claude vs Richard on the shared cells, once Richard's labels exist."""
    a, b = annotations.load(cfg, "claude"), annotations.load(cfg, "richard")
    shared = [c for c in cells.loc[cells.group == "shared", "cell_id"] if c in a and c in b]
    if not shared:
        return None
    m = na = nb = 0
    for c in shared:
        pa, pb = a[c][a[c][:, 2] == 1, :2], b[c][b[c][:, 2] == 1, :2]
        m += len(_greedy(pa, pb, tol))
        na, nb = na + len(pa), nb + len(pb)
    return {"cells": len(shared), "claude_courts": na, "richard_courts": nb, "matched": m,
            "f1_between_annotators": round(2 * m / max(na + nb, 1), 3)}


# ---------------------------------------------------------------- driver
def run(cfg: dict) -> dict:
    ec, hc = cfg["evaluate"], cfg["human_test"]
    out_dir, rep = repo_path(cfg["paths"]["output"], "x").parent, repo_path(cfg["paths"]["reports"], "x").parent
    for old in [*rep.glob("benchmark_*.csv"), *rep.glob("count_*.csv")]:
        old.unlink()
    sel = yaml.safe_load(repo_path("models", "selected.yaml").read_text())
    tau, thresholds = sel["conf"], sorted(set(ec["thresholds"]) | {sel["conf"]})

    dets = dedupe(pd.read_parquet(out_dir / "detections_raw.parquet"), cfg)
    groups = city_groups(cfg, dets)
    dets["seen"], dets["osm_cell"] = groups[0], groups[1]
    dets.to_parquet(out_dir / "detections_dedup.parquet")
    final = dets[dets.conf >= tau]
    final.to_file(out_dir / "courts.geojson", driver="GeoJSON")
    log.info("detections: %d after dedupe, %d at conf >= %.3f -> courts.geojson", len(dets), len(final), tau)

    cells_all = pd.read_csv(repo_path(cfg["paths"]["human_test"], "cells.csv"))
    used, truth_map = annotations.ground_truth(cfg, cells_all)
    tol = ec["match_m"] / gsd(float(cells_all.lat.mean()), cfg["imagery"]["zoom"])
    report = {"model": sel, "operating_conf": tau, "match_m": ec["match_m"], "detections_after_dedupe": len(dets),
              "detections_at_conf": len(final), "annotators": used.annotator.value_counts().to_dict(),
              "adjudication": annotations.adjudication(cfg).decision.value_counts().to_dict(), "sets": {}}
    tables = {}
    for name, c in {"all": used, **{a: used[used.annotator == a] for a in used.annotator.unique()}}.items():
        c = c.reset_index(drop=True)
        truth = [truth_map[cid] for cid in c.cell_id]
        w = design_weights(c, cfg)
        per_cell = cell_detections(dets, c, hc["cell"])
        bm = benchmark(per_cell, truth, w, thresholds, tol)
        ct = count_table(dets, per_cell, c, truth, w, thresholds, cfg, groups)
        tables[name] = (bm, ct)
        report["sets"][name] = {
            "cells": len(c), "courts": int(sum((t[:, 2] == 1).sum() for t in truth)),
            "unsure_points": int(sum((t[:, 2] == 0).sum() for t in truth)),
            "at_operating_conf": {k: (round(v, 3) if isinstance(v, float) else v)
                                  for k, v in bm[bm.conf == tau].iloc[0].to_dict().items()},
            "count": ct[ct.conf == tau].iloc[0].to_dict()}
        bm.round(4).to_csv(rep / f"benchmark_{name}.csv", index=False)
        ct.to_csv(rep / f"count_{name}.csv", index=False)
        if name == "all":
            report["by_stratum"] = _by_stratum(c, truth, w, per_cell, tau, tol)
            pd.DataFrame(report["by_stratum"]).to_csv(rep / "by_stratum.csv", index=False)
    report["agreement_shared_cells"] = agreement(cfg, cells_all, tol)
    (rep / "evaluation.json").write_text(json.dumps(report, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    _markdown(report, tables, rep / "evaluation.md")
    from .figures import evaluation_figures
    evaluation_figures(cfg, final, tables, tau, rep / "figures")
    a = report["sets"]["all"]
    log.info("N_hat = %d (95%% CI %s) at conf %.3f | P %.3f R %.3f on %d cells", a["count"]["N_hat"],
             a["count"]["CI95"], tau, a["at_operating_conf"]["precision"], a["at_operating_conf"]["recall"], a["cells"])
    return report


def _by_stratum(cells, truth, w, per_cell, tau, tol) -> list[dict]:
    sc = np.array([score_cell(pc.loc[pc.conf >= tau, ["x", "y"]].to_numpy(), t, tol) for pc, t in zip(per_cell, truth)])
    st = pd.DataFrame({"stratum": cells.stratum, "w": w, "courts": [int((t[:, 2] == 1).sum()) for t in truth],
                       "detections": [int((pc.conf >= tau).sum()) for pc in per_cell],
                       "tp": sc[:, 0], "fp": sc[:, 1], "fn": sc[:, 2]})
    g = st.groupby("stratum").agg(cells=("w", "size"), weight=("w", "first"), courts=("courts", "sum"),
                                  detections=("detections", "sum"), tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum"))
    g["weight"] = g.weight.round(1)
    return g.reset_index().to_dict(orient="records")


def _int(v):
    return "n/a" if v is None or v != v else int(v)


def _markdown(report: dict, tables: dict, path):
    tau = report["operating_conf"]
    L = ["# Evaluation on test-human", "",
         f"Detector `{report['model']['run']}`, operating confidence {tau} (maximum F1 on val), matching distance "
         f"{report['match_m']} m. Ground truth: {report['annotators']} cells per annotator file; unsure points resolved "
         f"by `adjudication.csv` ({report['adjudication']}).", "",
         "N_hat = eligible cells (difference estimator) + seen cells with an OSM tennis feature (detections × courts per "
         "detection in stratum A) + other seen cells (court density of strata B–D).", "",
         "| set | cells | courts | P | R | F1 | weighted P | weighted R | N_hat | 95% CI | eligible + seen OSM + seen other |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in report["sets"].items():
        a, c = s["at_operating_conf"], s["count"]
        L.append(f"| {name} | {s['cells']} | {s['courts']} | {a['precision']:.3f} | {a['recall']:.3f} | {a['f1']:.3f} "
                 f"| {a['w_precision']:.3f} | {a['w_recall']:.3f} | **{_int(c['N_hat'])}** "
                 f"| [{_int(c['CI95'][0])}, {_int(c['CI95'][1])}] "
                 f"| {_int(c['N_eligible'])} + {_int(c['N_seen_osm'])} + {_int(c['N_seen_other'])} |")
    L += ["", "## By stratum (all cells, at the operating confidence)", "",
          "| stratum | cells | weight | courts | detections | TP | FP | FN |", "|---|---|---|---|---|---|---|---|"]
    for r in report["by_stratum"]:
        L.append(f"| {r['stratum']} | {r['cells']} | {r['weight']} | {r['courts']} | {r['detections']} "
                 f"| {r['tp']} | {r['fp']} | {r['fn']} |")
    if report["agreement_shared_cells"]:
        L += ["", "## Agreement between annotators (shared cells)", "", f"`{report['agreement_shared_cells']}`"]
    bm, ct = tables["all"]
    L += ["", "## All thresholds (all cells)", "",
          "| conf | TP | FP | FN | P | R | F1 | detections in the city | N_hat | 95% CI |", "|---|---|---|---|---|---|---|---|---|---|"]
    for b, c in zip(bm.itertuples(), ct.itertuples()):
        L.append(f"| {b.conf:.3g} | {b.tp} | {b.fp} | {b.fn} | {b.precision:.3f} | {b.recall:.3f} | {b.f1:.3f} "
                 f"| {c.detections_city} | {_int(c.N_hat)} | {c.CI95} |")
    path.write_text("\n".join(L) + "\n")
