#!/usr/bin/env python
"""Paper: regenerate its figures and every number it quotes from the pipeline outputs, then compile.

    uv run python scripts/08_paper.py

Reads reports/, models/selected.yaml, runs/summary.csv and data/. Writes docs/paper/figures/*.png,
docs/paper/numbers{,_pt}.tex and the English and Portuguese PDFs docs/paper/paper{,_pt}.pdf (needs pdflatex).
"""
import argparse
import gzip
import json
import shutil
import subprocess

import geopandas as gpd
import pandas as pd
import yaml

from courts import annotations, figures
from courts.config import DEFAULT_CONFIG, load_config, repo_path
from courts.evaluate import cell_detections, score_cell
from courts.geo import gsd, load_boundary, lonlat_to_px
from courts.human_test import eligible_cells
from courts.splits import dataset_dir

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", default=DEFAULT_CONFIG)
cfg = load_config(ap.parse_args().config)
paper = repo_path("docs", "paper", "figures", "x").parent.parent
fig, hc, z = paper / "figures", cfg["human_test"], cfg["imagery"]["zoom"]
ev = json.loads(repo_path(cfg["paths"]["reports"], "evaluation.json").read_text())
sel = yaml.safe_load(repo_path("models", "selected.yaml").read_text())
cells = pd.read_csv(repo_path(cfg["paths"]["human_test"], "cells.csv"))
used, truth = annotations.ground_truth(cfg, cells)
chips = pd.read_parquet(repo_path(cfg["paths"]["interim"], "chips.parquet"))
osm = gpd.read_file(repo_path(cfg["paths"]["interim"], "osm_courts.geojson"))

# ---------------------------------------------------------------- figures (English in figures/, Portuguese in figures/pt/)
final = gpd.read_file(repo_path(cfg["paths"]["output"], "courts.geojson"))
tol = ev["match_m"] / gsd(float(cells.lat.mean()), z)
sc = pd.DataFrame([score_cell(d[["x", "y"]].to_numpy(), truth[c], tol)
                   for d, c in zip(cell_detections(final, used, hc["cell"]), used.cell_id)],
                  columns=["tp", "fp", "fn"]).assign(cell_id=used.cell_id, stratum=used.stratum)
examples = [sc[(sc.fp == 0) & (sc.fn == 0)].sort_values("tp").cell_id.iloc[-1],          # all courts found
            sc[(sc.fn > 0) & (sc.fp == 0)].sort_values(["fn", "tp"]).cell_id.iloc[-1],     # misses
            sc[(sc.fp > 0) & (sc.fn == 0)].sort_values(["fp", "tp"]).cell_id.iloc[-1],     # false alarm
            sc[(sc.stratum == "D") & (sc.tp + sc.fp + sc.fn == 0)].cell_id.iloc[0]]        # empty cell
rep = repo_path(cfg["paths"]["reports"], "x").parent
ct = pd.read_csv(rep / "count_all.csv").assign(CI95=lambda d: d.CI95.map(json.loads))
bm = pd.read_csv(rep / "benchmark_all.csv")
for lang, out in (("en", fig), ("pt", fig / "pt")):
    out.mkdir(parents=True, exist_ok=True)
    figures.threshold_figures(ct, bm, ev["operating_conf"], out, lang)
    figures.city_map(cfg, final, out / "city_map.png", lang)
    figures.dataset_examples(cfg, out / "dataset_examples.png", lang)
    figures.training_curves(cfg, out / "training_curves.png", lang)
    figures.stratum_bars(cfg, out / "strata.png", lang)
    figures.human_test_examples(cfg, out / "human_test_examples.png", examples, lang)
osm_miss, osm_train = figures.osm_audit(cfg, fig / "osm_audit.png")
shutil.copy(fig / "osm_audit.png", fig / "pt" / "osm_audit.png")

# ---------------------------------------------------------------- numbers
a, c = ev["sets"]["all"], ev["sets"]["all"]["count"]
at = a["at_operating_conf"]
design = json.loads(repo_path(cfg["paths"]["human_test"], "design.json").read_text())
pop = design["population_per_stratum"]
crops = pd.read_csv(dataset_dir(cfg) / "crops.csv")
boxes = {s: sum(len((dataset_dir(cfg) / s / "labels" / f"{t}.txt").read_text().splitlines())
                for t in crops[crops.split == s].stem) for s in ("train", "val", "test")}
tiles = len(gzip.decompress(repo_path(cfg["paths"]["raw"], "tiles_manifest.csv.gz").read_bytes()).splitlines()) - 1
counts = pd.read_csv(repo_path(cfg["paths"]["reports"], "count_all.csv"))
mid = counts[counts.conf.between(0.4, 0.7)]
strata = {r["stratum"]: r for r in ev["by_stratum"]}

single = osm[~osm.roofed & (osm.kind == "single")]
cen = single.to_crs(cfg["city"]["metric_crs"]).geometry.centroid.to_crs(4326)
x, y = lonlat_to_px(cen.x.values, cen.y.values, z)
per_cell = pd.Series(list(zip((x // hc["cell"] * hc["cell"]).astype(int), (y // hc["cell"] * hc["cell"]).astype(int)))).value_counts()
in_A = used[used.stratum == "A"]

n = {
    "Chips": len(chips), "Tiles": f"{tiles:,}",
    "OSMraw": len(json.loads(repo_path(cfg["paths"]["raw"], "osm_tennis.json").read_text())["elements"]),
    "OSMkept": len(osm), "OSMsingle": int((osm.kind == "single").sum()), "OSMignore": int((osm.kind != "single").sum()),
    "OSMroofed": int(osm.roofed.sum()),
    "ImgTrain": int((crops.split == "train").sum()), "ImgVal": int((crops.split == "val").sum()),
    "ImgTest": int((crops.split == "test").sum()), "BoxTrain": boxes["train"], "BoxVal": boxes["val"], "BoxTest": boxes["test"],
    "Eligible": f"{design['eligible_cells']:,}", "EligNow": f"{len(eligible_cells(cfg, chips)):,}",
    "PopA": pop["A"], "PopB": f"{pop['B']:,.0f}", "PopC": f"{pop['C']:,.0f}", "PopD": f"{pop['D']:,.0f}",
    "Tau": f"{sel['conf']:.2f}", "SelValF": f"{sel['val_f1_at_conf']:.2f}",
    "DetDedup": ev["detections_after_dedupe"], "DetFinal": ev["detections_at_conf"],
    "NHat": c["N_hat"], "CILo": c["CI95"][0], "CIHi": c["CI95"][1], "NElig": c["N_eligible"],
    "NSeenOSM": c["N_seen_osm"], "NSeenOther": c["N_seen_other"], "DElig": c["D_eligible"],
    "DSeenOSM": c["D_seen_osm"], "SeenOtherCells": f"{c['seen_other_cells']:,}",
    "NRangeLo": int(mid.N_hat.min()), "NRangeHi": int(mid.N_hat.max()),
    "NRangePct": round(100 * (mid.N_hat.max() - mid.N_hat.min()) / mid.N_hat.min()),
    "DRatio": f"{mid.detections_city.iloc[0] / mid.detections_city.iloc[-1]:.1f}",
    "AreaKm": f"{load_boundary(cfg).to_crs(cfg['city']['metric_crs']).area.iloc[0] / 1e6:,.0f}",
    "DRangeLo": int(counts.detections_city.min()), "DRangeHi": f"{int(counts.detections_city.max()):,}",
    "HTcells": a["cells"], "HTcourts": a["courts"], "HTp": f"{at['precision']:.2f}", "HTr": f"{at['recall']:.2f}",
    "HTf": f"{at['f1']:.2f}", "HTwp": f"{at['w_precision']:.2f}", "HTwr": f"{at['w_recall']:.2f}",
    "MatchM": ev["match_m"], "BTP": strata["B"]["tp"], "BCourts": strata["B"]["courts"],
    "WeightD": f"{strata['D']['weight']:.0f}",
    "AdjCourt": ev["adjudication"].get("court", 0), "AdjNot": ev["adjudication"].get("not_court", 0),
    "AdjUnknown": ev["adjudication"].get("unknown", 0),
    "OSMMissTrain": osm_miss, "OSMTrain": osm_train, "OSMMissPct": round(100 * osm_miss / osm_train),
    "AOSMsingles": int(sum(per_cell.get((r.px, r.py), 0) for r in in_A.itertuples())),
    "AAnnotated": int(sum((truth[k][:, 2] == 1).sum() for k in in_A.cell_id)),
}
for key, name in (("NClaude", "claude"), ("NRichard", "richard")):
    s = ev["sets"][name]["count"]
    n.update({key: s["N_hat"], key + "Lo": s["CI95"][0], key + "Hi": s["CI95"][1]})
n.update({"SetOne": ev["sets"]["claude"]["cells"], "SetTwo": ev["sets"]["richard"]["cells"]})
for run, r in pd.read_csv(repo_path(cfg["train"]["project"], "summary.csv")).set_index("run").iterrows():
    k = {"y11m_1024": "YmK", "y11s_1024": "YsK"}[run]
    n.update({f"{k}fit": f"{r.fitness:.3f}", f"{k}vmap": f"{r.val_mAP50:.3f}", f"{k}ep": int(r.best_epoch),
              f"{k}tp": f"{r.test_precision:.3f}", f"{k}tr": f"{r.test_recall:.3f}",
              f"{k}tmap": f"{r.test_mAP50:.3f}", f"{k}tmapb": f"{r.test_mAP50_95:.3f}"})
pt = str.maketrans({".": ",", ",": "."})          # Portuguese: decimal comma, thousands point
for name, fmt in (("numbers.tex", str), ("numbers_pt.tex", lambda v: str(v).translate(pt))):
    (paper / name).write_text("% generated by scripts/08_paper.py\n" +
                              "".join(f"\\newcommand{{\\{k}}}{{{fmt(v)}}}\n" for k, v in n.items()))

for doc in ("paper", "paper_pt"):                 # English and Portuguese versions
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{doc}.tex"], cwd=paper,
                       check=True, stdout=subprocess.DEVNULL)
    for ext in ("aux", "log", "out"):
        (paper / f"{doc}.{ext}").unlink(missing_ok=True)
    print("->", paper / f"{doc}.pdf")
