"""Figures for reports/ and the paper (English or Portuguese labels). Light theme, one hue per series."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from .config import repo_path  # noqa: E402
from .geo import load_boundary, lonlat_to_px  # noqa: E402
from .splits import dataset_dir  # noqa: E402

BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


TEXT = {
    "en": {"tau": "operating conf {}\n(max F1 on val)", "ci": "95% CI", "nhat": r"estimated courts $\hat N$",
           "dets": "detections in the city", "thr": "detector confidence threshold",
           "courts": "outdoor tennis courts in São Paulo", "score": "design-weighted score on test-human",
           "p": "precision", "r": "recall", "detected": "{} detected courts", "epoch": "epoch",
           "fitness": "val fitness (0.1 mAP50 + 0.9 mAP50-95)", "cells": "  {} cells, {} sampled",
           "eligible": "eligible cells in the city (log scale)", "stratum": "stratum {}",
           "pos": "positive (OSM court boxes)", "hneg": "hard negative (other sport / pool)", "neg": "random negative"},
    "pt": {"tau": "limiar de operação {}\n(F1 máximo na validação)", "ci": "IC de 95%", "nhat": r"quadras estimadas $\hat N$",
           "dets": "detecções na cidade", "thr": "limiar de confiança do detector",
           "courts": "quadras de tênis descobertas em São Paulo", "score": "medida ponderada pelo desenho",
           "p": "precisão", "r": "revocação", "detected": "{} quadras detectadas", "epoch": "época",
           "fitness": "fitness de validação (0,1 mAP50 + 0,9 mAP50-95)", "cells": "  {} células, {} sorteadas",
           "eligible": "células elegíveis na cidade (escala log)", "stratum": "estrato {}",
           "pos": "positivo (caixas do OSM)", "hneg": "negativo difícil", "neg": "negativo aleatório"},
}


def _num(v, lang, fmt="{:,.0f}"):
    s = fmt.format(v)
    return s.translate(str.maketrans({".": ",", ",": "."})) if lang == "pt" else s


def _decimal_ticks(ax, lang, axes="xy"):
    if lang == "pt":
        from matplotlib.ticker import FuncFormatter
        f = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
        if "x" in axes:
            ax.xaxis.set_major_formatter(f)
        if "y" in axes:
            ax.yaxis.set_major_formatter(f)


def _tau_line(ax, tau, y_frac, lang):
    ax.axvline(tau, color=INK2, lw=1, ls="--")
    ax.text(tau - 0.008, ax.get_ylim()[1] * y_frac, TEXT[lang]["tau"].format(_num(tau, lang, "{:.2f}")), va="top",
            ha="right", color=INK2, fontsize=7.5)


def evaluation_figures(cfg, final, tables, tau, out):
    bm, ct = tables["all"]
    threshold_figures(ct, bm, tau, out)
    city_map(cfg, final, out / "city_map.png")
    interactive_map(cfg, final, repo_path(cfg["paths"]["reports"], "courts_map.html"))


def threshold_figures(ct, bm, tau, out, lang="en"):
    """Count and design-weighted precision / recall / F1 as a function of the detector threshold."""
    t = TEXT[lang]
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    lo = np.array([np.nan if c[0] is None else c[0] for c in ct.CI95], float).clip(min=0)
    hi = np.array([np.nan if c[1] is None else c[1] for c in ct.CI95], float)
    ax.fill_between(ct.conf, lo, hi, color=BLUE, alpha=0.15, lw=0, label=t["ci"])
    ax.plot(ct.conf, ct.N_hat, color=BLUE, lw=2, marker="o", ms=4, label=t["nhat"])
    ax.plot(ct.conf, ct.detections_city, color=ORANGE, lw=2, label=t["dets"])
    ax.set_xlabel(t["thr"]), ax.set_ylabel(t["courts"])
    ax.set_ylim(0, ct.detections_city.max() * 1.08)
    _decimal_ticks(ax, lang, "x")
    _tau_line(ax, tau, 0.5, lang)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.0))
    fig.savefig(out / "count_vs_threshold.png"), plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for col, c, lab in (("w_precision", BLUE, t["p"]), ("w_recall", ORANGE, t["r"]), ("w_f1", AQUA, "F1")):
        ax.plot(bm.conf, bm[col], color=c, lw=2, label=lab)
    ax.set_xlabel(t["thr"]), ax.set_ylabel(t["score"])
    ax.set_ylim(0, 1.05)
    _decimal_ticks(ax, lang)
    _tau_line(ax, tau, 0.99, lang)
    ax.legend(loc="lower left", bbox_to_anchor=(0.25, 0.0))
    fig.savefig(out / "pr_vs_threshold.png"), plt.close(fig)


def city_map(cfg, final, path, lang="en"):
    b = load_boundary(cfg)
    fig, ax = plt.subplots(figsize=(4.2, 6.2))
    b.boundary.plot(ax=ax, color=INK2, lw=0.8)
    c = final.to_crs(cfg["city"]["metric_crs"]).geometry.centroid.to_crs(4326)
    ax.scatter(c.x, c.y, s=3, color=BLUE, lw=0, label=TEXT[lang]["detected"].format(len(final)))
    ax.set_aspect(1 / np.cos(np.radians(-23.6))), ax.set_axis_off()
    ax.legend(loc="lower left", markerscale=3)
    fig.savefig(path), plt.close(fig)


def interactive_map(cfg, final, path):
    import folium
    b = load_boundary(cfg)
    c = b.geometry.iloc[0].centroid
    m = folium.Map(location=[c.y, c.x], zoom_start=11, tiles=None)
    folium.TileLayer(cfg["imagery"]["url"], attr=cfg["imagery"]["attribution"],
                     name="Esri World Imagery", max_zoom=19).add_to(m)
    folium.GeoJson(b.boundary.__geo_interface__, name="city boundary",
                   style_function=lambda _: {"color": "#ffffff", "weight": 1.5}).add_to(m)
    folium.GeoJson(final[["conf", "long_m", "short_m", "geometry"]].round(3).__geo_interface__, name="detected courts",
                   style_function=lambda _: {"color": "#ffd400", "weight": 2, "fillOpacity": 0.1},
                   tooltip=folium.GeoJsonTooltip(["conf", "long_m", "short_m"])).add_to(m)
    folium.LayerControl().add_to(m)
    m.save(str(path))


# ------------------------------------------------------------------ paper-only figures
def dataset_examples(cfg, path, lang="en", stems=("pos", "pos", "hneg", "neg")):
    """One crop per kind from the train split, with its label boxes."""
    root = dataset_dir(cfg)
    crops = pd.read_csv(root / "crops.csv")
    tr = crops[crops.split == "train"]
    rng, picks = np.random.default_rng(7), []

    def n_boxes(stem):
        return len((root / "train" / "labels" / f"{stem}.txt").read_text().splitlines())
    for kind in stems:          # positives with at least two courts, so the boxes show the layout
        cand = [t for t in tr.stem if t.startswith(kind + "_") and t not in picks and (kind != "pos" or n_boxes(t) >= 2)]
        picks.append(cand[rng.integers(len(cand))])
    fig, axes = plt.subplots(1, len(picks), figsize=(2.1 * len(picks), 2.3))
    for ax, s in zip(axes, picks):
        im = Image.open(root / "train" / "images" / f"{s}.jpg").convert("RGB")
        d = ImageDraw.Draw(im)
        for line in (root / "train" / "labels" / f"{s}.txt").read_text().splitlines():
            q = np.array(line.split()[1:], float).reshape(4, 2) * im.size[0]
            d.polygon([tuple(p) for p in q], outline=(255, 212, 0), width=3)
        ax.imshow(im), ax.set_axis_off(), ax.set_title(TEXT[lang][s.split("_")[0]], fontsize=7.5, color=INK)
    fig.savefig(path), plt.close(fig)


def human_test_examples(cfg, path, cell_ids, lang="en"):
    """Test-human cells with annotated points (white = sure, grey = unsure) and detections at tau."""
    import geopandas as gpd
    from . import annotations
    hc = cfg["human_test"]
    cells = pd.read_csv(repo_path(cfg["paths"]["human_test"], "cells.csv")).set_index("cell_id")
    used, truth = annotations.ground_truth(cfg, cells.reset_index())
    final = gpd.read_file(repo_path(cfg["paths"]["output"], "courts.geojson"))
    fig, axes = plt.subplots(1, len(cell_ids), figsize=(2.3 * len(cell_ids), 2.6))
    ctx = hc["context"]
    for ax, cid in zip(axes, cell_ids):
        r = cells.loc[cid]
        im = Image.open(repo_path(cfg["paths"]["human_test"], "images", f"{cid}.jpg")).convert("RGB")
        d = ImageDraw.Draw(im)
        m = (final.gx >= r.px - ctx) & (final.gx < r.px + hc["cell"] + ctx) & (final.gy >= r.py - ctx) & (final.gy < r.py + hc["cell"] + ctx)
        for geom in final[m].geometry:
            qx, qy = lonlat_to_px(*np.asarray(geom.exterior.coords).T, cfg["imagery"]["zoom"])
            d.polygon([(x - r.px + ctx, y - r.py + ctx) for x, y in zip(qx, qy)], outline=(255, 212, 0), width=3)
        for x, y, s in truth.get(cid, np.zeros((0, 3))):
            col = (255, 255, 255) if s == 1 else (160, 160, 160)
            d.ellipse([x + ctx - 7, y + ctx - 7, x + ctx + 7, y + ctx + 7], fill=col, outline=(0, 0, 0))
        ax.imshow(im), ax.set_axis_off()
        ax.set_title(TEXT[lang]["stratum"].format(r.stratum), fontsize=8, color=INK)
    fig.savefig(path), plt.close(fig)


def training_curves(cfg, path, lang="en"):
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for run, c in zip(cfg["experiments"], (ORANGE, BLUE)):
        r = pd.read_csv(repo_path(cfg["train"]["project"], run, "results.csv"))
        fit = 0.1 * r["metrics/mAP50(B)"] + 0.9 * r["metrics/mAP50-95(B)"]
        ax.plot(r.epoch, fit, color=c, lw=1.5, label=run)
        ax.plot(r.epoch[fit.idxmax()], fit.max(), "o", color=c, ms=6, mec="white", mew=1.5)
    ax.set_xlabel(TEXT[lang]["epoch"]), ax.set_ylabel(TEXT[lang]["fitness"])
    _decimal_ticks(ax, lang, "y")
    ax.legend(loc="lower right")
    fig.savefig(path), plt.close(fig)


def stratum_bars(cfg, path, lang="en"):
    design = json.loads(repo_path(cfg["paths"]["human_test"], "design.json").read_text())
    cells = pd.read_csv(repo_path(cfg["paths"]["human_test"], "cells.csv"))
    pop = design["population_per_stratum"]
    n = cells.stratum.value_counts()
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    s = sorted(pop)
    ax.barh(s, [pop[k] for k in s], color=BLUE, height=0.6)
    for i, k in enumerate(s):
        ax.text(pop[k], i, TEXT[lang]["cells"].format(_num(pop[k], lang), n.get(k, 0)), va="center", fontsize=7.5, color=INK)
    ax.set_xscale("log"), ax.set_xlabel(TEXT[lang]["eligible"]), ax.invert_yaxis()
    ax.set_axisbelow(True), ax.grid(axis="y", visible=False)
    ax.set_xlim(right=max(pop.values()) * 40)
    fig.savefig(path), plt.close(fig)


def osm_audit(cfg, path, n=8, seed=1):
    """OSM single courts in the train split with no detection at all (any confidence): what is there?"""
    import geopandas as gpd
    from shapely.strtree import STRtree
    from .imagery import TileStore
    crs = cfg["city"]["metric_crs"]
    dets = gpd.read_parquet(repo_path(cfg["paths"]["output"], "detections_dedup.parquet")).to_crs(crs)
    tree = STRtree(dets.geometry.centroid.values)
    s = gpd.read_file(repo_path(cfg["paths"]["datasets"], "courts_split.geojson"))
    cen = s.to_crs(crs).geometry.centroid
    miss = [i for i, c in enumerate(cen) if s.split[i] == "train" and not len(tree.query(c.buffer(15)))]
    pick = np.random.default_rng(seed).choice(miss, n, replace=False)
    store, W = TileStore(cfg), 200
    fig, axes = plt.subplots(2, n // 2, figsize=(1.75 * n / 2 * 1.2, 4.3))
    for ax, i in zip(axes.ravel(), pick):
        g = s.geometry[i]
        cx, cy = lonlat_to_px(g.centroid.x, g.centroid.y, cfg["imagery"]["zoom"])
        ox, oy = int(cx - W / 2), int(cy - W / 2)
        im = Image.fromarray(store.window(ox, oy, W))
        xs, ys = lonlat_to_px(*np.asarray(g.exterior.coords).T, cfg["imagery"]["zoom"])
        ImageDraw.Draw(im).polygon([(x - ox, y - oy) for x, y in zip(xs, ys)], outline=(255, 0, 255), width=2)
        ax.imshow(im), ax.set_axis_off()
    fig.savefig(path), plt.close(fig)
    return len(miss), int((s.split == "train").sum())
