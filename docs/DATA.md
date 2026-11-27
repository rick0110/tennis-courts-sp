# Data reference

The data flows in one direction: `raw → interim → datasets → human_test → output → reports`.
Every file has exactly one producer, and only stage 01 touches the network.

- Every geometry is stored in **lon/lat WGS84 (EPSG:4326)**.
- Distances and areas are computed in **EPSG:31983** (SIRGAS 2000 / UTM 23S).
- Image positions are **global Web-Mercator pixels at zoom 18**. Pixel (X, Y) lies in tile (X // 256, Y // 256) at offset (X % 256, Y % 256). The resolution is ≈ 0.547 m/px in São Paulo.

## 1. External sources (stage 01, `scripts/01_download.py`)

| source | request |
|---|---|
| IBGE malhas API | `servicodados.ibge.gov.br/api/v3/malhas/municipios/3550308?formato=application/vnd.geo+json&qualidade=maxima` |
| OSM Overpass (tennis) | `nwr["sport"~"tennis"](bbox); out geom tags;` (three mirrors, tried in order) |
| OSM Overpass (hard negatives) | `way["leisure"="pitch"]["sport"!~"tennis"](bbox); way["leisure"="swimming_pool"](bbox); out center tags;` |
| Esri World Imagery | `server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}` |

The bbox is south −24.01, west −46.83, north −23.35, east −46.36.
The tiles fetched are every zoom-18 tile that intersects the city boundary buffered by 400 m (`download.tile_margin_m`), which covers every chip and every training crop.

## 2. Files

| path | producer | format | content | consumers |
|---|---|---|---|---|
| `data/raw/boundary_ibge_3550308.geojson` | 01 | GeoJSON FeatureCollection, 1 polygon | city boundary (1,157 vertices) | 02, 03, 06, 07 |
| `data/raw/osm_tennis.json` | 01 | Overpass JSON: `{osm3s:{timestamp}, elements:[{type, id, geometry:[{lat,lon}], tags}]}` | 876 elements: 847 ways, 21 nodes, 8 relations (no members, so they are dropped) | 02 |
| `data/raw/osm_hardneg.json` | 01 | Overpass JSON, elements with `center:{lat,lon}` and tags | 12,682 pitches and pools | 03 |
| `data/raw/tiles_manifest.csv.gz` | 01 | CSV `x,y,sha256` | one row per tile (85,803) | `01 --verify` |
| `data/raw/MANIFEST.json` | 01 | `{files: {name: {source, downloaded_utc, bytes, sha256}}}` | provenance of every raw file | `01 --verify` |
| `data/tiles/18/{x}/{y}.jpg` | 01 | JPEG RGB 256×256 | imagery (not in git) | 03, 04, 06 via `TileStore.window()` |
| `data/interim/chips.parquet` | 02 | Parquet: `chip_id, px, py, lon0, lat0, lon1, lat1` | 20,366 chips of 640 px every 512 px touching the city; (px, py) = top-left global pixel | 03, 04, 06 |
| `data/interim/osm_courts.geojson` | 02 | GeoJSON: `osm_id, leisure, sport, surface, covered, indoor, roofed, area_m2, long_m, short_m, kind` | 670 OSM tennis features. kind = single (599) / multi / small / point; roofed = covered or indoor | 03, 04 |
| `data/datasets/courts_split.geojson` | 03 | GeoJSON: `osm_id, block, split` | each outdoor single court with its 3 km block and split (384 / 82 / 133) | paper, audit |
| `data/datasets/yolo640/{train,val,test}/images/*.jpg` | 03 | JPEG 640×640 | 2,158 / 239 / 285 crops (`pos_*`, `hneg_*`, `neg_*`); not in git | 05 |
| `data/datasets/yolo640/{split}/labels/*.txt` | 03 | YOLO-OBB: `0 x1 y1 x2 y2 x3 y3 x4 y4` (corners normalised 0–1) | canonical 34×17 m boxes; an empty file = negative | 05 |
| `data/datasets/yolo640/crops.csv` | 03 | CSV: `stem, split, ox, oy, size` | global position of every crop | 04 (proves test-human cells are unseen) |
| `data/human_test/cells.csv` | 04 (frozen) | CSV: `chip_id, px, py, lon, lat, cell_id, osm, det_max, stratum, group, weight` | the 270 test-human cells (512 px from (px, py)) | 07 |
| `data/human_test/design.json` | 04 (frozen) | JSON | eligible cells, estimated population per stratum, sample sizes | 07 |
| `data/human_test/phase1_scores.csv` | 04 (frozen) | CSV: `cell_id, det_max` | stratifier score of the 3,000 phase-1 cells | 04 (only when re-sampling) |
| `data/human_test/images/<cell_id>.jpg` | 04 | JPEG 640×640 | the cell plus 64 px of dimmed context, with a white frame | annotation, figures |
| `data/human_test/annotations/<annotator>.jsonl` | annotators | one line per cell: `{"cell_id", "points": [[x, y, sure]]}`, cell pixels 0–512, sure ∈ {1, 0} | ground truth | 07 |
| `data/human_test/annotations/adjudication.csv` | second look (zoomed, blind) | CSV: `cell_id, annotator, x, y, decision, note`; decision ∈ court / not_court / unknown | resolves unsure points without editing the annotation files | 07 |
| `models/court_detector.pt`, `models/selected.yaml` | 05 `--select` | Ultralytics weights; YAML `{run, imgsz, conf, val_fitness, test}` | the final detector and its operating confidence | 06, 07 |
| `data/output/detections_raw.parquet` | 06 | Parquet: `chip_id, conf, poly` (8 floats: corners in global px) | every box with conf ≥ 0.05, before de-duplication | 07 |
| `data/output/detections_dedup.parquet` | 07 | GeoParquet: `conf, gx, gy, long_m, short_m, seen, osm_cell, geometry` | after rotated NMS, size filter and boundary filter | figures |
| `data/output/courts.geojson` | 07 | GeoJSON, same columns | **final map**: detections with conf ≥ τ | users |
| `reports/evaluation.{md,json}`, `benchmark_*.csv`, `count_*.csv`, `by_stratum.csv` | 07 | Markdown / JSON / CSV | P / R / F1 and N̂ with CI per threshold and annotator file | paper |
| `reports/figures/*.png`, `reports/courts_map.html` | 07 | PNG; Leaflet HTML | plots and interactive map | paper, demo |

## 3. Seeds

| seed | value | where |
|---|---|---|
| Choice of test blocks | 42 | `splits.seed` |
| Choice of val blocks | 43 | `seed + 1` |
| Crop jitter, pool shuffle and negatives | 42 | `default_rng(splits.seed)` |
| Test-human sampling | 2026 | `human_test.seed` |
| Training | 42 | `train.seed` |
| Bootstrap | 0 | `evaluate.seed` |
