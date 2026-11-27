# Outdoor tennis courts in São Paulo

This project estimates the number of outdoor (uncovered) tennis courts in the municipality of São Paulo from
satellite imagery. The estimate is **793 courts, with a 95% interval of 686 to 917**, and it stays between 790 and 836
for every detector threshold between 0.4 and 0.7. The method and results are described in
[`docs/paper/paper.pdf`](docs/paper/paper.pdf) (in Portuguese: [`docs/paper/paper_pt.pdf`](docs/paper/paper_pt.pdf)); `reports/evaluation.md` holds all numbers, and
`reports/courts_map.html` shows the detected courts over the imagery.

<p align="center"><img src="imgs/mapa_linkedin_en.png" alt="Density of outdoor tennis courts in São Paulo" width="540"></p>

## Overview

The imagery is Esri World Imagery at zoom 18 (≈0.55 m/px). The city is covered by 20,366 overlapping chips of 640 px.

A YOLO11m oriented-bounding-box detector, pre-trained on DOTA, is fine-tuned on weak labels from OpenStreetMap:
- every OSM polygon with the size and shape of a single court becomes a 34×17 m rotated box;
- multi-court outlines and points become regions without crops;
- OSM football, futsal, basketball and multi-sport pitches and pools supply hard negatives.

Train, validation and test are separated by 3 km blocks. The model and its operating confidence (0.61, maximum F1)
are chosen on validation. On the OSM test split the detector reaches precision 0.91, recall 0.75 and mAP50 0.82.

Detections alone do not give the count, because the detector misses courts and produces false alarms. The count comes
from 270 cells of 280×280 m, never seen in training, in which every outdoor court was annotated:
- the cells were drawn by two-phase stratified sampling, so each carries a known weight;
- they form two annotation sets with different annotators: 150 cells labelled by the Claude vision-language model and 120 by Richard, with 30 cells labelled by both.

The city's cells are split into three groups, and each is estimated from the part of the sample that represents it:
- cells away from training areas: a difference estimator (detections plus the weighted balance of misses and false alarms), 363 courts;
- training areas with OSM tennis features: detections times the courts per detection measured in similar unseen cells, 337 courts;
- other training areas: the court density of the sample, 93 courts.

On the annotated cells the detector has precision 0.85 and recall 0.56; most of its misses are courts that OSM does not record.

## Architecture

The pipeline has seven stages, one script each. Every stage reads only what earlier stages wrote, all settings live
in `configs/config.yaml`, and only the first stage uses the network. The library code is in `src/courts/`.

| stage | script | writes |
|---|---|---|
| 01 download | `scripts/01_download.py` | `data/raw/` (boundary, OSM snapshots, SHA-256 manifests), `data/tiles/` |
| 02 prepare | `scripts/02_prepare.py` | `data/interim/`: chip grid, cleaned and classified OSM courts |
| 03 dataset | `scripts/03_build_dataset.py` | `data/datasets/`: spatial split and YOLO-OBB dataset |
| 04 test-human | `scripts/04_human_test.py` | `data/human_test/`: the sampled cells and their images |
| 05 train, select | `scripts/05_train.py` | `runs/`, `models/court_detector.pt`, `models/selected.yaml` |
| 06 inference | `scripts/06_infer_city.py` | `data/output/detections_raw.parquet` |
| 07 evaluation | `scripts/07_evaluate.py` | `reports/`, `data/output/courts.geojson` |

`scripts/08_paper.py` regenerates the paper's figures, the numbers it quotes and the PDFs in English and Portuguese. `docs/DATA.md` describes
every file: its format, who writes it and who reads it.

## How to run

The project needs Linux, [uv](https://docs.astral.sh/uv/) and about 3 GB of disk. Training needs a GPU; the other stages also run on CPU.

```bash
make setup         # locked environment (Python 3.12, PyTorch, Ultralytics 8.4)
make download      # snapshots and 85,803 imagery tiles (~1.7 GB, about an hour)
make verify        # checks every downloaded file against its SHA-256
make prepare dataset human_test
make train select  # two detectors, about 2 h on one RTX A4500
make infer         # about 7 min on GPU
make evaluate      # about 1 min
make paper         # needs pdflatex
```

`make reproduce` runs verification, stages 02–04, inference and evaluation with the shipped model.
`make all` runs everything, training included.

The test-human sample is stored in `data/human_test/cells.csv` and is reused, not drawn again. Stages 02–04 are
deterministic.

## Demo guide

Open `reports/evaluation.md` for the count, its interval, precision and recall per annotator file and per stratum,
and the results at every threshold. Its figures are in `reports/figures/`.

Open `reports/courts_map.html` in a browser to see the detected courts over the imagery, with confidence and size on hover.

Running `uv run python scripts/07_evaluate.py` recomputes everything from the detections and the annotations in under a minute.

The annotations are in `data/human_test/annotations/`, one JSON-lines file per annotator, plus `adjudication.csv` with the second look at unsure points:
- `claude.jsonl` is the first annotation set, 150 cells (groups claude and shared), labelled by the Claude vision-language model;
- `richard.jsonl` is the second annotation set, 120 cells (group richard), labelled by Richard, plus his labels of the 30 cells labelled by both.

Training logs, curves and test metrics of both detectors are in `runs/`.

## Limitations

The interval is driven by courts that OSM does not record. They are rare and scattered, the detector finds few of
them, and in the emptiest stratum one sampled cell stands for 188 cells; more annotated cells there would narrow it.

The sampling frame (11,464 cells) is slightly smaller than the area untouched by the final training crops (12,334
cells). This affects the estimate at low thresholds and little at the operating one.

Esri World Imagery mixes capture dates, and the 8 OSM tennis relations are not used, because the query returns no members.
