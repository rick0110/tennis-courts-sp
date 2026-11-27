# Outdoor tennis courts in São Paulo. Every setting lives in configs/config.yaml.
.PHONY: setup download verify prepare dataset human_test train select infer evaluate paper reproduce all

PY = uv run python

setup:      ## install the locked environment
	uv sync
download:   ## 01  boundary, OSM snapshots, imagery tiles -> data/raw, data/tiles (the only online stage)
	$(PY) scripts/01_download.py
verify:     ##     re-hash every downloaded file against the manifests
	$(PY) scripts/01_download.py --verify
prepare:    ## 02  chip grid + cleaned OSM courts -> data/interim
	$(PY) scripts/02_prepare.py
dataset:    ## 03  spatial split + YOLO-OBB dataset -> data/datasets
	$(PY) scripts/03_build_dataset.py
human_test: ## 04  test-human cells (frozen) and their images -> data/human_test
	$(PY) scripts/04_human_test.py
train:      ## 05  train the detectors (GPU)
	$(PY) scripts/05_train.py --exp y11s_1024 y11m_1024
select:     ## 05  choose the detector and its confidence on val -> models/
	$(PY) scripts/05_train.py --select
infer:      ## 06  run the detector over the city -> data/output/detections_raw.parquet
	$(PY) scripts/06_infer_city.py
evaluate:   ## 07  benchmark on test-human + count -> reports/, data/output/courts.geojson
	$(PY) scripts/07_evaluate.py
paper:      ##     figures, numbers and PDF -> docs/paper/
	$(PY) scripts/08_paper.py

reproduce: verify prepare dataset human_test infer evaluate   # with the shipped model, no training
all: download prepare dataset human_test train select infer evaluate paper
