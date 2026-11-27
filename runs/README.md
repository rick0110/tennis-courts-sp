# Training runs

`y11s_1024/` and `y11m_1024/` are the two detectors defined in `configs/config.yaml` (`experiments`), trained on
`data/datasets/yolo640` with early stopping on val. Each folder holds the Ultralytics logs (`results.csv`, `args.yaml`,
curves, confusion matrices, validation batches) and `test_metrics.json`, the single evaluation on the test split.
`summary.csv` lists the best val epoch, val fitness and test metrics of both; the run with the higher val fitness is
copied to `models/court_detector.pt`. `stratifier_yolo11n_cpu/` is the training log of `models/stratifier_yolo11n.pt`,
the small detector that defined test-human strata B–D. Weights other than the selected model are not in git.
