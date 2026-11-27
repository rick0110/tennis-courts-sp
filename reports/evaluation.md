# Evaluation on test-human

Detector `y11m_1024`, operating confidence 0.607 (maximum F1 on val), matching distance 15 m. Ground truth: {'claude': 150, 'richard': 120} cells per annotator file; unsure points resolved by `adjudication.csv` ({'court': 20, 'not_court': 19}).

N_hat = eligible cells (difference estimator) + seen cells with an OSM tennis feature (detections × courts per detection in stratum A) + other seen cells (court density of strata B–D).

| set | cells | courts | P | R | F1 | weighted P | weighted R | N_hat | 95% CI | eligible + seen OSM + seen other |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 270 | 130 | 0.849 | 0.562 | 0.676 | 0.826 | 0.413 | **793** | [686, 917] | 363 + 337 + 93 |
| claude | 150 | 77 | 0.857 | 0.623 | 0.722 | 0.844 | 0.471 | **756** | [629, 907] | 352 + 311 + 93 |
| richard | 120 | 53 | 0.833 | 0.472 | 0.602 | 0.793 | 0.333 | **855** | [663, 1129] | 378 + 385 + 93 |

## By stratum (all cells, at the operating confidence)

| stratum | cells | weight | courts | detections | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| A | 68 | 1.2 | 101 | 78 | 67 | 11 | 34 |
| B | 100 | 5.2 | 29 | 8 | 6 | 2 | 23 |
| C | 56 | 39.1 | 0 | 0 | 0 | 0 | 0 |
| D | 46 | 188.5 | 0 | 0 | 0 | 0 | 0 |

## Agreement between annotators (shared cells)

`{'cells': 30, 'claude_courts': 20, 'richard_courts': 22, 'matched': 19, 'f1_between_annotators': 0.905}`

## All thresholds (all cells)

| conf | TP | FP | FN | P | R | F1 | detections in the city | N_hat | 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 113 | 174 | 17 | 0.394 | 0.869 | 0.542 | 4102 | 940 | [-69, 1703] |
| 0.1 | 106 | 109 | 24 | 0.493 | 0.815 | 0.614 | 2597 | 644 | [-298, 1315] |
| 0.15 | 103 | 84 | 27 | 0.551 | 0.792 | 0.650 | 1979 | 830 | [371, 1160] |
| 0.2 | 100 | 66 | 30 | 0.602 | 0.769 | 0.676 | 1617 | 805 | [377, 1099] |
| 0.25 | 95 | 52 | 35 | 0.646 | 0.731 | 0.686 | 1395 | 972 | [837, 1099] |
| 0.3 | 91 | 43 | 39 | 0.679 | 0.700 | 0.689 | 1209 | 925 | [795, 1049] |
| 0.35 | 89 | 35 | 41 | 0.718 | 0.685 | 0.701 | 1073 | 893 | [761, 1021] |
| 0.4 | 88 | 33 | 42 | 0.727 | 0.677 | 0.701 | 951 | 836 | [707, 960] |
| 0.45 | 86 | 29 | 44 | 0.748 | 0.662 | 0.702 | 848 | 797 | [665, 923] |
| 0.5 | 83 | 25 | 47 | 0.769 | 0.638 | 0.697 | 772 | 790 | [656, 919] |
| 0.55 | 80 | 17 | 50 | 0.825 | 0.615 | 0.705 | 672 | 803 | [702, 918] |
| 0.6 | 74 | 13 | 56 | 0.851 | 0.569 | 0.682 | 573 | 793 | [688, 910] |
| 0.607 | 73 | 13 | 57 | 0.849 | 0.562 | 0.676 | 563 | 793 | [686, 917] |
| 0.65 | 62 | 12 | 68 | 0.838 | 0.477 | 0.608 | 487 | 795 | [672, 946] |
| 0.7 | 41 | 6 | 89 | 0.872 | 0.315 | 0.463 | 331 | 822 | [655, 1112] |
| 0.75 | 30 | 3 | 100 | 0.909 | 0.231 | 0.368 | 149 | 651 | [497, 953] |
| 0.8 | 2 | 0 | 128 | 1.000 | 0.015 | 0.030 | 9 | 722 | [472, 1252] |
