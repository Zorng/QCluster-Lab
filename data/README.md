# WDBC dataset and handoff

## Source and preparation

The Wisconsin Diagnostic Breast Cancer (WDBC) dataset is published by the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), DOI [10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). UCI credits William H. Wolberg, W. Nick Street, and Olvi L. Mangasarian; the dataset was donated in 1995. Features describe cell nuclei measured from images of breast-mass fine-needle aspirates. This project uses the data for research, not diagnosis.

Download the original, headerless [wdbc.data](https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data) to the ignored `data/raw/` directory using the command in the root README. The accompanying [UCI field descriptions](https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.names) define the schema. On 2026-11-28, the downloaded file's SHA-256 was `d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a`. Check the checksum before comparing runs; record any differing file identity rather than silently treating it as the same dataset.

The first field is the original sample ID, retained as a string. The second is diagnosis: `B` (benign) or `M` (malignant), reserved for evaluation. Neither ID nor diagnosis is a feature. The remaining 30 fields are numeric, in three consecutive blocks: mean, standard error (`se`), and worst. Each block follows this order: radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension. UCI defines worst as the mean of the three largest measurements for each feature. `FEATURE_NAMES` in the loader records these in source order (for example, `mean_radius`, `se_radius`, `worst_radius`).

## Observed inspection and validation

For the file with the checksum above, the loader inspected 569 rows and 30 features, with 569 unique IDs, no duplicate IDs, no duplicate 30-feature rows, no missing or nonfinite features, and no zero-variance feature columns. Evaluation labels were 357 `B` and 212 `M`. These counts describe this file, not an experiment. The loader rejects empty, malformed, nonnumeric, nonfinite, invalid-label, and duplicate-ID records. It retains duplicate feature rows because distinct samples can have the same measurements. It neither imputes nor scales data; failures require an explicit later data policy.

## Proposed downstream handoff

`load_wdbc(path)` returns two separate objects. `FeatureData` contains `sample_ids` as an ordered tuple of original ID strings, `feature_names` as an ordered 30-name tuple, and `X` as a NumPy `float64` array of shape `(n_samples, 30)`. `EvaluationLabels` holds the corresponding IDs and `B`/`M` strings separately. `select_subset(features, n_samples, seed)` samples source-row positions uniformly without replacement using Python's seeded `random.Random`, then restores source order. It reads no labels; the selected IDs can subsequently align labels using `labels.for_ids(selected.sample_ids)` for evaluation only.

The subset array is an independent copy; consumers should copy mutable arrays before modifying a shared object. Labels must never be passed to preprocessing, graph construction, QAOA, or unsupervised selection. Record input checksum, sample IDs, seed, source order, Python and dependency versions for reproducibility; a seed by itself is not a substitute for the selected IDs. This handoff is a proposed interface for downstream review, not a claim that other components already consume it.
