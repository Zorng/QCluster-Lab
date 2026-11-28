"""Load WDBC samples and select an unsupervised, reproducible subset."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np
from numpy.typing import NDArray

_BASE_FEATURES = (
    "radius", "texture", "perimeter", "area", "smoothness", "compactness",
    "concavity", "concave_points", "symmetry", "fractal_dimension",
)
FEATURE_NAMES = tuple(f"{stat}_{name}" for stat in ("mean", "se", "worst") for name in _BASE_FEATURES)


@dataclass(frozen=True)
class FeatureData:
    """Label-free samples; rows of X correspond to sample_ids in source order."""

    sample_ids: tuple[str, ...]
    feature_names: tuple[str, ...]
    X: NDArray[np.float64]


@dataclass(frozen=True)
class EvaluationLabels:
    """Reference diagnoses, reserved for evaluation and keyed by original ID."""

    sample_ids: tuple[str, ...]
    diagnosis: tuple[str, ...]

    def for_ids(self, sample_ids: tuple[str, ...]) -> "EvaluationLabels":
        lookup = dict(zip(self.sample_ids, self.diagnosis, strict=True))
        try:
            return EvaluationLabels(tuple(sample_ids), tuple(lookup[i] for i in sample_ids))
        except KeyError as exc:
            raise ValueError(f"Unknown sample ID: {exc.args[0]}") from exc


def load_wdbc(path: str | Path) -> tuple[FeatureData, EvaluationLabels]:
    """Read headerless UCI wdbc.data; reject malformed records and duplicate IDs."""
    ids: list[str] = []
    seen: set[str] = set()
    labels: list[str] = []
    rows: list[list[float]] = []
    with Path(path).open(newline="", encoding="utf-8") as source:
        for line, row in enumerate(csv.reader(source, strict=True), 1):
            if len(row) != 32:
                raise ValueError(f"Row {line}: expected 32 fields, got {len(row)}")
            sample_id, label = row[:2]
            if not sample_id or sample_id != sample_id.strip() or not sample_id.isascii() or not sample_id.isdigit():
                raise ValueError(f"Row {line}: invalid sample ID")
            if sample_id in seen:
                raise ValueError(f"Row {line}: duplicate sample ID {sample_id}")
            if label not in {"B", "M"}:
                raise ValueError(f"Row {line}: invalid diagnosis label")
            try:
                values = [float(value) for value in row[2:]]
            except ValueError as exc:
                raise ValueError(f"Row {line}: missing or nonnumeric feature") from exc
            if not np.isfinite(values).all():
                raise ValueError(f"Row {line}: nonfinite feature")
            ids.append(sample_id)
            seen.add(sample_id)
            labels.append(label)
            rows.append(values)
    if not rows:
        raise ValueError("Dataset is empty")
    sample_ids = tuple(ids)
    return FeatureData(sample_ids, FEATURE_NAMES, np.array(rows, dtype=np.float64)), EvaluationLabels(sample_ids, tuple(labels))


def select_subset(data: FeatureData, n_samples: int, seed: int) -> FeatureData:
    """Sample positions without replacement, restoring source order; never inspect labels."""
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or not 1 <= n_samples <= len(data.sample_ids):
        raise ValueError("n_samples must be an integer between 1 and the dataset size")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    indices = sorted(random.Random(seed).sample(range(len(data.sample_ids)), n_samples))
    return FeatureData(tuple(data.sample_ids[i] for i in indices), data.feature_names, data.X[indices].copy())
