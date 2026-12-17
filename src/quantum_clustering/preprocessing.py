"""Fit and apply label-free scaling with a portable, auditable fit record."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .data import FeatureData


def _validate(data: FeatureData, *, copy: bool = True) -> np.ndarray:
    """Check the feature matrix and IDs. With copy=False, treat the result as read-only."""
    x = np.asarray(data.X)
    if x.ndim != 2 or x.shape != (len(data.sample_ids), len(data.feature_names)) or not x.size:
        raise ValueError("X must be nonempty and match sample IDs and feature names")
    if any(not isinstance(v, str) or not v for v in data.sample_ids) or len(set(data.sample_ids)) != len(data.sample_ids):
        raise ValueError("sample IDs must be unique nonempty strings")
    if any(not isinstance(v, str) or not v for v in data.feature_names) or len(set(data.feature_names)) != len(data.feature_names):
        raise ValueError("feature names must be unique nonempty strings")
    if x.dtype.kind not in 'iuf':
        raise ValueError("features must be numeric values, not strings or objects")
    with np.errstate(over='ignore', invalid='ignore'):
        x = x.astype(np.float64, copy=copy)
    if not np.isfinite(x).all():
        raise ValueError("features must be finite and nonmissing")
    return x


@dataclass(frozen=True)
class FittedScaler:
    """Fit metadata: center and scale correspond to kept features in source order."""
    method: str
    fit_sample_ids: tuple[str, ...]
    feature_names: tuple[str, ...]
    kept_features: tuple[str, ...]
    dropped_features: tuple[str, ...]
    center: tuple[float, ...]
    scale: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {'version': 1, 'method': self.method, 'missing_policy': 'reject',
                'constant_policy': 'drop', 'fit_sample_ids': list(self.fit_sample_ids),
                'feature_names': list(self.feature_names), 'kept_features': list(self.kept_features),
                'dropped_features': list(self.dropped_features), 'center': list(self.center), 'scale': list(self.scale)}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> 'FittedScaler':
        try:
            if value['version'] != 1 or value['missing_policy'] != 'reject' or value['constant_policy'] != 'drop':
                raise ValueError('unsupported preprocessing metadata')
            obj = cls(value['method'], tuple(value['fit_sample_ids']), tuple(value['feature_names']),
                      tuple(value['kept_features']), tuple(value['dropped_features']),
                      tuple(value['center']), tuple(value['scale']))
            obj._check()
            return obj
        except (KeyError, TypeError) as exc:
            raise ValueError('invalid preprocessing metadata') from exc

    def _check(self) -> list[int]:
        if self.method not in ('zscore', 'range'):
            raise ValueError('unsupported scaling method')
        for values in (self.fit_sample_ids, self.feature_names, self.kept_features):
            if not values or any(not isinstance(v, str) or not v for v in values) or len(set(values)) != len(values):
                raise ValueError('invalid fit IDs or feature names')
        kept_names = set(self.kept_features)
        kept_indices = []
        dropped_names = []
        for index, name in enumerate(self.feature_names):
            if name in kept_names:
                kept_indices.append(index)
            else:
                dropped_names.append(name)
        if (tuple(self.feature_names[i] for i in kept_indices) != self.kept_features or
                tuple(dropped_names) != self.dropped_features):
            raise ValueError('invalid kept/dropped feature mapping')
        if len(self.center) != len(self.kept_features) or len(self.scale) != len(self.kept_features):
            raise ValueError('invalid fit parameter lengths')
        try:
            raw_c, raw_s = np.asarray(self.center), np.asarray(self.scale)
            if raw_c.ndim != 1 or raw_s.ndim != 1 or raw_c.dtype.kind not in 'iuf' or raw_s.dtype.kind not in 'iuf':
                raise ValueError('fit parameters must be one-dimensional numeric values')
            c = raw_c.astype(np.float64)
            s = raw_s.astype(np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('invalid fit parameters') from exc
        if not np.isfinite(c).all() or not np.isfinite(s).all() or np.any(s <= 0):
            raise ValueError('fit parameters must be finite with positive scales')
        return kept_indices

    def transform(self, data: FeatureData) -> FeatureData:
        kept_indices = self._check()
        x = _validate(data, copy=False)
        if tuple(data.feature_names) != self.feature_names:
            raise ValueError('feature schema or order differs from fitted schema')
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            result = (x[:, kept_indices] - np.asarray(self.center)) / np.asarray(self.scale)
        if not np.isfinite(result).all():
            raise ValueError('nonfinite transformed values')
        return FeatureData(tuple(data.sample_ids), self.kept_features, result)


def fit_scaler(data: FeatureData, method: str = 'zscore') -> FittedScaler:
    """Fit z-score (population std) or centered range scaling; drop constant columns."""
    x = _validate(data, copy=False)
    if method not in ('zscore', 'range'):
        raise ValueError('method must be zscore or range')
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        center = np.mean(x, axis=0)
        spans = np.max(x, axis=0) - np.min(x, axis=0)
        scales = np.std(x, axis=0, ddof=0) if method == 'zscore' else spans
    if not np.isfinite(center).all() or not np.isfinite(spans).all() or not np.isfinite(scales).all():
        raise ValueError('nonfinite fit statistics')
    keep = spans != 0
    if not keep.any():
        raise ValueError('all features are constant in the fit population')
    if np.any(scales[keep] <= 0):
        raise ValueError('nonconstant feature has unusable scale')
    names = tuple(data.feature_names)
    return FittedScaler(
        method=method,
        fit_sample_ids=tuple(data.sample_ids),
        feature_names=names,
        kept_features=tuple(name for name, keep_column in zip(names, keep) if keep_column),
        dropped_features=tuple(name for name, keep_column in zip(names, keep) if not keep_column),
        center=tuple(center[keep].tolist()),
        scale=tuple(scales[keep].tolist()),
    )
