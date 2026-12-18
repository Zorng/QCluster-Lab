"""Classical PCA fitted on label-free features using centered NumPy SVD."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import warnings

import numpy as np
from .data import FeatureData
from .preprocessing import _validate

_DEGENERACY_RTOL = 1e-10


@dataclass(frozen=True)
class FittedPCA:
    fit_sample_ids: tuple[str, ...]
    feature_names: tuple[str, ...]
    mean: tuple[float, ...]
    components: tuple[tuple[float, ...], ...]  # k rows, original feature order
    singular_values: tuple[float, ...]  # complete economy-SVD spectrum
    eigenvalues: tuple[float, ...]
    explained_variance_ratio: tuple[float, ...]
    total_variance: float
    numerical_rank: int
    rank_tolerance: float
    boundary_ambiguous: bool

    @property
    def n_components(self) -> int:
        return len(self.components)

    def to_dict(self) -> dict[str, Any]:
        return {'version': 1, 'method': 'centered_svd', 'variance_ddof': 1,
                'fit_sample_ids': list(self.fit_sample_ids), 'feature_names': list(self.feature_names),
                'mean': list(self.mean), 'components': [list(row) for row in self.components],
                'singular_values': list(self.singular_values), 'eigenvalues': list(self.eigenvalues),
                'explained_variance_ratio': list(self.explained_variance_ratio),
                'total_variance': self.total_variance, 'numerical_rank': self.numerical_rank,
                'rank_tolerance': self.rank_tolerance, 'n_components': self.n_components,
                'boundary_ambiguous': self.boundary_ambiguous, 'boundary_rtol': _DEGENERACY_RTOL}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'FittedPCA':
        try:
            if data['version'] != 1 or data['method'] != 'centered_svd' or data['variance_ddof'] != 1 or data['boundary_rtol'] != _DEGENERACY_RTOL:
                raise ValueError('unsupported PCA metadata')
            obj = cls(tuple(data['fit_sample_ids']), tuple(data['feature_names']), tuple(data['mean']),
                      tuple(tuple(row) for row in data['components']), tuple(data['singular_values']),
                      tuple(data['eigenvalues']), tuple(data['explained_variance_ratio']),
                      data['total_variance'], data['numerical_rank'], data['rank_tolerance'], data['boundary_ambiguous'])
            if type(data['n_components']) is not int or data['n_components'] != obj.n_components:
                raise ValueError('invalid component count')
            obj._check()
            return obj
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError('invalid PCA metadata') from exc

    def _check(self) -> tuple[np.ndarray, np.ndarray]:
        n, d, k = len(self.fit_sample_ids), len(self.feature_names), self.n_components
        for seq in (self.fit_sample_ids, self.feature_names):
            if any(not isinstance(v, str) or not v for v in seq) or len(set(seq)) != len(seq):
                raise ValueError('invalid fit IDs or feature names')
        if n < 2 or d < 1 or not 1 <= k <= min(n - 1, d) or type(self.numerical_rank) is not int or not k <= self.numerical_rank <= min(n - 1, d):
            raise ValueError('invalid PCA dimensions or rank')
        def numeric(value, shape):
            a = np.asarray(value)
            if a.shape != shape or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
                raise ValueError('invalid PCA numerical metadata')
            return a

        m = min(n, d)
        mean = numeric(self.mean, (d,))
        components = numeric(self.components, (k, d))
        comp = components.astype(float, copy=False)
        singular = numeric(self.singular_values, (m,)).astype(float, copy=False)
        eigen = numeric(self.eigenvalues, (m,)).astype(float, copy=False)
        ratio = numeric(self.explained_variance_ratio, (m,)).astype(float, copy=False)
        total = numeric(self.total_variance, ()).astype(float, copy=False)
        tolerance = numeric(self.rank_tolerance, ()).astype(float, copy=False)
        if (total <= 0 or tolerance < 0 or np.any(singular < 0) or np.any(singular[:-1] < singular[1:]) or
            np.any(eigen < 0) or not np.allclose(comp @ comp.T, np.eye(k), rtol=1e-8, atol=1e-8) or
            not np.allclose(eigen, singular**2 / (n-1), rtol=1e-8, atol=0) or
            not np.isclose(total, eigen.sum(), rtol=1e-8, atol=0) or
            not np.allclose(ratio, eigen / total, rtol=1e-8, atol=0) or
            int(np.count_nonzero(singular > tolerance)) != self.numerical_rank):
            raise ValueError('inconsistent PCA metadata')
        ambiguous = bool(k < m and np.isclose(singular[k-1], singular[k], rtol=_DEGENERACY_RTOL, atol=float(tolerance)))
        if type(self.boundary_ambiguous) is not bool or self.boundary_ambiguous != ambiguous:
            raise ValueError('inconsistent PCA boundary ambiguity')
        return mean, components

    def transform(self, data: FeatureData) -> FeatureData:
        mean, components = self._check()
        x = _validate(data, copy=False)
        if tuple(data.feature_names) != self.feature_names:
            raise ValueError('feature schema or order differs from PCA fit')
        with np.errstate(over='ignore', invalid='ignore'):
            scores = (x - mean) @ components.T
        if not np.isfinite(scores).all():
            raise ValueError('nonfinite PCA scores')
        return FeatureData(tuple(data.sample_ids), tuple(f'PC{i+1}' for i in range(self.n_components)), scores)


def fit_pca(data: FeatureData, n_components: int) -> FittedPCA:
    x = _validate(data, copy=False)
    n, d = x.shape
    if n < 2:
        raise ValueError('PCA requires at least two samples')
    if type(n_components) is not int or not 1 <= n_components <= min(n - 1, d):
        raise ValueError('n_components must be an integer between 1 and min(n-1, d)')
    with np.errstate(over='ignore', invalid='ignore'):
        mean = x.mean(axis=0)
        centered = x - mean
    if not np.isfinite(centered).all() or not np.isfinite(mean).all():
        raise ValueError('nonfinite centered data')
    try:
        _, singular, vh = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError('PCA SVD did not converge') from exc
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        # Squared singular values of the centered data give the covariance spectrum.
        eigen = singular**2 / (n - 1)
        total = eigen.sum()
        tolerance = singular[0] * max(n, d) * np.finfo(np.float64).eps
    if not np.isfinite(singular).all() or not np.isfinite(total) or total <= 0 or not np.isfinite(tolerance):
        raise ValueError('zero or nonfinite total variance')
    rank = int(np.count_nonzero(singular > tolerance))
    if n_components > rank:
        raise ValueError('n_components exceeds numerical rank')
    ambiguous = bool(n_components < len(singular) and np.isclose(
        singular[n_components - 1], singular[n_components], rtol=_DEGENERACY_RTOL, atol=tolerance,
    ))
    if ambiguous:
        warnings.warn('PCA retained boundary intersects a degenerate or unresolved eigenspace', UserWarning, stacklevel=2)
    return FittedPCA(
        fit_sample_ids=tuple(data.sample_ids),
        feature_names=tuple(data.feature_names),
        mean=tuple(mean.tolist()),
        components=tuple(tuple(row) for row in vh[:n_components].tolist()),
        singular_values=tuple(singular.tolist()),
        eigenvalues=tuple(eigen.tolist()),
        explained_variance_ratio=tuple((eigen / total).tolist()),
        total_variance=float(total),
        numerical_rank=rank,
        rank_tolerance=float(tolerance),
        boundary_ambiguous=ambiguous,
    )
