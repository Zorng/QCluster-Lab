"""Matched two-feature classical/quantum PCA comparison; no graph or clustering."""
from __future__ import annotations

from time import perf_counter
import numpy as np

from .data import FeatureData
from .interfaces import validate_representation
from .pca import fit_pca
from .preprocessing import FittedScaler, fit_scaler
from .quantum_pca import fit_quantum_pca


def compare_axes(data: FeatureData, classical, quantum) -> dict:
    """Evaluate measured axis against the classical fit without sign dependence."""
    return _compare_axes(validate_representation(data), classical, quantum)


def _compare_axes(data, classical, quantum, scores=None):
    if data.X.shape[1] != 2 or classical.n_components != 1:
        raise ValueError('comparison requires exactly two features and one classical component')
    if tuple(data.sample_ids) != tuple(classical.fit_sample_ids) or tuple(data.sample_ids) != tuple(quantum.fit['fit_sample_ids']):
        raise ValueError('comparison requires the same ordered fit sample IDs')
    if tuple(data.feature_names) != tuple(classical.feature_names) or tuple(data.feature_names) != tuple(quantum.fit['feature_names']):
        raise ValueError('comparison requires the same ordered feature schema')
    if quantum.status != 'completed':
        return {'status': 'failed', 'reason': quantum.reason}
    if classical.boundary_ambiguous:
        return {'status': 'unresolved', 'reason': 'classical leading subspace is not unique'}
    classical_axis = np.asarray(classical.components[0])
    measured_axis = np.asarray(quantum.fit['axis'])
    cosine = float(np.clip(abs(np.dot(classical_axis, measured_axis)), 0, 1))
    if scores is None:
        scores = classical.transform(data), quantum.transform(data)
    classical_scores, measured_scores = scores
    pc = classical_scores.X[:, 0]
    pq = measured_scores.X[:, 0]
    centered = data.X - data.X.mean(axis=0)
    covariance = centered.T @ centered / (len(data.sample_ids)-1)
    first, second = np.triu_indices(len(data.sample_ids), k=1)
    classical_distances = np.abs(pc[first] - pc[second])
    measured_distances = np.abs(pq[first] - pq[second])
    captured = float(measured_axis @ covariance @ measured_axis / np.trace(covariance))
    optimal = float(classical.explained_variance_ratio[0])
    return {'status': 'completed', 'reason': None,
            'projector_distance': float(np.linalg.norm(np.outer(classical_axis, classical_axis)
                                                       - np.outer(measured_axis, measured_axis))),
            'principal_angle_radians': float(np.arccos(cosine)),
            'eigenvalue_absolute_error': float(abs(quantum.fit['eigenvalue_estimates'][0] - classical.eigenvalues[0])),
            'pair_distance_mean_absolute_error': float(np.abs(classical_distances - measured_distances).mean()),
            'quantum_captured_variance_ratio': captured, 'classical_optimal_variance_ratio': optimal,
            'captured_variance_gap': optimal - captured}


def summarize(rows: list[dict]) -> dict:
    fields = ('projector_distance','principal_angle_radians','eigenvalue_absolute_error',
              'pair_distance_mean_absolute_error','quantum_captured_variance_ratio',
              'classical_optimal_variance_ratio','captured_variance_gap')
    good = [r for r in rows if r['status'] == 'completed']
    result = {'attempts': len(rows), 'successes': len(good), 'failures': sum(r['status']=='failed' for r in rows),
              'unresolved': sum(r['status']=='unresolved' for r in rows), 'metrics': {}}
    for field in fields:
        vals = np.asarray([r[field] for r in good], dtype=float)
        result['metrics'][field] = {'count': len(vals), 'mean': float(vals.mean()) if len(vals) else None,
                                    'std_ddof0': float(vals.std(ddof=0)) if len(vals) else None}
    return result


def compare_pca(data: FeatureData, *, scaling: str, seeds: list[int], m: int = 8,
                shots_per_setting: int = 8192) -> dict:
    """Fit shared preprocessing once and both PCA methods on identical two-feature rows."""
    result, _, _ = _compare_pca(data, scaling=scaling, seeds=seeds, m=m,
                                shots_per_setting=shots_per_setting)
    return result


def _compare_pca(data: FeatureData, *, scaling: str, seeds: list[int], m: int,
                 shots_per_setting: int) -> tuple[dict, FeatureData, FittedScaler]:
    if not seeds or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError('seeds must be nonempty nonnegative integers')
    raw = validate_representation(data)
    if raw.X.shape[1] != 2 or len(raw.sample_ids) < 2:
        raise ValueError('comparison requires at least two rows and exactly two features')
    start = perf_counter()
    scaler = fit_scaler(raw, scaling)
    scaled = scaler.transform(raw)
    preparation_seconds = perf_counter() - start
    if scaled.X.shape[1] != 2:
        raise ValueError('both selected features must survive scaling')
    start = perf_counter()
    classical = fit_pca(scaled, 1)
    classical_fit_seconds = perf_counter() - start
    start = perf_counter()
    classical_scores = classical.transform(scaled)
    classical_transform_seconds = perf_counter() - start
    rows = []
    runs = []
    for seed in seeds:
        quantum = fit_quantum_pca(scaled, m=m, shots_per_setting=shots_per_setting, seed=seed)
        transform_seconds = None
        score_output = None
        scores = None
        if quantum.status == 'completed':
            start = perf_counter()
            projected = quantum.transform(scaled)
            transform_seconds = perf_counter() - start
            score_output = {'sample_ids': list(projected.sample_ids), 'feature_names': list(projected.feature_names), 'values': projected.X[:, 0].tolist()}
            scores = classical_scores, projected
        metric = _compare_axes(scaled, classical, quantum, scores)
        row = {'seed': seed, **metric, 'shots': quantum.resources['shots'],
               'circuit_executions': quantum.resources['circuit_executions'],
               'quantum_fit_seconds': quantum.timing['total_seconds'], 'quantum_transform_seconds': transform_seconds,
               'quantum_pipeline_seconds': preparation_seconds + quantum.timing['total_seconds'] + transform_seconds if transform_seconds is not None else None,
               'scores': score_output}
        rows.append(row)
        runs.append(quantum.to_dict())
    result = {'sample_ids': list(raw.sample_ids), 'feature_names': list(raw.feature_names),
            'scaler': scaler.to_dict(), 'classical_fit': classical.to_dict(),
            'classical_scores': {'sample_ids': list(classical_scores.sample_ids), 'feature_names': list(classical_scores.feature_names), 'values': classical_scores.X[:, 0].tolist()},
            'timing': {'shared_scaler_fit_transform_seconds': preparation_seconds,
                       'classical_fit_seconds': classical_fit_seconds, 'classical_transform_seconds': classical_transform_seconds,
                       'classical_pipeline_seconds': preparation_seconds + classical_fit_seconds + classical_transform_seconds,
                       'boundary': 'scaler fit and transform plus PCA fit and transform; excludes loading, selection, metrics, export'},
            'runs': runs, 'rows': rows, 'summary': summarize(rows),
            'execution_note': 'Quantum time is ideal classical statevector simulation, including classical operator construction; no hardware or graph execution.'}
    return result, scaled, scaler
