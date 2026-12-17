"""Fixed-data, finite-shot PCA subspace comparison and portable run export."""
from __future__ import annotations
import hashlib
import json
import platform
import subprocess
import time
import uuid
from pathlib import Path
import numpy as np
import scipy
from .data import load_wdbc, select_features
from .preprocessing import fit_scaler
from .pca import fit_pca
from .full_quantum_pca import fit_measured_subspace
from .run_records import feature_identity


def prepare_full_pca(data, scaling):
    """Fit one scaler and transform the entire unlabeled representation population."""
    started = time.perf_counter()
    scaler = fit_scaler(data, method=scaling)
    scaled = scaler.transform(data)
    return scaled, scaler, time.perf_counter() - started


def fit_full_classical_pca(scaled, k):
    """Return the fitted basis, ordered scores and separate fit/transform timings."""
    started = time.perf_counter()
    fitted = fit_pca(scaled, k)
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    scores = fitted.transform(scaled)
    return fitted, scores, fit_seconds, time.perf_counter() - started


def fit_full_quantum_pca(scaled, k, config, seed):
    """Measure one full-data subspace with the declared sampling settings."""
    return fit_measured_subspace(scaled, k, m=config['phase_bits'], discovery_shots=config['discovery_shots'],
                                 tomography_shots=config['tomography_shots_per_basis'], seed=seed)


def validate_paired_components(scaled, components):
    """Check dimensions shared by classical PCA and measured PCA after scaling."""
    samples, features = scaled.X.shape
    limit = min(samples - 1, features - 1)
    if (not 2 <= features <= 32 or not isinstance(components, (list, tuple)) or not components
            or any(type(k) is not int or not 1 <= k <= limit for k in components)
            or len(set(components)) != len(components)):
        raise ValueError(f'paired PCA needs 2–32 effective features and unique retained counts '
                         f'in 1..{limit}; got {features} effective features and {components}')


def feature_panel_details(scaler, quantum_settings):
    """Describe the fitting columns and the work planned for one measured fit."""
    features = len(scaler.kept_features)
    feature_qubits = (features - 1).bit_length()
    padded = 2**feature_qubits
    settings = 3**feature_qubits
    discovery = quantum_settings['discovery_shots']
    tomography = settings * quantum_settings['tomography_shots_per_basis']
    return {
        'requested_feature_count': len(scaler.feature_names), 'effective_feature_count': features,
        'selected_feature_names': list(scaler.feature_names), 'effective_feature_names': list(scaler.kept_features),
        'dropped_feature_names': list(scaler.dropped_features),
        'covariance_shape': [features, features], 'padded_shape': [padded, padded],
        'feature_register_qubits': feature_qubits, 'phase_estimation_qubits': quantum_settings['phase_bits'],
        'planned_tomography_settings': settings, 'planned_discovery_shots': discovery,
        'planned_tomography_shots': tomography, 'planned_total_shots': discovery + tomography,
    }


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_comparison(config, output):
    """Compare PCA fits. When feature_names are supplied, output must be a new directory."""
    output = Path(output)
    path = Path(config['data_path'])
    started = time.perf_counter()
    data, _labels = load_wdbc(path)
    feature_names = config.get('feature_names')
    selected = select_features(data, feature_names)
    scaled, scaler, _ = prepare_full_pca(selected, config['scaling'])
    validate_paired_components(scaled, config['components'])
    preparation = time.perf_counter() - started
    output.mkdir(parents=True, exist_ok=feature_names is None)
    if feature_names is not None:
        config = {**config, 'feature_names': list(selected.feature_names)}

    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() or None
    status = subprocess.run(['git', 'status', '--porcelain'], capture_output=True, text=True).stdout
    diff = subprocess.run(['git', 'diff', '--binary', 'HEAD'], capture_output=True).stdout
    source_files = ['src/quantum_clustering/full_quantum_pca.py', 'src/quantum_clustering/full_pca_experiment.py']
    code = {
        'git_commit': commit, 'git_dirty': bool(status), 'git_status': status.splitlines(),
        'tracked_diff_sha256': hashlib.sha256(diff).hexdigest(),
        'source_sha256': {file: _sha(file) for file in source_files},
    }
    config_bytes = json.dumps(config, sort_keys=True, separators=(',', ':')).encode()
    runs = []
    result = {
        'study_id': str(uuid.uuid4()), 'configuration': config,
        'configuration_sha256': hashlib.sha256(config_bytes).hexdigest(),
        'memory': {'peak_process_bytes': None, 'reason': 'not measured'},
        'record_format': 'focused PCA comparison, not v1 run record', 'dataset_sha256': _sha(path),
        'code': code, 'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                                  'scipy': scipy.__version__},
        'preparation_seconds': preparation, 'scaler': scaler.to_dict(), 'runs': runs,
    }
    if feature_names is not None:
        result.update(feature_panel=feature_panel_details(scaler, config), fit_input=feature_identity(scaled))

    centered = scaled.X - scaled.X.mean(axis=0)
    covariance = centered.T @ centered / (len(centered) - 1)
    total_variance = np.trace(covariance)
    first, second = np.triu_indices(len(centered), 1)
    summary = {}
    for k in config['components']:
        classical, scores, fit_seconds, transform_seconds = fit_full_classical_pca(scaled, k)
        classical_axes = np.asarray(classical.components).T
        classical_distances = np.linalg.norm(scores.X[first] - scores.X[second], axis=-1)
        classical_variance = float(np.trace(classical_axes.T @ covariance @ classical_axes) / total_variance)
        for seed in config['seeds']:
            measured = fit_full_quantum_pca(scaled, k, config, seed)
            if feature_names is not None:
                resources = measured['resources']
                accepted = sum(measured['diagnostics'].get('accepted_per_basis', {}).values())
                resources.update(tomography_accepted_shots=accepted,
                                 tomography_rejected_shots=resources['tomography_shots'] - accepted)
            row = {
                'run_id': str(uuid.uuid4()), 'k': k, 'seed': seed,
                'classical_fit_seconds': fit_seconds, 'classical_transform_seconds': transform_seconds,
                'classical_pipeline_seconds': preparation + fit_seconds + transform_seconds,
                'quantum_pipeline_seconds': preparation + measured['diagnostics']['elapsed_seconds'],
                'quantum': measured, 'metrics': None,
            }
            if measured['status'] == 'completed':
                measured_axes = np.asarray(measured['axis'])
                measured_scores = np.asarray(measured['scores'])
                cosines = np.linalg.svd(classical_axes.T @ measured_axes, compute_uv=False)
                measured_distances = np.linalg.norm(measured_scores[first] - measured_scores[second], axis=-1)
                row['metrics'] = {
                    'projector_distance': float(np.linalg.norm(classical_axes @ classical_axes.T
                                                               - measured_axes @ measured_axes.T)),
                    'principal_angles_radians': np.arccos(np.clip(cosines, 0, 1)).tolist(),
                    'classical_captured_variance': classical_variance,
                    'quantum_captured_variance': float(np.trace(measured_axes.T @ covariance @ measured_axes)
                                                       / total_variance),
                    'mean_pair_distance_absolute_error': float(np.mean(np.abs(classical_distances - measured_distances))),
                }
            runs.append(row)
    for k in config['components']:
        fits = [row['quantum'] for row in runs if row['k'] == k]
        completed = sum(fit['status'] == 'completed' for fit in fits)
        summary[str(k)] = {'attempted': len(fits), 'completed': completed, 'failed': len(fits) - completed,
                           'reasons': [fit['reason'] for fit in fits if fit['reason']]}
    result['summary'] = summary
    (output / 'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return result


def _orthonormal(axes):
    basis, _ = np.linalg.qr(np.asarray(axes, dtype=float))
    return basis


def captured_variance(scaled, axes):
    """Fraction of the scaled population's total variance inside the span of ``axes`` (d x k)."""
    x = np.asarray(scaled.X, dtype=float)
    centered = x - x.mean(axis=0)
    covariance = centered.T @ centered / (len(x) - 1)
    basis = _orthonormal(axes)
    return float(np.trace(basis.T @ covariance @ basis) / np.trace(covariance))


def compare_subspaces(scaled, classical_axes, quantum_axes):
    """Agreement of two k-dimensional subspaces of the same scaled features (#78).

    Both bases are d x k. The measures depend only on the spans, so they are unchanged by sign flips,
    reordering or any rotation of the axes inside either subspace (measured axes are not ordered
    components): principal angles, the projector distance ||P_c - P_q||_F, and
    ``subspace_agreement`` = mean squared cosine of the principal angles = ||V_c^T V_q||_F^2 / k,
    1 for the same subspace and 0 for orthogonal ones.
    """
    return {**subspace_agreement(classical_axes, quantum_axes),
            "captured_variance": {"classical": captured_variance(scaled, classical_axes),
                                  "quantum": captured_variance(scaled, quantum_axes)}}


def subspace_agreement(first_axes, second_axes):
    """The basis-invariant part of ``compare_subspaces``: principal angles, projector distance and
    mean squared cosine. Needs only the two d x k bases."""
    v, w = _orthonormal(first_axes), _orthonormal(second_axes)
    if v.shape != w.shape:
        raise ValueError(f"subspaces differ in shape: {v.shape} vs {w.shape}")
    cosines = np.clip(np.linalg.svd(v.T @ w, compute_uv=False), 0.0, 1.0)
    return {"components": int(v.shape[1]),
            "subspace_agreement": float(np.mean(cosines ** 2)),
            "principal_angles_radians": np.arccos(cosines).tolist(),
            "projector_distance": float(np.linalg.norm(v @ v.T - w @ w.T))}


def fit_axes(fit):
    """The d x k basis of a fit record from ``fit_full_representation`` (classical rows or measured axis)."""
    data = fit.get("fit") or {}
    if fit.get("branch") == "classical" and data.get("components") is not None:
        return np.asarray(data["components"], dtype=float).T
    if data.get("axis") is not None:
        return np.asarray(data["axis"], dtype=float)
    return None
