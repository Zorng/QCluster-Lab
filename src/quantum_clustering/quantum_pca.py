"""Two-feature QPE and postselected tomography on an ideal Qiskit simulator.

The target is a balanced classical mixture, not a classically obtained eigenvector.
The operator is constructed classically; this is not density-matrix exponentiation.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
import json
import math
import platform

import numpy as np
import scipy
from scipy.linalg import expm
from qiskit import QuantumCircuit, transpile, __version__ as qiskit_version
from qiskit.circuit.library import QFTGate, UnitaryGate
from qiskit.quantum_info import Statevector

from .data import FeatureData
from .interfaces import validate_representation


@dataclass(frozen=True)
class QuantumPCAResult:
    status: str
    reason: str | None
    fit: dict
    diagnostics: dict
    resources: dict
    timing: dict

    def transform(self, data: FeatureData) -> FeatureData:
        if self.status != 'completed':
            raise ValueError('no measured component available: ' + str(self.reason))
        validated = validate_representation(data)
        if list(validated.feature_names) != self.fit['feature_names']:
            raise ValueError('feature schema or order differs from fit')
        with np.errstate(over='ignore', invalid='ignore'):
            scores = (validated.X - np.asarray(self.fit['mean'])) @ np.asarray(self.fit['axis'])
        if not np.isfinite(scores).all():
            raise ValueError('nonfinite scores')
        return FeatureData(validated.sample_ids, ('PC1',), scores.reshape(-1, 1))

    @classmethod
    def from_dict(cls, value: dict) -> 'QuantumPCAResult':
        try:
            value = json.loads(json.dumps(value, allow_nan=False))
            result = cls(value['status'], value['reason'], value['fit'], value['diagnostics'], value['resources'], value['timing'])
            if result.status not in ('completed', 'failed') or (result.status == 'failed' and not result.reason):
                raise ValueError('invalid status')
            if result.status == 'failed' and result.fit.get('axis') is not None:
                raise ValueError('failed fit must not contain an axis')
            ids = result.fit['fit_sample_ids']
            if not isinstance(ids, list) or not ids or any(not isinstance(i,str) or not i for i in ids) or len(set(ids)) != len(ids):
                raise ValueError('invalid fit IDs')
            if result.status == 'completed':
                names = result.fit['feature_names']; mean = np.asarray(result.fit['mean']); axis = np.asarray(result.fit['axis'])
                if (len(names) != 2 or len(set(names)) != 2 or any(not isinstance(n, str) or not n for n in names) or
                    mean.shape != (2,) or axis.shape != (2,) or mean.dtype.kind not in 'iuf' or axis.dtype.kind not in 'iuf' or
                    not np.isfinite(mean).all() or not np.isfinite(axis).all() or not np.isclose(np.linalg.norm(axis), 1.0)):
                    raise ValueError('invalid measured axis or feature schema')
            return result
        except (KeyError, TypeError) as exc:
            raise ValueError('invalid quantum PCA record') from exc

    def to_dict(self) -> dict:
        return json.loads(json.dumps({'status': self.status, 'reason': self.reason, 'fit': self.fit,
                'diagnostics': self.diagnostics, 'resources': self.resources, 'timing': self.timing}, allow_nan=False))


def build_circuit(rho: np.ndarray, m: int, initial: int, basis: str) -> QuantumCircuit:
    """Phase qubits 0..m-1 are little-endian; target is qubit m."""
    circuit = QuantumCircuit(m + 1)
    if initial:
        circuit.x(m)
    circuit.h(range(m))
    for j in range(m):
        power = expm(1j * np.pi * (2**j) * rho)
        circuit.append(UnitaryGate(power).control(1), [j, m])
    circuit.append(QFTGate(m).inverse(), list(range(m)))
    if basis == 'Y':
        circuit.sdg(m)
    if basis in ('X', 'Y'):
        circuit.h(m)
    elif basis not in ('Z', 'phase'):
        raise ValueError('unknown measurement basis')
    return circuit


def _window(q, bins): return [(q - 1) % bins, q, (q + 1) % bins]


def _peaks(counts, threshold):
    bins = len(counts)
    # Only physical peak centers; circular windows preserve phase-zero leakage.
    maxima = [q for q in range(bins // 2 + 1)
              if counts[q] >= counts[(q-1) % bins] and counts[q] >= counts[(q+1) % bins] and counts[q] > 0]
    ranked = sorted(maxima, key=lambda q: (-int(counts[_window(q, bins)].sum()), q))
    selected = []
    for q in ranked:
        if counts[_window(q, bins)].sum() < threshold: continue
        if all(min((q-p) % bins, (p-q) % bins) >= 6 for p in selected): selected.append(q)
    return sorted(selected)


def _phase_mean(counts, q):
    bins = len(counts)
    offsets = np.array([-1, 0, 1])
    weights = counts[_window(q, bins)]
    # Unwrap locally around the peak; no circular mean ambiguity within 3 bins.
    return (q + float(np.dot(offsets, weights) / weights.sum())) / bins


def fit_quantum_pca(data: FeatureData, *, m: int = 8, shots_per_setting: int = 8192,
                    seed: int = 42, min_accepted: int = 300) -> QuantumPCAResult:
    """Run discovery then conditional X/Y/Z tomography; failure retains consumed work."""
    start = perf_counter()
    if type(m) is not int or not 4 <= m <= 8: raise ValueError('m must be an integer in 4..8')
    if type(shots_per_setting) is not int or not 2 <= shots_per_setting <= 8192 or shots_per_setting % 2:
        raise ValueError('shots_per_setting must be an even integer in 2..8192')
    if type(seed) is not int or seed < 0 or type(min_accepted) is not int or min_accepted < 1:
        raise ValueError('seed must be nonnegative and min_accepted positive')
    data = validate_representation(data)
    if data.X.shape[0] < 2 or data.X.shape[1] != 2: raise ValueError('requires at least two rows and exactly two features')
    fit = {'fit_sample_ids': list(data.sample_ids), 'feature_names': list(data.feature_names),
           'mean': None, 'axis': None, 'trace': None, 'rho': None, 'phase_bits': m,
           'shots_per_setting': shots_per_setting, 'seed': seed, 'min_accepted': min_accepted,
           'thresholds': {'min_bloch_length': 0.85, 'max_abs_y': 0.15, 'physical_alpha': 0.05, 'min_peak_separation_bins': 6},
           'phase_order': 'qubit j contributes 2**j; target qubit m', 'operator': 'classical expm(i*pi*2**j*rho)'}
    diag = {'discovery_histogram': None, 'peaks': None, 'tomography': {}, 'backend': 'qiskit.quantum_info.Statevector',
            'qiskit_version': qiskit_version, 'partial_joint_histograms': {}, 'circuit_counts_kind': 'transpiled u/cx basis, optimization_level=0; not hardware routing', 'circuits': []}
    resources = {'circuit_executions': 0, 'shots': 0}
    timing = {'covariance_seconds': None, 'build_compile_seconds': 0.0, 'sampling_seconds': 0.0, 'reconstruction_seconds': None, 'total_seconds': None}
    def finish(reason=None):
        timing['total_seconds'] = perf_counter() - start
        return QuantumPCAResult('failed' if reason else 'completed', reason, fit, diag, resources, timing)
    t = perf_counter()
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        mean = data.X.mean(axis=0)
        centered = data.X - mean
        covariance = centered.T @ centered / (len(data.sample_ids) - 1)
        trace = float(np.trace(covariance))
        rho = covariance / trace
    timing['covariance_seconds'] = perf_counter() - t
    if not np.isfinite(rho).all() or not np.isfinite(trace) or trace <= 0:
        return finish('zero or nonfinite covariance trace')
    fit.update(mean=mean.tolist(), trace=trace, rho=rho.tolist())
    rng = np.random.default_rng(seed)
    def sample(basis):
        joint = np.zeros((2, 2**m), dtype=np.int64)
        for initial in (0, 1):
            t0 = perf_counter()
            circuit = build_circuit(rho, m, initial, basis)
            circuit = transpile(circuit, basis_gates=['u', 'cx'], optimization_level=0)
            timing['build_compile_seconds'] += perf_counter() - t0
            t0 = perf_counter()
            probabilities = Statevector.from_instruction(circuit).probabilities()
            counts = rng.multinomial(shots_per_setting // 2, probabilities)
            joint += counts.reshape(2, 2**m)
            diag['partial_joint_histograms'][basis] = joint.tolist()
            timing['sampling_seconds'] += perf_counter() - t0
            resources['circuit_executions'] += 1
            resources['shots'] += shots_per_setting // 2
            diag['circuits'].append({'basis': basis, 'initial': initial, 'depth': circuit.depth(), 'operations': dict(circuit.count_ops())})
        return joint
    try:
        discovery = sample('phase').sum(axis=0)
        diag['discovery_histogram'] = discovery.tolist()
        peaks = _peaks(discovery, min_accepted)
        diag['peaks'] = peaks
        if len(peaks) != 2:
            return finish('unresolved spectrum: expected two supported peaks')
        bins = 2**m
        if peaks[0] <= 1 or peaks[-1] >= bins // 2 - 1:
            return finish('unresolved spectrum: peak window meets physical phase boundary')
        phases = [_phase_mean(discovery, q) for q in peaks]
        diag['phase_estimates'] = phases
        windows = [_window(peak, bins) for peak in peaks]
        window_counts = []
        local_errors = []
        bin_offsets = np.array([-1, 0, 1]) / bins
        for peak, phase, window in zip(peaks, phases, windows):
            counts = discovery[window]
            window_total = counts.sum()
            offsets_from_mean = bin_offsets - (phase - peak / bins)
            local_variance = np.sum(counts * offsets_from_mean**2) / window_total
            local_errors.append(float(np.sqrt(local_variance) / np.sqrt(window_total)))
            window_counts.append(int(window_total))
        diag['phase_windows'] = windows
        diag['phase_window_counts'] = window_counts
        diag['phase_uncertainty'] = {
            'local_standard_error': local_errors,
            'note': 'conditional histogram dispersion only; not a confidence interval or phase-resolution bound',
        }
        diag['normalized_eigenvalue_estimates'] = [2*p for p in phases[::-1]]
        if min(phases) < 0 or max(phases) > .5 or abs(2 * sum(phases) - 1) > 12 / 2**m:
            return finish('unresolved spectrum: wrapped or inconsistent peak estimates')
        fit['eigenvalue_estimates'] = [2 * p * trace for p in phases[::-1]]
        window = windows[-1]
        diag['leading_window'] = window
        bloch = []
        for basis in ('X', 'Y', 'Z'):
            joint = sample(basis)
            counts = joint[:, window].sum(axis=1)
            accepted = int(counts.sum())
            diag['tomography'][basis] = {'joint_histogram': joint.tolist(), 'accepted': accepted,
                                          'rejected': shots_per_setting - accepted, 'target_counts': counts.tolist()}
            if accepted:
                b_est = float((counts[0] - counts[1]) / accepted)
                diag['tomography'][basis]['standard_error'] = float(math.sqrt(max(0, 1 - b_est*b_est) / accepted))
            if accepted < min_accepted:
                return finish(f'insufficient accepted {basis} shots')
            bloch.append(b_est)
        t = perf_counter()
        b = np.array(bloch); norm = float(np.linalg.norm(b))
        delta = math.sqrt(sum(2*math.log(6/.05)/diag['tomography'][basis]['accepted'] for basis in ('X','Y','Z')))
        diag.update(bloch_raw=b.tolist(), bloch_length=norm, raw_purity=(1+norm**2)/2, physical_tolerance=delta)
        if norm > 1 + delta or norm < .85 or abs(b[1]) > .15:
            timing['reconstruction_seconds'] = perf_counter() - t
            return finish('tomography did not meet physicality, purity, or realness criteria')
        physical = b / max(1., norm)
        real = physical.copy(); real[1] = 0
        measured = np.array([[1 + real[2], real[0]], [real[0], 1 - real[2]]]) / 2
        _, vecs = np.linalg.eigh(measured)  # measured tomography state only
        axis = vecs[:, -1]
        if axis[np.argmax(np.abs(axis))] < 0: axis = -axis
        fit['axis'] = axis.tolist()
        diag.update(bloch_physical=physical.tolist(), bloch_real=real.tolist(), discarded_y=float(physical[1]),
                    y_standard_error=float(math.sqrt(max(0, 1-b[1]**2)/diag['tomography']['Y']['accepted'])))
        timing['reconstruction_seconds'] = perf_counter() - t
        return finish()
    except Exception as exc:
        return finish('simulation or reconstruction failed: ' + str(exc))


def representation_run_record(result: QuantumPCAResult, *, run_id: str, dataset: dict,
                              code: dict, scaler: dict | None = None) -> dict:
    """Represent a PCA-only attempt in v1 shape; no partition or metrics are implied."""
    if not isinstance(run_id, str) or not run_id: raise ValueError('run_id required')
    usage = {'objective_evaluations': 0, 'gradient_evaluations': 0,
             'circuit_executions': result.resources['circuit_executions'], 'shots': result.resources['shots']}
    zero = {'objective_evaluations': 0, 'gradient_evaluations': 0, 'circuit_executions': 0, 'shots': 0}
    record = {'schema_version': 1, 'kind': 'experiment', 'run_id': run_id,
              'code': code, 'dataset': dataset, 'sample_ids': result.fit['fit_sample_ids'],
              'configuration': {'representation': {'kind': 'quantum_pca_two_feature', 'scaler': scaler, 'fit': result.fit},
                                'graph': None, 'objective': None, 'solver': None, 'optimizer': None,
                                'budget': {'shots_per_setting': result.fit['shots_per_setting']},
                                'execution': {'mode': 'ideal_finite_shot_simulation', 'backend': result.diagnostics['backend'], 'noise': None},
                                'decoding': None},
              'seeds': {'sampling': result.fit['seed']},
              'versions': {'python': platform.python_version(), 'qiskit': qiskit_version, 'numpy': np.__version__, 'scipy': scipy.__version__},
              'outputs': {'quantum_pca': result.to_dict(), 'optimizer': None, 'solver': None},
              'validity': {'valid': None, 'reason': 'partition not attempted'},
              'resources': {'training': usage, 'final': zero.copy(), 'diagnostic': zero.copy(), 'total': usage.copy()},
              'timing': {'boundary': 'quantum_pca_fit_only', 'end_to_end_seconds': result.timing['total_seconds'],
                         'components_seconds': result.timing, 'metrics_seconds': None, 'diagnostic_seconds': None},
              'metrics': {'clustering': {'value': None, 'reason': 'partition not attempted'}},
              'status': result.status, 'failure_reason': result.reason,
              'reuse': {'reused': False, 'source_run_id': None, 'cache_key': None}}
    return json.loads(json.dumps(record, allow_nan=False))
