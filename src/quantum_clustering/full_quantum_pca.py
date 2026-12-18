"""Finite-shot QPE and Pauli tomography of a measured principal subspace.

The simulator applies a classically constructed unitary to every basis state of a
maximally mixed target. It never uses the covariance eigensystem for selection.
"""
from __future__ import annotations
from itertools import product
from time import perf_counter
import numpy as np
from scipy.linalg import expm
from .preprocessing import _validate

_PAULI = {
    'I': np.eye(2), 'X': np.array([[0, 1], [1, 0]]),
    'Y': np.array([[0, -1j], [1j, 0]]), 'Z': np.diag([1., -1.]),
}
_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
_ROT = {'X': _H, 'Y': _H @ np.diag([1., -1j]), 'Z': np.eye(2)}


def _kron(items):
    out = np.array([[1.]], dtype=complex)
    for item in items:
        out = np.kron(out, item)
    return out

def qpe_operators(rho, m):
    """Return the target operator for each of the 2**m measured phase bins."""
    rho = np.asarray(rho, dtype=complex)
    if rho.ndim != 2 or rho.shape[0] != rho.shape[1] or not 2 <= m <= 12:
        raise ValueError('invalid operator or phase bits')
    if not np.isfinite(rho).all() or not np.allclose(rho, rho.conj().T):
        raise ValueError('operator must be finite and Hermitian')

    dimension = len(rho)
    phase_bins = 2**m
    unitary = expm(1j * np.pi * rho)
    powers = np.empty((phase_bins, dimension, dimension), complex)
    powers[0] = np.eye(dimension)
    for power in range(1, phase_bins):
        powers[power] = unitary @ powers[power - 1]
    # The inverse-QFT amplitudes are the FFT of the controlled powers, divided by the bin count.
    return np.fft.fft(powers, axis=0) / phase_bins


def peak_windows(counts, k, d, *, min_mass=None, min_separation=8, radius=2):
    """Select k largest measured phase peaks and verify a resolved next peak."""
    n = len(counts)
    counts = np.asarray(counts)
    total_shots = counts.sum()
    min_mass = .45 / d if min_mass is None else min_mass
    threshold = total_shots * min_mass
    maxima = []
    for q in range(1, n // 2):
        if counts[q] >= counts[q - 1] and counts[q] >= counts[q + 1] and counts[q] > 0:
            mass = int(counts[max(0, q - radius):q + radius + 1].sum())
            if mass >= threshold:
                maxima.append((mass, q))

    # Keep the strongest separated peaks first, then order them by estimated eigenvalue.
    selected = []
    for _, q in sorted(maxima, key=lambda peak: (-peak[0], peak[1])):
        if all(abs(q - other) >= min_separation for other in selected):
            selected.append(q)
    selected.sort(reverse=True)
    if len(selected) < k + 1:
        raise ValueError('insufficient resolved phase peaks including boundary')
    chosen = selected[:k]
    next_peak = selected[k]
    for q in selected[:k + 1]:
        mass = float(counts[max(0, q - radius):q + radius + 1].sum()) / total_shots
        if mass > 1.5 / d:
            raise ValueError('merged or degenerate phase peak')
    if chosen[-1] - next_peak < min_separation:
        raise ValueError('unresolved retained boundary')
    windows = [list(range(q - radius, q + radius + 1)) for q in chosen]
    return chosen, next_peak, windows


def reconstruct_tomography(state, nqubits, shots, rng, min_accepted=300, resources=None, partial=None):
    """Sample Pauli measurement bases and reconstruct the state from accepted shots."""
    dimension = 2**nqubits
    state = np.asarray(state, complex)
    trace = float(np.trace(state).real)
    if state.shape != (dimension, dimension) or trace <= 0 or trace > 1 + 1e-8:
        raise ValueError('invalid postselected state')

    coefficients = {}
    accepted = {}
    outcomes = {}
    total = 0

    # A 0 measurement has Pauli sign +1 and a 1 has sign -1.
    bit_signs = np.array([
        [(-1)**((outcome >> (nqubits - 1 - wire)) & 1) for wire in range(nqubits)]
        for outcome in range(dimension)
    ])
    mask_signs = []
    for mask in product((False, True), repeat=nqubits):
        signs = np.prod(bit_signs[:, np.array(mask, dtype=bool)], axis=1)
        mask_signs.append((mask, signs))

    for basis in product('XYZ', repeat=nqubits):
        rotation = _kron(_ROT[axis] for axis in basis)
        probabilities = np.diag(rotation @ state @ rotation.conj().T).real
        if probabilities.min() < -1e-9:
            raise ValueError('negative simulation probability')
        probabilities = np.maximum(probabilities, 0)
        probabilities = probabilities / probabilities.sum() * trace
        # Bin zero records rejected shots. The other bins record target measurements.
        probabilities = np.r_[max(0., 1 - trace), probabilities]
        counts = rng.multinomial(shots, probabilities / probabilities.sum())
        total += shots
        if resources is not None:
            resources['tomography_shots'] += shots
            resources['tomography_settings'] += 1

        basis_name = ''.join(basis)
        target_counts = counts[1:]
        accepted_shots = int(target_counts.sum())
        accepted[basis_name] = accepted_shots
        outcomes[basis_name] = counts.tolist()
        if partial is not None:
            partial['accepted_per_basis'] = dict(accepted)
            partial['tomography_outcomes'] = dict(outcomes)
        if accepted_shots < min_accepted:
            raise ValueError(f'insufficient accepted tomography shots in {basis_name}')

        # Masked wires contribute the identity. Average repeated estimates of each Pauli term.
        for mask, signs in mask_signs:
            key = ''.join(axis if measured else 'I' for axis, measured in zip(basis, mask))
            value = float(target_counts @ signs / accepted_shots)
            entry = coefficients.setdefault(key, [0., 0])
            entry[0] += value
            entry[1] += 1

    result = np.zeros((dimension, dimension), complex)
    for key, (value, count) in coefficients.items():
        result += (value / count) * _kron(_PAULI[axis] for axis in key) / dimension
    return (result + result.conj().T) / 2, accepted, total, outcomes


def fit_measured_subspace(data, k, *, m=12, discovery_shots=1048576, tomography_shots=8192, seed=7):
    """Estimate the leading subspace, keeping diagnostics and spent shots on failure."""
    start = perf_counter()
    x = _validate(data, copy=False)
    n_samples, n_features = x.shape
    bounds = [
        ('k', k, 1, 31), ('m', m, 4, 12),
        ('discovery_shots', discovery_shots, 1, 10000000),
        ('tomography_shots', tomography_shots, 1, 1000000),
        ('seed', seed, 0, 2**63 - 1),
    ]
    for name, value, low, high in bounds:
        if type(value) is not int or not low <= value <= high:
            raise ValueError('invalid ' + name)

    timing = {}
    stage = perf_counter()
    if n_samples < 2 or not 1 <= k < n_features or n_features > 32:
        raise ValueError('unsupported shape or component count')
    means = x.mean(axis=0)
    centered = x - means
    covariance = centered.T @ centered / (n_samples - 1)
    total_variance = float(np.trace(covariance))
    if not np.isfinite(covariance).all() or total_variance <= 0:
        raise ValueError('zero or nonfinite variance')

    # Normalize the variance weights and pad to a dimension a qubit register can hold.
    nqubits = int(np.ceil(np.log2(n_features)))
    target_dimension = 2**nqubits
    rho = np.zeros((target_dimension, target_dimension))
    rho[:n_features, :n_features] = covariance / total_variance
    resources = {
        'discovery_shots': 0, 'tomography_shots': 0, 'tomography_settings': 0,
        'target_basis_states': target_dimension,
    }
    diagnostics = {
        'phase_bits': m, 'seed': seed, 'retained': k, 'padding': target_dimension - n_features,
        'min_peak_mass_fraction': .45 / target_dimension, 'min_peak_separation_bins': 8,
        'window_radius_bins': 2,
        'heuristics': {'max_physical_correction': .3, 'max_imaginary_norm': .2,
                       'min_reconstructed_gap': .01, 'min_retained_mass': .6},
    }
    timing['covariance_seconds'] = perf_counter() - stage
    try:
        stage = perf_counter()
        operators = qpe_operators(rho, m)
        timing['qpe_operator_simulation_seconds'] = perf_counter() - stage
        diagnostics['qpe_operator_array_bytes'] = int(operators.nbytes)

        stage = perf_counter()
        # A uniform mixture over initial target states gives each state equal weight.
        phase_probabilities = np.sum(np.abs(operators)**2, axis=(1, 2)) / target_dimension
        phase_probabilities = np.maximum(phase_probabilities, 0)
        phase_probabilities /= phase_probabilities.sum()
        rng = np.random.default_rng(seed)
        histogram = rng.multinomial(discovery_shots, phase_probabilities)
        resources['discovery_shots'] = discovery_shots
        diagnostics['discovery_histogram'] = histogram.tolist()
        peaks, boundary, windows = peak_windows(histogram, k, target_dimension)
        diagnostics.update(peaks=peaks, next_peak=boundary, windows=windows)

        # Keep only target states associated with the selected phase windows.
        selected_operators = operators[np.array(windows).ravel()]
        postselected = np.einsum('qij,qkj->ik', selected_operators, selected_operators.conj()) / target_dimension
        diagnostics['postselection_probability'] = float(np.trace(postselected).real)
        timing['discovery_and_postselection_seconds'] = perf_counter() - stage

        stage = perf_counter()
        measured, accepted, _, outcomes = reconstruct_tomography(
            postselected, nqubits, tomography_shots, rng, resources=resources, partial=diagnostics,
        )
        timing['tomography_seconds'] = perf_counter() - stage

        stage = perf_counter()
        diagnostics.update(accepted_per_basis=accepted, tomography_outcomes=outcomes)
        # Finite-shot tomography can yield negative eigenvalues. Clip and renormalize the estimate.
        measured_values, measured_vectors = np.linalg.eigh(measured)
        clipped = np.maximum(measured_values, 0)
        positive_mass = clipped.sum()
        if positive_mass <= 0:
            raise ValueError('tomography has no positive spectrum')
        physical = (measured_vectors * (clipped / positive_mass)) @ measured_vectors.conj().T
        diagnostics['physical_projection_frobenius'] = float(np.linalg.norm(physical - measured))
        diagnostics['imaginary_frobenius'] = float(np.linalg.norm(physical.imag))
        if diagnostics['physical_projection_frobenius'] > .3 or diagnostics['imaginary_frobenius'] > .2:
            raise ValueError('tomography correction exceeds heuristic tolerance')
        real_state = (physical.real + physical.real.T) / 2
        values, vectors = np.linalg.eigh(real_state)
        diagnostics['reconstructed_eigenvalues'] = values.tolist()
        diagnostics['retained_mass'] = float(values[-k:].sum())
        if diagnostics['retained_mass'] < .6:
            raise ValueError('insufficient reconstructed retained mass')
        if values[-k] - values[-k - 1] < .01:
            raise ValueError('unresolved reconstructed subspace boundary')

        # Remove the padded coordinates before turning the basis into feature-space scores.
        padded_axes = vectors[:, -k:]
        leakage = float(np.linalg.norm(padded_axes[n_features:, :])**2)
        diagnostics['padding_leakage'] = leakage
        if leakage > .1:
            raise ValueError('measured subspace has excessive padding leakage')
        feature_axes = padded_axes[:n_features, :]
        if np.linalg.matrix_rank(feature_axes) < k:
            raise ValueError('rank deficient after removing padding')
        subspace, _ = np.linalg.qr(feature_axes)
        scores = centered @ subspace
        timing['reconstruction_and_projection_seconds'] = perf_counter() - stage
        diagnostics['elapsed_seconds'] = perf_counter() - start
        diagnostics['timing_seconds'] = timing
        return {
            'status': 'completed', 'reason': None, 'sample_ids': list(data.sample_ids),
            'feature_names': list(data.feature_names), 'mean': means.tolist(),
            'axis': subspace.tolist(), 'scores': scores.tolist(),
            'diagnostics': diagnostics, 'resources': resources,
        }
    except ValueError as exc:
        diagnostics['elapsed_seconds'] = perf_counter() - start
        diagnostics['timing_seconds'] = timing
        diagnostics['failed_stage_timing'] = 'not separately captured'
        return {
            'status': 'failed', 'reason': str(exc), 'sample_ids': list(data.sample_ids),
            'feature_names': list(data.feature_names), 'axis': None, 'scores': None,
            'diagnostics': diagnostics, 'resources': resources,
        }
