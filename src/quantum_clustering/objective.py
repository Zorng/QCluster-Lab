"""Similarity-cut objective with a soft balance penalty, its QUBO, and its Ising form (Issue #15).

For a ``WeightedGraph`` with similarity weights ``w_ij`` (larger = more similar), bits
``x_i in {0, 1}`` and penalty ``lam >= 0``, the objective to **minimize** is::

    C(x) = sum_{i<j} w_ij (x_i - x_j)**2  +  lam * (sum_i x_i - n/2)**2

The first term is the cut weight: each undirected edge is counted **once** (``i < j``)
exactly when its endpoints are in different groups. Cutting similar samples is
penalized; this is not MaxCut of positive similarities. The second term is a *soft*
balance penalty: it does not guarantee two nonempty groups.

Conventions (shared with Issue #16):

* Bit ``x[i]`` belongs to graph vertex ``i`` and ``sample_ids[i]``. A displayed string
  such as ``"0011"`` lists ``x[0] x[1] x[2] x[3]`` left to right. Backend bit orders
  (e.g. little-endian registers) must be converted by the backend adapter.
* Spin ``z_i = 1 - 2 x_i`` is the Pauli-Z eigenvalue: ``x=0 -> z=+1``, ``x=1 -> z=-1``.
* QUBO and Ising pair coefficients are stored in strictly upper-triangular ``(n, n)``
  matrices (``i < j``), each pair once. Constants are kept so reported energies equal
  the original objective, not just its minimizer.
* Exact enumeration is for tiny instances only (``n <= EXACT_MAX_VERTICES``).
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

from .interfaces import WeightedGraph

OBJECTIVE_NAME = "similarity_cut_soft_balance"
OBJECTIVE_VERSION = 1
EXACT_MAX_VERTICES = 20
TIE_TOLERANCE = 1e-9


def _penalty(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
        raise ValueError("penalty must be a finite number >= 0")
    return float(value)


def _graph(graph: Any) -> WeightedGraph:
    if not isinstance(graph, WeightedGraph):
        raise TypeError("graph must be a WeightedGraph")
    return graph


def objective_configuration(penalty: float) -> dict[str, Any]:
    """JSON-compatible record of every convention needed to reproduce a reported cost."""
    return {
        "name": OBJECTIVE_NAME,
        "version": OBJECTIVE_VERSION,
        "direction": "minimize",
        "formula": "sum_{i<j} w_ij (x_i - x_j)^2 + penalty * (sum_i x_i - n/2)^2",
        "penalty": _penalty(penalty),
        "penalty_scaling": "absolute, in similarity-weight units; no normalization",
        "pair_counting": "each undirected edge once, i < j",
        "bit_order": "x[i] is vertex i / sample_ids[i]; display string left-to-right is x[0]..x[n-1]",
        "spin_convention": "z_i = 1 - 2 x_i (Pauli-Z eigenvalue; x=0 -> +1, x=1 -> -1)",
        "constants": "retained in QUBO and Ising energies",
        "valid_partition": "both groups nonempty (0 < sum_i x_i < n)",
    }


# --------------------------------------------------------------------------- assignments

def as_assignment(value: str | Sequence[int] | NDArray[Any], n: int) -> NDArray[np.int8]:
    """Validate one assignment (display string or 0/1 vector of length ``n``)."""
    if isinstance(value, str):
        if len(value) != n or set(value) - {"0", "1"}:
            raise ValueError(f"assignment string must contain exactly {n} characters 0/1")
        return np.array([int(c) for c in value], dtype=np.int8)
    x = np.asarray(value)
    if x.shape != (n,) or x.dtype.kind not in "biu" or not np.isin(x, (0, 1)).all():
        raise ValueError(f"assignment must be a 0/1 integer vector of length {n}")
    return x.astype(np.int8)


def assignment_string(x: Sequence[int] | NDArray[Any]) -> str:
    return "".join(str(int(b)) for b in x)


def bits_to_spins(x: NDArray[Any]) -> NDArray[np.int8]:
    """``z = 1 - 2x``; works on a vector or a stack of assignments."""
    return (1 - 2 * np.asarray(x, dtype=np.int8)).astype(np.int8)


def spins_to_bits(z: NDArray[Any]) -> NDArray[np.int8]:
    z = np.asarray(z)
    if not np.isin(z, (-1, 1)).all():
        raise ValueError("spins must be +1 or -1")
    return ((1 - z) // 2).astype(np.int8)


def is_valid_partition(x: NDArray[Any]) -> bool:
    """Two nonempty groups. A soft penalty does not guarantee this."""
    ones = int(np.sum(x))
    return 0 < ones < len(x)


def enumerate_assignments(n: int) -> NDArray[np.int8]:
    """All ``2**n`` assignments; row ``k`` displays as ``format(k, f"0{n}b")``.

    Vertex 0 is the most significant (leftmost) bit, matching the display convention.
    """
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= EXACT_MAX_VERTICES:
        raise ValueError(f"exact enumeration supports 1 <= n <= {EXACT_MAX_VERTICES}")
    k = np.arange(2 ** n, dtype=np.int64)[:, None]
    shifts = np.arange(n - 1, -1, -1, dtype=np.int64)[None, :]
    return ((k >> shifts) & 1).astype(np.int8)


def _stack(assignments: NDArray[Any], n: int) -> tuple[NDArray[np.float64], bool]:
    a = np.asarray(assignments)
    single = a.ndim == 1
    a = np.atleast_2d(a)
    if a.shape[1] != n or not np.isin(a, (0, 1)).all():
        raise ValueError(f"assignments must be 0/1 with {n} columns")
    return a.astype(np.float64, copy=False), single


# --------------------------------------------------------------------------- original cost

def _cut_values(w: NDArray[np.float64], x: NDArray[np.float64]) -> NDArray[np.float64]:
    i, j = np.triu_indices(w.shape[0], k=1)
    return (x[:, i] != x[:, j]).astype(np.float64) @ w[i, j]

def cut_weight(graph: WeightedGraph, assignments: NDArray[Any]) -> float | NDArray[np.float64]:
    """Sum of ``w_ij`` over pairs ``i < j`` with different bits (each edge once)."""
    w = _graph(graph).weights
    x, single = _stack(assignments, w.shape[0])
    cut = _cut_values(w, x)
    return float(cut[0]) if single else cut

def _balance_values(x: NDArray[np.float64], penalty: float) -> NDArray[np.float64]:
    return _penalty(penalty) * (x.sum(axis=1) - x.shape[1] / 2) ** 2

def balance_penalty(n: int, assignments: NDArray[Any], penalty: float) -> float | NDArray[np.float64]:
    """``penalty * (sum_i x_i - n/2)**2``; its minimum is ``penalty/4`` when ``n`` is odd."""
    x, single = _stack(assignments, n)
    value = _balance_values(x, penalty)
    return float(value[0]) if single else value


def original_cost(graph: WeightedGraph, assignments: NDArray[Any], penalty: float) -> float | NDArray[np.float64]:
    """``C(x)`` from its definition (no QUBO algebra), for one assignment or a stack."""
    weights = _graph(graph).weights
    n = weights.shape[0]
    if isinstance(assignments, str):
        assignments = as_assignment(assignments, n)
    x, single = _stack(assignments, n)
    costs = _cut_values(weights, x) + _balance_values(x, penalty)
    return float(costs[0]) if single else costs


# --------------------------------------------------------------------------- QUBO / Ising

def _upper(matrix: NDArray[Any], n: int, name: str) -> NDArray[np.float64]:
    m = np.array(matrix, dtype=np.float64)
    if m.shape != (n, n) or not np.isfinite(m).all():
        raise ValueError(f"{name} must be a finite ({n}, {n}) matrix")
    if np.any(np.tril(m) != 0):
        raise ValueError(f"{name} must be strictly upper triangular (pairs i < j once)")
    m.setflags(write=False)
    return m


def _vector(values: NDArray[Any], n: int, name: str) -> NDArray[np.float64]:
    v = np.array(values, dtype=np.float64)
    if v.shape != (n,) or not np.isfinite(v).all():
        raise ValueError(f"{name} must be a finite vector of length {n}")
    v.setflags(write=False)
    return v


def _quadratic_energy(constant: float, linear: NDArray, pairs: NDArray, v: NDArray) -> NDArray:
    return constant + v @ linear + np.einsum("ki,ij,kj->k", v, pairs, v)


@dataclass(frozen=True)
class QUBO:
    """``E(x) = constant + sum_i linear[i] x_i + sum_{i<j} quadratic[i, j] x_i x_j``."""

    constant: float
    linear: NDArray[np.float64]
    quadratic: NDArray[np.float64]

    def __post_init__(self) -> None:
        n = np.asarray(self.linear).shape[0] if np.ndim(self.linear) == 1 else -1
        object.__setattr__(self, "constant", float(self.constant))
        object.__setattr__(self, "linear", _vector(self.linear, n, "linear"))
        object.__setattr__(self, "quadratic", _upper(self.quadratic, n, "quadratic"))

    @property
    def n(self) -> int:
        return self.linear.shape[0]

    def energy(self, assignments: NDArray[Any]) -> float | NDArray[np.float64]:
        if isinstance(assignments, str):
            assignments = as_assignment(assignments, self.n)
        x, single = _stack(assignments, self.n)
        e = _quadratic_energy(self.constant, self.linear, self.quadratic, x)
        return float(e[0]) if single else e

    def to_dict(self) -> dict[str, Any]:
        return {"constant": self.constant, "linear": self.linear.tolist(),
                "quadratic_upper": self.quadratic.tolist()}


@dataclass(frozen=True)
class IsingHamiltonian:
    """Diagonal ``H = constant*I + sum_i h[i] Z_i + sum_{i<j} J[i, j] Z_i Z_j``.

    Its eigenvalue on computational basis state ``x`` equals the QUBO energy of ``x``,
    with ``z = 1 - 2x``. The constant is only a global phase in a circuit but must be
    restored when reporting energies or objective gaps.
    """

    constant: float
    h: NDArray[np.float64]
    J: NDArray[np.float64]

    def __post_init__(self) -> None:
        n = np.asarray(self.h).shape[0] if np.ndim(self.h) == 1 else -1
        object.__setattr__(self, "constant", float(self.constant))
        object.__setattr__(self, "h", _vector(self.h, n, "h"))
        object.__setattr__(self, "J", _upper(self.J, n, "J"))

    @property
    def n(self) -> int:
        return self.h.shape[0]

    def energy_spins(self, spins: NDArray[Any]) -> float | NDArray[np.float64]:
        z = np.asarray(spins)
        single = z.ndim == 1
        z = np.atleast_2d(z)
        if z.shape[1] != self.n or not np.isin(z, (-1, 1)).all():
            raise ValueError(f"spins must be +/-1 with {self.n} columns")
        e = _quadratic_energy(self.constant, self.h, self.J, z.astype(np.float64))
        return float(e[0]) if single else e

    def energy(self, assignments: NDArray[Any]) -> float | NDArray[np.float64]:
        """Energy of bit assignments, converted with ``z = 1 - 2x``."""
        if isinstance(assignments, str):
            assignments = as_assignment(assignments, self.n)
        x, single = _stack(assignments, self.n)
        e = _quadratic_energy(self.constant, self.h, self.J, 1.0 - 2.0 * x)
        return float(e[0]) if single else e

    def diagonal(self) -> NDArray[np.float64]:
        """All ``2**n`` eigenvalues in ``enumerate_assignments`` row order (tiny n only)."""
        return self.energy(enumerate_assignments(self.n))

    def terms(self, atol: float = 0.0) -> list[tuple[tuple[int, ...], float]]:
        """Nonzero Pauli-Z terms ``((i,), h_i)`` and ``((i, j), J_ij)`` with ``i < j``."""
        out = [((i,), float(c)) for i, c in enumerate(self.h) if abs(c) > atol]
        i, j = np.triu_indices(self.n, k=1)
        out += [((int(a), int(b)), float(self.J[a, b])) for a, b in zip(i, j) if abs(self.J[a, b]) > atol]
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"constant": self.constant, "h": self.h.tolist(), "J_upper": self.J.tolist(),
                "spin_convention": "z = 1 - 2x"}


def to_qubo(graph: WeightedGraph, penalty: float) -> QUBO:
    """Expand ``C(x)`` using ``x_i**2 = x_i``.

    With degree ``d_i = sum_{j != i} w_ij``::

        constant      = lam * n**2 / 4
        linear[i]     = d_i + lam * (1 - n)
        quadratic[ij] = 2 * (lam - w_ij)        for i < j

    The ``2*lam`` balance coupling is present on **every** pair, so the QUBO is dense
    even when the graph is sparse (``n(n-1)/2`` interactions when ``lam > 0``).
    """
    w = _graph(graph).weights
    lam = _penalty(penalty)
    n = w.shape[0]
    return QUBO(lam * n * n / 4, w.sum(axis=1) + lam * (1 - n), np.triu(2 * (lam - w), k=1))


def qubo_to_ising(qubo: QUBO) -> IsingHamiltonian:
    """General substitution ``x_i = (1 - z_i) / 2``, keeping the constant.

    ``a x_i -> a/2 - (a/2) z_i`` and ``b x_i x_j -> b/4 (1 - z_i - z_j + z_i z_j)``.
    """
    a, b = qubo.linear, qubo.quadratic
    sym = b + b.T
    constant = qubo.constant + a.sum() / 2 + b.sum() / 4
    h = -a / 2 - sym.sum(axis=1) / 4
    return IsingHamiltonian(constant, h, b / 4)


def to_ising(graph: WeightedGraph, penalty: float) -> IsingHamiltonian:
    """Ising form of ``C``: ``constant = sum_{i<j} w_ij/2 + lam*n/4``, ``J_ij = (lam - w_ij)/2``, ``h = 0``.

    The single-Z fields vanish for this symmetric objective (the cost is unchanged by
    swapping the two group names); they are kept as an explicit zero vector. This closed
    form is built directly (exact zeros) and is tested against ``qubo_to_ising(to_qubo(...))``.
    """
    w = _graph(graph).weights
    lam = _penalty(penalty)
    n = w.shape[0]
    constant = np.triu(w, k=1).sum() / 2 + lam * n / 4
    return IsingHamiltonian(constant, np.zeros(n), np.triu((lam - w) / 2, k=1))


# --------------------------------------------------------------------------- exact enumeration

@dataclass(frozen=True)
class ExactSolution:
    """Exhaustive results for a tiny instance. Minimizer strings follow the display convention.

    ``unconstrained_*`` is the true minimum of ``C`` over all ``2**n`` assignments and may
    include a single-group assignment. ``best_valid_*`` is the minimum over assignments with
    two nonempty groups. Ties (within ``TIE_TOLERANCE`` relative) are all listed, so label-
    swapped pairs appear together.
    """

    n: int
    penalty: float
    unconstrained_cost: float
    unconstrained_minimizers: tuple[str, ...]
    best_valid_cost: float
    best_valid_minimizers: tuple[str, ...]
    single_group_cost: float

    @property
    def unconstrained_includes_single_group(self) -> bool:
        return any(not is_valid_partition(as_assignment(s, self.n)) for s in self.unconstrained_minimizers)

    @property
    def unconstrained_is_valid(self) -> bool:
        """True only if every unconstrained minimizer is a two-group partition."""
        return not self.unconstrained_includes_single_group

    def gap_to_best_valid(self, assignment: str | Sequence[int], cost: float) -> float:
        """``cost - best_valid_cost`` for a **valid** candidate; refuses single-group candidates.

        Comparing an invalid (single-group) answer to the valid optimum, or a valid answer
        to an invalid unconstrained optimum, is not a meaningful gap.
        """
        if not is_valid_partition(as_assignment(assignment, self.n)):
            raise ValueError("gap is defined only for two-group assignments")
        return float(cost) - self.best_valid_cost

    def to_dict(self) -> dict[str, Any]:
        return {"n": self.n, "penalty": self.penalty,
                "unconstrained_cost": self.unconstrained_cost,
                "unconstrained_minimizers": list(self.unconstrained_minimizers),
                "unconstrained_includes_single_group": self.unconstrained_includes_single_group,
                "best_valid_cost": self.best_valid_cost,
                "best_valid_minimizers": list(self.best_valid_minimizers),
                "single_group_cost": self.single_group_cost}


def _minimizers(costs: NDArray, rows: NDArray) -> tuple[float, tuple[str, ...]]:
    best = float(costs.min())
    tied = np.abs(costs - best) <= TIE_TOLERANCE * max(1.0, abs(best))
    return best, tuple(assignment_string(r) for r in rows[tied])


def exact_solve(graph: WeightedGraph, penalty: float) -> ExactSolution:
    """Enumerate every assignment of a tiny graph using the original definition of ``C``."""
    n = _graph(graph).weights.shape[0]
    lam = _penalty(penalty)
    rows = enumerate_assignments(n)
    costs = original_cost(graph, rows, lam)
    ones = rows.sum(axis=1)
    valid = (ones > 0) & (ones < n)
    u_cost, u_min = _minimizers(costs, rows)
    v_cost, v_min = _minimizers(costs[valid], rows[valid])
    return ExactSolution(n, lam, u_cost, u_min, v_cost, v_min, lam * n * n / 4)
