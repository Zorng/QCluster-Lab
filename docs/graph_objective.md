# Graph objective, QUBO, and Ising mapping

This is the implementation for [Issue #15](https://github.com/Zorng/QCluster-Lab/issues/15).
It follows the candidate objective in the reports repository
(`reports/quantum_computing/02_literature_review/03_clustering_and_qaoa/`) and the
graph and objective contracts in [pipeline_interfaces.md](pipeline_interfaces.md).
The code is `src/quantum_clustering/objective.py`; the checks are
`tests/test_objective.py`; the walkthrough is
[08_graph_objective.ipynb](../notebooks/08_graph_objective.ipynb).

This module defines costs and their mappings only. It builds no circuit, measures
nothing, and does not choose a penalty value. Those belong to Issue #16 and later review.

## Objective

Input: a `WeightedGraph` with `n >= 2` vertices and finite nonnegative **similarity**
weights `w_ij` (zero = no edge). Assignment bits `x_i ∈ {0, 1}`; penalty `λ >= 0`.

```
C(x) = Σ_{i<j} w_ij (x_i − x_j)²  +  λ (Σ_i x_i − n/2)²        (minimize)
```

| Term | Meaning |
|---|---|
| Cut | `(x_i − x_j)² = 1` exactly when `i` and `j` are in different groups. Each undirected edge is summed **once** (`i < j`), even though the matrix stores it twice. |
| Balance | Penalizes deviation from half the samples in each group. It is **soft**: it trades against cut weight and never forces two nonempty groups. |

Minimizing the cut keeps similar samples together. Maximizing a cut of positive
similarities would do the opposite, so no MaxCut substitution is made
(see `test_not_maxcut_of_similarity`).

`C(x) = C(1 − x)`: swapping the group names changes nothing, so every partition
appears as two tied bitstrings (for example `0011` and `1100`).

## Conventions

| Item | Convention |
|---|---|
| Bit order | `x[i]` is vertex `i` and `sample_ids[i]`. The display string `"0011"` lists `x[0] x[1] x[2] x[3]` left to right. Backend registers (often little-endian) must be converted by the backend adapter in #16. |
| Enumeration order | Row `k` of `enumerate_assignments(n)` displays as `format(k, f"0{n}b")`: vertex 0 is the most significant bit. `IsingHamiltonian.diagonal()` uses the same order. |
| Spins | `z_i = 1 − 2x_i`, the Pauli-Z eigenvalue: `x = 0 → z = +1`, `x = 1 → z = −1`. |
| Pair storage | QUBO `quadratic` and Ising `J` are strictly upper-triangular `(n, n)` matrices; each pair appears once at `[i, j]` with `i < j`. Lower-triangular or diagonal entries are rejected. |
| Constants | Kept in both the QUBO and Ising forms, so every reported energy equals `C(x)`. |
| Penalty scaling | `λ` is absolute, in the same units as the similarity weights. Nothing is normalized automatically. Any rescaling must be recorded in the configuration. |
| Valid partition | Two nonempty groups: `0 < Σ x_i < n`. |

`objective_configuration(λ)` returns these conventions as a JSON-compatible dictionary
for `ObjectiveSpec.configuration` and the run record.

## QUBO expansion

Using `x_i² = x_i` and the degree `d_i = Σ_{j≠i} w_ij`:

```
C(x) = λn²/4  +  Σ_i [d_i + λ(1 − n)] x_i  +  Σ_{i<j} 2(λ − w_ij) x_i x_j
```

Derivation: `Σ_{i<j} w_ij (x_i + x_j − 2x_i x_j)` gives `Σ_i d_i x_i − 2Σ_{i<j} w_ij x_i x_j`.
`(Σx − n/2)² = Σ_i x_i + 2Σ_{i<j} x_i x_j − nΣ_i x_i + n²/4`.

**Dense balance interactions.** The `2λ` term couples **every** pair, so with `λ > 0`
there are `n(n−1)/2` pair terms even for a sparse graph (for example a k-NN graph). With `λ = 0`
only graph edges appear. This affects the number of `ZZ` gates in #16.

## Ising Hamiltonian

`qubo_to_ising` is a general conversion that substitutes `x_i = (1 − z_i)/2`. For this objective
`to_ising` builds the closed form directly:

```
H_C = (½ Σ_{i<j} w_ij + λn/4) I  +  Σ_{i<j} ((λ − w_ij)/2) Z_i Z_j
```

There are no single-`Z` fields, because the cost is unchanged when the group names are
swapped. `h` is stored as an explicit zero vector, and a test checks that the closed form
matches the general conversion. The constant is only a global phase in a circuit,
but it must be added back for reported energies and gaps. `IsingHamiltonian.terms()`
lists the nonzero `((i,), h_i)` and `((i, j), J_ij)` terms for circuit construction.

## Exact enumeration (tiny instances only)

`exact_solve(graph, λ)` evaluates `C` from its definition on all `2ⁿ` assignments
(`n <= EXACT_MAX_VERTICES = 20`). It returns:

| Field | Meaning |
|---|---|
| `unconstrained_cost`, `unconstrained_minimizers` | True minimum over all assignments. It **may** be a single-group assignment, and this is reported rather than hidden (`unconstrained_includes_single_group`). |
| `best_valid_cost`, `best_valid_minimizers` | Minimum over two-group partitions only. |
| `single_group_cost` | `λn²/4`, the cost of `00…0` and `11…1` (no edges cut). |

Ties within a relative tolerance of `1e-9` are all listed. `gap_to_best_valid(assignment, cost)`
compares a **valid** candidate with the best valid cost and refuses single-group candidates.
A gap between a valid answer and an invalid unconstrained optimum, or the reverse, is
never computed.

Behaviour worth knowing:

- With `λ = 0` (and with small `λ`) a single group has cost `≈ 0` and can be the unconstrained
  optimum. On the test triangle this holds up to `λ = 0.5` and stops by `λ = 1`.
- With odd `n` the smallest balance term is `λ/4`, not 0. With zero weights and `n = 5`, all
  20 assignments with 2 or 3 ones tie at `0.25λ`.
- With zero weights and `λ = 0` every assignment ties.

## Checks

```sh
python -m unittest tests.test_objective -v
```

- Original, QUBO, Ising (bits and spins), and the Ising diagonal agree for **every** assignment
  of seven fixtures (even and odd `n`, sparse random weights, all-zero weights, a single edge)
  at penalties `0, 0.3, 1, 5`.
- Hand-computed coefficients for a triangle; each edge is counted once; the constant is retained.
- The closed-form Ising matches the general QUBO→Ising conversion; the general conversion
  is also checked on a random QUBO with nonzero fields.
- Exact enumeration matches an independent `itertools.product` brute force, distinguishes
  single-group and valid optima, and the objective is not MaxCut of similarities.
- Input validation: negative, non-finite, or boolean penalties; malformed assignments;
  non-`WeightedGraph` input; oversized enumeration; non-upper-triangular coefficients.
