"""Matched WDBC QAOA optimizer evaluation and convergence exports (Notebook 16)."""

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .comparison import file_sha256
from .data import EvaluationLabels, FeatureData, load_wdbc, select_subset
from .evaluation import EvaluationSpace, prepare_evaluation_space
from .experiments import prepare_representation
from .graphs import GraphConfig, build_similarity_graph
from .interfaces import OptimizationBudget, WeightedGraph
from .objective import exact_solve
from .optimizers import OptimizerConfig
from .qaoa import QAOAConfig, QAOAObjective, run_qaoa_experiment


def optimizer_run_seed(base, subset_seed):
    """Pair optimizer and QAOA streams across conditions on the same subset."""
    return int(np.random.SeedSequence([base, subset_seed]).generate_state(1)[0])


@dataclass(frozen=True)
class _OptimizerCases:
    checksum: str
    diagnoses: EvaluationLabels
    subsets: dict[int, FeatureData]
    graphs: dict[int, WeightedGraph]
    scoring_spaces: dict[int, EvaluationSpace]
    budgets: dict[str, OptimizationBudget]
    budget_checks: list[dict]


def _prepare_cases(root, config, phase, graph_config, angles):
    subset_settings = config["subsets"]
    representation = config["representation"]
    qaoa_settings = config["qaoa"]
    conditions = config["conditions"]
    raw_path = root / config["dataset"]["path"]
    checksum = file_sha256(raw_path)
    assert checksum == config["dataset"]["sha256"], "WDBC checksum does not match the protocol."
    features, diagnoses = load_wdbc(raw_path)
    subsets = {
        seed: select_subset(features, subset_settings["n_samples"], seed)
        for purpose in ("development", "evaluation")
        for seed in subset_settings[f"{purpose}_seeds"]
    }
    all_ids = [sample_id for subset in subsets.values() for sample_id in subset.sample_ids]
    assert len(set(all_ids)) == len(all_ids), "Development and reserved subsets must be disjoint."
    assert config["evaluation"]["fit_population"] == "full_unlabeled_dataset"

    active = {seed: subsets[seed] for seed in subset_settings[f"{phase}_seeds"]}
    graphs, scoring_spaces = {}, {}
    condition_budgets = [(condition, OptimizationBudget(condition["max_objective_evaluations"], condition["max_shots"]))
                         for condition in conditions]
    budget_checks = []
    for seed, subset in active.items():
        coordinates, fit = prepare_representation(subset, **representation, input_metadata=None)
        graph = build_similarity_graph(coordinates, graph_config, representation_metadata=fit)
        graphs[seed] = graph
        scoring_spaces[seed] = prepare_evaluation_space(
            features, method=config["evaluation"]["method"], evaluation_features=subset,
        )
        problem = QAOAObjective(graph, penalty=qaoa_settings["penalty"], p=qaoa_settings["p"]).problem()
        shifts = problem.gradient_factory(angles, problem.spec).bound.objective_evaluations
        required_evaluations = 1 + config["minimum_adam_updates"] * (shifts + 1)
        for condition, budget in condition_budgets:
            required_shots = required_evaluations * condition["optimization_shots"]
            if required_evaluations > budget.max_objective_evaluations or required_shots > budget.max_shots:
                raise ValueError(f"Subset {seed}, {condition['name']}: the cap cannot cover the planned Adam updates.")
            budget_checks.append({
                "subset_seed": seed, "condition": condition["name"], "shifts_per_gradient": shifts,
                "evaluations_for_planned_updates": required_evaluations, "shots_for_planned_updates": required_shots,
            })
    budgets = {condition["name"]: budget for condition, budget in condition_budgets}
    return _OptimizerCases(checksum, diagnoses, active, graphs, scoring_spaces, budgets, budget_checks)


def _run_attempts(root, config, phase, output, protocol_sha256, graph_config, angles, cases):
    representation = config["representation"]
    qaoa_settings = config["qaoa"]
    conditions = config["conditions"]
    repeats = config["repeats"][:1] if phase == "development" else config["repeats"]
    records = []
    for subset_seed, subset in cases.subsets.items():
        dataset = {
            "id": config["dataset"]["id"], "sha256": cases.checksum,
            "selection": {"seed": subset_seed, "n_samples": len(subset.sample_ids), "labels_used": False},
        }
        for condition in conditions:
            name = condition["name"]
            for repeat, seeds in enumerate(repeats, start=1):
                qaoa = QAOAConfig(
                    p=qaoa_settings["p"], penalty=qaoa_settings["penalty"],
                    optimization_shots=condition["optimization_shots"], final_shots=qaoa_settings["final_shots"],
                    seed=optimizer_run_seed(seeds["qaoa_seed"], subset_seed),
                )
                for method in config["optimizers"]:
                    optimizer = OptimizerConfig(**method, seed=optimizer_run_seed(seeds["optimizer_seed"], subset_seed))
                    record = run_qaoa_experiment(
                        subset, dataset=dataset, config=qaoa, graph_config=graph_config, optimizer=optimizer,
                        budget=cases.budgets[name], initial_parameters=angles, **representation,
                        representation_metadata={"study": config["name"], "phase": phase, "condition": name,
                                                 "repeat": repeat, "protocol_sha256": protocol_sha256},
                        evaluation_space=cases.scoring_spaces[subset_seed],
                        evaluation_labels=cases.diagnoses if phase == "evaluation" else None,
                        project_root=root, output_dir=output / "runs",
                    )
                    recorded_graph = record["outputs"].get("graph")
                    if recorded_graph is not None:
                        expected_graph = cases.graphs[subset_seed]
                        assert tuple(recorded_graph["sample_ids"]) == expected_graph.sample_ids
                        np.testing.assert_array_equal(recorded_graph["weights"], expected_graph.weights)
                    records.append(record)
                    print(subset_seed, name, repeat, optimizer.method, record["status"], record["run_id"])
    return records


def _unused(cap, used):
    return None if used is None else cap - used


def _export_attempts(records, graphs, penalty, output):
    optima, diagnostics = {}, []
    for seed, graph in graphs.items():
        started = perf_counter()
        exact = exact_solve(graph, penalty)
        elapsed = perf_counter() - started
        optima[seed] = exact
        diagnostics.append({
            "subset_seed": seed, "sample_ids": json.dumps(graph.sample_ids), "penalty": exact.penalty,
            "unconstrained_optimum": exact.unconstrained_cost, "two_group_optimum": exact.best_valid_cost,
            "assignments_evaluated": 2 ** exact.n, "circuit_executions": 0, "shots": 0, "seconds": elapsed,
        })
    pd.DataFrame(diagnostics).to_csv(output / "exact_diagnostics.csv", index=False)

    attempt_rows, trace_rows = [], []
    for record in records:
        cfg = record["configuration"]
        case = cfg["representation"]["input_metadata"]
        run_id = record["run_id"]
        seed = record["dataset"]["selection"]["seed"]
        qaoa = record["outputs"].get("qaoa") or {}
        run = qaoa.get("optimizer_run") or {}
        solver = record["outputs"].get("solver") or {}
        assignment_cost = solver.get("objective_value")
        valid = record["validity"]["valid"]
        gap = optima[seed].gap_to_best_valid(solver["labels"], assignment_cost) if valid else None
        training = record["resources"]["training"]
        final = record["resources"]["final"]
        usage_by_purpose = run.get("usage_by_purpose", {}) if run.get("accounting_complete") else {}
        attempt_rows.append({
            "run_id": run_id, "phase": case["phase"], "condition": case["condition"], "repeat": case["repeat"],
            "subset_seed": seed, "optimizer": cfg["optimizer"]["method"],
            "optimizer_seed": record["seeds"]["optimizer"], "qaoa_root_seed": record["seeds"]["qaoa_root"],
            "training_sampling_seed": record["seeds"]["optimization_sampling"],
            "final_sampling_seed": record["seeds"]["final_sampling"],
            "status": record["status"], "valid": valid,
            "reason": record["failure_reason"] or record["validity"]["reason"],
            "outcome": "failed" if record["status"] == "failed" else "valid" if valid else "invalid",
            "termination": run.get("result", {}).get("termination_reason"),
            "completed_updates": run.get("completed_updates"), "restart_index": run.get("restart_index"),
            "accounting_complete": run.get("accounting_complete"),
            "training_expectation_estimate": run.get("result", {}).get("loss"),
            "returned_angles_exact_expectation": qaoa.get("ideal_expected_cost"),
            "final_sampled_mean_cost": (qaoa.get("final_sampling") or {}).get("sampled_mean_cost"),
            "selected_assignment_cost": assignment_cost, "gap_to_two_group_optimum": gap,
            "optimizer_seconds": run.get("elapsed_seconds"),
            "pipeline_seconds": record["timing"]["end_to_end_seconds"],
            **{f"training_{key}": value for key, value in training.items()},
            **{f"{purpose}_evaluations": usage_by_purpose.get(purpose, {}).get("objective_evaluations")
               for purpose in ("optimization", "gradient", "monitoring", "calibration")},
            "unused_evaluations": _unused(cfg["budget"]["max_objective_evaluations"], training["objective_evaluations"]),
            "unused_training_shots": _unused(cfg["budget"]["max_shots"], training["shots"]),
            "final_circuits": final["circuit_executions"], "final_shots": final["shots"],
            **{key: score["value"] for key, score in record["metrics"].items()},
            **{f"{key}_reason": score["reason"] for key, score in record["metrics"].items()},
        })
        if run and run["accounting_complete"]:
            for point, seconds in zip(run["trace"], run["trace_elapsed_seconds"], strict=True):
                if (point["kind"] == "objective" and point["status"] == "completed"
                        and point["purpose"] in ("optimization", "monitoring")):
                    trace_rows.append({
                        "run_id": run_id, "condition": case["condition"], "optimizer": cfg["optimizer"]["method"],
                        "subset_seed": seed, "repeat": case["repeat"], "loss": point["loss"], "seconds": seconds,
                        **point["cumulative_resources"],
                    })
    attempts = pd.DataFrame(attempt_rows)
    attempts.to_csv(output / "attempts.csv", index=False)
    progress = pd.DataFrame(trace_rows)
    progress.to_csv(output / "convergence.csv", index=False)
    return attempts, progress


def _summarize_attempts(attempts, output):
    feasible_cost = attempts["selected_assignment_cost"].where(attempts["outcome"].eq("valid"))
    by_method = attempts.assign(feasible_cost=feasible_cost).groupby(["condition", "optimizer"], sort=False)
    summary = by_method.agg(
        attempts=("run_id", "size"),
        valid=("outcome", lambda states: states.eq("valid").sum()),
        invalid=("outcome", lambda states: states.eq("invalid").sum()),
        failed=("outcome", lambda states: states.eq("failed").sum()),
        silhouette=("silhouette", "median"), silhouette_n=("silhouette", "count"),
        ari=("ari", "median"), ari_n=("ari", "count"),
        median_exact_expectation=("returned_angles_exact_expectation", "median"),
        median_selected_assignment_cost=("feasible_cost", "median"),
        median_evaluations=("training_objective_evaluations", "median"),
        median_circuits=("training_circuit_executions", "median"),
        median_shots=("training_shots", "median"), median_optimizer_seconds=("optimizer_seconds", "median"),
    )
    summary.to_csv(output / "summary.csv")
    return summary


def _plot_convergence(progress, conditions, phase, output):
    colors = {"cobyla": "tab:blue", "spsa": "tab:orange", "adam": "tab:green"}
    for condition in conditions:
        name = condition["name"]
        traces = progress[progress["condition"].eq(name)] if not progress.empty else progress
        if traces.empty:
            continue
        axes = [("objective_evaluations", "Objective evaluations"), ("circuit_executions", "Circuit executions"),
                ("seconds", "Optimizer wall time (s)")]
        if condition["optimization_shots"]:
            axes.append(("shots", "Training shots"))
        fig, panels = plt.subplots(1, len(axes), figsize=(3.6 * len(axes), 3.5), layout="constrained")
        for ax, (field, label) in zip(panels, axes):
            for method, group in traces.groupby("optimizer", sort=False):
                for i, (_, trace) in enumerate(group.groupby("run_id", sort=False)):
                    ax.plot(trace[field], trace["loss"], marker=".", markersize=2,
                            color=colors[method], alpha=0.65, label=method.upper() if i == 0 else None)
            ax.set(xlabel=label, ylabel="Training objective estimate")
        panels[0].legend()
        fig.suptitle(f"{name.replace('_', ' ').title()} | {phase} | one curve per attempt")
        fig.savefig(output / f"convergence_{name}.png", dpi=150)
        plt.close(fig)


def run_optimizer_study(project_root: str | Path, *, phase: str = "evaluation"):
    """Run the declared optimizer experiment and save its tables, figures and v1 records."""
    root = Path(project_root).resolve()
    config_path = root / "configs/optimizer_comparison.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    protocol_sha256 = file_sha256(config_path)
    if phase not in ("development", "evaluation"):
        raise ValueError("Set QCLUSTER_OPTIMIZER_PHASE to development or evaluation.")
    graph = GraphConfig(**config["graph"])
    angles = np.asarray(config["qaoa"]["initial_parameters"], dtype=float)
    cases = _prepare_cases(root, config, phase, graph, angles)
    output = root / "results/optimizer_comparison" / f"{phase}-{uuid4().hex}"
    output.mkdir(parents=True)
    (output / config_path.name).write_bytes(config_path.read_bytes())
    records = _run_attempts(root, config, phase, output, protocol_sha256, graph, angles, cases)
    preflight = pd.DataFrame(cases.budget_checks)
    preflight.to_csv(output / "budget_preflight.csv", index=False)
    attempts, progress = _export_attempts(records, cases.graphs, config["qaoa"]["penalty"], output)
    summary = _summarize_attempts(attempts, output)
    _plot_convergence(progress, config["conditions"], phase, output)
    return output, preflight, summary
