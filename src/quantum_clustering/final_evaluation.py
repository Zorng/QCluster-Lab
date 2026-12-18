"""Assemble the final WDBC evaluation with the existing matched protocols (Notebook 19)."""

import json
from itertools import product
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd

from .comparison import file_sha256
from .data import EvaluationLabels, FeatureData, load_wdbc, select_subset
from .evaluation import EvaluationSpace, evaluate_ari, evaluate_silhouette
from .final_evaluation_figures import (
    plot_example_circuit, plot_five_method_summary, plot_fixed_angle_measurements, plot_frozen_noise,
    plot_matched_subsets, plot_optimizer_measurements, plot_optimizer_summary, plot_readout_pairs,
)
from .graphs import GraphConfig
from .interfaces import OptimizationBudget, SolverResult, WeightedGraph
from .kmeans import KMeansConfig, run_kmeans_experiment
from .noise import QAOANoise, ReadoutError
from .optimizer_study import optimizer_run_seed
from .optimizers import OptimizerConfig
from .pca import FittedPCA
from .preprocessing import FittedScaler, fit_scaler
from .qaoa import QAOAConfig, QAOAObjective, canonical_partition, run_qaoa_experiment
from .run_records import code_provenance, feature_identity, load_run, software_versions, summary_rows
from .spectral import SpectralConfig, run_spectral_experiment


CLUSTERING_LABELS = {
    "kmeans": "K-Means", "spectral": "Spectral clustering",
    "qaoa_cobyla": "QAOA + COBYLA", "qaoa_spsa": "QAOA + SPSA", "qaoa_adam": "QAOA + Adam",
}
METHOD_ORDER = list(CLUSTERING_LABELS)
METRIC_LABELS = {"silhouette": "Silhouette", "ari": "ARI"}
READOUT_CONDITION = "readout_finite_shot"
OPTIMIZER_LABELS = {"cobyla": "COBYLA", "spsa": "SPSA", "adam": "Adam"}
TRAINING_LABELS = {"exact_reference": "Exact training", "ideal_finite_shot": "Ideal finite shot",
                   READOUT_CONDITION: "Readout-noisy finite shot"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _study_directory(root, source_index, override, index_key, parent, pattern, required_file, variable):
    if override or index_key in source_index:
        return root / (override or source_index[index_key])
    candidates = sorted(p for p in (root / parent).glob(pattern) if (p / required_file).is_file())
    if len(candidates) != 1:
        found = ", ".join(p.name for p in candidates) or "none"
        raise ValueError(f"Choose one study with {variable}. Matching folders: {found}")
    return candidates[0]


def _resolve_sources(root, source_index_path, optimizer_source, noise_source):
    index_path = root / (source_index_path or "results/report-issue-20/source_runs.json")
    source_index = read_json(index_path) if source_index_path or index_path.is_file() else {}
    optimizer_dir = _study_directory(
        root, source_index, optimizer_source, "optimizer_directory", "results/optimizer_comparison", "evaluation-*",
        "optimizer_comparison.json", "QCLUSTER_FINAL_OPTIMIZER_DIR",
    )
    noise_dir = _study_directory(
        root, source_index, noise_source, "noise_directory", "results/noise_experiments", "study-*",
        "wdbc_attempts.csv", "QCLUSTER_FINAL_NOISE_DIR",
    )
    if not (noise_dir / "wdbc_attempts.csv").is_file():
        raise FileNotFoundError("Run Notebook 17 with WDBC replay enabled and select that study.")
    print(f"Optimizer study: {optimizer_dir.name}")
    print(f"WDBC noise study: {noise_dir.name}")
    return optimizer_dir, noise_dir


def require_grid(observed, expected, study):
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError(f"{study} needs one complete set of matched attempts, with no duplicate conditions.")


def attempts_frame(records):
    rows = summary_rows(records)
    for row, record in zip(rows, records):
        row["subset_seed"] = record["dataset"].get("selection", {}).get("seed")
        row["sample_count"] = len(record["sample_ids"])
        row["outcome"] = "failed" if row["status"] == "failed" else ("valid" if row["valid"] else "invalid")
    frame = pd.DataFrame(rows)
    frame["metric_silhouette"] = pd.to_numeric(frame["metric_silhouette"])
    frame["metric_ari"] = pd.to_numeric(frame["metric_ari"])
    return frame


def outcome_counts(frame, groups):
    return (
        frame.groupby([*groups, "outcome"], sort=False).size().unstack(fill_value=0)
        .reindex(columns=["valid", "invalid", "failed"], fill_value=0)
    )


def _load_optimizer_study(optimizer_dir):
    optimizer_config = read_json(optimizer_dir / "optimizer_comparison.json")
    optimizer_paths = sorted(optimizer_dir.glob("runs/run-*/record.json"))
    if not optimizer_paths:
        raise FileNotFoundError(f"No saved optimizer run records in {optimizer_dir}.")
    optimizer_records = [load_run(p) for p in optimizer_paths]
    paired_ideal = {
        record["run_id"]: record for record in optimizer_records
        if record["configuration"]["representation"]["input_metadata"]["condition"] == "ideal_finite_shot"
    }
    if not paired_ideal:
        raise ValueError("Select a Notebook 16 study with ideal finite-shot evaluation records.")
    for record in paired_ideal.values():
        config = record["configuration"]
        case = config["representation"]["input_metadata"]
        if (case["phase"] != "evaluation" or case["study"] != optimizer_config["name"]
                or record["dataset"]["sha256"] != optimizer_config["dataset"]["sha256"]
                or config["qaoa"]["optimization_shots"] <= 0 or config["execution"]["noise"] is not None):
            raise ValueError(f"Expected an ideal finite-shot WDBC evaluation run: {record['run_id']}")
    require_grid(
        [(r["configuration"]["optimizer"]["method"], r["dataset"]["selection"]["seed"],
          r["configuration"]["representation"]["input_metadata"]["repeat"]) for r in paired_ideal.values()],
        set(product([o["method"] for o in optimizer_config["optimizers"]],
                    optimizer_config["subsets"]["evaluation_seeds"],
                    range(1, len(optimizer_config["repeats"]) + 1))),
        "Notebook 16 ideal finite-shot comparison",
    )


    optimizer_methods = [entry["method"] for entry in optimizer_config["optimizers"]]
    if set(optimizer_methods) != {"cobyla", "spsa", "adam"}:
        raise ValueError("The five-method comparison needs all three QAOA optimizers.")
    return optimizer_config, optimizer_paths, optimizer_records, paired_ideal


def saved_scoring(record):
    payload = record["outputs"]["evaluation"]
    features = FeatureData(tuple(payload["sample_ids"]), tuple(payload["feature_names"]),
                           np.asarray(payload["X"], dtype=float))
    if feature_identity(features) != record["configuration"]["evaluation"]["identity"]:
        raise ValueError(f"The saved scoring coordinates differ for {record['run_id']}.")
    raw_labels = payload.get("reference_labels")
    labels = None if raw_labels is None else EvaluationLabels(
        tuple(raw_labels["sample_ids"]), tuple(raw_labels["diagnosis"]),
    )
    return features, labels


def restore_clustering_features(inputs, fit):
    if fit["scaler"] is not None:
        inputs = FittedScaler.from_dict(fit["scaler"]).transform(inputs)
    if fit["pca"] is not None:
        inputs = FittedPCA.from_dict(fit["pca"]).transform(inputs)
    return inputs


def _validate_matched_subset(matched, subset, scoring, representation, n_clusters, seed):
    expected_input = feature_identity(subset)["input_sha256"]
    expected_geometry = scoring.to_dict()
    for record in matched:
        config = record["configuration"]
        if (record["sample_ids"] != list(subset.sample_ids)
                or record["dataset"]["input_sha256"] != expected_input
                or config["evaluation"] != expected_geometry
                or any(config["representation"][key] != value for key, value in representation.items())
                or config["solver"]["n_clusters"] != n_clusters):
            raise ValueError(f"Clustering inputs or scoring space differ for {record['run_id']}.")

    fits = [r["outputs"]["representation"]["fit"] for r in matched
            if r["outputs"].get("representation") is not None]
    if fits:
        expected = restore_clustering_features(subset, fits[0])
        for fit in fits[1:]:
            transformed = restore_clustering_features(subset, fit)
            if transformed.feature_names != expected.feature_names or not np.allclose(
                transformed.X, expected.X, rtol=0, atol=1e-10,
            ):
                raise ValueError(f"Preprocessed clustering features differ for WDBC subset {seed}.")
    graphs = [r["outputs"]["graph"] for r in matched if r["outputs"].get("graph") is not None]
    for graph in graphs[1:]:
        if graph["sample_ids"] != graphs[0]["sample_ids"] or not np.allclose(
            graph["weights"], graphs[0]["weights"], rtol=0, atol=1e-10,
        ):
            raise ValueError(f"Spectral and QAOA graph weights differ for WDBC subset {seed}.")


def _run_matched_comparison(root, optimizer_config, output):
    # The added seeds follow Notebook 16's first two seeds in ascending order,
    # skipping draws whose sample IDs overlapped a previously selected subset.
    subset_seeds = [4801, 4802, 4803, 4808, 4811, 4812, 4816, 4817]
    subset_size = optimizer_config["subsets"]["n_samples"]
    development_seeds = optimizer_config["subsets"]["development_seeds"]
    dataset_config = optimizer_config["dataset"]
    wdbc_path = root / dataset_config["path"]
    if file_sha256(wdbc_path) != dataset_config["sha256"]:
        raise ValueError("WDBC checksum differs from the optimizer protocol.")
    features, diagnoses = load_wdbc(wdbc_path)
    subsets = {seed: select_subset(features, subset_size, seed) for seed in subset_seeds}
    development_ids = [
        sample_id for seed in development_seeds
        for sample_id in select_subset(features, subset_size, seed).sample_ids
    ]
    selected_ids = development_ids + [sample_id for subset in subsets.values() for sample_id in subset.sample_ids]
    if len(set(selected_ids)) != len(selected_ids):
        raise ValueError("Development and final evaluation subsets must be disjoint.")

    ideal = next(c for c in optimizer_config["conditions"] if c["name"] == "ideal_finite_shot")
    budget = OptimizationBudget(ideal["max_objective_evaluations"], ideal["max_shots"])
    qaoa_settings = optimizer_config["qaoa"]
    representation = optimizer_config["representation"]
    evaluation = optimizer_config["evaluation"]
    if evaluation["fit_population"] != "full_unlabeled_dataset":
        raise ValueError("The five-method study requires the common full-dataset scoring fit.")
    evaluation_scaler = fit_scaler(features, evaluation["method"])
    graph_config = GraphConfig(**optimizer_config["graph"])
    classical_settings = read_json(root / "configs/end_to_end_comparison.json")
    kmeans = KMeansConfig(**classical_settings["kmeans"])
    spectral = SpectralConfig(n_clusters=kmeans.n_clusters, kmeans=kmeans)

    matched_protocol = {
        **optimizer_config,
        "name": "matched_five_method_wdbc",
        "subsets": {**optimizer_config["subsets"], "evaluation_seeds": subset_seeds},
        "conditions": [ideal],
        "kmeans": classical_settings["kmeans"],
        "spectral": {"n_clusters": spectral.n_clusters, "embedding_kmeans": classical_settings["kmeans"]},
    }
    protocol_path = output / "matched_method_protocol.json"
    protocol_path.write_text(json.dumps(matched_protocol, indent=2) + "\n", encoding="utf-8")
    protocol_sha256 = file_sha256(protocol_path)
    matched_runs = output / "matched_runs"

    comparison_records = []
    for seed, subset in subsets.items():
        scoring = EvaluationSpace(evaluation_scaler.transform(subset), evaluation_scaler)
        dataset = {
            "id": dataset_config["id"], "sha256": dataset_config["sha256"],
            "selection": {"seed": seed, "n_samples": len(subset.sample_ids), "labels_used": False},
        }
        common = dict(dataset=dataset, **representation, evaluation_space=scoring, evaluation_labels=diagnoses,
                      project_root=root, output_dir=matched_runs)
        metadata = {"study": matched_protocol["name"], "protocol_sha256": protocol_sha256}
        matched = [
            run_kmeans_experiment(subset, config=kmeans, representation_metadata=metadata, **common),
            run_spectral_experiment(subset, config=spectral, graph_config=graph_config,
                                    representation_metadata=metadata, **common),
        ]
        for repeat, seeds in enumerate(optimizer_config["repeats"], start=1):
            qaoa = QAOAConfig(
                p=qaoa_settings["p"], penalty=qaoa_settings["penalty"], final_shots=qaoa_settings["final_shots"],
                optimization_shots=ideal["optimization_shots"], seed=optimizer_run_seed(seeds["qaoa_seed"], seed),
            )
            for settings in optimizer_config["optimizers"]:
                optimizer = OptimizerConfig(**settings, seed=optimizer_run_seed(seeds["optimizer_seed"], seed))
                matched.append(run_qaoa_experiment(
                    subset, config=qaoa, graph_config=graph_config, optimizer=optimizer, budget=budget,
                    initial_parameters=qaoa_settings["initial_parameters"],
                    representation_metadata={**metadata, "condition": ideal["name"], "repeat": repeat},
                    **common,
                ))

        _validate_matched_subset(matched, subset, scoring, representation, kmeans.n_clusters, seed)
        comparison_records.extend(matched)

    comparison_paths = [matched_runs / record["run_id"] / "record.json" for record in comparison_records]
    return subset_seeds, protocol_path, protocol_sha256, comparison_records, comparison_paths


def _summarize_matched(comparison_records, subset_seeds, repeat_count):
    method_order = METHOD_ORDER
    comparison = attempts_frame(comparison_records)
    comparison["method"] = [
        f"qaoa_{r['configuration']['optimizer']['method']}" if method == "qaoa" else method
        for method, r in zip(comparison["method"], comparison_records, strict=True)
    ]
    comparison["repeat"] = [
        r["configuration"]["representation"]["input_metadata"].get("repeat") for r in comparison_records
    ]
    expected_attempts = {
        (seed, method, repeat) for seed in subset_seeds for method in method_order
        for repeat in (range(1, repeat_count + 1) if method.startswith("qaoa_") else [0])
    }
    require_grid(
        list(comparison.assign(repeat=comparison["repeat"].fillna(0).astype(int))
             [["subset_seed", "method", "repeat"]].itertuples(index=False, name=None)),
        expected_attempts, "Five-method comparison",
    )
    # Compare time to a valid partition. All attempt times remain in the original table.
    valid_partition_seconds = comparison["end_to_end_seconds"].where(comparison["outcome"].eq("valid"))
    comparison_by_subset = comparison.assign(valid_partition_seconds=valid_partition_seconds).groupby(
        ["subset_seed", "method"]
    ).agg(
        silhouette=("metric_silhouette", "median"),
        ari=("metric_ari", "median"),
        scored_silhouette_runs=("metric_silhouette", "count"),
        scored_ari_runs=("metric_ari", "count"),
        runtime_seconds=("valid_partition_seconds", "median"),
        timed_valid_runs=("valid_partition_seconds", "count"),
    ).reindex(pd.MultiIndex.from_product([subset_seeds, method_order], names=["subset_seed", "method"]))

    # Match the subset set independently for each measure.
    measurements = comparison_by_subset[["silhouette", "ari", "runtime_seconds"]]
    paired_measurements = measurements.where(measurements.notna().groupby(level="subset_seed").transform("all"))
    comparison_summary = outcome_counts(comparison, ["method"]).join(
        paired_measurements.groupby("method").agg(
            silhouette_median=("silhouette", "median"), silhouette_subsets=("silhouette", "count"),
            silhouette_min=("silhouette", "min"), silhouette_max=("silhouette", "max"),
            ari_median=("ari", "median"), ari_subsets=("ari", "count"),
            ari_min=("ari", "min"), ari_max=("ari", "max"),
            runtime_seconds_median=("runtime_seconds", "median"),
            runtime_seconds_subsets=("runtime_seconds", "count"),
            runtime_seconds_min=("runtime_seconds", "min"),
            runtime_seconds_max=("runtime_seconds", "max"),
        )
    ).reindex(method_order)
    return comparison, comparison_by_subset, paired_measurements, comparison_summary


def _matched_tables(comparison_by_subset, subset_seeds):
    method_order = METHOD_ORDER
    metric_labels = METRIC_LABELS
    score_tables = {}
    lead_counts = {}
    for metric, label in metric_labels.items():
        scores = comparison_by_subset[metric].unstack("method").reindex(index=subset_seeds, columns=method_order)
        score_tables[metric] = scores
        complete = scores.dropna()
        best = complete.sub(complete.max(axis=1), axis=0).abs().le(1e-12)
        sole = best.sum(axis=1).eq(1)
        lead_counts[metric] = pd.DataFrame({
            "Sole first": best.loc[sole].sum(),
            "Tied first": best.loc[~sole].sum(),
        }).rename_axis("Method")

    runtime_table = comparison_by_subset["runtime_seconds"].unstack("method").reindex(
        index=subset_seeds, columns=method_order,
    )
    return score_tables, lead_counts, runtime_table


def _load_readout_training(root, optimizer_dir, noise_dir, optimizer_config, paired_ideal, enable_training):
    readout_condition = READOUT_CONDITION
    noise_config_path = noise_dir / "noise_experiments.json"
    noise_settings = read_json(noise_config_path)["readout_noise"]
    noise_digest = file_sha256(noise_config_path)
    readout_study = root / "results/optimizer_comparison/readout_training" / f"{optimizer_dir.name}-{noise_digest[:12]}"
    readout_index = readout_study / "source_runs.json"
    wdbc_path = root / optimizer_config["dataset"]["path"]


    def readout_model(n):
        return QAOANoise(
            readout=tuple(ReadoutError(**row) for row in noise_settings["wires"][:n]),
            readout_source=noise_settings["source"],
        )


    def run_readout_training():
        if file_sha256(wdbc_path) != optimizer_config["dataset"]["sha256"]:
            raise ValueError("WDBC checksum differs from the paired optimizer study.")
        features, diagnoses = load_wdbc(wdbc_path)
        scaler = fit_scaler(features, optimizer_config["evaluation"]["method"])
        subsets, scoring_spaces = {}, {}
        batch = readout_study / f"batch-{uuid4().hex}"
        batch.mkdir(parents=True)
        (batch / noise_config_path.name).write_bytes(noise_config_path.read_bytes())
        paths = []
        for ideal_id, ideal_record in paired_ideal.items():
            config = ideal_record["configuration"]
            seed = ideal_record["dataset"]["selection"]["seed"]
            count = len(ideal_record["sample_ids"])
            if seed not in subsets:
                subsets[seed] = select_subset(features, count, seed)
                scoring_spaces[seed] = EvaluationSpace(scaler.transform(subsets[seed]), scaler)
            subset, scoring = subsets[seed], scoring_spaces[seed]
            if (list(subset.sample_ids) != ideal_record["sample_ids"]
                    or feature_identity(subset)["input_sha256"] != ideal_record["dataset"]["input_sha256"]
                    or scoring.to_dict()["identity"] != config["evaluation"]["identity"]):
                raise ValueError(f"WDBC inputs or scoring geometry differ from the paired run {ideal_id}.")

            qaoa = QAOAConfig(**{key: config["qaoa"][key]
                                for key in ("p", "penalty", "optimization_shots", "final_shots", "seed")})
            optimizer_config_saved = config["optimizer"]
            optimizer = OptimizerConfig(**{key: optimizer_config_saved[key] for key in ("method", "settings", "seed")})
            representation = config["representation"]
            record = run_qaoa_experiment(
                subset, dataset=ideal_record["dataset"], config=qaoa, graph_config=GraphConfig(**config["graph"]),
                optimizer=optimizer, budget=OptimizationBudget(**config["budget"]),
                initial_parameters=config["parameters"]["initial"], scaling=representation["scaling"],
                pca_components=representation["pca_components"],
                representation_metadata={**representation["input_metadata"], "condition": readout_condition,
                                         "paired_ideal_run_id": ideal_id, "readout_config_sha256": noise_digest},
                evaluation_space=scoring, evaluation_labels=diagnoses, noise=readout_model(count),
                project_root=root, output_dir=batch / "runs",
            )
            paths.append((batch / "runs" / record["run_id"] / "record.json").relative_to(readout_study).as_posix())
            print(seed, optimizer.method.upper(), record["status"], record["run_id"])

        # Publish the complete batch only after all attempts have a saved record.
        batch_index = batch / "source_runs.json"
        batch_index.write_text(json.dumps(paths, indent=2) + "\n", encoding="utf-8")
        batch_index.replace(readout_index)


    if not readout_index.is_file() and wdbc_path.is_file() and enable_training:
        print("Running the matched ibm_boston readout-only training condition.")
        run_readout_training()

    readout_paths = []
    readout_records = []
    if readout_index.is_file():
        readout_paths = [readout_study / p for p in read_json(readout_index)]
        readout_records = [load_run(p) for p in readout_paths]
        readout_pairs = []
        for record in readout_records:
            cfg = record["configuration"]
            meta = cfg["representation"]["input_metadata"]
            ideal_id = meta["paired_ideal_run_id"]
            if ideal_id not in paired_ideal or meta["readout_config_sha256"] != noise_digest:
                raise ValueError("Saved readout training uses a different optimizer study or noise snapshot.")
            original = paired_ideal[ideal_id]
            original_cfg = original["configuration"]
            graph = record["outputs"].get("graph")
            original_graph = original["outputs"].get("graph")
            if (record["sample_ids"] != original["sample_ids"]
                    or record["dataset"]["input_sha256"] != original["dataset"]["input_sha256"]
                    or record["seeds"] != original["seeds"]
                    or any(cfg[key] != original_cfg[key] for key in ("qaoa", "optimizer", "budget", "parameters", "graph", "objective"))
                    or cfg["evaluation"]["identity"] != original_cfg["evaluation"]["identity"]
                    or cfg["execution"]["noise"] != readout_model(len(record["sample_ids"])).to_dict()
                    or (graph is not None and original_graph is not None and graph["weights"] != original_graph["weights"])):
                raise ValueError(f"Readout settings or matched inputs differ for {record['run_id']}.")
            readout_pairs.append(ideal_id)
        if len(readout_pairs) != len(paired_ideal) or set(readout_pairs) != set(paired_ideal):
            raise ValueError("Expected one saved readout attempt for every ideal finite-shot attempt.")
        print(f"Using {len(readout_records)} matched readout-noisy training records.")
    else:
        print("Readout training unavailable. Supply the matching WDBC file and run with QCLUSTER_RUN_READOUT_TRAINING=1.")
    return readout_index, readout_paths, readout_records


def _summarize_optimizers(optimizer_records, optimizer_config, has_readout):
    readout_condition = READOUT_CONDITION
    optimizer = attempts_frame(optimizer_records)
    optimizer_fields = []
    for record in optimizer_records:
        config = record["configuration"]
        meta = config["representation"]["input_metadata"]
        if meta["phase"] != "evaluation" or meta["study"] != optimizer_config["name"]:
            raise ValueError("Select Notebook 16 evaluation runs, separate from optimizer development.")
        qaoa = record["outputs"].get("qaoa") or {}
        training = record["resources"]["training"]
        used = training.get("objective_evaluations")
        cap = config["budget"]["max_objective_evaluations"]
        expectation = qaoa.get("exact_probability_expectation") or {}
        optimizer_fields.append({
            "training": meta["condition"],
            "optimizer": config["optimizer"]["method"],
            "repeat": meta["repeat"],
            "exact_expectation": expectation.get("value", qaoa.get("ideal_expected_cost")),
            "expectation_distribution": expectation.get("distribution"),
            "paired_ideal_run_id": meta.get("paired_ideal_run_id"),
            "sampled_cost": (qaoa.get("final_sampling") or {}).get("sampled_mean_cost"),
            "training_evaluations": used,
            "unused_evaluations": None if used is None else cap - used,
            "training_circuits": training["circuit_executions"],
            "training_shots": training["shots"],
            "optimizer_seconds": (qaoa.get("optimizer_run") or {}).get("elapsed_seconds"),
            "final_shots": record["resources"]["final"]["shots"],
        })
    optimizer = optimizer.join(pd.DataFrame(optimizer_fields))
    optimizer_groups = ["training", "optimizer"]
    conditions = [c["name"] for c in optimizer_config["conditions"]]
    if has_readout:
        conditions.append(readout_condition)
    methods = [o["method"] for o in optimizer_config["optimizers"]]
    require_grid(
        list(optimizer[["training", "optimizer", "subset_seed", "repeat"]].itertuples(index=False, name=None)),
        set(product(conditions, methods, optimizer_config["subsets"]["evaluation_seeds"],
                    range(1, len(optimizer_config["repeats"]) + 1))),
        "Notebook 16",
    )
    for column in ("exact_expectation", "sampled_cost", "assignment_cost", "training_evaluations",
                   "unused_evaluations", "training_circuits", "training_shots", "optimizer_seconds", "final_shots"):
        optimizer[column] = pd.to_numeric(optimizer[column])
    optimizer_summary = outcome_counts(optimizer, optimizer_groups).join(
        optimizer.groupby(optimizer_groups).agg(
            exact_expectation=("exact_expectation", "median"),
            selected_cost=("assignment_cost", "median"),
            silhouette=("metric_silhouette", "median"),
            silhouette_n=("metric_silhouette", "count"),
            ari=("metric_ari", "median"),
            ari_n=("metric_ari", "count"),
            evaluations=("training_evaluations", "median"),
            unused_evaluations=("unused_evaluations", "median"),
            circuits=("training_circuits", "median"),
            training_shots=("training_shots", "median"),
            final_shots=("final_shots", "median"),
            optimizer_seconds=("optimizer_seconds", "median"),
        )
    ).reindex(pd.MultiIndex.from_product([conditions, methods], names=optimizer_groups))
    return optimizer, optimizer_summary, methods, conditions


def _pair_readout_runs(optimizer, output):
    readout_condition = READOUT_CONDITION
    pair_keys = ["paired_ideal_run_id", "optimizer", "subset_seed", "repeat"]
    pair_fields = ["outcome", "exact_expectation", "training_evaluations", "metric_silhouette", "metric_ari"]
    ideal_pairs = (
        optimizer.loc[optimizer["training"].eq("ideal_finite_shot"), ["run_id", *pair_keys[1:], *pair_fields]]
        .rename(columns={"run_id": "paired_ideal_run_id", **{field: f"ideal_{field}" for field in pair_fields}})
    )
    readout_pairs = (
        optimizer.loc[optimizer["training"].eq(readout_condition), ["run_id", *pair_keys, *pair_fields]]
        .rename(columns={"run_id": "readout_run_id", **{field: f"readout_{field}" for field in pair_fields}})
    )
    optimizer_pairs = readout_pairs.merge(ideal_pairs, on=pair_keys, how="left", validate="one_to_one", indicator=True)
    if not optimizer_pairs["_merge"].eq("both").all():
        raise ValueError("Each readout result needs its saved ideal match with the same optimizer, subset, and repeat.")
    optimizer_pairs = optimizer_pairs.drop(columns="_merge")
    optimizer_pairs["valid_pair"] = optimizer_pairs["ideal_outcome"].eq("valid") & optimizer_pairs["readout_outcome"].eq("valid")
    for field in pair_fields[1:]:
        optimizer_pairs[f"{field}_change"] = (
            optimizer_pairs[f"readout_{field}"] - optimizer_pairs[f"ideal_{field}"]
        ).where(optimizer_pairs["valid_pair"])
    optimizer_pairs = optimizer_pairs.sort_values(["optimizer", "subset_seed", "repeat"])
    optimizer_pairs.to_csv(output / "optimizer_readout_noise_pairs.csv", index=False)
    return optimizer_pairs


def _optimizer_measurements(optimizer, optimizer_records, optimizer_config, optimizer_summary, output):
    optimizer_labels = OPTIMIZER_LABELS
    training_labels = TRAINING_LABELS
    optimizer_by_id = {r["run_id"]: r for r in optimizer_records}
    final_fields = []
    for run_id in optimizer["run_id"]:
        record = optimizer_by_id[run_id]
        qaoa = record["outputs"].get("qaoa") or {}
        sampling = qaoa.get("final_sampling") or {}
        selected = sampling.get("selected") or {}
        shots = sampling.get("shots")
        hits = selected.get("count")
        final_fields.append({
            "final_readout": "Simulated readout noise" if record["configuration"]["execution"].get("noise") else "Ideal",
            "measurement_shots": shots,
            "selected_bitstring": selected.get("bitstring"),
            "selected_partition_hits": hits,
            "selected_partition_shot_fraction": hits / shots if hits is not None and shots else None,
        })
    final_measurements = optimizer[[
        "run_id", "optimizer", "training", "subset_seed", "repeat", "outcome", "reason",
        "sampled_cost", "assignment_cost", "metric_silhouette", "metric_ari",
    ]].join(pd.DataFrame(final_fields))
    final_measurements.to_csv(output / "optimizer_final_measurements.csv", index=False)

    example_seed = optimizer_config["subsets"]["evaluation_seeds"][0]
    example_repeat = 1
    example = (
        final_measurements.loc[final_measurements["subset_seed"].eq(example_seed) & final_measurements["repeat"].eq(example_repeat)]
        .set_index(["training", "optimizer"]).reindex(optimizer_summary.index).reset_index()
    )
    example_table = pd.DataFrame({
        "Optimizer": example["optimizer"].map(optimizer_labels),
        "Training": example["training"].map(training_labels),
        "Final readout": example["final_readout"],
        "Selected bitstring": example["selected_bitstring"],
        "Selected hits": example["selected_partition_hits"],
        "Final shots": example["measurement_shots"],
        "Silhouette": example["metric_silhouette"],
        "ARI": example["metric_ari"],
    })
    sample_order = optimizer_by_id[example["run_id"].iloc[0]]["sample_ids"]
    return final_measurements, example, example_table, example_seed, example_repeat, sample_order, optimizer_by_id


def noise_condition(record):
    settings = record["configuration"]["execution"]["noise"]
    if settings is None:
        return "Ideal"
    enabled = (settings.get("gate") is not None, settings.get("readout") is not None)
    if enabled == (True, False):
        return "Gate only"
    if enabled == (False, True):
        return "Readout only"
    raise ValueError("Expected a gate-only or readout-only configuration from Notebook 17.")


def score_partition(record, scoring, references):
    solver = record["outputs"].get("solver")
    if solver is None or record["status"] == "failed":
        reason = record["failure_reason"] or record["validity"]["reason"] or "no_saved_partition"
        return {"metric_silhouette": None, "metric_silhouette_reason": reason,
                "metric_ari": None, "metric_ari_reason": reason, "partition": None}
    result = SolverResult(
        sample_ids=tuple(solver["sample_ids"]), labels=solver["labels"], status=solver["status"],
        n_clusters=solver["n_clusters"], reason=solver["reason"], objective_value=solver["objective_value"],
    )
    silhouette = evaluate_silhouette(scoring, result)
    ari = evaluate_ari(result, references)
    partition = canonical_partition("".join(map(str, result.labels))) if result.valid else None
    return {"metric_silhouette": silhouette.value, "metric_silhouette_reason": silhouette.reason,
            "metric_ari": ari.value, "metric_ari_reason": ari.reason, "partition": partition}


def _summarize_fixed_noise(noise_dir, optimizer_by_id):
    noise_config = read_json(noise_dir / "noise_experiments.json")
    noise_paths = []
    noise_records = []
    for path in sorted(noise_dir.glob("runs/run-*/record.json")):
        record = load_run(path)
        if record["dataset"]["id"] == "wdbc":
            noise_paths.append(path)
            noise_records.append(record)
    if not noise_records:
        raise ValueError("Notebook 17 contains only the fixture. Run its WDBC replay first.")
    noise = attempts_frame(noise_records)

    source_ids = {r["configuration"]["parameters"]["source_run_id"] for r in noise_records}
    if len(source_ids) != 1 or not source_ids <= optimizer_by_id.keys():
        raise ValueError("Select the Notebook 16 evaluation directory that supplied the WDBC noise angles.")
    source = optimizer_by_id[next(iter(source_ids))]
    scoring, references = saved_scoring(source)
    score_digest = feature_identity(scoring)["input_sha256"]

    source_config = source["configuration"]
    source_qaoa = source["outputs"]["qaoa"]
    noise_fields = []
    for record in noise_records:
        config = record["configuration"]
        graph = record["outputs"].get("graph")
        if (record["sample_ids"] != source["sample_ids"]
                or record["dataset"]["input_sha256"] != source["dataset"]["input_sha256"]
                or config["parameters"]["fixed"] != source_qaoa["parameters"]
                or config["objective"] != source_config["objective"]
                or config["qaoa"]["p"] != source_config["qaoa"]["p"]
                or config["qaoa"]["final_shots"] != noise_config["final_shots"]
                or (graph is not None and not np.allclose(
                    graph["weights"], source["outputs"]["graph"]["weights"],
                    rtol=0, atol=noise_config["probability_absolute_tolerance"],
                ))):
            raise ValueError(f"Frozen WDBC setup differs from its source run: {record['run_id']}")
        qaoa = record["outputs"].get("qaoa") or {}
        noise_fields.append({
            "condition": noise_condition(record),
            "measurement_root_seed": record["seeds"]["qaoa_root"],
            "final_sampling_seed": record["seeds"]["final_sampling"],
            "parameter_source_run_id": source["run_id"],
            "exact_expectation": (qaoa.get("exact_probability_expectation") or {}).get("value"),
            "sampled_cost": (qaoa.get("final_sampling") or {}).get("sampled_mean_cost"),
            **score_partition(record, scoring, references),
        })

    for column in ("metric_silhouette", "metric_silhouette_reason", "metric_ari", "metric_ari_reason"):
        del noise[column]
    noise = noise.join(pd.DataFrame(noise_fields))
    noise_conditions = ["Ideal", "Gate only", "Readout only"]
    require_grid(
        list(noise[["condition", "measurement_root_seed"]].itertuples(index=False, name=None)),
        set(product(noise_conditions, noise_config["measurement_root_seeds"])),
        "Notebook 17 WDBC replay",
    )
    if not noise.groupby("measurement_root_seed")["final_sampling_seed"].nunique().eq(1).all():
        raise ValueError("Each WDBC noise repeat needs the same final sampling seed across conditions.")

    ideal = noise.loc[noise["condition"].eq("Ideal")].set_index("final_sampling_seed")
    noise["ideal_run_id"] = noise["final_sampling_seed"].map(ideal["run_id"])
    noise["ideal_partition"] = noise["final_sampling_seed"].map(ideal["partition"])
    comparable = noise["partition"].notna() & noise["ideal_partition"].notna()
    noise["same_partition_as_ideal"] = (
        noise["partition"].eq(noise["ideal_partition"]).astype("boolean").where(comparable)
    )
    for column in ("exact_expectation", "sampled_cost", "metric_silhouette", "metric_ari"):
        noise[column] = pd.to_numeric(noise[column])
    ideal_exact_cost = noise["final_sampling_seed"].map(pd.to_numeric(ideal["exact_expectation"]))
    noise["exact_cost_shift"] = noise["exact_expectation"] - ideal_exact_cost
    noise["sampled_cost_shift"] = noise["sampled_cost"] - ideal_exact_cost
    noise_summary = outcome_counts(noise, ["condition"]).join(
        noise.groupby("condition").agg(
            exact_cost_shift=("exact_cost_shift", "median"),
            mean_sampled_cost=("sampled_cost", "mean"),
            sampled_cost_sd=("sampled_cost", "std"),
            silhouette=("metric_silhouette", "median"),
            silhouette_n=("metric_silhouette", "count"),
            ari=("metric_ari", "median"),
            ari_n=("metric_ari", "count"),
            comparable_pairs=("same_partition_as_ideal", "count"),
            same_partition=("same_partition_as_ideal", lambda values: values.sum(min_count=1)),
        )
    ).reindex(noise_conditions)
    return noise_config, noise, noise_summary, noise_records, noise_paths, source, score_digest, noise_conditions


def _fixed_measurements(source, noise_config, noise, noise_records, output):
    source_config = source["configuration"]
    source_qaoa = source["outputs"]["qaoa"]
    reference_partition = (source_qaoa.get("final_sampling") or {}).get("selected")
    if reference_partition is None:
        print("The source run has no selected partition for the final-measurement comparison.")
    else:
        bits = canonical_partition(reference_partition["bitstring"])
        swapped = "".join("1" if bit == "0" else "0" for bit in bits)
        source_graph = source["outputs"]["graph"]
        graph = WeightedGraph(tuple(source_graph["sample_ids"]), np.array(source_graph["weights"]),
                              source_graph["construction"])
        penalty = source_config["qaoa"]["penalty"]
        depth = source_config["qaoa"]["p"]
        started = perf_counter()
        reference_circuit = QAOAObjective(graph, penalty, p=depth)
        probabilities = reference_circuit.probabilities(np.array(source_qaoa["parameters"]))
        elapsed = perf_counter() - started
        exact_share = float(probabilities[int(bits, 2)] + probabilities[int(swapped, 2)])
        saved_ideal_cost = noise.loc[noise["condition"].eq("Ideal"), "exact_expectation"].dropna()
        np.testing.assert_allclose(saved_ideal_cost, probabilities @ reference_circuit.costs, rtol=0, atol=1e-10)

        rows = [{
            "condition": "Exact ideal reference", "measurement_root_seed": None,
            "target_partition": bits, "selected_partition": None, "hits": None, "shots": 0,
            "fraction": exact_share, "run_id": None, "unavailable_reason": None,
            "parameter_source_run_id": source["run_id"], "additional_circuits": 1,
            "additional_seconds": elapsed,
        }]
        for record in noise_records:
            sampling = (record["outputs"].get("qaoa") or {}).get("final_sampling") or {}
            selected = sampling.get("selected") or {}
            reported_bits, shots = selected.get("bitstring"), sampling.get("shots")
            hits = selected.get("count") if reported_bits and canonical_partition(reported_bits) == bits else None
            rows.append({
                "condition": noise_condition(record), "measurement_root_seed": record["seeds"]["qaoa_root"],
                "target_partition": bits, "selected_partition": reported_bits, "hits": hits, "shots": shots,
                "fraction": hits / shots if hits is not None and shots else None,
                "run_id": record["run_id"], "parameter_source_run_id": source["run_id"],
                "unavailable_reason": None if hits is not None and shots else "target_count_unavailable",
                "additional_circuits": 0, "additional_seconds": 0.,
            })

        measurement = pd.DataFrame(rows)
        measurement.to_csv(output / "fixed_angle_final_measurement.csv", index=False)
        return measurement
    return None


def _print_findings(comparison_summary, score_tables, subset_seeds, noise_summary, noise_conditions):
    metric_labels = METRIC_LABELS
    clustering_labels = CLUSTERING_LABELS
    for metric, label in metric_labels.items():
        values = comparison_summary[f"{metric}_median"].dropna()
        complete = score_tables[metric].dropna()
        if complete.empty:
            print(f"{label}: no subset has a score for all five methods.")
            continue
        leaders = ", ".join(clustering_labels[method] for method in values.index
                            if abs(values[method] - values.max()) <= 1e-12)
        print(f"{label}: {leaders} had the highest median ({values.max():.3f}) "
              f"across {len(complete)} of {len(subset_seeds)} matched subsets.")

    runtime_medians = comparison_summary["runtime_seconds_median"].dropna()
    runtime_subsets = int(comparison_summary["runtime_seconds_subsets"].max())
    if runtime_medians.empty:
        print("Runtime: no subset has a measured time to a valid partition for all five methods.")
    else:
        fastest = ", ".join(clustering_labels[method] for method in runtime_medians.index
                            if abs(runtime_medians[method] - runtime_medians.min()) <= 1e-12)
        print(f"Runtime: {fastest} had the lowest median ({runtime_medians.min():.4f} s) "
              f"across {runtime_subsets} of {len(subset_seeds)} matched subsets.")

    for condition in noise_conditions[1:]:
        row = noise_summary.loc[condition]
        pairs = int(row["comparable_pairs"])
        if pairs:
            changed = pairs - int(row["same_partition"])
            print(f"{condition}: {changed} of {pairs} comparable WDBC partitions differed from the paired ideal result.")
        else:
            print(f"{condition}: no valid partition pairs to compare.")


def _export_tables(output, comparison, comparison_by_subset, comparison_summary, optimizer, noise,
                   optimizer_summary, noise_summary, runtime_table, score_tables, lead_counts):
    metric_labels = METRIC_LABELS
    for name, frame in (
        ("matched_method_attempts", comparison), ("matched_method_by_subset", comparison_by_subset),
        ("matched_method_summary", comparison_summary), ("optimizer_attempts", optimizer),
        ("noise_wdbc_attempts", noise), ("optimizer_summary", optimizer_summary),
        ("noise_wdbc_summary", noise_summary),
    ):
        frame.to_csv(output / f"{name}.csv", index=name.endswith(("_summary", "_by_subset")))


    runtime_table.to_csv(output / "runtime_seconds_by_subset.csv")
    for metric in metric_labels:
        score_tables[metric].to_csv(output / f"{metric}_by_subset.csv")
        lead_counts[metric].to_csv(output / f"{metric}_lead_counts.csv")


def source_refs(paths, records):
    return [
        {"path": str(path), "run_id": record["run_id"], "code": record["code"]}
        for path, record in zip(paths, records)
    ]


def _write_manifest(root, output, protocol_path, protocol_sha256, comparison_paths, comparison_records,
                    optimizer_paths, optimizer_records, readout_index, readout_paths, noise_paths,
                    noise_records, source, score_digest):
    manifest = {
        "evaluation_code": code_provenance(root),
        "evaluation_versions": software_versions(),
        "matched_method_protocol": str(protocol_path),
        "matched_method_protocol_sha256": protocol_sha256,
        "matched_method_records": source_refs(comparison_paths, comparison_records),
        "optimizer_records": source_refs(optimizer_paths, optimizer_records),
        "readout_training_index": str(readout_index) if readout_paths else None,
        "noise_wdbc_records": source_refs(noise_paths, noise_records),
        "noise_parameter_source_run_id": source["run_id"],
        "noise_evaluation_space_sha256": score_digest,
    }
    (output / "source_runs.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved final evaluation: {output.relative_to(root)}")


def run_final_evaluation(project_root: str | Path, *, source_index: str | Path | None = None,
                         optimizer_source: str | Path | None = None, noise_source: str | Path | None = None,
                         enable_readout_training: bool = True):
    """Run the matched methods and assemble saved optimizer and noise comparisons."""
    root = Path(project_root).resolve()
    optimizer_dir, noise_dir = _resolve_sources(root, source_index, optimizer_source, noise_source)
    config, optimizer_paths, optimizer_records, ideal_records = _load_optimizer_study(optimizer_dir)
    output = root / "results/final_evaluation" / f"review-{uuid4().hex}"
    output.mkdir(parents=True)

    seeds, protocol_path, digest, matched_records, matched_paths = _run_matched_comparison(root, config, output)
    comparison, by_subset, paired, summary = _summarize_matched(matched_records, seeds, len(config["repeats"]))
    score_tables, lead_counts, runtime_table = _matched_tables(by_subset, seeds)
    plot_matched_subsets(paired, summary, METHOD_ORDER, CLUSTERING_LABELS, output)
    plot_five_method_summary(summary, METHOD_ORDER, CLUSTERING_LABELS, output)

    readout_index, readout_paths, readout_records = _load_readout_training(
        root, optimizer_dir, noise_dir, config, ideal_records, enable_readout_training,
    )
    optimizer_paths.extend(readout_paths)
    optimizer_records.extend(readout_records)
    optimizer, optimizer_summary, methods, conditions = _summarize_optimizers(optimizer_records, config, bool(readout_paths))
    optimizer_pairs = _pair_readout_runs(optimizer, output)
    final, example, example_table, example_seed, example_repeat, sample_order, by_id = _optimizer_measurements(
        optimizer, optimizer_records, config, optimizer_summary, output,
    )
    plot_readout_pairs(optimizer_pairs, methods, output)
    plot_optimizer_measurements(final, methods, conditions, OPTIMIZER_LABELS, READOUT_CONDITION, output)
    plot_example_circuit(example, by_id, output)
    plot_optimizer_summary(optimizer_summary, methods, conditions, OPTIMIZER_LABELS, TRAINING_LABELS, output)

    noise_config, noise, noise_summary, noise_records, noise_paths, source, score_digest, noise_conditions = (
        _summarize_fixed_noise(noise_dir, by_id)
    )
    plot_frozen_noise(noise, noise_summary, noise_conditions, noise_config, output)
    fixed = _fixed_measurements(source, noise_config, noise, noise_records, output)
    plot_fixed_angle_measurements(fixed, noise_config, len(source["sample_ids"]), output)
    _print_findings(summary, score_tables, seeds, noise_summary, noise_conditions)
    _export_tables(output, comparison, by_subset, summary, optimizer, noise, optimizer_summary, noise_summary,
                   runtime_table, score_tables, lead_counts)
    _write_manifest(root, output, protocol_path, digest, matched_paths, matched_records, optimizer_paths,
                    optimizer_records, readout_index, readout_paths, noise_paths, noise_records, source, score_digest)
    return output, {
        "method_summary": summary.rename(index=CLUSTERING_LABELS),
        "scores_by_subset": {METRIC_LABELS[key]: table.rename(columns=CLUSTERING_LABELS)
                             for key, table in score_tables.items()},
        "lead_counts": {METRIC_LABELS[key]: table.rename(index=CLUSTERING_LABELS) for key, table in lead_counts.items()},
        "runtime_by_subset": runtime_table.rename(columns=CLUSTERING_LABELS),
        "optimizer_summary": optimizer_summary, "optimizer_example": example_table,
        "example_seed": example_seed, "example_repeat": example_repeat, "sample_order": sample_order,
        "noise_summary": noise_summary, "noise_source_id": source["run_id"],
        "noise_partitions": noise[["condition", "measurement_root_seed", "partition", "ideal_partition",
                                   "same_partition_as_ideal", "metric_silhouette", "metric_ari", "run_id"]],
    }
