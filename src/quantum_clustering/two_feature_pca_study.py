"""Downstream experiment for the original two-feature PCA demonstration (Notebook 18)."""

import json
from pathlib import Path
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .comparison import file_sha256
from .data import EvaluationLabels, FeatureData, load_wdbc, select_subset
from .pca_clustering import METHODS, run_pca_clustering
from .run_records import code_provenance, software_versions, summary_rows


def _run_cases(root, protocol, output):
    sources = {}
    for fixture in protocol["fixtures"]:
        case = fixture["id"]
        ids = tuple(f"{case}-{i + 1}" for i in range(len(fixture["coordinates"])))
        data = FeatureData(ids, ("x", "y"), np.asarray(fixture["coordinates"], dtype=float))
        labels = None if fixture["labels"] is None else EvaluationLabels(ids, tuple(fixture["labels"]))
        sources[case] = run_pca_clustering(
            data, labels, protocol, dataset={"id": case}, quantum_seeds=fixture["quantum_seeds"],
            kind="fixture", project_root=root, output_dir=output / "runs",
        )

    wdbc = protocol["dataset"]
    raw_path = root / wdbc["path"]
    if file_sha256(raw_path) != wdbc["sha256"]:
        raise ValueError("The WDBC file differs from the predeclared study.")
    raw, diagnoses = load_wdbc(raw_path)
    feature_names = tuple(wdbc["feature_names"])
    columns = [raw.feature_names.index(name) for name in feature_names]
    features = FeatureData(raw.sample_ids, feature_names, raw.X[:, columns])
    for seed in wdbc["subset_seeds"]:
        subset = select_subset(features, wdbc["subset_size"], seed)
        dataset = {"id": wdbc["id"], "sha256": wdbc["sha256"],
                   "selection": {"seed": seed, "n_samples": len(subset.sample_ids), "labels_used": False}}
        case = f"WDBC {seed}"
        sources[case] = run_pca_clustering(
            subset, diagnoses, protocol, dataset=dataset, project_root=root, output_dir=output / "runs",
        )
    return sources


def _representation_tables(sources):
    representation_rows = []
    pairs = []
    run_rows = []
    for case, result in sources.items():
        pairs.extend({"case": case, **row} for row in result["pairs"])
        run_rows.extend({"case": case, **row} for row in summary_rows(result["records"]))

        for attempt in result["representation_attempts"]:
            timing = attempt["timing"]
            axis = attempt.get("axis_comparison", {})
            check = attempt["sign_check"] or {}
            representation_rows.append({
                "case": case, "branch": attempt["branch"], "seed": attempt["quantum_seed"],
                "status": attempt["status"], "reason": attempt["reason"],
                "representation_id": attempt["representation_id"],
                "axis_angle_degrees": np.degrees(axis.get("principal_angle_radians", np.nan)),
                "captured_variance_gap": axis.get("captured_variance_gap"),
                "projected_distance_mae": axis.get("pair_distance_mean_absolute_error"),
                "sign_check": check.get("passed"),
                "rbf_bandwidth": result["graph"]["sigma"],
                "scaling_seconds": (timing["shared_scaler_fit_transform_seconds"] if attempt["branch"] == "classical"
                                    else timing["shared_scaling_seconds"]),
                "classical_fit_seconds": timing.get("classical_fit_seconds"),
                "covariance_seconds": timing.get("covariance_seconds"),
                "build_compile_seconds": timing.get("build_compile_seconds"),
                "simulation_sampling_seconds": timing.get("sampling_seconds"),
                "reconstruction_seconds": timing.get("reconstruction_seconds"),
                "projection_seconds": timing.get("projection_seconds", timing.get("classical_transform_seconds")),
                "preprocessing_seconds": attempt["preprocessing_seconds"],
                **attempt["resources"],
            })

    representation = pd.DataFrame(representation_rows)
    representation["seed"] = representation["seed"].astype("Int64")
    paired = pd.DataFrame(pairs)
    paired["same_partition"] = paired["same_partition"].astype("boolean")
    runs = pd.DataFrame(run_rows)
    return representation, paired, runs


def _plot_graph_comparison(sources, paired, output):
    first_pair = paired.loc[paired["method"].eq("spectral") & paired["graph_weight_mae"].notna()]
    if not first_pair.empty:
        example = first_pair.iloc[0]
        records = {record["run_id"]: record for record in sources[example["case"]]["records"]}
        a, b = (np.asarray(records[example[key]]["outputs"]["graph"]["weights"])
                for key in ("classical_run_id", "quantum_run_id"))
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
        fig.suptitle(f"RBF weights on {example['case']} (sample order)")
        for ax, values, title in zip(axes[:2], (a, b), ("Classical PCA", "Quantum PCA")):
            image = ax.imshow(values, vmin=0, vmax=1, cmap="viridis")
            ax.set_title(title)
        fig.colorbar(image, ax=axes[:2], shrink=0.75, label="Weight")
        diff = axes[2].imshow(np.abs(b - a), cmap="magma", vmin=0)
        axes[2].set_title("Absolute difference")
        fig.colorbar(diff, ax=axes[2], shrink=0.75)
        fig.savefig(output / "graph_comparison.png", dpi=160)
        plt.close(fig)


def _quality_tables(paired):
    outcomes = (
        paired.groupby(["case", "method", "quantum_outcome"]).size().unstack(fill_value=0)
        .reindex(columns=["valid", "invalid", "failed", "not_attempted"], fill_value=0)
    )
    quality = paired.groupby(["case", "method"], sort=False).agg(
        paired_partitions=("partition_ari", "count"),
        same_partitions=("same_partition", lambda values: values.sum(min_count=1)),
        graph_mae_median=("graph_weight_mae", "median"),
        silhouette_pairs=("silhouette_delta", "count"),
        silhouette_delta_median=("silhouette_delta", "median"),
        silhouette_delta_min=("silhouette_delta", "min"),
        silhouette_delta_max=("silhouette_delta", "max"),
        ari_pairs=("ari_delta", "count"),
        ari_delta_median=("ari_delta", "median"),
        ari_delta_min=("ari_delta", "min"),
        ari_delta_max=("ari_delta", "max"),
    )
    quality["same_partitions"] = quality["same_partitions"].astype("Int64")
    return outcomes, quality


def _plot_wdbc_differences(wdbc_pairs, output):
    cmap = plt.get_cmap("tab10")
    positions_by_method = dict(zip(METHODS, range(len(METHODS))))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for axis, metric, title in zip(axes, ("silhouette_delta", "ari_delta"), ("Silhouette", "External ARI")):
        axis.axhline(0, color="#66717d", linewidth=1)
        for case_index, (case, subset) in enumerate(wdbc_pairs.groupby("case", sort=False)):
            positions = subset["method"].map(positions_by_method).to_numpy()
            offset = (case_index - (wdbc_pairs["case"].nunique() - 1) / 2) * .16
            axis.scatter(positions + offset, pd.to_numeric(subset[metric]),
                         color=cmap(case_index % cmap.N), s=34, alpha=.75, label=case)
        axis.set_xticks(range(len(METHODS)), ("K-Means", "Spectral", "QAOA"))
        axis.set_ylabel("Quantum PCA minus classical PCA")
        axis.set_title(title)
    axes[1].legend(frameon=False)
    fig.savefig(output / "wdbc_score_differences.png", dpi=160)
    plt.close(fig)


def downstream_total(records, counter):
    values = [record["resources"]["total"][counter] for record in records]
    return None if any(value is None for value in values) else sum(values)


def _resource_table(sources, representation):
    resources = []
    for case, result in sources.items():
        fit_rows = representation.loc[representation["case"].eq(case)]
        downstream = result["records"]
        # The shared scaling is repeated in each pipeline's setup but was measured once.
        prep = fit_rows["preprocessing_seconds"].sum() - fit_rows["scaling_seconds"].iloc[0] * (len(fit_rows) - 1)
        resources.append({
            "case": case, "pca_attempts": len(fit_rows), "downstream_attempts": len(downstream),
            "pca_seconds": prep, "pca_circuits": int(fit_rows["circuit_executions"].sum()),
            "pca_shots": int(fit_rows["shots"].sum()),
            "bandwidth_seconds": result["bandwidth_seconds"],
            "downstream_seconds": result["bandwidth_seconds"] + sum(
                record["timing"]["measured_pipeline_seconds"] for record in downstream
            ),
            "downstream_circuits": downstream_total(downstream, "circuit_executions"),
            "downstream_shots": downstream_total(downstream, "shots"),
        })
    work = pd.DataFrame(resources)
    work["combined_pipeline_seconds"] = work["pca_seconds"] + work["downstream_seconds"]
    return work


def _export_study(output, root, config_path, sources, representation, paired, runs, outcomes, quality, work):
    from qiskit import __version__ as qiskit_version

    for name, table in (
        ("representations", representation), ("paired_results", paired), ("downstream_runs", runs),
        ("outcomes", outcomes.reset_index()), ("quality_summary", quality.reset_index()), ("resources", work),
    ):
        table.to_csv(output / f"{name}.csv", index=False)

    manifest = {
        "code": code_provenance(root),
        "versions": {**software_versions(), "qiskit": qiskit_version},
        "config_path": config_path.relative_to(root).as_posix(),
        "config_sha256": file_sha256(config_path),
        "cases": {
            case: {**{key: result[key] for key in ("raw_input", "evaluation", "graph", "bandwidth_seconds", "representation_attempts")},
                   "record_paths": {record["run_id"]: f"runs/{record['run_id']}/record.json" for record in result["records"]}}
            for case, result in sources.items()
        },
    }
    (output / "source_runs.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_two_feature_pca_study(project_root: str | Path):
    """Run the preserved one-component study and export its prior result formats."""
    root = Path(project_root).resolve()
    config_path = root / "configs/pca_clustering_comparison.json"
    config_bytes = config_path.read_bytes()
    protocol = json.loads(config_bytes)
    output = root / "results/pca_clustering_comparison" / f"study-{uuid4().hex}"
    output.mkdir(parents=True)
    (output / config_path.name).write_bytes(config_bytes)
    sources = _run_cases(root, protocol, output)
    representation, paired, runs = _representation_tables(sources)
    quantum = representation.loc[representation["branch"].eq("quantum")]
    wdbc_pairs = paired.loc[paired["case"].str.startswith("WDBC ")]
    outcomes, quality = _quality_tables(paired)
    work = _resource_table(sources, representation)
    _plot_graph_comparison(sources, paired, output)
    _plot_wdbc_differences(wdbc_pairs, output)
    _export_study(output, root, config_path, sources, representation, paired, runs, outcomes, quality, work)
    return output, {"quantum": quantum, "outcomes": outcomes, "quality": quality, "resources": work,
                    "wdbc_pairs": wdbc_pairs, "downstream_attempts": len(runs)}
