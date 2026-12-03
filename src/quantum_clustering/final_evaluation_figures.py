"""Charts for the matched clustering, optimizer and frozen-noise comparisons."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, PercentFormatter
from pennylane.drawer import MPLDrawer


def plot_matched_subsets(paired_measurements, comparison_summary, method_order, clustering_labels, output):
    method_figure, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True, layout="constrained")
    method_figure.suptitle("Clustering quality and runtime on matched WDBC subsets", fontweight="bold")
    positions = np.arange(len(method_order))
    panels = (
        ("silhouette", "Silhouette", "Score (higher is better)"),
        ("ari", "External ARI", "Score (higher is better)"),
        ("runtime_seconds", "End-to-end runtime", "Seconds (lower is better)"),
    )
    for axis, (measure, title, xlabel) in zip(axes, panels, strict=True):
        complete = paired_measurements[measure].unstack("method").reindex(columns=method_order).dropna()
        axis.set_title(f"{title} ({len(complete)} subsets)", loc="left", fontweight="bold")
        axis.set_xlabel(xlabel)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#E2E7EC", linewidth=.8)
        axis.spines[["top", "right"]].set_visible(False)
        if complete.empty:
            axis.text(.5, .5, "No complete matched subsets", ha="center", va="center", transform=axis.transAxes)
            continue

        for _, values in complete.iterrows():
            axis.plot(values, positions, color="#8395A7", alpha=.5, lw=1, marker="o", markersize=3)
        axis.scatter(comparison_summary[f"{measure}_median"], positions, color="#174A73",
                     marker="D", s=35, edgecolor="white", linewidth=.5, zorder=3)
        if measure == "runtime_seconds" and (complete > 0).all().all():
            axis.set_xscale("log")
            axis.set_xlabel("Seconds (log scale, lower is better)")

    axes[0].set_yticks(positions, [clustering_labels[method] for method in method_order])
    axes[0].invert_yaxis()
    legend = [
        Line2D([], [], color="#8395A7", lw=1, marker="o", markersize=3, label="One matched subset"),
        Line2D([], [], color="#174A73", linestyle="none", marker="D", markersize=6, label="Median"),
    ]
    method_figure.legend(handles=legend, loc="outside lower center", ncols=2, frameon=False)
    comparison_figure_path = output / "matched_clustering_comparison.png"
    method_figure.savefig(comparison_figure_path, dpi=180)
    plt.close(method_figure)


def plot_five_method_summary(comparison_summary, method_order, clustering_labels, output):
    headline = comparison_summary.reindex(method_order)
    positions = np.arange(len(method_order))
    metrics = (
        ("silhouette", "Silhouette", "Higher is better", 1., True, ".3f"),
        ("ari", "External ARI", "Higher is better", 1., True, ".3f"),
        ("runtime_seconds", "End-to-end runtime", "Milliseconds, lower is better", 1000., False, ",.1f"),
    )
    summary_figure, axes = plt.subplots(1, 3, figsize=(11.6, 4.35), sharey=True, layout="constrained")
    summary_figure.suptitle(
        "Five-method WDBC comparison\nMedian on matched subsets | QAOA uses ideal finite shots",
        fontweight="bold",
    )

    for axis, (metric, title, xlabel, scale, higher_is_better, number_format) in zip(axes, metrics, strict=True):
        values = headline[f"{metric}_median"].to_numpy(dtype=float) * scale
        available = np.isfinite(values)
        count = int(headline[f"{metric}_subsets"].max())
        axis.set_title(f"{title} ({count} subsets)", loc="left", fontweight="bold")
        axis.set_xlabel(xlabel)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#DEE6EB", linewidth=.8)
        axis.spines[["top", "right"]].set_visible(False)
        if not available.any():
            axis.text(.5, .5, "No matched values", transform=axis.transAxes, ha="center")
            continue

        best = values[available].max() if higher_is_better else values[available].min()
        leads = np.isclose(values, best, rtol=0, atol=1e-12)
        axis.scatter(values[available & ~leads], positions[available & ~leads],
                     color="#3A6489", marker="o", s=48, zorder=3)
        axis.scatter(values[leads], positions[leads], color="#08785F", marker="D", s=64, zorder=3)
        for row in positions[available]:
            axis.annotate(format(values[row], number_format), (values[row], row),
                          xytext=(7, 0), textcoords="offset points", va="center", fontsize=9,
                          fontweight="bold" if leads[row] else "normal",
                          color="#07654F" if leads[row] else "#233249")

        if metric == "runtime_seconds":
            if (values[available] > 0).all():
                axis.set_xscale("log")
                axis.set_xlabel("Milliseconds (log scale), lower is better")
                axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            axis.margins(x=.24)
        else:
            axis.set_xlim(-1 if values[available].min() < 0 else 0, 1.13)
            axis.set_xticks(np.linspace(-1 if values[available].min() < 0 else 0, 1, 5))

    axes[0].set_yticks(positions, [clustering_labels[method] for method in method_order])
    axes[0].set_ylim(len(positions) - .5, -.5)
    summary_figure.legend(
        handles=[
            Line2D([], [], color="#08785F", marker="D", linestyle="none", label="Best observed median"),
            Line2D([], [], color="#3A6489", marker="o", linestyle="none", label="Other method median"),
        ],
        loc="outside lower center", ncols=2, frameon=False,
    )
    summary_figure.savefig(output / "five_method_final_comparison.png", dpi=180)
    plt.close(summary_figure)


def plot_optimizer_summary(optimizer_summary, methods, conditions, optimizer_labels, training_labels, output):
    fig = plt.figure(figsize=(11, 7.5), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    work_ax = fig.add_subplot(grid[0, :])
    silhouette_ax = fig.add_subplot(grid[1, 0])
    ari_ax = fig.add_subplot(grid[1, 1])
    fig.suptitle("QAOA optimizer evaluation on WDBC", fontsize=15, fontweight="bold")

    positions = np.arange(len(methods))
    panels = [
        (work_ax, "evaluations", "Training work by optimizer", "Median training evaluations", "%.0f"),
        (silhouette_ax, "silhouette", "Silhouette", "Median score", "%.3f"),
        (ari_ax, "ari", "ARI", "Median score", "%.3f"),
    ]
    width = .72 / len(conditions)
    for ax, metric, title, ylabel, label_format in panels:
        for position, condition in enumerate(conditions):
            values = optimizer_summary.loc[condition, metric].reindex(methods)
            offset = width * (position - (len(conditions) - 1) / 2)
            bars = ax.bar(positions + offset, values, width, label=training_labels.get(condition, condition))
            ax.bar_label(bars, fmt=label_format, padding=3, fontsize=9 if ax is work_ax else 7.5)
        ax.set_xticks(positions, [optimizer_labels.get(method, method) for method in methods])
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E2E7EC", linewidth=.8)
        ax.spines[["top", "right"]].set_visible(False)

    score_floor = min(0, optimizer_summary[["silhouette", "ari"]].min().min())
    for ax in (silhouette_ax, ari_ax):
        ax.set_ylim(score_floor - .06 if score_floor < 0 else 0, 1.06)
    work_ax.margins(y=.25)
    work_ax.legend(frameon=False, loc="upper left", ncols=len(conditions), fontsize="small")

    figure_path = output / "final_evaluation.png"
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)


def plot_readout_pairs(optimizer_pairs, methods, output):
    if optimizer_pairs.empty:
        print("The optimizer noise chart needs paired readout-training results.")
    else:
        paired = optimizer_pairs.loc[optimizer_pairs["valid_pair"]]
        quality = paired[["metric_silhouette_change", "metric_ari_change"]].dropna()
        unchanged = np.isclose(quality, 0, rtol=0, atol=1e-12).all(axis=1).sum()
        print(f"Readout comparison: {len(paired)} of {len(optimizer_pairs)} pairs returned two valid partitions.")
        print(f"Silhouette and ARI were both unchanged in {unchanged} of {len(quality)} pairs with both scores.")

        optimizer_noise_figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, layout="constrained")
        optimizer_noise_figure.suptitle("QAOA optimizer runs with simulated readout noise", fontweight="bold")
        method_rows = {method: i for i, method in enumerate(methods)}
        pair_groups = list(optimizer_pairs.groupby(["subset_seed", "repeat"], sort=True))
        offsets = np.linspace(-.18, .18, len(pair_groups)) if len(pair_groups) > 1 else [0.]
        colors = plt.get_cmap("tab10").colors
        legend = []
        panels = (
            ("exact_expectation_change", "Expected graph cost at returned angles", "Readout minus ideal cost"),
            ("training_evaluations_change", "Training evaluations used", "Readout minus ideal evaluations"),
        )
        for index, ((seed, repeat), group) in enumerate(pair_groups):
            color = colors[index % len(colors)]
            y = group["optimizer"].map(method_rows) + offsets[index]
            for axis, (column, _, _) in zip(axes, panels, strict=True):
                available = group[column].notna()
                axis.scatter(group.loc[available, column], y[available], color=color, s=39, zorder=3)
            legend.append(Line2D([], [], color=color, marker="o", linestyle="none",
                                 label=f"Subset {seed}, repeat {repeat}"))

        for axis, (column, title, xlabel) in zip(axes, panels, strict=True):
            axis.axvline(0, color="#626B73", linestyle="--", linewidth=1)
            axis.set_title(title, loc="left", fontweight="bold")
            axis.set_xlabel(xlabel)
            axis.set_axisbelow(True)
            axis.grid(axis="x", color="#E2E7EC", linewidth=.8)
            axis.spines[["top", "right"]].set_visible(False)
            if optimizer_pairs[column].notna().sum() == 0:
                axis.text(.5, .5, "No comparable values", transform=axis.transAxes, ha="center")
        axes[0].set_yticks(list(method_rows.values()), [method.upper() if method != "adam" else "Adam" for method in methods])
        axes[0].set_ylim(len(methods) - .5, -.5)
        optimizer_noise_figure.legend(handles=legend, loc="outside lower center", ncols=2, frameon=False)
        optimizer_noise_figure.savefig(output / "optimizer_readout_noise_pairs.png", dpi=180)
        plt.close(optimizer_noise_figure)


def plot_optimizer_measurements(final_measurements, methods, conditions, optimizer_labels, readout_condition, output):
    final_figure, axes = plt.subplots(1, len(methods), figsize=(11.5, 4.3), sharey=True, layout="constrained")
    final_figure.suptitle("How often the selected partition appeared in the final shots", fontweight="bold")
    short_training_labels = {
        "exact_reference": "Exact\ntraining",
        "ideal_finite_shot": "Ideal\nfinite shot",
        readout_condition: "Readout-noisy\nfinite shot",
    }
    positions = np.arange(len(conditions))
    for axis, method in zip(axes, methods, strict=True):
        available = final_measurements.loc[
            final_measurements["optimizer"].eq(method) & final_measurements["outcome"].eq("valid")
        ]
        pairs = available.pivot(index=["subset_seed", "repeat"], columns="training",
                                values="selected_partition_shot_fraction").reindex(columns=conditions).dropna()
        axis.set_title(f"{optimizer_labels[method]} ({len(pairs)} matched runs)", loc="left", fontweight="bold")
        axis.set_xticks(positions, [short_training_labels[condition] for condition in conditions])
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#E2E7EC", linewidth=.8)
        axis.spines[["top", "right"]].set_visible(False)
        if pairs.empty:
            axis.text(.5, .5, "No complete matched runs", ha="center", va="center", transform=axis.transAxes)
            continue

        for _, values in pairs.iterrows():
            axis.plot(positions, values, color="#8395A7", alpha=.55, lw=1, marker="o", markersize=4)
        axis.scatter(positions, pairs.median(), color="#174A73", marker="D", s=42,
                     edgecolor="white", linewidth=.5, zorder=3)
    axes[0].set_ylabel("Share of final shots")
    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[0].set_ylim(bottom=0)
    final_figure.legend(
        handles=[
            Line2D([], [], color="#8395A7", lw=1, marker="o", markersize=4, label="One subset and repeat"),
            Line2D([], [], color="#174A73", linestyle="none", marker="D", markersize=6, label="Median"),
        ],
        loc="outside lower center", ncols=2, frameon=False,
    )
    final_figure.savefig(output / "optimizer_final_measurements.png", dpi=180)
    plt.close(final_figure)


def plot_example_circuit(example, optimizer_by_id, output):
    measurement_example = example.loc[
        example["optimizer"].eq("cobyla") & example["training"].eq("ideal_finite_shot")
    ].iloc[0]
    measurement_record = optimizer_by_id[measurement_example["run_id"]]
    qaoa = measurement_record["outputs"].get("qaoa") or {}
    sampling = qaoa.get("final_sampling") or {}
    selected = sampling.get("selected")
    if selected is None:
        print("Selected final measurement unavailable for this run.")
    else:
        bits = selected["bitstring"]
        wire_ids = measurement_record["sample_ids"]
        wires = range(len(wire_ids))
        angles = np.asarray(qaoa["parameters"]).reshape(-1, 2)
        measurement_column = 1 + 2 * len(angles)
        result_column = measurement_column + .9

        drawer = MPLDrawer(
            n_layers=measurement_column, wire_map={wire: wire for wire in wires},
            wire_options={"color": "#53667A", "linewidth": 1.3},
            figsize=(9.5 + 1.5 * (len(angles) - 1), max(3.2, .55 * len(wires) + 1.1)),
        )
        gate_style = {"facecolor": "#E8F1F7", "edgecolor": "#305A7C"}
        for wire, sample_id in enumerate(wire_ids):
            drawer.ax.text(-1.12, wire, f"q{wire}  /  {sample_id}", ha="right", va="center", fontsize=10)
            drawer.box_gate(0, wire, text="H", box_options=gate_style, text_options={"fontsize": 11})

        for layer, (gamma, beta) in enumerate(angles):
            drawer.box_gate(1 + 2 * layer, wires, text=f"Cost\n$\\gamma$ = {gamma:.3f}",
                            box_options=gate_style, text_options={"fontsize": 10}, autosize=False)
            drawer.box_gate(2 + 2 * layer, wires, text=f"Mixer\n$\\beta$ = {beta:.3f}",
                            box_options=gate_style, text_options={"fontsize": 10}, autosize=False)

        for wire, bit in enumerate(bits):
            drawer.measure(measurement_column, wire, box_options=gate_style, lines_options={"color": "#244B69"})
            drawer.ax.plot([measurement_column + .39, result_column - .18], [wire, wire],
                           color="#687687", linestyle=":", linewidth=1.2)
            drawer.ax.text(result_column, wire, bit, ha="center", va="center", color="#183552",
                           fontsize=13, fontweight="bold")

        drawer.ax.set_xlim(-2.45, result_column + .55)
        drawer.ax.text(-1.12, -.78, "Qubit / sample ID", ha="right", fontsize=10, fontweight="bold")
        drawer.ax.text(measurement_column, -.78, "Z measurement", ha="center", fontsize=10, fontweight="bold")
        drawer.ax.text(result_column, -.78, "Selected bit", ha="center", fontsize=10, fontweight="bold")
        measurement_figure = drawer.fig
        print(f"Selected partition {bits} appeared in {selected['count']} of {sampling['shots']} final shots, including swapped group labels.")
        measurement_figure.savefig(output / "final_measurement.png", dpi=180, bbox_inches="tight")
        plt.close(measurement_figure)


def plot_frozen_noise(noise, noise_summary, noise_conditions, noise_config, output):
    noise_labels = ["Ideal", "Depolarizing gate noise", "Readout noise"]
    positions = np.arange(len(noise_conditions))
    frozen_figure, (expected_ax, sampled_ax) = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True,
                                                        layout="constrained")
    frozen_figure.suptitle("Simulated noise on one fixed-angle WDBC circuit", fontweight="bold")
    expected = pd.to_numeric(noise_summary["exact_cost_shift"])
    expected_ax.scatter(expected, positions, color="#174A73", marker="D", s=50, zorder=3)
    for row, shift in enumerate(expected):
        if pd.notna(shift):
            expected_ax.annotate(f"{shift:+.4f}", (shift, row), xytext=(0, 10), textcoords="offset points",
                                 ha="center", fontsize=9)

    sampled = noise.dropna(subset=["sampled_cost_shift"])
    sampled_ax.scatter(sampled["sampled_cost_shift"], sampled["condition"].map(dict(zip(noise_conditions, positions))),
                       color="#B74B2A", alpha=.75, s=40, zorder=3)
    sampled_ax.scatter(expected, positions, color="#174A73", marker="D", s=50, zorder=4)
    expected_ax.set_title("Exact expectation", loc="left", fontweight="bold")
    sampled_ax.set_title(f"Sampled means ({noise_config['final_shots']:,} shots per batch)", loc="left", fontweight="bold")
    for axis in (expected_ax, sampled_ax):
        axis.set_xlabel("Cost change from the exact ideal expectation")
        axis.axvline(0, color="#626B73", linestyle="--", linewidth=1)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#E2E7EC", linewidth=.8)
        axis.spines[["top", "right"]].set_visible(False)
    expected_ax.margins(x=.24)
    expected_ax.set_yticks(positions, noise_labels)
    expected_ax.set_ylim(len(positions) - .5, -.5)
    frozen_figure.legend(
        handles=[
            Line2D([], [], marker="D", color="#174A73", linestyle="none", label="Exact expectation"),
            Line2D([], [], marker="o", color="#B74B2A", linestyle="none", label="One paired shot batch"),
        ],
        loc="outside lower center", ncols=2, frameon=False,
    )
    frozen_figure.savefig(output / "frozen_wdbc_noise.png", dpi=180)
    plt.close(frozen_figure)


def plot_fixed_angle_measurements(measurement, noise_config, sample_count, output):
    if measurement is None:
        return
    reference = measurement.iloc[0]
    bits = reference["target_partition"]
    exact_share = reference["fraction"]
    reference_seconds = reference["additional_seconds"]
    measured = measurement.iloc[1:]

    measurement_labels = ["Exact ideal reference", "Ideal finite shots",
                          "Depolarizing gate noise", "Readout noise"]
    positions = {"Ideal": 1, "Gate only": 2, "Readout only": 3}
    seeds = noise_config["measurement_root_seeds"]
    offsets = np.linspace(-.15, .15, len(seeds)) if len(seeds) > 1 else [0.]
    colors = ("#217F9A", "#BE6634", "#78599B")

    fig, ax = plt.subplots(figsize=(9.2, 4.4), layout="constrained")
    fig.suptitle(f"Final measurement of partition {bits}", fontweight="bold")
    subtitle = f"Same {sample_count}-sample WDBC circuit and angles | {noise_config['final_shots']:,} shots per batch"
    ax.set_title(subtitle,
                 loc="left", fontsize=10, color="#465563")
    ax.axvline(exact_share, color="#687987", linestyle="--", linewidth=1)
    ax.scatter(exact_share, 0, marker="D", color="#174A73", s=52, zorder=3, label="Exact probability")
    for i, (seed, offset) in enumerate(zip(seeds, offsets, strict=True)):
        cases = measured.loc[measured["measurement_root_seed"].eq(seed)].dropna(subset=["fraction"])
        ax.scatter(cases["fraction"], cases["condition"].map(positions) + offset, color=colors[i % len(colors)],
                   s=38, label=f"Shot batch {seed}", zorder=3)
    ax.set_yticks(range(4), measurement_labels)
    ax.set_ylim(3.45, -.45)
    ax.set_xlim(left=0)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    ax.set_xlabel("Exact probability or observed share of shots")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E2E7EC", linewidth=.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(output / "fixed_angle_final_measurement.png", dpi=180)
    plt.close(fig)
    print(f"Exact ideal probability: {exact_share:.2%}. Saved shot counts available for "
          f"{measured['fraction'].notna().sum()} of {len(measured)} batches.")
    print(f"Exact reference work: one additional simulator circuit, zero shots, {reference_seconds:.4f} s.")
