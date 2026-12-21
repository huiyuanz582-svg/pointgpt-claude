"""Plot measured iteration / CD / latency tradeoffs on a CPU-only computer.

Requires Python >= 3.8 and matplotlib (no torch, CUDA, or model weights).

Examples (PowerShell or a shell with an activated Python environment)::

    python tools/plot_iteration_tradeoff.py --results-root "path/to/results"
    python tools/plot_iteration_tradeoff.py first/summary.csv second/summary.csv

--results-root reads the 10K Gaussian 1%, 2%, and 3% summaries from both
rebuttle_cost and rebuttle_T_sweep_v2/PUNet/gaussian beneath that folder.
Use --noise-levels 0.01 to retain the previous single-scenario analysis.
Explicit CSV paths also support other experiments with the same column names.
For multiple noise levels, CD and latency are equal-weight scenario means at
each T; throughput is the reciprocal of mean latency. Every scenario must
contain the same T values. No missing conditions are silently dropped.
The default output is ONE dual-axis figure for T = 5, 10, 15, 20. Use --steps
to change the displayed T values and --format to choose PNG, PDF, or SVG.
CD figure labels truncate to three decimal places without rounding; numeric
calculations and exported source values retain their original precision.
The original summaries are read only. --full-report optionally restores the
multi-panel figures, tables, and text report from the earlier version.
Use --t10-latency-csv tools/plot_data/t10_punet10k_efficiency_20261208.csv
with the default single figure to replace only T=10 latency from a separate
rerun. All CD values and other latencies stay unchanged. The console notes and
.sources.json sidecar document the mixed sources; the figure has no footnotes.
"""

import argparse
import csv
from decimal import Decimal, ROUND_DOWN
import json
import math
from pathlib import Path


REQUIRED = ("steps", "mean_cd_x1e4", "mean_latency_s")
CONTEXT_KEYS = (
    "dataset", "resolution", "noise_family", "noise", "inference_sigma",
    "sor", "postprocessing", "step_size", "decay", "seed_ratio", "n_clouds",
    "n_points", "patches_per_cloud", "config", "checkpoint", "checkpoint_bytes",
    "checkpoint_mtime_ns", "data_root", "clean_root", "noisy_dir", "mesh_root",
    "patch_batch", "patch_size", "fuse_tau_ratio", "warmup", "seed",
    "timed_region", "gpu", "torch", "cuda",
)


def format_cd(value):
    """Display three decimal places by truncation; keep source values unchanged."""
    return format(Decimal(str(value)).quantize(Decimal("0.001"), rounding=ROUND_DOWN), ".3f")


def equivalent(a, b):
    """Compare numbers represented as either JSON numbers or CSV strings."""
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-12)
    except (ValueError, TypeError):
        return str(a).strip().lower() == str(b).strip().lower()


def numeric(raw, key, location, positive=False, integer=False):
    try:
        value = float(raw[key])
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError("{}: invalid or missing {}".format(location, key)) from exc
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError("{}: {} must be finite and {}".format(
            location, key, "positive" if positive else "nonnegative"))
    if integer and not value.is_integer():
        raise ValueError("{}: {} must be an integer".format(location, key))
    return int(value) if integer else value


def load_summaries(paths):
    rows, context, notes = [], {}, []
    seen_steps = set()
    for source_id, path in enumerate(paths, 1):
        meta_path = path.with_name("run_info.json")
        if meta_path.is_file():
            metadata = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        else:
            metadata = {}
            notes.append("No run_info.json for {}; hardware/checkpoint not verified.".format(path))
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            missing = set(REQUIRED) - set(reader.fieldnames or [])
            if missing:
                raise ValueError("{}: missing columns {}".format(path, sorted(missing)))
            raw_rows = list(reader)
        if not raw_rows:
            raise ValueError("{}: empty CSV".format(path))
        for line, raw in enumerate(raw_rows, 2):
            location = "{}:{}".format(path, line)
            # Fail rather than mixing conditions, checkpoints, or timing protocols.
            # Missing legacy metadata stays unknown; it is not fabricated.
            for data in (metadata, raw):
                for key in CONTEXT_KEYS:
                    value = data.get(key)
                    if value is None or value == "":
                        continue
                    if key in context and not equivalent(context[key], value):
                        raise ValueError("{}: inconsistent {} ({} vs {})".format(
                            location, key, context[key], value))
                    context[key] = value
            steps = numeric(raw, "steps", location, positive=True, integer=True)
            if steps in seen_steps:
                raise ValueError("Duplicate T={}; select one measurement per T.".format(steps))
            seen_steps.add(steps)
            latency = numeric(raw, "mean_latency_s", location, positive=True)
            cd = numeric(raw, "mean_cd_x1e4", location)
            throughput = 1.0 / latency
            if raw.get("clouds_per_s"):
                reported = numeric(raw, "clouds_per_s", location, positive=True)
                if not math.isclose(reported, throughput, rel_tol=1e-4):
                    raise ValueError("{}: clouds_per_s is not 1 / mean_latency_s".format(location))
            rows.append(dict(steps=steps, cd_x1e4=cd, mean_latency_s=latency,
                             clouds_per_s=throughput, source_id=source_id,
                             source_csv=str(path)))
    return sorted(rows, key=lambda row: row["steps"]), context, notes


def load_scenarios(paths):
    """Validate each noise level separately, then form matched macro averages."""
    if len(set(paths)) != len(paths):
        raise ValueError("The same input file was supplied more than once.")
    groups = {}
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            raw_rows = list(csv.DictReader(handle))
        if not raw_rows:
            raise ValueError("{}: empty CSV".format(path))
        meta_path = path.with_name("run_info.json")
        metadata = (json.loads(meta_path.read_text(encoding="utf-8-sig"))
                    if meta_path.is_file() else {})
        noise_values = set()
        for raw in raw_rows:
            value = raw.get("noise") or metadata.get("noise")
            noise_values.add(numeric({"noise": value}, "noise", str(path))
                             if value is not None else None)
        if len(noise_values) != 1:
            raise ValueError("{}: each CSV must contain one noise level.".format(path))
        noise = noise_values.pop()
        groups.setdefault(noise, []).append(path)
    if len(groups) > 1 and None in groups:
        raise ValueError("Noise level is missing from some inputs; cannot form scenario averages.")

    scenario_rows, scenarios, notes, common = [], [], [], {}
    source_ids = {str(path): index for index, path in enumerate(paths, 1)}
    per_scenario_keys = {"noise", "inference_sigma", "noisy_dir", "n_clouds"}
    expected_steps = None
    for noise in sorted(groups, key=lambda value: -1 if value is None else value):
        rows, context, scenario_notes = load_summaries(groups[noise])
        steps = {row["steps"] for row in rows}
        if expected_steps is not None and steps != expected_steps:
            raise ValueError("Noise {} has T={}, expected T={}; no partial averages are allowed.".format(
                noise, sorted(steps), sorted(expected_steps)))
        expected_steps = steps
        for key, value in context.items():
            if key in per_scenario_keys:
                continue
            if key in common and not equivalent(common[key], value):
                raise ValueError("Cannot average different {} settings ({} vs {}).".format(key, common[key], value))
            common[key] = value
        n_clouds = (numeric(context, "n_clouds", str(groups[noise]), positive=True, integer=True)
                    if "n_clouds" in context else None)
        for row in rows:
            row.update(noise=noise, n_clouds=n_clouds,
                       source_id=source_ids[row["source_csv"]])
        scenario_rows.extend(rows)
        scenarios.append(dict(noise=noise, context=context, rows=rows))
        notes.extend(scenario_notes)

    if len(scenarios) == 1:
        return scenarios[0]["rows"], scenarios[0]["context"], notes, scenario_rows
    common.update(noise_levels=[scenario["noise"] for scenario in scenarios],
                  n_scenarios=len(scenarios),
                  n_clouds_per_scenario={str(s["noise"]): s["rows"][0]["n_clouds"] for s in scenarios},
                  scenario_contexts=[s["context"] for s in scenarios],
                  aggregation="Equal-weight arithmetic mean of scenario CD and latency at each T")
    counts = [s["rows"][0]["n_clouds"] for s in scenarios]
    common["n_clouds_total"] = sum(counts) if all(c is not None for c in counts) else None
    averaged = []
    for steps in sorted(expected_steps):
        matching = [row for row in scenario_rows if row["steps"] == steps]
        count = len(matching)
        latency = math.fsum(row["mean_latency_s"] for row in matching) / count
        cd = math.fsum(row["cd_x1e4"] for row in matching) / count
        averaged.append(dict(steps=steps, cd_x1e4=cd, mean_latency_s=latency,
                             clouds_per_s=1.0 / latency, scenario_count=count,
                             n_clouds_total=common["n_clouds_total"], source_id=0,
                             source_csv=" | ".join(row["source_csv"] for row in matching)))
    return averaged, common, notes, scenario_rows


def apply_t10_latency_csv(path, rows, context, scenario_rows):
    """Replace only measured T=10 latency; retain every original CD value."""
    required = {
        "method", "dataset", "resolution", "noise_family", "noise", "steps",
        "patch_batch", "sor", "warmup", "repeats", "n_clouds",
        "timing_observations", "mean_latency_s",
    }
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError("{}: missing rerun columns {}".format(path, sorted(missing)))
        raw_rows = list(reader)
    if not raw_rows:
        raise ValueError("{}: empty rerun CSV".format(path))

    rerun = {}
    for line, raw in enumerate(raw_rows, 2):
        location = "{}:{}".format(path, line)
        for key, expected in (("method", "PointGPT"), ("dataset", "PUNet"),
                              ("noise_family", "gaussian")):
            if not equivalent(raw.get(key), expected):
                raise ValueError("{}: expected {}={}".format(location, key, expected))
        for key, expected in (("resolution", 10000), ("steps", 10), ("patch_batch", 2),
                              ("warmup", 2), ("repeats", 3), ("n_clouds", 20),
                              ("timing_observations", 60)):
            if numeric(raw, key, location, positive=True, integer=True) != expected:
                raise ValueError("{}: expected {}={}".format(location, key, expected))
        if str(raw.get("sor", "")).strip().lower() not in ("false", "off", "0"):
            raise ValueError("{}: rerun must have SOR off".format(location))
        noise = numeric(raw, "noise", location, positive=True)
        if noise not in (0.01, 0.02, 0.03):
            raise ValueError("{}: expected Gaussian noise 0.01, 0.02 or 0.03".format(location))
        if noise in rerun:
            raise ValueError("{}: duplicate rerun noise {}".format(path, noise))
        latency = numeric(raw, "mean_latency_s", location, positive=True)
        if raw.get("clouds_per_s") and not math.isclose(
                numeric(raw, "clouds_per_s", location, positive=True),
                1.0 / latency, rel_tol=1e-4):
            raise ValueError("{}: inconsistent rerun throughput".format(location))
        rerun[noise] = dict(raw, mean_latency_s=latency)

    for key, expected in (("dataset", "PUNet"), ("resolution", 10000),
                          ("noise_family", "gaussian"), ("patch_batch", 2)):
        if key not in context or not equivalent(context[key], expected):
            raise ValueError("Original sweep must establish {}={} for this rerun".format(key, expected))
    if str(context.get("sor", "")).strip().lower() not in ("false", "off", "0"):
        raise ValueError("Original sweep must establish SOR off for this rerun")

    aggregate = next((row for row in rows if row["steps"] == 10), None)
    matched = [row for row in scenario_rows if row["steps"] == 10]
    if aggregate is None or not matched:
        raise ValueError("T=10 must be included to apply its latency rerun")
    noise_levels = [row["noise"] for row in matched]
    if len(set(noise_levels)) != len(noise_levels) or not set(noise_levels) <= set(rerun):
        raise ValueError("Rerun CSV must cover each selected noise level exactly once")
    if any(row.get("n_clouds") != 20 for row in matched):
        raise ValueError("Original T=10 must have 20 clouds per selected noise level")

    # In a single-noise plot, aggregate and matched[0] are the same dict.
    # Capture all original measurements before updating either representation.
    original_mean = aggregate["mean_latency_s"]
    changes = [dict(noise=row["noise"], original_mean_latency_s=row["mean_latency_s"],
                    new_mean_latency_s=rerun[row["noise"]]["mean_latency_s"],
                    original_source_csv=row["source_csv"]) for row in matched]
    for row in matched:
        row["original_mean_latency_s"] = row["mean_latency_s"]
        row["mean_latency_s"] = rerun[row["noise"]]["mean_latency_s"]
        row["clouds_per_s"] = 1.0 / row["mean_latency_s"]
        row["latency_source_csv"] = str(path)
    new_mean = math.fsum(item["new_mean_latency_s"] for item in changes) / len(changes)
    aggregate.update(original_mean_latency_s=original_mean, mean_latency_s=new_mean,
                     clouds_per_s=1.0 / new_mean, latency_source_csv=str(path))
    context["t10_latency_override"] = dict(
        source_csv=str(path), original_mean_latency_s=original_mean,
        new_mean_latency_s=new_mean, per_noise=changes,
        selected_rerun_rows=[rerun[noise] for noise in sorted(noise_levels)],
        note="Only T=10 latency is replaced. All CD and other latencies retain the original sweep.",
        provenance="User-provided summary; rerun hardware, checkpoint and timing records not independently verified.",
        comparison_limit="Latency values come from different measurement runs; not a single controlled timing sweep.",
    )


def dominates(left, right):
    """Both measured objectives are minimized; at least one must be lower."""
    return (left["cd_x1e4"] <= right["cd_x1e4"]
            and left["mean_latency_s"] <= right["mean_latency_s"]
            and (left["cd_x1e4"] < right["cd_x1e4"]
                 or left["mean_latency_s"] < right["mean_latency_s"]))


def prepare_comparison(rows, selected_t):
    selected = next((row for row in rows if row["steps"] == selected_t), None)
    if selected is None:
        raise ValueError("Selected T={} is absent from the input.".format(selected_t))
    for row in rows:
        row["latency_vs_selected_x"] = row["mean_latency_s"] / selected["mean_latency_s"]
        row["latency_change_pct"] = 100 * (row["latency_vs_selected_x"] - 1)
        # Positive means lower/better CD; negative means worse than the selected T.
        row["cd_improvement_vs_selected_pct"] = (
            100 * (selected["cd_x1e4"] - row["cd_x1e4"]) / selected["cd_x1e4"]
            if selected["cd_x1e4"] else None)
        row["pareto_optimal"] = not any(dominates(other, row) for other in rows)
        row["dominated_by_selected"] = dominates(selected, row)
    best = min(rows, key=lambda row: (row["cd_x1e4"], row["mean_latency_s"]))
    return selected, best


def default_title(context):
    parts = [str(context.get("dataset", "Point-cloud denoising"))]
    if "resolution" in context:
        parts.append("{:g}K points".format(float(context["resolution"]) / 1000))
    if "noise_levels" in context:
        levels = ", ".join("{:g}%".format(value * 100) for value in context["noise_levels"])
        parts.append("{} noise: {} (mean)".format(
            str(context.get("noise_family", "")).capitalize(), levels))
    elif "noise" in context:
        parts.append("{} noise {:g}%".format(
            str(context.get("noise_family", "")).capitalize(), float(context["noise"]) * 100))
    return " | ".join(parts)


def draw_single_figure(rows, selected, context, title, output_path, dpi):
    """One plot with independent, explicitly labeled CD and time axes."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Install the plotting dependency: python -m pip install matplotlib") from exc

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    blue, orange = "#2867A5", "#C57020"
    fig, cd_axis = plt.subplots(figsize=(8.8, 4.9))
    fig.subplots_adjust(left=0.12, right=0.87, top=0.80, bottom=0.14)
    time_axis = cd_axis.twinx()
    steps = [row["steps"] for row in rows]
    cd = [row["cd_x1e4"] for row in rows]
    times = [row["mean_latency_s"] for row in rows]
    cd_line, = cd_axis.plot(steps, cd, color=blue, marker="o", markersize=7,
                            linewidth=2, label="Mean CD (left axis)")
    time_line, = time_axis.plot(steps, times, color=orange, marker="s", markersize=6,
                                linewidth=2, linestyle="--", label="Mean latency (right axis)")
    cd_axis.set_xlabel("Iterations T")
    cd_axis.set_ylabel(r"Mean CD ($\times 10^4$, lower is better)", color=blue)
    time_axis.set_ylabel("Mean latency (s/cloud, lower is better)", color=orange)
    cd_axis.tick_params(axis="y", colors=blue)
    time_axis.tick_params(axis="y", colors=orange)
    cd_axis.set_xticks(steps)
    cd_axis.margins(x=0.12)
    cd_span = max(cd) - min(cd)
    padding = max(cd_span * 0.25, max(cd) * 0.03, 0.01)
    cd_axis.set_ylim(max(0, min(cd) - padding), max(cd) + padding)
    time_axis.set_ylim(0, max(times) * 1.2)
    cd_axis.ticklabel_format(axis="y", style="plain", useOffset=False)
    cd_axis.spines["top"].set_visible(False)
    time_axis.spines["top"].set_visible(False)
    cd_axis.grid(axis="y", alpha=0.16)
    cd_axis.axvline(selected["steps"], color="#89929B", linewidth=1, linestyle=":")
    for ax, key, color in ((cd_axis, "cd_x1e4", blue), (time_axis, "mean_latency_s", orange)):
        ax.scatter(selected["steps"], selected[key], marker="*", s=200,
                   color=color, edgecolor="white", linewidth=0.8, zorder=5)
    for row in rows:
        cd_axis.annotate(format_cd(row["cd_x1e4"]),
                         (row["steps"], row["cd_x1e4"]),
                         xytext=(0, 11 if row is rows[0] else -21),
                         textcoords="offset points", ha="center", color=blue, fontsize=10)
        time_axis.annotate("{:.3f} s".format(row["mean_latency_s"]),
                           (row["steps"], row["mean_latency_s"]), xytext=(0, 11),
                           textcoords="offset points", ha="center", color=orange, fontsize=10)
    fig.suptitle(title, y=0.975, fontsize=13, fontweight="bold")
    fig.legend(handles=[cd_line, time_line], loc="upper center", bbox_to_anchor=(0.5, 0.91),
               ncol=2, frameon=False, fontsize=10)

    fig.savefig(output_path, dpi=dpi, facecolor="white")
    plt.close(fig)


def draw_outputs(rows, selected, best, context, title, output_dir, dpi, scenario_rows=None):
    try:
        import matplotlib
        matplotlib.use("Agg")  # Works without a GUI, GPU, or display server.
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError as exc:
        raise RuntimeError("Install the plotting dependency: python -m pip install matplotlib") from exc

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.labelsize": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    blue, orange, green, gray = "#2867A5", "#CB7523", "#258272", "#929BA5"
    selected_t = selected["steps"]
    multi_scenario = int(context.get("n_scenarios", 1)) > 1
    mean_label = "Mean CD" if multi_scenario else "CD"
    later = [row for row in rows if row["steps"] > selected_t]

    def efficient(row):
        if "pareto_optimal" in row:
            return row["pareto_optimal"]
        return not any(
            other["cd_x1e4"] <= row["cd_x1e4"]
            and other["mean_latency_s"] <= row["mean_latency_s"]
            and (other["cd_x1e4"] < row["cd_x1e4"]
                 or other["mean_latency_s"] < row["mean_latency_s"])
            for other in rows)

    frontier = sorted((row for row in rows if efficient(row)),
                      key=lambda row: row["mean_latency_s"])
    dominated = [row for row in rows if not efficient(row)]
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 5.1))
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.29, top=0.76, wspace=0.38)
    fig.suptitle(title, y=0.975, fontsize=15, fontweight="bold")

    def style_axes(ax):
        ax.grid(axis="y", alpha=0.18)
        ax.tick_params(labelsize=9)
        ax.margins(x=0.08, y=0.17)

    def curve(ax, data, xkey, ykey, color):
        ax.plot([r[xkey] for r in data], [r[ykey] for r in data],
                color=color, linewidth=1.8, marker="o", markersize=5, zorder=2)
        if selected in data:
            ax.scatter(selected[xkey], selected[ykey], marker="*", s=200,
                       color=orange, edgecolor="white", linewidth=0.7, zorder=5)
        style_axes(ax)

    curve(axes[0], rows, "steps", "cd_x1e4", blue)
    axes[0].set(title="(a) Denoising quality", xlabel="Iterations T",
                ylabel=mean_label + r" ($\times 10^4$, lower is better)")
    curve(axes[1], rows, "steps", "mean_latency_s", green)
    axes[1].set(title="(b) Inference cost", xlabel="Iterations T", ylabel="Mean latency (s/cloud)", ylim=(0, None))
    for ax in axes[:2]:
        ax.set_xticks([row["steps"] for row in rows])
        ax.axvline(selected_t, color=orange, linestyle="--", linewidth=1, alpha=0.7)
    axes[0].annotate("T={}: {}".format(selected_t, format_cd(selected["cd_x1e4"])),
                     xy=(selected_t, selected["cd_x1e4"]), xytext=(15, 24),
                     textcoords="offset points", fontsize=10, color=orange,
                     arrowprops=dict(arrowstyle="-", color=orange))
    axes[1].annotate("T={}: {:.2f} s".format(selected_t, selected["mean_latency_s"]),
                     xy=(selected_t, selected["mean_latency_s"]), xytext=(9, -25),
                     textcoords="offset points", fontsize=10, color=orange)

    # Show the measured Pareto frontier, without inventing a quality/cost score.
    # Both axes are minimized: a point is dominated only if another measured
    # setting is no worse on either axis and strictly better on at least one.
    axes[2].plot([row["mean_latency_s"] for row in rows],
                 [row["cd_x1e4"] for row in rows], color=gray,
                 linestyle=":", linewidth=1.2, zorder=1)
    axes[2].plot([row["mean_latency_s"] for row in frontier],
                 [row["cd_x1e4"] for row in frontier], color=blue,
                 marker="o", markersize=6, linewidth=1.8, zorder=3)
    if dominated:
        axes[2].scatter([row["mean_latency_s"] for row in dominated],
                        [row["cd_x1e4"] for row in dominated],
                        color=gray, marker="x", s=45, linewidth=1.5, zorder=3)
    axes[2].scatter(selected["mean_latency_s"], selected["cd_x1e4"],
                    marker="*", s=200, color=orange, edgecolor="white",
                    linewidth=0.7, zorder=5)
    style_axes(axes[2])
    axes[2].set(title="(c) Quality / cost tradeoff", xlabel="Mean latency (s/cloud)",
                ylabel=mean_label + r" ($\times 10^4$)")
    axes[2].ticklabel_format(axis="y", style="plain", useOffset=False)
    for index, row in enumerate(rows):
        if row is selected:
            offset = (0, -19)
        else:
            offset = (0, 11 if index % 2 else -19)
        axes[2].annotate("T={}".format(row["steps"]),
                         (row["mean_latency_s"], row["cd_x1e4"]),
                         textcoords="offset points", xytext=offset, ha="center", fontsize=9,
                         color=orange if row is selected else (blue if efficient(row) else "#606A75"))
    axes[2].text(0.97, 0.94, "Lower-left is better", transform=axes[2].transAxes,
                 ha="right", va="top", fontsize=9, color="#606A75")

    handles = [Line2D([], [], linestyle="none", marker="*", markersize=13,
                      color=orange, label="Selected T={}".format(selected_t)),
               Line2D([], [], color=blue, marker="o", label="Pareto-efficient (panel c)")]
    if dominated:
        handles.append(Line2D([], [], linestyle="none", color=gray, marker="x",
                              label="Dominated (panel c)"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.90),
               ncol=len(handles), frameon=False)
    improvement = best["cd_improvement_vs_selected_pct"]
    if best is not selected and improvement is not None:
        message = "Selected T={} to best-CD T={}: CD improves {:.2f}%; latency {:+.2f}% ({:.2f}x).".format(
            selected_t, best["steps"], improvement,
            best["latency_change_pct"], best["latency_vs_selected_x"])
    elif later and selected["cd_x1e4"]:
        next_row = min(later, key=lambda row: row["steps"])
        cd_difference = 100 * (next_row["cd_x1e4"] / selected["cd_x1e4"] - 1)
        time_saved = 100 * (1 - selected["mean_latency_s"] / next_row["mean_latency_s"])
        message = "T={} vs T={}: mean CD difference {:.3f}%; T={} uses {:.1f}% {} time.".format(
            selected_t, next_row["steps"], abs(cd_difference), selected_t,
            abs(time_saved), "less" if time_saved >= 0 else "more")
    else:
        message = "Selected T={} attains the lowest measured CD.".format(selected_t)
    fig.text(0.5, 0.125, message, ha="center", fontsize=11, fontweight="bold")
    if multi_scenario:
        counts = {int(row["n_clouds"]) for row in (scenario_rows or []) if row.get("n_clouds") is not None}
        cloud_note = ("{} clouds/noise level. ".format(next(iter(counts))) if len(counts) == 1 else "")
        measurement_note = "Equal-weight mean of {} noise levels; {}Lines connect measured means.".format(
            context["n_scenarios"], cloud_note)
    else:
        cloud_note = "Mean over {} clouds. ".format(context["n_clouds"]) if "n_clouds" in context else ""
        measurement_note = cloud_note + "Lines connect measured values."
    fig.text(0.5, 0.071, measurement_note, ha="center", fontsize=9, color="#525B65")
    fig.text(0.5, 0.031, "Pareto-efficient: no tested setting has both no higher CD and no longer latency, with one strictly lower.",
             ha="center", fontsize=8.5, color="#525B65")
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output_dir / ("iteration_tradeoff." + extension), dpi=dpi, facecolor="white")
    plt.close(fig)

    # A second, compact figure can be pasted directly into slides or a report.
    table_fig, table_ax = plt.subplots(figsize=(11, 1.65 + 0.42 * len(rows)))
    table_ax.axis("off")
    labels = ["T", "CD ($\\times 10^4$)\n(lower better)", "Latency\n(s/cloud)",
              "Throughput\n(clouds/s)", "Latency /\nT={}".format(selected_t),
              "CD gain vs T={}\n(%, + is better)".format(selected_t)]
    cells = [[str(r["steps"]), format_cd(r["cd_x1e4"]),
              "{:.3f}".format(r["mean_latency_s"]), "{:.4f}".format(r["clouds_per_s"]),
              "{:.2f}x".format(r["latency_vs_selected_x"]),
              "{:+.2f}".format(r["cd_improvement_vs_selected_pct"])
              if r["cd_improvement_vs_selected_pct"] is not None else "N/A"] for r in rows]
    table = table_ax.table(cellText=cells, colLabels=labels, cellLoc="center", loc="center",
                           colWidths=[0.07, 0.17, 0.16, 0.18, 0.16, 0.26])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.9)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if i == 0:
            cell.set_facecolor("#E6ECF2")
            cell.get_text().set_weight("bold")
            cell.set_height(cell.get_height() * 1.35)
        else:
            cell.set_facecolor("#FFF0DC" if rows[i - 1] is selected else
                               ("#F3F5F7" if i % 2 else "#FFFFFF"))
            if (rows[i - 1] is selected and j != 1) or (rows[i - 1] is best and j == 1):
                cell.get_text().set_weight("bold")
    table_ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    table_fig.text(0.5, 0.025, "Highlighted row: selected T. Bold CD: measured minimum. No smoothing or fitted values.",
                   ha="center", fontsize=9, color="#525B65")
    table_fig.tight_layout(rect=(0.015, 0.06, 0.985, 0.98))
    table_fig.savefig(output_dir / "iteration_table.png", dpi=dpi, facecolor="white")
    plt.close(table_fig)

    if multi_scenario and scenario_rows:
        noise_levels = sorted({float(row["noise"]) for row in scenario_rows})
        scenario_fig, scenario_axes = plt.subplots(1, len(noise_levels),
                                                  figsize=(4.4 * len(noise_levels), 4.4), squeeze=False)
        scenario_fig.subplots_adjust(left=0.07, right=0.985, bottom=0.22,
                                      top=0.76, wspace=0.30)
        scenario_fig.suptitle("Per-noise CD curves | selected T={}".format(selected_t),
                              y=0.98, fontsize=15, fontweight="bold")
        for ax, noise in zip(scenario_axes[0], noise_levels):
            data = sorted((row for row in scenario_rows if float(row["noise"]) == noise),
                          key=lambda row: row["steps"])
            local_best = min(data, key=lambda row: (row["cd_x1e4"], row["mean_latency_s"]))
            local_selected = next(row for row in data if row["steps"] == selected_t)
            curve(ax, data, "steps", "cd_x1e4", blue)
            ax.scatter(local_best["steps"], local_best["cd_x1e4"], marker="D",
                       s=75, facecolor="none", edgecolor=green, linewidth=1.8, zorder=4)
            ax.scatter(local_selected["steps"], local_selected["cd_x1e4"], marker="*",
                       s=180, color=orange, edgecolor="white", linewidth=0.7, zorder=5)
            ax.axvline(selected_t, color=orange, linestyle="--", linewidth=1, alpha=0.6)
            ax.set(title="Gaussian noise {:g}% | best T={}".format(100 * noise, local_best["steps"]),
                   xlabel="Iterations T", ylabel=r"CD ($\times 10^4$)")
            ax.set_xticks([row["steps"] for row in data])
            ax.annotate("Best: {}".format(format_cd(local_best["cd_x1e4"])),
                        (local_best["steps"], local_best["cd_x1e4"]),
                        textcoords="offset points", xytext=(12, 25), fontsize=10,
                        color=green, arrowprops=dict(arrowstyle="-", color=green))
        scenario_fig.legend(handles=[
            Line2D([], [], color=orange, linestyle="none", marker="*", markersize=12,
                   label="Selected T={}".format(selected_t)),
            Line2D([], [], color=green, linestyle="none", marker="D", markerfacecolor="none",
                   label="Minimum measured CD in each noise level")],
            loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=2, frameon=False)
        scenario_fig.text(0.5, 0.06, "Each noise level is shown separately; its best T can differ from the best T of the aggregate mean.",
                          ha="center", fontsize=9, color="#525B65")
        scenario_fig.savefig(output_dir / "iteration_per_scenario.png", dpi=dpi, facecolor="white")
        plt.close(scenario_fig)


def write_data(rows, selected, best, context, notes, paths, output_dir, scenario_rows=None):
    fields = ["steps", "scenario_count", "n_clouds_total", "cd_x1e4", "mean_latency_s", "clouds_per_s",
              "latency_vs_selected_x", "latency_change_pct",
              "cd_improvement_vs_selected_pct", "pareto_optimal", "dominated_by_selected",
              "source_csv"]
    with (output_dir / "iteration_tradeoff.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            record = {key: row.get(key) for key in fields}
            record["scenario_count"] = row.get("scenario_count", 1)
            record["n_clouds_total"] = row.get("n_clouds_total", row.get("n_clouds"))
            writer.writerow(record)
    if scenario_rows:
        detail_fields = ["noise", "steps", "n_clouds", "cd_x1e4", "mean_latency_s",
                         "clouds_per_s", "source_id", "source_csv"]
        with (output_dir / "iteration_per_scenario.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=detail_fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(scenario_rows)
    report = [default_title(context), "", "INPUTS"]
    report.extend("Run {}: {}".format(i, path) for i, path in enumerate(paths, 1))
    report.extend(["", "MEASUREMENT CONTEXT", json.dumps(context, indent=2, ensure_ascii=False), "",
                   "CD values are already scaled by 10^4 in the source CSVs.",
                   "Latency uses source mean_latency_s; see timed_region above for its scope.",
                   "This script does not add any separate SOR, metric or file-output time.",
                   "Throughput = 1 / mean_latency_s (clouds/second).",
                   "For multiple noise levels, CD and latency are arithmetic means of the scenario means.",
                   "Each noise level has equal weight; all scenarios must contain exactly the same T values.",
                   "Aggregate throughput is 1 / average latency, NOT the average of scenario throughputs.",
                   "n_clouds_total counts cloud-noise observations per T, not distinct shapes.",
                   "Latency ratio = latency(T) / latency(selected T).",
                   "CD gain (%) = 100 * (CD(selected T) - CD(T)) / CD(selected T).",
                   "The selected T is user-specified, not an automatically established optimum.",
                   "These are measured means, not significance tests or repeated-run confidence intervals.",
                   "Separate CSV files represent separate measurements; timing may vary between runs.", "",
                   "RESULTS", "Selected T={}: CD={:.6f}, latency={:.6f} s/cloud".format(
                       selected["steps"], selected["cd_x1e4"], selected["mean_latency_s"]),
                   "Minimum measured CD at T={}: CD={:.6f}, latency={:.6f} s/cloud".format(
                       best["steps"], best["cd_x1e4"], best["mean_latency_s"])])
    report.append("Measured Pareto front (minimize CD and latency): T={}".format(
        ", ".join(str(row["steps"]) for row in rows if row["pareto_optimal"])))
    report.append("T values dominated by selected T on measured CD and latency: {}".format(
        ", ".join(str(row["steps"]) for row in rows if row["dominated_by_selected"]) or "none"))
    later = [row for row in rows if row["steps"] > selected["steps"]]
    if later:
        next_row = later[0]
        saved = 100 * (1 - selected["mean_latency_s"] / next_row["mean_latency_s"])
        report.append("Selected T={} saves {:.4f}% time relative to T={}.".format(
            selected["steps"], saved, next_row["steps"]))
        if next_row["cd_improvement_vs_selected_pct"] is not None:
            report.append("T={} CD change relative to selected T (positive is worse): {:+.6f}%.".format(
                next_row["steps"], -next_row["cd_improvement_vs_selected_pct"]))
    if context.get("n_scenarios", 1) > 1:
        report.extend(["", "PER-SCENARIO MINIMUM CD (not necessarily the same T as the macro mean)"])
        for noise in context["noise_levels"]:
            scene_best = min((row for row in scenario_rows if row["noise"] == noise),
                             key=lambda row: (row["cd_x1e4"], row["mean_latency_s"]))
            report.append("Noise {:g}%: best measured CD at T={} ({:.6f}).".format(
                noise * 100, scene_best["steps"], scene_best["cd_x1e4"]))
    if best["cd_improvement_vs_selected_pct"] is not None:
        report.append("Selected T -> best-CD T: CD improves {:.4f}%; latency changes {:+.4f}%.".format(
            best["cd_improvement_vs_selected_pct"], best["latency_change_pct"]))
    if notes:
        report.extend(["", "NOTES"] + notes)
    (output_dir / "iteration_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csvs", nargs="*", type=Path, help="One or more summary.csv files")
    parser.add_argument("--results-root", type=Path, help="Root containing rebuttle_cost and rebuttle_T_sweep_v2")
    parser.add_argument("--noise-levels", type=float, nargs="+", default=None,
                        help="Noise levels under --results-root (default: 0.01 0.02 0.03)")
    parser.add_argument("--output-dir", type=Path,
                        help="Default: experiments/iteration_tradeoff_compact for the single figure")
    parser.add_argument("--steps", type=int, nargs="+", default=[5, 10, 15, 20],
                        help="T values to include (default: 5 10 15 20)")
    parser.add_argument("--format", choices=("png", "pdf", "svg"), default="png",
                        help="Format of the single output figure (default: png)")
    parser.add_argument("--full-report", action="store_true",
                        help="Opt in to the earlier multi-panel figures, CSV tables and text report")
    parser.add_argument("--t10-latency-csv", type=Path,
                        help="Replace only T=10 latency using a separate PUNet10k PB2 rerun summary; "
                             "single-figure mode only; preserve all original CD values")
    parser.add_argument("--selected-t", type=int, default=10, help="Highlight this measured T (default: 10)")
    parser.add_argument("--title", help="Override the automatically inferred figure title")
    parser.add_argument("--dpi", type=int, default=220, help="PNG resolution (default: 220)")
    args = parser.parse_args()
    if bool(args.csvs) == bool(args.results_root):
        parser.error("Supply CSV paths OR --results-root, but not both.")
    if args.t10_latency_csv and args.full_report:
        parser.error("--t10-latency-csv supports the single figure only, not --full-report")
    if args.t10_latency_csv and 10 not in args.steps:
        parser.error("--t10-latency-csv requires T=10 in --steps")
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    if any(steps <= 0 for steps in args.steps) or len(set(args.steps)) != len(args.steps):
        parser.error("--steps must contain distinct positive integers")
    if args.noise_levels is not None and not args.results_root:
        parser.error("--noise-levels is only used with --results-root; explicit CSVs define their own noise levels.")
    noise_levels = args.noise_levels if args.noise_levels is not None else [0.01, 0.02, 0.03]
    if any(not math.isfinite(level) or level < 0 for level in noise_levels):
        parser.error("--noise-levels must be finite and nonnegative")
    if len(set(noise_levels)) != len(noise_levels):
        parser.error("--noise-levels contains duplicates")
    paths = args.csvs or [
        args.results_root / run / ("10000_{:g}".format(noise)) / "summary.csv"
        for noise in noise_levels
        for run in ("rebuttle_cost", "rebuttle_T_sweep_v2/PUNet/gaussian")
    ]
    paths = [path.expanduser().resolve() for path in paths]
    try:
        rows, context, notes, scenario_rows = load_scenarios(paths)
        requested_steps = set(args.steps)
        missing_steps = requested_steps - {row["steps"] for row in rows}
        if missing_steps:
            raise ValueError("Requested T values are missing: {}".format(sorted(missing_steps)))
        rows = [row for row in rows if row["steps"] in requested_steps]
        scenario_rows = [row for row in scenario_rows if row["steps"] in requested_steps]
        context["included_steps"] = sorted(requested_steps)
        if args.t10_latency_csv:
            apply_t10_latency_csv(args.t10_latency_csv.expanduser().resolve(), rows, context, scenario_rows)
            notes.append(context["t10_latency_override"]["note"])
            notes.append(context["t10_latency_override"]["comparison_limit"])
            notes.append(context["t10_latency_override"]["provenance"])
        selected, best = prepare_comparison(rows, args.selected_t)
        output_name = ("iteration_tradeoff_mean" if context.get("n_scenarios", 1) > 1
                       else "iteration_tradeoff") if args.full_report else "iteration_tradeoff_compact"
        default_output = Path(__file__).resolve().parents[1] / "experiments" / output_name
        output_dir = (args.output_dir or default_output).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        if args.full_report:
            draw_outputs(rows, selected, best, context, args.title or default_title(context), output_dir, args.dpi,
                         scenario_rows=scenario_rows)
            write_data(rows, selected, best, context, notes, paths, output_dir, scenario_rows=scenario_rows)
        else:
            output_path = output_dir / ("iteration_tradeoff." + args.format)
            draw_single_figure(rows, selected, context, args.title or default_title(context), output_path, args.dpi)
            if args.t10_latency_csv:
                provenance = dict(
                    original_sweep_context={key: value for key, value in context.items()
                                            if key != "t10_latency_override"},
                    t10_latency_override=context["t10_latency_override"],
                    plotted_rows=rows, scenario_rows=scenario_rows,
                )
                output_path.with_suffix(".sources.json").write_text(
                    json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, "Error: {}\n".format(exc))
    print("T       CD x 1e4    seconds/cloud    clouds/second    time / T={}".format(args.selected_t))
    for row in rows:
        print("{steps:<7} {cd_x1e4:<12.6f} {mean_latency_s:<16.3f} {clouds_per_s:<16.4f} {latency_vs_selected_x:.2f}x".format(**row))
    print("Among the displayed T values: selected T={}; lowest measured CD at T={}.".format(args.selected_t, best["steps"]))
    print("Saved full report to: {}".format(output_dir) if args.full_report
          else "Saved one figure to: {}".format(output_path))
    for note in notes:
        print("Note: " + note)


if __name__ == "__main__":
    main()
