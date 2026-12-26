"""Model-independent charts built from summarized benchmark measurements.

Individual plot functions return ``(figure, axes)`` without displaying or saving.
``generate_charts`` owns file output and optional display for an experiment.
"""

from pathlib import Path

import matplotlib.pyplot as plt


def _labels(results):
    return [row["configuration_label"] for row in results]


def _setup(results, title, xlabel, model_name, direction):
    if not results:
        raise ValueError("No analysis results to plot.")
    fig, ax = plt.subplots(figsize=(9, max(4, len(results) * 0.65 + 2)))
    subtitle = f"{model_name} · {direction}" if model_name else direction
    ax.set_title(f"{title}\n{subtitle}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Configuration")
    ax.set_yticks(range(len(results)), _labels(results))
    ax.invert_yaxis()
    return fig, ax


def _bar_chart(results, metric, title, xlabel, model_name, direction):
    fig, ax = _setup(results, title, xlabel, model_name, direction)
    ax.barh(range(len(results)), [row[metric] for row in results])
    ax.set_xlim(left=0)
    fig.tight_layout()
    return fig, ax


def plot_latency(analysis_results, *, model_name=None):
    """Compare mean inference latency across labeled configurations."""
    return _bar_chart(
        analysis_results, "mean_latency_ms", "Mean inference latency",
        "Mean latency (ms)", model_name, "Lower is better",
    )


def plot_throughput(analysis_results, *, model_name=None):
    """Compare measured throughput, independently of the latency measurement."""
    return _bar_chart(
        analysis_results, "mean_throughput", "Mean inference throughput",
        "Throughput (inferences/s)", model_name, "Higher is better",
    )


def plot_speedup(analysis_results, *, model_name=None, scaling_key=None):
    """Use numeric scaling when supplied, otherwise compare labeled categories."""
    if scaling_key is None:
        fig, ax = _bar_chart(
            analysis_results, "speedup", "Inference speedup",
            "Speedup relative to baseline (×)", model_name, "Higher is better",
        )
        ax.axvline(1, color="gray", linestyle="--", label="Baseline (1×)")
    else:
        if not analysis_results:
            raise ValueError("No analysis results to plot.")
        fig, ax = plt.subplots(figsize=(9, 5))
        rows = sorted(analysis_results, key=lambda row: row[scaling_key])
        values = [row[scaling_key] for row in rows]
        ax.plot(values, [row["speedup"] for row in rows], marker="o")
        ax.set_xticks(values)
        ax.set_xlabel("CPU threads" if scaling_key == "threads" else scaling_key)
        ax.set_ylabel("Speedup relative to baseline (×)")
        subtitle = f"{model_name} · Higher is better" if model_name else "Higher is better"
        ax.set_title(f"Inference scaling and speedup\n{subtitle}")
        ax.axhline(1, color="gray", linestyle="--", label="Baseline (1×)")
        ax.set_ylim(bottom=0)
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_tail_latency(analysis_results, *, model_name=None):
    """Compare averages of per-trial percentiles, not pooled percentiles."""
    fig, ax = _setup(
        analysis_results, "Tail latency: averages of trial statistics",
        "Latency (ms)", model_name, "Lower is better",
    )
    metrics = [
        ("avg_trial_median_ms", "Average trial median"),
        ("avg_trial_p95_ms", "Average trial P95"),
        ("avg_trial_p99_ms", "Average trial P99"),
    ]
    for offset, (metric, label) in zip((-0.25, 0, 0.25), metrics):
        ax.barh(
            [index + offset for index in range(len(analysis_results))],
            [row[metric] for row in analysis_results], height=0.25, label=label,
        )
    ax.set_xlim(left=0)
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_trial_variability(analysis_results, *, model_name=None):
    """Show sample SD of trial means; a single trial has no estimated SD."""
    fig, ax = _setup(
        analysis_results, "Trial variability: mean latency ± sample SD of trial means",
        "Mean latency (ms)", model_name, "Lower is better",
    )
    for index, row in enumerate(analysis_results):
        std = row["trial_mean_latency_std_ms"]
        ax.errorbar(
            row["mean_latency_ms"], index, xerr=std,
            fmt="o", capsize=4, color="tab:blue",
        )
        if std is None:
            ax.annotate(
                "Variability unavailable (single trial)",
                (row["mean_latency_ms"], index), xytext=(8, 8),
                textcoords="offset points", fontsize=8,
            )
    ax.set_xlim(left=0)
    fig.tight_layout()
    return fig, ax


def generate_charts(
    analysis_results, *, output_prefix, model_name=None, scaling_key=None, show=True,
):
    """Save five PNG charts using one report prefix, optionally displaying them.

    For headless execution select the Agg backend before importing this module
    and pass ``show=False``. Model execution is never required here.
    """
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    plots = [
        ("latency", plot_latency, {}),
        ("throughput", plot_throughput, {}),
        ("speedup", plot_speedup, {"scaling_key": scaling_key}),
        ("tail_latency", plot_tail_latency, {}),
        ("trial_variability", plot_trial_variability, {}),
    ]
    paths = {}
    existing_figures = set(plt.get_fignums())
    try:
        for name, plot, options in plots:
            path = prefix.parent / f"{prefix.name}_{name}.png"
            try:
                fig, _ = plot(analysis_results, model_name=model_name, **options)
                fig.savefig(path, dpi=150)
            except Exception as exc:
                raise RuntimeError(f"Could not generate chart {path}: {exc}") from exc
            paths[name] = str(path)
        if show:
            plt.show()
    finally:
        for figure_number in set(plt.get_fignums()) - existing_figures:
            plt.close(figure_number)
    return paths
