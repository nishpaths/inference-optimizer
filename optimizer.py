"""Coordinate CPU experiments, statistical analysis, and chart output."""

from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import onnxruntime as ort

import analysis
import benchmark
import load_model


def optimize(
    model_path, thread_counts, trials=3, *, baseline_threads=1,
    shape_overrides=None, output_dir="results", show_plots=True,
):
    """Run a thread sweep and return the saved experiment report.

    Each run saves experiment.json and charts in its own UTC-stamped directory.
    Unlike the original API,
    the return value contains both raw ``configurations`` and
    ``analysis_results``. Dynamic model inputs require concrete shape overrides.
    """
    thread_counts = list(thread_counts)
    if not thread_counts or any(
        not isinstance(value, int) or isinstance(value, bool) or value <= 0
        for value in thread_counts
    ):
        raise ValueError("Thread counts must be positive integers.")
    if len(set(thread_counts)) != len(thread_counts):
        raise ValueError("Thread configurations must be unique.")
    if baseline_threads not in thread_counts:
        raise ValueError(f"Baseline of {baseline_threads} threads was not tested.")
    if not isinstance(trials, int) or isinstance(trials, bool) or trials < 1:
        raise ValueError("Trials must be a positive integer.")

    settings = {
        "warmup_runs": 100,
        "benchmark_runs": 1000,
        "throughput_runs": 1000,
        "trials_per_config": trials,
    }
    experiment_results = []
    input_metadata = None
    for threads in thread_counts:
        trial_results = []
        for trial in range(trials):
            session = load_model.run_session(model_path, intra_op_num_threads=threads)
            configured_threads = load_model.number_of_threads(session)
            if threads != configured_threads:
                print(
                    f"Warning: Requested {threads} threads, but session is using "
                    f"{configured_threads} threads."
                )
            input_feed = benchmark.create_input_feed(
                session, shape_overrides=shape_overrides,
            )
            if input_metadata is None:
                input_metadata = [
                    {
                        "name": info.name,
                        "declared_shape": info.shape,
                        "shape": list(input_feed[info.name].shape),
                        "type": info.type,
                    }
                    for info in session.get_inputs()
                ]
            trial_results.append({
                "trial": trial + 1,
                "thread": threads,
                "latency_stats": benchmark.benchmark_inference(
                    session, input_feed,
                    warmup_runs=settings["warmup_runs"],
                    benchmark_runs=settings["benchmark_runs"],
                ),
                "throughput": benchmark.measure_throughput(
                    session, input_feed, throughput_runs=settings["throughput_runs"],
                ),
            })
        experiment_results.append({threads: trial_results})

    analyzed_results = analysis.analyze_results(
        experiment_results, baseline_threads=baseline_threads,
    )
    model_name = Path(model_path).stem
    experiment = {
        "environment": {
            "platform": platform.system(),
            "processor": platform.processor(),
            "onnxruntime_version": ort.__version__,
        },
        "model_info": {
            "model_path": str(model_path),
            "model_name": model_name,
            "inputs": input_metadata,
        },
        "benchmark_settings": settings,
        "configurations": experiment_results,
        "analysis_results": analyzed_results,
    }
    experiment_dir = Path(output_dir) / datetime.now(timezone.utc).strftime(
        "experiment_%Y%m%d_%H%M%S_%f"
    )
    experiment_dir.mkdir(parents=True, exist_ok=False)
    prefix = experiment_dir / "experiment"
    report_path = prefix.with_suffix(".json")
    try:
        with report_path.open("w", encoding="utf-8") as report:
            json.dump(experiment, report, indent=2)
    except OSError as exc:
        raise OSError(f"Could not save experiment report {report_path}: {exc}") from exc
    print(f"\nResults saved to {report_path}")

    # Import after saving so even a missing plotting dependency leaves a report.
    import visualization

    chart_paths = visualization.generate_charts(
        analyzed_results, output_prefix=prefix, model_name=model_name,
        scaling_key="threads", show=show_plots,
    )
    for chart_path in chart_paths.values():
        print(f"Chart saved to {chart_path}")
    return experiment


def anaylyze_results(experiment_results, baseline_threads=1):
    """Compatibility wrapper for the original misspelled analysis entry point."""
    return analysis.analyze_results(experiment_results, baseline_threads)


def reccomend_config(experiment_results):
    # Placeholder for recommendation logic.
    pass
