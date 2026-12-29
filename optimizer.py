"""Coordinate CPU experiments, statistical analysis, and chart output."""

from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import analysis
import benchmark
from backends.onnx import ONNXBackend


def optimize(
    model_path, thread_counts, trials=3, *, baseline_threads=1,
    shape_overrides=None, dimension_values=None, input_feed=None,
    output_dir="results", show_plots=True,
):
    """Run a thread sweep and return the saved experiment report.

    Each run saves experiment.json and charts in its own UTC-stamped directory.
    Unlike the original API,
    the return value contains both raw ``configurations`` and
    ``analysis_results``. Dynamic N/batch_size symbols default to 1 and
    L/sequence_length to 128. Other dynamic sizes require ``dimension_values``
    or concrete per-input ``shape_overrides``.
    ``input_feed`` supplies model-specific NumPy arrays, including integer inputs.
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
        "dimension_values": {} if dimension_values is None else dict(dimension_values),
    }
    experiment_results = []
    input_metadata = None
    for threads in thread_counts:
        trial_results = []
        for trial in range(trials):
            backend = ONNXBackend()
            backend.load_model(model_path, {"intra_op_num_threads": threads})
            configured_threads = backend.get_config()["intra_op_num_threads"]
            if threads != configured_threads:
                print(
                    f"Warning: Requested {threads} threads, but session is using "
                    f"{configured_threads} threads."
                )
            prepared_inputs = backend.prepare_inputs(
                shape_overrides=shape_overrides, dimension_values=dimension_values,
                input_feed=input_feed,
            )
            if input_metadata is None:
                input_metadata = [
                    {
                        "name": info["name"],
                        "declared_shape": info["shape"],
                        "shape": list(prepared_inputs[info["name"]].shape),
                        "type": info["type"],
                        "source": "supplied" if input_feed is not None and info["name"] in input_feed else "generated",
                    }
                    for info in backend.get_model_info()["inputs"]
                ]
            trial_results.append({
                "trial": trial + 1,
                "thread": threads,
                "latency_stats": benchmark.benchmark_inference(
                    backend, prepared_inputs,
                    warmup_runs=settings["warmup_runs"],
                    benchmark_runs=settings["benchmark_runs"],
                ),
                "throughput": benchmark.measure_throughput(
                    backend, prepared_inputs, throughput_runs=settings["throughput_runs"],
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
            "onnxruntime_version": ONNXBackend.runtime_version,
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
