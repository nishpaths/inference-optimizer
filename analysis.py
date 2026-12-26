"""Statistical aggregation of measured CPU thread experiments."""

from statistics import mean, stdev


def analyze_results(experiment_results, baseline_threads=1):
    """Summarize trial statistics in input order relative to a tested baseline."""
    analyzed_results = []
    seen_threads = set()

    for configuration in experiment_results:
        for thread_key, trials in configuration.items():
            threads = int(thread_key)

            if threads in seen_threads:
                raise ValueError(f"Duplicate thread configuration: {threads}")
            seen_threads.add(threads)

            if not trials:
                raise ValueError(f"No trials recorded for {threads} threads.")

            latency_stats = [trial["latency_stats"] for trial in trials]
            trial_means = [stats["mean_ms"] for stats in latency_stats]
            throughputs = [trial["throughput"] for trial in trials]

            summary = {
                "threads": threads,
                "configuration_label": f"{threads} {'thread' if threads == 1 else 'threads'}",
                "trial_count": len(trials),
                "mean_latency_ms": mean(trial_means),
                "avg_trial_median_ms": mean(s["median_ms"] for s in latency_stats),
                "avg_trial_p95_ms": mean(s["p95_ms"] for s in latency_stats),
                "avg_trial_p99_ms": mean(s["p99_ms"] for s in latency_stats),
                "min_latency_ms": min(s["min_ms"] for s in latency_stats),
                "max_latency_ms": max(s["max_ms"] for s in latency_stats),
                "mean_throughput": mean(throughputs),
                "trial_mean_latency_std_ms": (
                    stdev(trial_means) if len(trials) > 1 else None
                ),
            }
            analyzed_results.append(summary)

    baseline = next(
        (row for row in analyzed_results if row["threads"] == baseline_threads),
        None,
    )
    if baseline is None:
        raise ValueError(f"Baseline of {baseline_threads} threads was not tested.")

    baseline_latency = baseline["mean_latency_ms"]
    if baseline_latency <= 0:
        raise ValueError("Baseline mean latency must be positive.")

    for summary in analyzed_results:
        latency = summary["mean_latency_ms"]
        if latency <= 0:
            raise ValueError(f"Mean latency must be positive for {summary['threads']} threads.")

        summary["baseline_threads"] = baseline_threads
        summary["speedup"] = baseline_latency / latency
        summary["latency_reduction_pct"] = 100 * (1 - latency / baseline_latency)

    return analyzed_results
