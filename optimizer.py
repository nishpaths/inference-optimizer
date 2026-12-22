import load_model
import benchmark
from statistics import mean, stdev


#thread count is a tuple....need to make the thread count automated for later use/final project 
def optimize(model_path, thread_counts, trials=3):
   experiment_results = []
   for threads in thread_counts:
      config_results = {threads: []}
      for trial in range(trials):
         #need to put trial number in the results so that we can see which trial is which
         trial_results = {"trial": trial + 1, "thread": threads}
         session = load_model.run_session(model_path, intra_op_num_threads=threads)

         configured_threads = load_model.number_of_threads(session)
         if threads != configured_threads:
            print(f"Warning: Requested {threads} threads, but session is using {configured_threads} threads.")


         input_feed = benchmark.create_input_feed(session, shape_overrides={"input": (1, 3, 224, 224)})
         trial_results["latency_stats"] = benchmark.benchmark_inference(session, input_feed, warmup_runs=100, benchmark_runs=1000)
         trial_results["throughput"] = benchmark.measure_throughput(session, input_feed, throughput_runs=1000)
         config_results[threads].append(trial_results)
      experiment_results.append(config_results)
   return experiment_results

def anaylyze_results(experiment_results, baseline_threads = 1):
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

def reccomend_config(experiment_results):
   # Placeholder for recommendation logic

   pass