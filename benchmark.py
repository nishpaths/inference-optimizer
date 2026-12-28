"""Measure inference through a backend's run and synchronization methods."""

import time
import numpy as np



# Warm-up
def benchmark_inference(backend, input_feed, warmup_runs=100, benchmark_runs=1000):
    latencies = []
    print("Warming up...")

    for _ in range(warmup_runs):
        backend.run_inference(input_feed)

    backend.synchronize()
    for _ in range(benchmark_runs):
        start_time = time.perf_counter()
        backend.run_inference(input_feed)
        backend.synchronize()
        end_time = time.perf_counter()

        latency_ms = (end_time - start_time) * 1000
        latencies.append(latency_ms)

    # Measure inference latency
    print("Measurements collected:", len(latencies))
    print(f"Mean latency: {np.mean(latencies):.6f} ms")
    print(f"Median latency: {np.median(latencies):.6f} ms")
    print(f"Minimum latency: {np.min(latencies):.6f} ms")
    print(f"Maximum latency: {np.max(latencies):.6f} ms")
    print(f"Standard deviation: {np.std(latencies):.6f} ms")
    print(f"P95 latency: {np.percentile(latencies, 95):.6f} ms")
    print(f"P99 latency: {np.percentile(latencies, 99):.6f} ms")

    estimated_throughput = 1000 / np.mean(latencies)

    print(f"Estimated throughput: {estimated_throughput:.2f} inferences/sec")

    return {
        "measurements": len(latencies),
        "mean_ms": float(np.mean(latencies)),
        "median_ms": float(np.median(latencies)),
        "min_ms": float(np.min(latencies)),
        "max_ms": float(np.max(latencies)),
        "std_ms": float(np.std(latencies)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99))
    }

def measure_throughput(backend, input_feed, throughput_runs):
    # Measure throughput
    backend.synchronize()
    start_time = time.perf_counter()
    for _ in range(throughput_runs):
        backend.run_inference(input_feed)
    backend.synchronize()
    end_time = time.perf_counter()
    total_time = end_time - start_time
    throughput = throughput_runs / total_time

    print(f"Throughput: {throughput:.2f} inferences/sec")
    
    return throughput
