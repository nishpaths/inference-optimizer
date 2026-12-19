import time
import numpy as np



def create_input_feed(session, shape_overrides=None):
    shape_overrides = shape_overrides or {}
    rng = np.random.default_rng(42)
    input_feed = {}

    for info in session.get_inputs():
        shape = shape_overrides.get(info.name, info.shape)

        if any(not isinstance(dim, int) or dim < 0 for dim in shape):
            raise ValueError(
                f"Input '{info.name}' has dynamic shape {info.shape}. "
                "Provide a concrete shape in shape_overrides."
            )

        if info.type == "tensor(float)":
            data = rng.random(shape).astype(np.float32)
        elif info.type == "tensor(float16)":
            data = rng.random(shape).astype(np.float16)
        elif info.type == "tensor(double)":
            data = rng.random(shape).astype(np.float64)
        else:
            raise ValueError(
                f"Input '{info.name}' uses {info.type}. "
                "Provide model-specific test data for this input."
            )

        input_feed[info.name] = data

    return input_feed


# Warm-up
def benchmark_inference(session, input_feed, warmup_runs=100, benchmark_runs=1000):
    latencies = []
    print("Warming up...")

    for _ in range(warmup_runs):
        session.run(None, input_feed)

    for _ in range(benchmark_runs):
        start_time = time.perf_counter()
        session.run(None, input_feed)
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

def measure_throughput(session, input_feed, throughput_runs):
    # Measure throughput
    start_time = time.perf_counter()
    for _ in range(throughput_runs):
        session.run(None, input_feed)
    end_time = time.perf_counter()
    total_time = end_time - start_time
    throughput = throughput_runs / total_time

    print(f"Throughput: {throughput:.2f} inferences/sec")
    
    return throughput