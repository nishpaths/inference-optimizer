import load_model
import benchmark
import numpy as np


import json
from pathlib import Path
from datetime import datetime, timezone


import platform
import onnxruntime as ort


def main():
    model_path = "models/mobilenetv2-10.onnx"
    session = load_model.run_session(model_path)

    print("Model loaded successfully!")
    load_model.display_model_info(session)

    # Create synthetic input once
    input_feed = benchmark.create_input_feed(
        session,
        shape_overrides={"input": (1, 3, 224, 224)}
    )

    # Run one inference to check execution
    outputs = load_model.run_inference(session, input_feed)
    scores = outputs[0]

    for name, data in input_feed.items():
        print(f"\nInput '{name}' shape:", data.shape)
        print("Input dtype:", data.dtype)

    print("Output shape:", scores.shape)

    class_index = int(np.argmax(scores[0]))
    print("Highest-scoring class index:", class_index)
    print("Highest score:", scores[0, class_index])

    # Measure performance using the same input
    latency_stats = benchmark.benchmark_inference(session, input_feed, warmup_runs=100, benchmark_runs=1000)
    throughput = benchmark.measure_throughput(session, input_feed, throughput_runs=1000)


    environment = {
        "platform": platform.system(),
        "processor": platform.processor(),
        "onnxruntime_version": ort.__version__
    }
    results = {
        "environment": environment,
        "input_shape": {name: data.shape for name, data in input_feed.items()},
        "providers": session.get_providers(),
        "warmup runs": 100,
        "benchmark runs": 1000,
        "latency_stats": latency_stats,
        "throughput": throughput
    }

    Path("results").mkdir(exist_ok=True)
    filename = datetime.now(timezone.utc).strftime(
        "results/benchmark_%Y%m%d_%H%M%S_%f.json"
    )

    with open(filename, "w") as file:
        json.dump(results, file, indent=2)

    print(f"\nResults saved to {filename}")

if __name__ == "__main__":
    main()