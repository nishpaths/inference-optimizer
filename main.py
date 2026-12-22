import load_model
import benchmark
import numpy as np
import optimizer


import json
from pathlib import Path
from datetime import datetime, timezone


import platform
import onnxruntime as ort

def main():
    model_path = "models/mobilenetv2-10.onnx"
    thread_counts = [1, 2, 4, 8]  # Example thread counts to test on my CPU currently

    optimizer_results = optimizer.optimize(model_path, thread_counts=[1, 2, 4, 8], trials=3)

    environment = {
        "platform": platform.system(),
        "processor": platform.processor(),
        "onnxruntime_version": ort.__version__,
    }
    model_info = {
        "model_path": model_path,
        "input_shape": None,  # need to find out how to get this later
    }
    benchmark_settings = {
        "warmup_runs": 100,
        "benchmark_runs": 1000,
        "throughput_runs": 1000,
        "trials_per_config": 3,
    }
    experiment = {
        "environment": environment,
        "model_info": model_info,
        "benchmark_settings": benchmark_settings,
        "configurations": optimizer_results,
    }

    Path("results").mkdir(exist_ok=True)
    filename = datetime.now(timezone.utc).strftime(
        "results/benchmark_%Y%m%d_%H%M%S_%f.json"
    )

    with open(filename, "w") as file:
        json.dump(experiment, file, indent=2)

    print(f"\nResults saved to {filename}")

    analyzed_results = optimizer.anaylyze_results(optimizer_results)
    print("\nAnalyzed Results:")
    print(json.dumps(analyzed_results, indent=2))
if __name__ == "__main__":
    main()