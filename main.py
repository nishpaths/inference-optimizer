import json

import numpy as np

import optimizer


def main():
    #testing resnet model right now
    experiment = optimizer.optimize(
    "models/resnet18-v1-7.onnx",
    thread_counts=[1, 2, 4, 8],
    trials=3,
    )
    print("\nAnalyzed Results:")
    print(json.dumps(experiment["analysis_results"], indent=2))


if __name__ == "__main__":
    main()
