import json

import numpy as np

import optimizer


def main():
    model_path = "models/resnet18-v1-7.onnx"
    thread_counts = [1, 2, 4, 8]
    dimension_values = {"N": 1}
    input_feed = None
    shape = (dimension_values["N"], 3, 224, 224)
    # Synthetic tensors test inference performance, not prediction accuracy.
    # For real text, use input_ids and attention_mask from the matching tokenizer.
    experiment = optimizer.optimize(
        model_path, thread_counts=thread_counts, trials=3,
        dimension_values=dimension_values,
        input_feed=input_feed,
    )
    print("\nAnalyzed Results:")
    print(json.dumps(experiment["analysis_results"], indent=2))


if __name__ == "__main__":
    main()
