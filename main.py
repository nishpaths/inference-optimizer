import json

import optimizer


def main():
    model_path = "models/mobilenetv2-10.onnx"
    thread_counts = [1, 2, 4, 8]
    # This experiment measures one image per inference. The model declares a
    # symbolic batch size, so its concrete input shape belongs in run settings.
    shape_overrides = {"input": (1, 3, 224, 224)}
    experiment = optimizer.optimize(
        model_path, thread_counts=thread_counts, trials=3,
        shape_overrides=shape_overrides,
    )
    print("\nAnalyzed Results:")
    print(json.dumps(experiment["analysis_results"], indent=2))


if __name__ == "__main__":
    main()
