import onnxruntime as ort
import numpy as np


def run_session(model_path):
    return ort.InferenceSession(
        model_path,
        providers=["CPUExecutionProvider"]
    )


def display_model_info(session):
    print("\nModel Inputs:")
    for info in session.get_inputs():
        print("Name:", info.name)
        print("Shape:", info.shape)
        print("Type:", info.type)

    print("\nModel Outputs:")
    for info in session.get_outputs():
        print("Name:", info.name)
        print("Shape:", info.shape)
        print("Type:", info.type)

    print("\nExecution Provider:", session.get_providers())


def run_inference(session, input_feed):
    return session.run(None, input_feed)

    