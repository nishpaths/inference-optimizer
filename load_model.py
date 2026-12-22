import onnxruntime as ort
import numpy as np



def number_of_threads(session):
   return session.get_session_options().intra_op_num_threads 

def run_session(model_path, intra_op_num_threads=4):
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = intra_op_num_threads
    return ort.InferenceSession(
        model_path,
        providers=["CPUExecutionProvider"],
        sess_options=session_options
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

    