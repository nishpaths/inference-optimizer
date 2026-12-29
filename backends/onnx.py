"""ONNX Runtime model loading and synchronous CPU inference."""

from collections.abc import Mapping

import numpy as np
import onnxruntime as ort

from backends.base import BaseBackend


class ONNXBackend(BaseBackend):
    runtime_version = ort.__version__

    def __init__(self):
        self.session = None

    def load_model(self, model_path, config):
        """Replace the current session only after a successful CPU model load."""
        if not isinstance(config, dict):
            raise TypeError("config must be a dictionary")

        unsupported = config.keys() - {"intra_op_num_threads"}
        if unsupported:
            raise ValueError(f"Unsupported configuration keys: {list(unsupported)!r}")

        threads = config.get("intra_op_num_threads", 4)
        if isinstance(threads, bool) or not isinstance(threads, int):
            raise TypeError("intra_op_num_threads must be an integer")
        if threads < 0:
            raise ValueError("intra_op_num_threads must be non-negative")

        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"],
            sess_options=session_options,
        )

    def _require_session(self):
        if self.session is None:
            raise RuntimeError("Load a model before using the backend.")
        return self.session

    def get_model_info(self):
        """Return serializable input/output metadata and execution providers."""
        session = self._require_session()

        def describe(values):
            return [
                {
                    "name": info.name,
                    "shape": list(info.shape) if info.shape is not None else None,
                    "type": info.type,
                }
                for info in values
            ]

        return {
            "inputs": describe(session.get_inputs()),
            "outputs": describe(session.get_outputs()),
            "providers": session.get_providers(),
        }

    def get_config(self):
        """Return the thread configuration stored by the active session."""
        options = self._require_session().get_session_options()
        return {"intra_op_num_threads": options.intra_op_num_threads}

    def prepare_inputs(self, shape_overrides=None, *, dimension_values=None, input_feed=None):
        """Validate supplied arrays and generate missing floating-point inputs.

        Explicit input shapes take precedence over symbolic dimension values.
        Fixed model dimensions must match any explicit shape override.
        Missing N/batch_size symbols default to 1; L/sequence_length to 128.
        """
        session = self._require_session()
        shape_overrides = {} if shape_overrides is None else shape_overrides
        dimension_values = {} if dimension_values is None else dimension_values
        supplied = {} if input_feed is None else input_feed
        if not isinstance(shape_overrides, Mapping):
            raise TypeError("shape_overrides must be a mapping of input names to shapes")
        if not isinstance(dimension_values, Mapping):
            raise TypeError("dimension_values must be a mapping of symbols to sizes")
        if not isinstance(supplied, Mapping):
            raise TypeError("input_feed must be a mapping of input names to NumPy arrays")
        for symbol, size in dimension_values.items():
            if not isinstance(symbol, str) or not symbol:
                raise ValueError("dimension_values keys must be non-empty symbol names")
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                raise ValueError(f"Dimension '{symbol}' must be a non-negative integer")

        inputs = session.get_inputs()
        unknown_inputs = shape_overrides.keys() - {info.name for info in inputs}
        if unknown_inputs:
            raise ValueError(f"Unknown input names in shape_overrides: {list(unknown_inputs)!r}")
        unknown_inputs = supplied.keys() - {info.name for info in inputs}
        if unknown_inputs:
            raise ValueError(f"Unknown input names in input_feed: {list(unknown_inputs)!r}")
        rng = np.random.default_rng(42)
        input_feed = {}
        resolved_symbols = {}
        dimension_defaults = {"N": 1, "batch_size": 1, "L": 128, "sequence_length": 128}
        dtypes = {
            "tensor(float)": np.float32,
            "tensor(float16)": np.float16,
            "tensor(double)": np.float64,
            "tensor(int8)": np.int8,
            "tensor(int16)": np.int16,
            "tensor(int32)": np.int32,
            "tensor(int64)": np.int64,
            "tensor(uint8)": np.uint8,
            "tensor(uint16)": np.uint16,
            "tensor(uint32)": np.uint32,
            "tensor(uint64)": np.uint64,
            "tensor(bool)": np.bool_,
        }

        for info in inputs:
            data = supplied.get(info.name)
            if info.name in supplied:
                if not isinstance(data, np.ndarray):
                    raise TypeError(f"Input '{info.name}' must be a NumPy array")
                if info.type not in dtypes or data.dtype != np.dtype(dtypes[info.type]):
                    raise ValueError(
                        f"Input '{info.name}' requires {info.type}, got NumPy dtype {data.dtype}"
                    )
            if info.name in shape_overrides:
                shape = shape_overrides[info.name]
            elif data is not None:
                shape = data.shape
                if info.shape is not None:
                    for axis, dim in enumerate(info.shape):
                        if isinstance(dim, str) and dim in dimension_values:
                            if axis < data.ndim and data.shape[axis] != dimension_values[dim]:
                                raise ValueError(
                                    f"Input '{info.name}' axis {axis} must match "
                                    f"dimension_values[{dim!r}]={dimension_values[dim]}"
                                )
            elif info.shape is None:
                raise ValueError(
                    f"Input '{info.name}' has unknown rank. "
                    "Provide its concrete shape in shape_overrides."
                )
            else:
                shape = []
                for axis, dim in enumerate(info.shape):
                    resolved = (
                        dimension_values.get(dim, dimension_defaults.get(dim))
                        if isinstance(dim, str) else dim
                    )
                    if isinstance(resolved, bool) or not isinstance(resolved, int) or resolved < 0:
                        raise ValueError(
                            f"Input '{info.name}' axis {axis} has unresolved dimension {dim!r} "
                            f"in shape {info.shape}. Provide a value for this symbol in "
                            "dimension_values, or a concrete input shape in shape_overrides."
                        )
                    shape.append(resolved)

            if not isinstance(shape, (list, tuple)) or any(
                isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in shape
            ):
                raise ValueError(f"Input '{info.name}' requires a list or tuple of non-negative integer sizes")
            if info.shape is not None:
                if len(shape) != len(info.shape):
                    raise ValueError(f"Input '{info.name}' requires rank {len(info.shape)}, got shape {shape}")
                for axis, (declared, actual) in enumerate(zip(info.shape, shape)):
                    if isinstance(declared, int) and declared >= 0 and declared != actual:
                        raise ValueError(
                            f"Input '{info.name}' axis {axis} requires size {declared}, got {actual}"
                        )
                    if isinstance(declared, str) and declared:
                        if declared in resolved_symbols and resolved_symbols[declared] != actual:
                            raise ValueError(
                                f"Input '{info.name}' gives shared dimension '{declared}' "
                                f"size {actual}, expected {resolved_symbols[declared]}"
                            )
                        resolved_symbols[declared] = actual
            if data is not None:
                if tuple(shape) != data.shape:
                    raise ValueError(
                        f"Input '{info.name}' has shape {data.shape}, expected {tuple(shape)}"
                    )
                input_feed[info.name] = data
                continue
            if info.type not in dtypes or not np.issubdtype(dtypes[info.type], np.floating):
                raise ValueError(
                    f"Input '{info.name}' uses {info.type}. "
                    "Provide model-specific test data for this input via input_feed."
                )
            input_feed[info.name] = rng.random(shape).astype(dtypes[info.type])

        return input_feed

    def run_inference(self, input_feed):
        """Run all outputs using caller-provided or generated input tensors."""
        return self._require_session().run(None, input_feed)

    def synchronize(self):
        """CPU session.run is synchronous, so no additional wait is required."""
        self._require_session()
