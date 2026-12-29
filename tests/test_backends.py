"""Verify backend ownership and timing boundaries without model inference."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from backends.onnx import ONNXBackend
from backends.base import BaseBackend
import benchmark


class BaseBackendTests(unittest.TestCase):
    def test_base_and_incomplete_backends_cannot_be_instantiated(self):
        class MissingSynchronizationBackend(BaseBackend):
            load_model = Mock()
            get_model_info = Mock()
            get_config = Mock()
            prepare_inputs = Mock()
            run_inference = Mock()

        with self.assertRaises(TypeError):
            BaseBackend()
        with self.assertRaisesRegex(TypeError, "synchronize"):
            MissingSynchronizationBackend()

    def test_onnx_backend_implements_the_interface(self):
        self.assertIsInstance(ONNXBackend(), BaseBackend)


class ONNXBackendTests(unittest.TestCase):
    def test_unloaded_methods_report_missing_model(self):
        backend = ONNXBackend()
        for method, args in (
            (backend.get_model_info, ()),
            (backend.get_config, ()),
            (backend.prepare_inputs, ()),
            (backend.run_inference, ({},)),
            (backend.synchronize, ()),
        ):
            with self.subTest(method=method.__name__):
                with self.assertRaisesRegex(RuntimeError, "Load a model"):
                    method(*args)

    def test_load_configuration_defaults_and_failed_reload(self):
        backend = ONNXBackend()
        with patch("backends.onnx.ort.InferenceSession") as create:
            self.assertIsNone(backend.load_model("first.onnx", {}))
            options = create.call_args.kwargs["sess_options"]
            self.assertEqual(options.intra_op_num_threads, 4)
            self.assertEqual(create.call_args.kwargs["providers"], ["CPUExecutionProvider"])
            session = backend.session
            session.get_session_options.return_value = options
            self.assertEqual(backend.get_config(), {"intra_op_num_threads": 4})

            create.side_effect = OSError("bad model")
            with self.assertRaisesRegex(OSError, "bad model"):
                backend.load_model("broken.onnx", {"intra_op_num_threads": 0})
            self.assertIs(backend.session, session)
            self.assertEqual(create.call_args.kwargs["sess_options"].intra_op_num_threads, 0)
            self.assertIsNot(create.call_args.kwargs["sess_options"], options)

    def test_invalid_configuration_does_not_create_session(self):
        backend = ONNXBackend()
        invalid = (
            (None, TypeError),
            ({"inter_op_num_threads": 2}, ValueError),
            ({"intra_op_num_threads": True}, TypeError),
            ({"intra_op_num_threads": 1.5}, TypeError),
            ({"intra_op_num_threads": -1}, ValueError),
        )
        with patch("backends.onnx.ort.InferenceSession") as create:
            for config, error in invalid:
                with self.subTest(config=config), self.assertRaises(error):
                    backend.load_model("unused.onnx", config)
            create.assert_not_called()

    def test_metadata_and_multiple_input_preparation(self):
        backend = ONNXBackend()
        backend.session = Mock()
        backend.session.get_inputs.return_value = [
            SimpleNamespace(name="features", shape=["batch", 3], type="tensor(float)"),
            SimpleNamespace(name="weights", shape=[3], type="tensor(double)"),
            SimpleNamespace(name="scale", shape=[], type="tensor(float16)"),
        ]
        backend.session.get_outputs.return_value = [
            SimpleNamespace(name="scores", shape=["batch", 1], type="tensor(float)"),
        ]
        backend.session.get_providers.return_value = ["CPUExecutionProvider"]
        info = backend.get_model_info()
        self.assertEqual(info["inputs"][0]["shape"], ["batch", 3])
        self.assertEqual(info["outputs"][0]["name"], "scores")
        self.assertEqual(info["providers"], ["CPUExecutionProvider"])
        with self.assertRaisesRegex(ValueError, "shape_overrides"):
            backend.prepare_inputs()
        first = backend.prepare_inputs({"features": (2, 3)})
        second = backend.prepare_inputs({"features": (2, 3)})
        self.assertEqual(first["features"].shape, (2, 3))
        for name, dtype in (("features", np.float32), ("weights", np.float64), ("scale", np.float16)):
            self.assertEqual(first[name].dtype, dtype)
            np.testing.assert_array_equal(first[name], second[name])

    def test_custom_integer_inputs_run_without_generation(self):
        backend = ONNXBackend()
        backend.session = Mock()
        backend.session.get_inputs.return_value = [
            SimpleNamespace(name="tokens", shape=[1, 3], type="tensor(int64)"),
        ]
        with self.assertRaisesRegex(ValueError, "model-specific test data"):
            backend.prepare_inputs()
        feed = {"tokens": np.array([[1, 2, 3]], dtype=np.int64)}
        outputs = backend.run_inference(feed)
        self.assertIs(outputs, backend.session.run.return_value)
        backend.session.run.assert_called_once_with(None, feed)
        backend.synchronize()
        self.assertEqual(backend.session.run.call_count, 1)

    def test_symbols_resolve_across_multiple_inputs_and_axes(self):
        backend = ONNXBackend()
        backend.session = Mock()
        backend.session.get_inputs.return_value = [
            SimpleNamespace(name="features", shape=["batch", "sequence", 3], type="tensor(float)"),
            SimpleNamespace(name="mask", shape=["batch", "sequence"], type="tensor(float)"),
            SimpleNamespace(name="fixed", shape=[2, 3], type="tensor(float)"),
        ]
        feed = backend.prepare_inputs(dimension_values={"batch": 2, "sequence": 8})
        self.assertEqual(feed["features"].shape, (2, 8, 3))
        self.assertEqual(feed["mask"].shape, (2, 8))
        self.assertEqual(feed["fixed"].shape, (2, 3))

    def test_static_shape_needs_no_settings(self):
        backend = ONNXBackend()
        backend.session = Mock()
        backend.session.get_inputs.return_value = [
            SimpleNamespace(name="arbitrary_name", shape=[1, 3, 8, 8], type="tensor(float)"),
        ]
        self.assertEqual(backend.prepare_inputs()["arbitrary_name"].shape, (1, 3, 8, 8))

    def test_unresolved_dimensions_identify_input_axis_and_symbol(self):
        backend = ONNXBackend()
        backend.session = Mock()
        backend.session.get_inputs.return_value = [
            SimpleNamespace(name="features", shape=["batch", "sequence", 3], type="tensor(float)"),
        ]
        with self.assertRaisesRegex(ValueError, "features.*axis 1.*'sequence'.*dimension_values"):
            backend.prepare_inputs(dimension_values={"batch": 1})

    def test_named_dimension_defaults_apply_across_inputs(self):
        backend = ONNXBackend()
        backend.session = Mock()
        for batch, sequence in (("N", "L"), ("batch_size", "sequence_length")):
            with self.subTest(batch=batch, sequence=sequence):
                backend.session.get_inputs.return_value = [
                    SimpleNamespace(name="features", shape=[batch, sequence, 3], type="tensor(float)"),
                    SimpleNamespace(name="mask", shape=[batch, sequence], type="tensor(float)"),
                    SimpleNamespace(name="fixed", shape=[8, 64], type="tensor(float)"),
                ]
                feed = backend.prepare_inputs()
                self.assertEqual(feed["features"].shape, (1, 128, 3))
                self.assertEqual(feed["mask"].shape, (1, 128))
                self.assertEqual(feed["fixed"].shape, (8, 64))

    def test_explicit_dimensions_shapes_and_arrays_override_defaults(self):
        backend = ONNXBackend()
        backend.session = Mock()
        backend.session.get_inputs.return_value = [
            SimpleNamespace(name="features", shape=["N", "L"], type="tensor(float)"),
        ]
        feed = backend.prepare_inputs(dimension_values={"N": 2, "L": 32})
        self.assertEqual(feed["features"].shape, (2, 32))
        feed = backend.prepare_inputs({"features": (4, 16)})
        self.assertEqual(feed["features"].shape, (4, 16))
        data = np.zeros((3, 8), dtype=np.float32)
        self.assertIs(backend.prepare_inputs(input_feed={"features": data})["features"], data)

    def test_other_symbols_still_require_explicit_values(self):
        backend = ONNXBackend()
        backend.session = Mock()
        backend.session.get_inputs.return_value = [
            SimpleNamespace(name="features", shape=["N", "height", 3], type="tensor(float)"),
        ]
        with self.assertRaisesRegex(ValueError, "axis 1.*'height'.*dimension_values"):
            backend.prepare_inputs()
        feed = backend.prepare_inputs(dimension_values={"height": 16})
        self.assertEqual(feed["features"].shape, (1, 16, 3))

    def test_unnamed_dimensions_and_unknown_rank_require_full_override(self):
        backend = ONNXBackend()
        backend.session = Mock()
        for declared in ([None, 3], None):
            with self.subTest(shape=declared):
                backend.session.get_inputs.return_value = [
                    SimpleNamespace(name="features", shape=declared, type="tensor(float)"),
                ]
                with self.assertRaisesRegex(ValueError, "shape_overrides"):
                    backend.prepare_inputs(dimension_values={"batch": 1})
                feed = backend.prepare_inputs({"features": (2, 3)})
                self.assertEqual(feed["features"].shape, (2, 3))

    def test_explicit_shapes_take_precedence_but_preserve_static_dimensions(self):
        backend = ONNXBackend()
        backend.session = Mock()
        backend.session.get_inputs.return_value = [
            SimpleNamespace(name="features", shape=["batch", 3], type="tensor(float)"),
        ]
        feed = backend.prepare_inputs({"features": (2, 3)}, dimension_values={"batch": 1})
        self.assertEqual(feed["features"].shape, (2, 3))
        for shape in ((2,), (2, 4), (True, 3), (-1, 3), (1.5, 3), None):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                backend.prepare_inputs({"features": shape})
        with self.assertRaisesRegex(ValueError, "Unknown input names"):
            backend.prepare_inputs({"wrong_name": (2, 3)})

    def test_dimension_values_require_non_negative_integer_sizes(self):
        backend = ONNXBackend()
        backend.session = Mock()
        backend.session.get_inputs.return_value = [
            SimpleNamespace(name="features", shape=["batch", 3], type="tensor(float)"),
        ]
        for value in (-1, True, 1.5, "1", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "batch"):
                backend.prepare_inputs(dimension_values={"batch": value})
        with self.assertRaises(TypeError):
            backend.prepare_inputs(dimension_values=[])
        for key in (1, ""):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "symbol names"):
                backend.prepare_inputs(dimension_values={key: 1})

    def test_supplied_integer_arrays_define_dynamic_sizes_without_generation(self):
        backend = ONNXBackend()
        backend.session = Mock()
        backend.session.get_inputs.return_value = [
            SimpleNamespace(name=name, shape=["batch", "sequence"], type="tensor(int64)")
            for name in ("ids", "mask")
        ]
        supplied = {
            "ids": np.zeros((1, 8), dtype=np.int64),
            "mask": np.ones((1, 8), dtype=np.int64),
        }
        feed = backend.prepare_inputs(input_feed=supplied)
        self.assertIs(feed["ids"], supplied["ids"])
        self.assertIs(feed["mask"], supplied["mask"])
        with self.assertRaisesRegex(ValueError, "shared dimension"):
            backend.prepare_inputs(input_feed={**supplied, "mask": np.ones((1, 4), dtype=np.int64)})

    def test_supplied_arrays_validate_names_types_shapes_and_dimension_settings(self):
        backend = ONNXBackend()
        backend.session = Mock()
        backend.session.get_inputs.return_value = [
            SimpleNamespace(name="ids", shape=["batch", 8], type="tensor(int64)"),
        ]
        for data, error in (
            (np.zeros((1, 8), dtype=np.int32), ValueError),
            (np.zeros((1, 7), dtype=np.int64), ValueError),
            (np.zeros((8,), dtype=np.int64), ValueError),
            ([[0] * 8], TypeError),
            (None, TypeError),
        ):
            with self.subTest(data=data), self.assertRaises(error):
                backend.prepare_inputs(input_feed={"ids": data})
        with self.assertRaisesRegex(ValueError, "Unknown input names"):
            backend.prepare_inputs(input_feed={"typo": np.zeros((1, 8), dtype=np.int64)})
        with self.assertRaises(TypeError):
            backend.prepare_inputs(input_feed=[])
        supplied = {"ids": np.zeros((1, 8), dtype=np.int64)}
        with self.assertRaisesRegex(ValueError, "dimension_values"):
            backend.prepare_inputs(input_feed=supplied, dimension_values={"batch": 2})
        with self.assertRaisesRegex(ValueError, "expected"):
            backend.prepare_inputs({"ids": (2, 8)}, input_feed=supplied)

    def test_partial_feed_generates_only_missing_float_inputs(self):
        backend = ONNXBackend()
        backend.session = Mock()
        backend.session.get_inputs.return_value = [
            SimpleNamespace(name="ids", shape=[1, 8], type="tensor(int64)"),
            SimpleNamespace(name="features", shape=[1, 8], type="tensor(float)"),
        ]
        ids = np.zeros((1, 8), dtype=np.int64)
        feed = backend.prepare_inputs(input_feed={"ids": ids})
        self.assertIs(feed["ids"], ids)
        self.assertEqual(feed["features"].dtype, np.float32)
        self.assertEqual(feed["features"].shape, (1, 8))


class BenchmarkBackendTests(unittest.TestCase):
    def test_latency_waits_for_completion_within_measurement(self):
        events = []
        backend = SimpleNamespace(
            run_inference=lambda feed: events.append("run"),
            synchronize=lambda: events.append("sync"),
        )

        def clock():
            events.append("clock")
            return len(events) / 1000

        with patch.object(benchmark.time, "perf_counter", side_effect=clock):
            stats = benchmark.benchmark_inference(backend, {}, warmup_runs=1, benchmark_runs=2)
        self.assertEqual(events, ["run", "sync"] + ["clock", "run", "sync", "clock"] * 2)
        self.assertEqual(stats["measurements"], 2)
        self.assertAlmostEqual(stats["mean_ms"], 3)

    def test_throughput_waits_before_and_after_timed_batch(self):
        events = []
        backend = SimpleNamespace(
            run_inference=lambda feed: events.append("run"),
            synchronize=lambda: events.append("sync"),
        )

        def clock():
            events.append("clock")
            return len(events)

        with patch.object(benchmark.time, "perf_counter", side_effect=clock):
            throughput = benchmark.measure_throughput(backend, {}, throughput_runs=2)
        self.assertEqual(events, ["sync", "clock", "run", "run", "sync", "clock"])
        self.assertEqual(throughput, 0.5)


if __name__ == "__main__":
    unittest.main()
