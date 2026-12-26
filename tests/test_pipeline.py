"""Verify plots and orchestration without executing model inference."""

import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

import analysis
import main
import optimizer
import visualization


SAVED_REPORT = (
    Path(__file__).resolve().parents[1]
    / "results/benchmark_20261222_195622_062323.json"
)


class VisualizationTests(unittest.TestCase):
    def setUp(self):
        self.raw = json.loads(SAVED_REPORT.read_text())["configurations"]
        self.rows = analysis.analyze_results(self.raw)

    def tearDown(self):
        plt.close("all")

    def test_import_has_no_plotting_side_effects(self):
        with patch.object(plt, "show") as show:
            importlib.reload(visualization)
        show.assert_not_called()
        self.assertEqual(plt.get_fignums(), [])

    def test_analysis_preserves_order_and_supports_other_baselines(self):
        rows = analysis.analyze_results(list(reversed(self.raw)), baseline_threads=4)
        self.assertEqual([row["threads"] for row in rows], [8, 4, 2, 1])
        self.assertEqual(rows[1]["speedup"], 1)
        self.assertAlmostEqual(rows[0]["speedup"], rows[1]["mean_latency_ms"] / rows[0]["mean_latency_ms"])
        self.assertEqual(optimizer.anaylyze_results(self.raw), self.rows)

    def test_all_chart_values_and_categorical_order(self):
        rows = list(reversed(self.rows))
        for plot, metric in (
            (visualization.plot_latency, "mean_latency_ms"),
            (visualization.plot_throughput, "mean_throughput"),
            (visualization.plot_speedup, "speedup"),
        ):
            with self.subTest(metric=metric):
                fig, ax = plot(rows, model_name="An arbitrary model")
                fig.canvas.draw()
                self.assertTrue(ax.yaxis_inverted())
                self.assertEqual([p.get_width() for p in ax.patches], [r[metric] for r in rows])
                self.assertGreater(ax.get_xlim()[1], max(r[metric] for r in rows))
                self.assertEqual([t.get_text() for t in ax.get_yticklabels()], [r["configuration_label"] for r in rows])
                self.assertIn("An arbitrary model", ax.get_title())
                plt.close(fig)
        fig, ax = visualization.plot_tail_latency(rows)
        for bars, metric in zip(ax.containers, ("avg_trial_median_ms", "avg_trial_p95_ms", "avg_trial_p99_ms")):
            self.assertEqual([p.get_width() for p in bars], [r[metric] for r in rows])
        self.assertTrue(ax.yaxis_inverted())
        self.assertGreater(ax.get_xlim()[1], max(r["avg_trial_p99_ms"] for r in rows))
        fig, ax = visualization.plot_trial_variability(rows)
        for container, row in zip(ax.containers, rows):
            segment = container.lines[2][0].get_segments()[0]
            self.assertAlmostEqual(segment[0][0], row["mean_latency_ms"] - row["trial_mean_latency_std_ms"])
            self.assertAlmostEqual(segment[1][0], row["mean_latency_ms"] + row["trial_mean_latency_std_ms"])
        self.assertTrue(ax.yaxis_inverted())
        self.assertGreater(ax.get_xlim()[1], max(r["mean_latency_ms"] + r["trial_mean_latency_std_ms"] for r in rows))

    def test_numeric_scaling_uses_sorted_thread_values(self):
        fig, ax = visualization.plot_speedup(list(reversed(self.rows)), scaling_key="threads")
        self.assertEqual(list(ax.lines[0].get_xdata()), [1, 2, 4, 8])
        self.assertEqual(list(ax.lines[0].get_ydata()), [r["speedup"] for r in self.rows])

    def test_single_trial_and_non_thread_labels(self):
        raw = [{key: trials[:1]} for config in self.raw for key, trials in config.items()]
        rows = analysis.analyze_results(raw)
        for row, label in zip(rows, ("FP32", "INT8", "Provider A", "Provider B")):
            row.pop("threads")
            row["configuration_label"] = label
            self.assertIsNone(row["trial_mean_latency_std_ms"])
        with TemporaryDirectory() as directory, patch.object(plt, "show") as show:
            paths = visualization.generate_charts(rows, output_prefix=Path(directory) / "generic", show=False)
            self.assertEqual(len(paths), 5)
            show.assert_not_called()
        fig, ax = visualization.plot_trial_variability(rows)
        self.assertEqual(len(ax.texts), 4)
        self.assertTrue(all("unavailable" in text.get_text() for text in ax.texts))

    def test_save_show_and_cleanup(self):
        original, _ = plt.subplots()
        with TemporaryDirectory() as directory, patch.object(plt, "show") as show:
            prefix = Path(directory) / "experiment"
            paths = visualization.generate_charts(self.rows, output_prefix=prefix, show=True)
            show.assert_called_once_with()
            self.assertEqual(len(paths), 5)
            for name, path in paths.items():
                self.assertEqual(Path(path).name, f"experiment_{name}.png")
                self.assertTrue(Path(path).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(plt.get_fignums(), [original.number])
        with TemporaryDirectory() as directory, patch.object(Figure, "savefig", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(RuntimeError, r"broken_latency.png"):
                visualization.generate_charts(self.rows, output_prefix=Path(directory) / "broken", show=False)
        self.assertEqual(plt.get_fignums(), [original.number])


class OptimizerTests(unittest.TestCase):
    def test_main_supplies_concrete_shape_for_dynamic_batch(self):
        session = SimpleNamespace(get_inputs=lambda: [
            SimpleNamespace(name="input", shape=["batch_size", 3, 224, 224], type="tensor(float)"),
        ])

        def check_input_configuration(model_path, **settings):
            feed = optimizer.benchmark.create_input_feed(
                session, shape_overrides=settings["shape_overrides"],
            )
            self.assertEqual(feed["input"].shape, (1, 3, 224, 224))
            return {"analysis_results": []}

        with patch.object(main.optimizer, "optimize", side_effect=check_input_configuration) as run:
            main.main()
            run.assert_called_once()

    def test_pipeline_forwards_metadata_and_saves_before_display(self):
        stats = json.loads(SAVED_REPORT.read_text())["configurations"][0]["1"][0]["latency_stats"]
        session = SimpleNamespace(get_inputs=lambda: [
            SimpleNamespace(name="features", shape=[None, 3], type="tensor(float)"),
        ])
        with TemporaryDirectory() as directory, \
             patch.object(optimizer.load_model, "run_session", return_value=session) as run, \
             patch.object(optimizer.load_model, "number_of_threads", side_effect=[4, 4, 2, 2]), \
             patch.object(optimizer.benchmark, "benchmark_inference", return_value=stats), \
             patch.object(optimizer.benchmark, "measure_throughput", return_value=123.0), \
             patch.object(plt, "show") as show:
            def check_outputs():
                folders = list(Path(directory).iterdir())
                self.assertEqual(len(folders), 1)
                self.assertTrue(folders[0].is_dir())
                self.assertRegex(folders[0].name, r"^experiment_\d{8}_\d{6}_\d{6}$")
                self.assertTrue((folders[0] / "experiment.json").is_file())
                self.assertEqual(len(list(folders[0].glob("*.png"))), 5)
            show.side_effect = check_outputs
            report = optimizer.optimize(
                "custom-model.onnx", [4, 2], trials=2, baseline_threads=2,
                shape_overrides={"features": (1, 3)}, output_dir=directory,
            )
            show.assert_called_once_with()
            self.assertEqual(run.call_count, 4)
            saved_path = next(Path(directory).glob("*/experiment.json"))
            saved = json.loads(saved_path.read_text())
            self.assertEqual(saved["analysis_results"], report["analysis_results"])
            self.assertEqual(saved["model_info"]["model_name"], "custom-model")
            self.assertEqual(saved["model_info"]["inputs"][0]["shape"], [1, 3])
            self.assertEqual(saved["benchmark_settings"]["trials_per_config"], 2)
            self.assertEqual([r["configuration_label"] for r in saved["analysis_results"]], ["4 threads", "2 threads"])
            self.assertEqual(
                {p.name for p in saved_path.parent.glob("*.png")},
                {f"experiment_{name}.png" for name in (
                    "latency", "throughput", "speedup", "tail_latency", "trial_variability",
                )},
            )

    def test_report_survives_chart_failure_and_headless_flag_is_forwarded(self):
        stats = json.loads(SAVED_REPORT.read_text())["configurations"][0]["1"][0]["latency_stats"]
        session = SimpleNamespace(get_inputs=lambda: [
            SimpleNamespace(name="features", shape=[1, 3], type="tensor(float)"),
        ])
        with TemporaryDirectory() as directory, \
             patch.object(optimizer.load_model, "run_session", return_value=session), \
             patch.object(optimizer.load_model, "number_of_threads", return_value=1), \
             patch.object(optimizer.benchmark, "benchmark_inference", return_value=stats), \
             patch.object(optimizer.benchmark, "measure_throughput", return_value=123.0), \
             patch.object(visualization, "generate_charts", side_effect=RuntimeError("chart failed")) as charts:
            with self.assertRaisesRegex(RuntimeError, "chart failed"):
                optimizer.optimize("other-model.onnx", [1], trials=1, output_dir=directory, show_plots=False)
            self.assertFalse(charts.call_args.kwargs["show"])
            report_path = next(Path(directory).glob("*/experiment.json"))
            report = json.loads(report_path.read_text())
            self.assertEqual(report["model_info"]["inputs"][0]["shape"], [1, 3])
            self.assertIsNone(report["analysis_results"][0]["trial_mean_latency_std_ms"])

            # Another run must get its own directory and preserve the first report.
            charts.side_effect = None
            charts.return_value = {}
            optimizer.optimize("third-model.onnx", [1], trials=1, output_dir=directory, show_plots=False)
            reports = list(Path(directory).glob("*/experiment.json"))
            self.assertEqual(len(reports), 2)
            self.assertEqual(json.loads(report_path.read_text()), report)

    def test_invalid_experiments_fail_before_benchmarking(self):
        with patch.object(optimizer.load_model, "run_session") as run:
            for counts, trials, baseline in (([], 1, 1), ([1, 1], 1, 1), ([2], 1, 1), ([1], 0, 1), ([0, 1], 1, 1)):
                with self.subTest(counts=counts, trials=trials), self.assertRaises(ValueError):
                    optimizer.optimize("unused.onnx", counts, trials=trials, baseline_threads=baseline)
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
