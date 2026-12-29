# Inference optimizer

Benchmark ONNX models across CPU thread configurations, summarize repeated
trials, and save five performance charts alongside each JSON experiment report.

## Run an experiment

Install dependencies in an active virtual environment:

```powershell
python -m pip install -r requirements.txt
python main.py
```

`main.py` supplies experiment settings to `optimizer.optimize()`. The optimizer
runs the benchmarks, calls `analysis.analyze_results()`, saves the JSON, and calls
`visualization.generate_charts()`. Charts are saved before they are displayed;
close their windows to let the program finish.

Experiments use `backends.onnx.ONNXBackend` for model loading, metadata,
thread configuration, input preparation, and inference on CPUExecutionProvider.
The backend owns the ONNX Runtime session; `load_model.py` has been removed.
Benchmark functions accept a backend with `run_inference()` and `synchronize()`
methods, keeping session operations inside the runtime backend.

`backends.base.BaseBackend` defines the shared abstract interface: `load_model`,
`get_model_info`, `get_config`, `prepare_inputs`, `run_inference`, and `synchronize`.
`ONNXBackend` implements this interface. Future backends should inherit from
`BaseBackend` and preserve these method signatures. Python prevents instantiation
when abstract methods remain unimplemented; it does not check override signatures.

Each run gets a separate directory named with its UTC start-of-report timestamp
(including microseconds). The report always uses the name `experiment.json`:

```text
results/
  experiment_YYYYMMDD_HHMMSS_ffffff/
    experiment.json
    experiment_latency.png
    experiment_throughput.png
    experiment_speedup.png
    experiment_tail_latency.png
    experiment_trial_variability.png
```

Earlier reports stored directly under `results/` can still be plotted using
the saved-report workflow below.

To use a different model or experiment settings, call the optimizer directly:

```python
from optimizer import optimize

experiment = optimize(
    model_path,
    thread_counts=thread_counts,
    trials=trial_count,
    baseline_threads=baseline_threads,
    dimension_values=dimension_values,
    shape_overrides=shape_overrides,
    input_feed=input_feed,
    output_dir="results",
    show_plots=True,
)
```

The variables above are supplied by the caller. Static shapes and input names
come from model metadata automatically. Dynamic symbols named exactly `N` or
`batch_size` default to 1; `L` or `sequence_length` default to 128. These are
project naming conventions, not universal ONNX meanings. Fixed dimensions are
preserved. For other dynamic symbols or to override these defaults, `dimension_values`
maps exact symbolic names to concrete sizes, such as `{"N": 2}` or
`{"batch": 1, "sequence": 128}`. The backend applies each symbol to every input
that uses it. Supplied arrays and explicit shape overrides determine shapes
before defaults are considered; explicit dimension values also override defaults.

Both shape settings are optional. For unnamed dimensions or unknown rank,
`shape_overrides` maps input names to complete concrete shapes. Explicit shapes
take precedence over symbol values but must preserve the model's rank and fixed
dimensions. Unknown override input names and unresolved dimensions produce
descriptive errors. Sizes must be non-negative integers; booleans are rejected.
Unused symbol settings have no effect. Reports record declared/resolved input
shapes and the supplied `dimension_values` in `benchmark_settings`.

Synthetic input generation currently supports float32, float16, and float64
tensors. For integer, boolean, or model-specific inputs, pass `input_feed` as a
mapping of model input names to NumPy arrays. The backend validates names,
dtypes, ranks, fixed dimensions, shared symbols, and supplied dimension settings.
Array shapes can resolve dynamic dimensions without separate shape settings.
Missing floating-point inputs are generated; other missing inputs raise an error.
Caller arrays are reused across benchmark trials without conversion or copying.
Reports record each input's source (`supplied` or `generated`), not tensor values.

To use the ONNX backend directly without running an experiment:

```python
from backends.onnx import ONNXBackend

backend = ONNXBackend()
backend.load_model("models/mobilenetv2-10.onnx", {"intra_op_num_threads": 4})
print(backend.get_model_info()["inputs"])
inputs = backend.prepare_inputs(dimension_values={"batch_size": 1})
outputs = backend.run_inference(inputs)
```

`get_model_info()` returns input/output metadata and providers; `get_config()`
returns the active thread setting. CPU inference completes synchronously, so
`synchronize()` requires no additional wait. Methods that use a model raise
`RuntimeError` if no model has been loaded. For integer or other unsupported
generated input types, pass compatible tensors through `prepare_inputs(input_feed=...)`
or `optimize(input_feed=...)`. Direct `run_inference()` calls rely on ONNX Runtime
to validate the supplied tensors.

The default experiment in `main.py` uses the included DistilBERT model with
`dimension_values={"batch_size": 1, "sequence_length": 32}`. It supplies zero-valued
`input_ids` and an all-ones `attention_mask`, both int64 arrays of shape `(1, 32)`.
These synthetic tensors test performance and execution only. For real text,
provide the matching tokenizer's input IDs and attention mask; tokenization is
outside the timed inference loop.

For ResNet18, use `dimension_values={"N": 1}`; for MobileNetV2, use
`dimension_values={"batch_size": 1}`. Omit the DistilBERT-specific `input_feed`
when switching to those image models. Inspect `get_model_info()["inputs"]` to
find a model's symbols and input types. Workload settings belong to the
experiment; the backend does not assume input names, image sizes, or the meaning
of symbolic names.

The optimizer returns the complete experiment dictionary, including raw
`configurations` and `analysis_results`. This replaces its original raw-list
return value. The old `optimizer.anaylyze_results()` name remains a compatibility
wrapper for `analysis.analyze_results()`.

## Plot an existing report without inference

```python
import json
from pathlib import Path

import analysis
import visualization

report_path = Path(report_filename)
report = json.loads(report_path.read_text(encoding="utf-8"))
summaries = report.get("analysis_results")
if summaries is None:
    summaries = analysis.analyze_results(report["configurations"])

paths = visualization.generate_charts(
    summaries,
    output_prefix=report_path.with_suffix(""),
    model_name=Path(report["model_info"]["model_path"]).stem,
    scaling_key="threads",
    show=True,
)
```

`report_filename` is the path to an existing report. The five PNG outputs share
its filename prefix: latency, throughput, speedup, tail latency, and trial
variability. Tail statistics are averages of per-trial median/P95/P99, rather
than pooled percentiles. Variability error bars show the sample standard
deviation of trial means, rather than within-trial variation or confidence
intervals. Single-trial variability is labeled unavailable.

Each individual plotting function accepts summarized rows and returns
`(figure, axes)` without saving or displaying. Configuration labels come from
`configuration_label`; visualization does not load models or assume fixed
thread values. For comparisons such as precision or execution provider, supply
labels and the same summary metric fields, and omit `scaling_key` to use
categorical speedup. New optimization runners must provide their own summaries.
The current experiment runner supports ONNX Runtime CPU execution.

For unattended use, select the `Agg` backend before importing visualization
(or set `MPLBACKEND=Agg`) and set `show_plots=False` on the optimizer, or
`show=False` on `generate_charts()`.

## Verify without inference

```powershell
python -m unittest discover -s tests -v
```

The tests use an existing report and mocked benchmarks; they do not run model
inference.
