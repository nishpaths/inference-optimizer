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
    shape_overrides=shape_overrides,
    output_dir="results",
    show_plots=True,
)
```

The variables above are supplied by the caller. `shape_overrides` maps actual
input names to concrete shapes for dynamic inputs; static shapes come from model
metadata. Synthetic input generation currently supports float32, float16, and
float64 tensors. Other input types require extending the input generator.

The default experiment in `main.py` uses MobileNetV2 with batch size 1, passing
`{"input": (1, 3, 224, 224)}` because the model declares a symbolic batch size.
When changing models, update the run's shape overrides to match its inputs.
These settings belong to the experiment; the optimizer and visualization do
not assume this input name or image size.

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
