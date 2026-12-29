# Project Map

## Purpose
Benchmark ONNX inference across CPU thread configurations and produce experiment reports and charts (README.md).

## Requirements
User wants to select an ONNX model and automatically load it, prepare suitable input shapes and tensors, run inference, and obtain benchmark results. Currently they manually change input feeds and shapes for three models. They have started introducing an ONNX backend to support this goal. Exact supported model scope and handling of unresolved shapes or model-specific input constraints remain open.

## Implemented dimension policy
User-approved: Exact dynamic names N/batch_size default to 1; L/sequence_length default to 128. Fixed dimensions and explicit inputs/settings retain precedence; other unresolved dimensions raise errors. Implemented in ONNXBackend.prepare_inputs(), with tests and documentation. These names are project conventions, not universal ONNX semantics. Automatic integer/model-specific tensor generation remains unimplemented.

## Components
- backends/base.py: BaseBackend uses ABC and six abstract public methods copied from ONNXBackend; ONNXBackend inherits from it. User-directed and implemented. Initialization and ONNX session checks remain backend-specific. No TensorRT/PyTorch backend or runtime selection has been implemented.
Chosen direction, not implemented: Model profiles will provide model-specific input-generation rules outside main.py. User deferred implementation. Profile format, model matching, generator rules, and fallback behavior remain undecided.

- main.py configures a ResNet18 experiment and calls optimizer.optimize().
- optimizer.py imports benchmark, analysis, and ONNXBackend; defines optimize().
- backends/onnx.py: ONNXBackend owns the CPU ONNX Runtime session. get_model_info() exposes input/output metadata. prepare_inputs() resolves shapes from metadata, caller-supplied dimension values, explicit shapes, or supplied arrays; validates inputs; generates missing floating-point tensors; requires caller data for other types. run_inference() calls session.run().
- README.md describes analysis.py as summarizing repeated trials and visualization.py as generating five charts.
- src/ contains additional optimizer, inference, and benchmark modules; their role is unverified.

## Main Flow
Verified entry: main.py -> optimizer.optimize(). README-described continuation: backend / benchmarks -> analysis -> JSON report and charts; implementation details not yet inspected.

## Data and Trust Boundaries
Unknown.

## Build and Deployment
requirements.txt lists matplotlib, numpy, and onnxruntime. README.md documents python main.py and python -m unittest discover -s tests -v. Deployment is unverified.

## Unknowns
Intended architecture changes; detailed component contracts; role of src/; data and trust boundaries; deployment. README.md describes a DistilBERT default, while main.py currently selects ResNet18.
