# Learning Progress

## Pending decision
- Decision: Model profile design and implementation.
- Stage: awaiting reasoning (Build checkpoint), deferred at user's request.
- Chosen direction: Model profiles for model-specific input generation, keeping main.py simple.
- Awaiting when resumed: Learner's approach to profile structure, model selection/matching, and input-generation rules. No profile code changes are approved yet.
- Separate deferred question: Optimization objective and workload constraints for comparing threads, batch sizes, and sequence lengths.

## Model-specific benchmark inputs
- Introduced: Shapes and dtypes do not establish valid tensor contents. Token IDs have model-specific constraints; masks indicate usable token positions.
- Introduced: Model profiles, generic generation with overrides, and sample input files as possible approaches. NumPy .npz files can hold input-name-keyed arrays, but a saved shape represents a particular workload.
- Chosen: User selected model profiles as the direction and explicitly deferred implementation. No detailed design or reasoning evidence recorded.

## Shared backend interface
- Learner design: Introduce backends/base.py with an abstract interface based on ONNXBackend so future TensorRT and PyTorch backends share its methods.
- Implemented on direct instruction: BaseBackend with six public abstract methods; ONNXBackend inherits from it. Constructors and ONNX session helper remain backend-specific.
- Verification: 30/31 tests passed, including two new tests for abstract-method enforcement and concrete ONNX inheritance. Existing main/DistilBERT configuration test still fails; current main omits dimension_values expected by that test. No real inference run for this change.
- Introduced: ABC enforces implementation of abstract methods, but does not validate override signatures.

## Deferred configuration search
- Decision: Objective for comparing thread, batch-size, and sequence-length configurations.
- Stage: awaiting reasoning (Build checkpoint).
- User is considering varying batch size and sequence length alongside threads and asks whether resulting recommendations would be valid.
- Awaiting: Desired optimization objective and workload constraints. No broader search implementation is approved.

## Metadata-driven input preparation
- Demonstrated understanding: Learner connected ONNX Runtime model metadata to constructing input shapes for benchmarking.
- Introduced: Metadata supplies declared shapes and types; fixed dimensions can directly determine tensor shapes.
- Needs reinforcement: Choosing concrete dynamic dimensions and valid model-specific tensor contents remains unresolved.
- Introduced: Batch size counts examples per inference call; text sequence length counts token positions. Batch size 1 measures single-example workloads, must respect fixed shapes, and does not resolve sequence length.
- Demonstrated understanding: Learner proposed preserving a declared fixed batch size and defaulting an unspecified batch size to 1.
- Confirmed and implemented: User approved exact-name defaults N/batch_size=1 and L/sequence_length=128, preserving fixed sizes and explicit values. Defaults live in the existing backend resolver (AI-proposed detail, approved).
- Verification: 28/29 tests passed, including three new default/override/unknown-symbol tests. Existing DistilBERT main-configuration test fails because main.py currently selects ResNet18; failure reproduced with the original HEAD backend. No real model inference run.

## Comparing workloads
- Introduced: Trials repeat one fixed configuration; changing shape creates a different configuration. Larger batches may improve throughput while increasing latency; shorter sequences perform less work.
- Verified code: benchmark.measure_throughput() counts inference calls per second, not examples or tokens per second.
- Needs reinforcement: Recommendation objective, fair workload comparisons, and shape-specific input data remain undecided.
