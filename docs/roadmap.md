# Roadmap

## First release goal

Build an offline tool that compares a specific base model with a fine-tuned derivative and generates one detailed report a reader can verify. The primary workflow is `ftscan pair`. Start with local GGUF and safetensors artifacts for supported text-model architectures.

## Prototype today

The prototype inventories files, compares metadata and tensor structure, measures deltas on matched weights, and checks claims extracted by deterministic card rules. It reports coverage, storage noise, compatible numerical patterns, and unexplained residuals. A synthetic suite exercises readers, report generation, and representative weight and metadata differences.

## Work toward a usable pair scanner

1. **Harden input handling.** Define supported file and architecture combinations. Add resource budgets, clear failure modes, and tests for filesystem boundaries, parser limits, and malformed inputs.
2. **Make comparisons reproducible.** Record exact input identity and user-provided revisions. Show matched and skipped tensors, storage noise, and the assumptions each detector uses. Verify comparable results across supported environments.
3. **Calibrate the evidence.** Measure false positives and detection limits on synthetic controls and permission-reviewed local reference pairs. Test quantization, low-rank and dense changes, and mismatched base revisions. Document unsupported cases and how they affect confidence.
4. **Improve the reports.** Show the evidence and limitations next to each claim assessment. Add expected output for the runnable synthetic example and check that readers can reproduce the examples, distinguish an unsupported claim from a contradiction, and see when a stage was skipped.

The first usable release should pass the offline suite, document its supported inputs and resource limits, and ship expected results for the synthetic example. Later candidates include broader format and adapter coverage. Any behavioral evaluation would require its own isolation design and validation.

The public project focuses on inspection. Its releases exclude real-model modification tooling, reusable model-change vectors, model weights, datasets, and named-model case studies without a separate review.
