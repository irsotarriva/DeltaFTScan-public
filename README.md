# DeltaFTScan

DeltaFTScan is an early research prototype for inspecting a fine-tuned language model before running it. It compares a local derivative with a supplied base and checks which statements in the derivative's model card are supported by the files. It writes a detailed Markdown report and a machine-readable JSON report.

## Try a local comparison

Use Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/). Dependency installation may use the package index. Scans and tests run locally with no model or dataset downloads. Run these commands from the repository root.

```sh
uv sync --locked
uv run --offline --locked ftscan pair --base ./base --ft ./fine-tune --out ./out/pair
```

The model paths can be GGUF v2/v3 files, safetensors files, or sharded safetensors directories. Qwen3 is the current cross-format name mapping. Weight comparison for GGUF supports F16, BF16, F32, F64, and Q8_0. Some other encodings can be inventoried from their headers. Use the exact upstream base revision when available and record how you obtained both inputs. Supply a separate card with `--card ./model-card.md`. A derivative directory's `README.md` is used by default. Use `--skip-delta` for a file and card comparison without the weight-delta fit. See `ftscan pair --help` for all options.

A model-free example generates a tiny synthetic pair in the ignored `out/` directory.

```sh
uv run --offline --locked python -c "from pathlib import Path; from tests.toy.pairs import build_case; build_case(Path('out/demo'), 'lora4', 'accurate')"
uv run --offline --locked ftscan pair --base out/demo/toy-base --ft out/demo/toy-lora4 --card out/demo/card-accurate.md --out out/demo/report
```

Open `out/demo/report/report.md` or `out/demo/report/report.json` after the demo.

## Read a report

- **Static findings** cover file types, supported headers, metadata, tokenizer changes, and chat template text. An `analysis blocked` status means the scanner stopped before weight comparison and card assessment.
- **Weight delta** describes matched tensors, differences consistent with storage rounding or quantization, numerical patterns such as low-rank updates, and differences the current tests cannot explain. A projection fit means a change is consistent with reducing a direction in the weight matrices. Its effect on refusal behavior remains untested. Other numerical patterns can also have multiple causes.
- **Card check** pairs each testable statement with the relevant measurement. A claim may be supported, partly supported, contradicted by the supplied files, or outside the tests' coverage. An undeclared observation simply was not found in the claims the scanner extracted.
- **Not tested** records omitted checks and coverage limits. Adapter-only directories receive static and card checks. The scanner does not compose adapter weights with the base.

The supplied base is a comparison reference. Model provenance is a working assumption supplied by the operator. Publisher size, training cost, and reputation do not establish artifact integrity or model behavior. Changes shared by both inputs can be invisible to a pair comparison.

If a report has few or no findings, check which stages ran, how many tensors were compared, and the detection limits. Findings concern the specific inputs and tests. They do not establish intent, model behavior, or fitness for deployment. Use [the security notes](SECURITY.md) when handling downloaded inputs or sharing reports.

## Development

Run the synthetic test suite with `uv run --offline --locked pytest -q -m "not slow"`. The optional slow tests use model files already on disk. Follow the [roadmap](docs/roadmap.md) for the planned pair scanner and its release criteria.

`deltaftscan/pair.py` coordinates the scan. The `io` package reads tensor files, `static` compares file structure and metadata, `delta` measures matched weights, `claims` assesses card statements, and `report` writes the results. The synthetic fixture generators live under `tests/toy`.

DeltaFTScan source and documentation are available under the [MIT license](LICENSE). See [third-party references](docs/third-party.md) for format references, dependencies, and the scope of the project license.
