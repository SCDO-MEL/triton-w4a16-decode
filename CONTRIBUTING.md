# Contributing to w4a16-triton

Thanks for your interest in contributing! Contributions include bug reports, documentation, tests, benchmarks, and code. By participating, you agree to follow our [Code of Conduct](CODE_OF_CONDUCT.md). See [GOVERNANCE.md](GOVERNANCE.md) for how decisions and releases work.

For non-trivial changes, open a [GitHub Issue](https://github.com/SCDO-MEL/triton-w4a16-decode/issues) first to discuss the proposed approach. Report security vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

## Development Setup

Python 3.10 or newer is required. Triton GPU kernels require a supported NVIDIA GPU (compute capability 7.0 or newer).

```bash
git clone https://github.com/SCDO-MEL/triton-w4a16-decode.git
cd triton-w4a16-decode

# Using pip
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[safetensors,transformers]"   # or: pip install -e .
pip install pytest numpy
```

Alternatively, using uv:

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -e ".[safetensors,transformers]"
uv pip install pytest numpy
```

## CPU Tests

Run the CPU test suite from the repository root:

```bash
pytest -v tests/test_cpu.py
```

To run without a GPU, set `CUDA_VISIBLE_DEVICES=""` before running the tests. CI also builds the distributions and checks package metadata:

```bash
pip install build twine
python -m build
twine check dist/*
```

## GPU Verification

For changes to kernels, quantization, model integration, or the serving path, run GPU verification on a supported NVIDIA GPU:

```bash
# Benchmark default decode and batched workloads
w4a16-bench --preset llama8b --dtype fp16 --batch 1,4,8,32 --swiglu

# Fused AWQ input_scale correctness and torch.library opcheck
python check_fused.py

# Checkpoint save/load round trip (requires transformers; may download the model)
python test_checkpoint.py --out /tmp/test_checkpoint_results.json
```

Run `w4a16-bench --help` for other benchmark options. `check_fused.py` writes `check_fused.json`, and `python test_checkpoint.py` without `--out` writes `test_checkpoint_results.json`. Do not include regenerated benchmark output in your pull request unless the change is specifically intended to update it.

## Pull Request Guidelines

- Keep each pull request focused on one change, target `main`, and describe what changed, why, and how it was tested. Link related issues.
- Add tests for new behavior and regression tests for bug fixes.
- **Write deterministic tests.** Use fixed random seeds, avoid reliance on wall-clock timing, network access, or unordered iteration, and compare floating-point results with appropriate numerical tolerances.
- **Preserve backward compatibility.** Do not make breaking changes to public APIs, CLI options, or checkpoint formats without first deprecating the old behavior. Issue a `DeprecationWarning` or an equivalent notice, document the replacement in [CHANGELOG.md](CHANGELOG.md), and keep the deprecated behavior for at least one minor release before removing it in a new major release.
- Update [README.md](README.md) and [CHANGELOG.md](CHANGELOG.md) when user-visible behavior changes.
- Include GPU model, software versions, and before/after measurements for performance changes.
- Ensure CI passes and address review feedback before requesting a merge. Commit only the files relevant to the change, and never commit secrets or credentials.

## License

This project is licensed under the [MIT License](LICENSE). By submitting a contribution, you agree that it is licensed under the same MIT License.

Existing Python files generally identify themselves with a module docstring. If you add a license header to a new file, use:

```python
# SPDX-License-Identifier: MIT
```

New dependencies and third-party code must be compatible with the MIT License. Identify any third-party material in your pull request and preserve its copyright and license notices.
