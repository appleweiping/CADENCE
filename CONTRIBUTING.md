# Contributing to CADENCE

Thank you for contributing to **CADENCE**. Please follow the engineering and scientific reproducibility standards below when opening issues or pull requests.

## Local Setup

```bash
pip install -e .
pip install pytest hypothesis "coverage[toml]" ruff mypy pyyaml
```

## Pre-Submission Checks

Run all local quality gates before pushing:

```bash
ruff check .
ruff format --check .
mypy
coverage run -m pytest && coverage report
python3 tools/ci/check_versions.py
python3 tools/ci/scan_secrets.py
python3 tools/ci/check_readme.py
npm --prefix extension run lint
npm --prefix extension test
```

## Scientific & Privacy Invariants

1. **Zero Data Leakage**: Every benchmark fold (`LOTO`, `LOAFO`, `LOAFO x LOTO`, `Leave-One-LLM-Out`) must fit all scalers, Brownian Bridge covariances (`PC-MBB`), motif inverse-trace frequencies (`RC-IMH`), orthogonal task projections (`OCTD`), temperature scalers, and conformal thresholds strictly on the training split.
2. **Zero PII & Zero Secret Exposure**: Trace schemas (`cadence-trace-v2`, `cui-trace-v2`) prohibit raw keystroke text, clipboard contents, cookies, and query strings. Never commit API keys, tokens, or private endpoints; `tools/ci/scan_secrets.py` enforces this in pre-commit and CI.
