# Continuous Integration & Verification Gates

Every pull request and push to `main` runs the automated gates configured in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml):

1. **Lint & Secret Hygiene (`lint`)**:
   - `ruff check .` and `ruff format --check .` over Python sources, benchmarks, tests, and CI tools.
   - `python3 tools/ci/check_actions_pinned.py` — verifies every GitHub Action is pinned to an immutable commit SHA.
   - `python3 tools/ci/check_versions.py` — verifies version parity (`1.0.0`) across `pyproject.toml`, `src/cadence/__init__.py`, `extension/app/manifest.json`, `extension/package.json`, `extension/package-lock.json`, and `CITATION.cff`.
   - `python3 tools/ci/scan_secrets.py` — scans every tracked and untracked text file for API credentials, tokens, private keys, and disallowed proxy endpoints.
   - `npm --prefix extension run lint` — ESLint v10 static analysis over the Chrome Manifest V3 extension.
2. **Strict Type Checking (`typecheck`)**:
   - `mypy` (`--strict` configured in `pyproject.toml`) over `src/cadence`.
3. **Python Unit & Property Suite (`test-python`)**:
   - `coverage run -m pytest` + `coverage report` enforcing `>= 80%` branch coverage on `cadence`, including Hypothesis property checks for Theorem 1 ($O(Td)$ vs. $O(T^3)$ exactness) and zero-PII privacy validation.
4. **Chrome Extension Unit & Coverage Suite (`test-node`)**:
   - `npm test`, `npm run test:coverage`, and `npm run version:check` on Ubuntu and Windows.
5. **Benchmark Evidence Integrity (`evidence`)**:
   - `python3 tools/ci/verify_evidence.py` — validates all four benchmark artifacts under `benchmarks/results/`.
6. **Documentation & Live CLI Smoke (`docs`)**:
   - `python3 tools/ci/check_readme.py` — validates relative links, `cadence` CLI commands, hygiene rules, and executes the README quickstart block.
7. **Deterministic Packaging (`build`)**:
   - Builds Python wheel + sdist (`twine check --strict`) and verifies byte-for-byte reproducibility of `dist/cadence-trace-recorder-1.0.0.zip`.
