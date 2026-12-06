# Third-Party Notices

CADENCE (`src/cadence/`, `extension/`, `demo/`, and `benchmarks/`) is licensed under the MIT License (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).

## Runtime & Development Dependencies

No third-party library source code is vendored inside the repository; dependencies are resolved from PyPI and the public npm registry:

| Package | Usage | License |
| :--- | :--- | :--- |
| NumPy, SciPy, scikit-learn | Linear algebra, $O(Td)$ Wiener bridge estimation, `OCTD` eigendecomposition, metrics | BSD-3-Clause |
| PyTorch | Two-tower gated `DeconfoundedBridgeMotifNet` (`GRL` + `SupCon`) and sequence baselines | BSD-3-Clause |
| XGBoost | Gradient-boosted tree branch and tabular baselines | Apache-2.0 |
| jsonschema | JSON Schema Draft 2020-12 trace validation | MIT |
| ESLint, Puppeteer | Chrome Manifest V3 extension static analysis and Chromium E2E harness | MIT / Apache-2.0 |

## Public Research Datasets Referenced in Benchmarks

Benchmark evaluation scripts stream public external research corpora outside the repository checkout:

- **FP-Agent** (*Wang et al., 2026*, `arXiv:2605.01247`) — Human and 7 CUA browser interaction sessions.
- **Known By Their Actions** (*Lugoloobi et al., 2026*, `arXiv:2605.14786`, `CoffeeGitta/known-actions-traces`) — 14-LLM multi-benchmark interaction traces (CC-BY-4.0).
