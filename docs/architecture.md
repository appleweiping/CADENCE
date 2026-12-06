# CADENCE Architecture & Mathematical Formulation

**CADENCE** models every browser or desktop episode as a coupled continuous-discrete stochastic process over an irregular wall-clock timeline, resolving four fundamental vulnerabilities of static aggregate computer-use agent (`CUA`) detectors:

1. **Per-action trajectory mimicry (`GhostCursor` / `DarkAgent` / `Behavium`)**: Synthetic B-spline cursor generators match static speed and curvature statistics within isolated clicks while resetting kinematic phase across LLM planning boundaries.
2. **Timing-jitter vulnerability**: Injecting random sleeps or throttling execution shifts raw duration and inter-event-interval histograms without altering the underlying action-verification topology.
3. **Task & environment confounding**: Multi-domain benchmarks induce spurious correlations between task affordances (e.g., long scrolling in e-commerce vs. multi-hop tab navigation in QA) and actor labels.
4. **Open-set & hybrid co-execution blindness**: Closed-set binary classifiers produce overconfident posteriors on unseen agent families and cannot localize mid-session `Human <-> Agent` handoffs.

## Four Core Modules

### 1. Phase-Coupled Multi-Scale Irregular Brownian Bridge (`PC-MBB`, `src/cadence/bridge/`)

- **Elementary Interaction Unit (`EIU`) Segmentation (`src/cadence/trace/eiu.py`)**: Maps raw zero-PII browser events into 7 semantic interaction primitives (`SEEK`, `VERIFY`, `COMMIT`, `ELABORATE`, `NAVIGATE`, `PAUSE_STALL`, `SCROLL_SCAN`) embedded in an 8-dimensional kinematic-cognitive state space.
- **Theorem 1 ($O(Td)$ Exact Irregular-Grid Wiener Bridge)**: Exploits the symmetric tridiagonal inverse of the pinned Wiener bridge covariance $[\Sigma_u]_{i,j} = \min(u_i, u_j) - u_i u_j$ to evaluate exact anisotropic bridge log-densities, Mahalanobis jump energies, and closed-form shrinkage MLE in linear $O(Td)$ time rather than $O(T^3)$ dense inversion.
- **Proposition 2 (Cross-Action Phase Decoupling)**: Multi-scale bridge evaluation across full-episode, 6-EIU sub-trajectory, and 3-EIU micro-action horizons exposes boundary phase discontinuities even when intra-action strokes follow smooth minimum-jerk splines.

### 2. Recursive Cognitive-Interaction Motif Hypergraph (`RC-IMH`, `src/cadence/motif/`)

- Constructs a **timing-invariant** 3-level directed recursive hypergraph over EIUs (`Level-1` micro-triads, `Level-2` goal-clause hyperedges, `Level-3` episode root).
- Extracts **18 canonical Single-Triad and Double-Triad** Motif-Frequency Inverse-Trace-Frequency (`MF-ITF`) descriptors, **Weighted Hyperedge Depth (`WHD`)**, **Levi bipartite spectral readout**, and **behavioral homogenization entropy** measuring cognitive motif collapse across frontier LLMs.

### 3. Orthogonal Causal Task Deconfounder (`OCTD`, `src/cadence/deconfound/`)

- Projects standardized `[PC-MBB || RC-IMH]` representations onto the orthogonal complement of the within-actor task/environment nuisance subspace (`src/cadence/deconfound/hsic.py`), minimizing empirical Hilbert-Schmidt Independence Criterion (`HSIC`) against task identity while preserving actor discriminability (Theorem 3).
- Pairs a two-tower gated `DeconfoundedBridgeMotifNet` (trained with Gradient Reversal + Supervised Contrastive loss) with an orthogonalized gradient-boosted tree ensemble and a split-conformal **Human Reference Manifold Gate**.

### 4. Selective Test-Time Calibration & Conformal Takeover Localization (`STTC-CPA`, `src/cadence/calibration/`)

- **Selective Test-Time Calibration (`sttc.py`)**: Temperature scaling with anchor-balanced high-confidence covariate drift re-centering.
- **Split-Conformal Open-Set Auditor (`openset.py`)**: Combines class-conditional regularized Mahalanobis distance with Helmholtz free energy for finite-sample valid abstention on unseen agent architectures.
- **Co-Execution Takeover Segmenter (`takeover.py`)**: Penalized dynamic-programming change-point localization identifying `Human -> Agent` and `Agent -> Human` control handoffs at EIU resolution.
