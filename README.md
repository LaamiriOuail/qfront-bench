# qfront-bench

**qfront** stands for *quantum front end*: the study asks which classical front end (DR method, target dimension R,
encoding) to put in front of a quantum classifier, and whether the quantum stage adds anything once that front end is
strong.

Code for contribution **C1**: a pre-registered, variance-decomposition benchmark of the classical-to-quantum
pipeline, crossing DR method × target dimension R × encoding × quantum kernel against tuned classical models on the
same reduced features. Phase I runs in exact noiseless simulation; Phase II repeats a slice on noisy simulators.

The protocol is the source of truth:
- `../research_notes/Quantum DR literature review/12_C1_protocol.md` (v0.9; markdown)
- `../papers/c1_protocol/main.tex` (paper) and `../papers/c1_protocol/visual/index.html` (overview page)

Each module's docstring names the protocol section and the library sources (LRxxx ids) it implements.
Settings that are protocol decisions rather than literature results are marked `decision`.

## Layout

| Path | Pipeline layer | Contents |
|---|---|---|
| `configs/phase1.yaml` | all | factor levels, splits, seed rule, tuning spaces |
| `configs/datasets.csv` | L0 | the 26 datasets and the selection rule's outcome for all 35 binary OpenML-CC18 tasks |
| `configs/dr_arms.yaml`, `configs/hidden_manifold.yaml` | L2, L0 | DR and data-generator settings, each value sourced |
| `src/qfront/data/` | L0 | loaders (OpenML, UCI id 350, Fashion-MNIST, hidden manifold), splits, duplicate audit |
| `src/qfront/preprocess.py` | L1, L3 | imputation, one-hot, numeric standardisation; min-max to [−1, 1] |
| `src/qfront/dr/arms.py` | L2 | PCA, kernel PCA, FastICA, NCA, UMAP, autoencoder |
| `src/qfront/encodings/states.py` | L4 | E1, E2, E2′, E3, E5 as exact statevectors |
| `src/qfront/kernels/` | L5 | FQK, PQK, closed forms, RBF / degree-2 / Gaussian-twin comparators |
| `src/qfront/models.py` | L6 | SVM on precomputed kernels, classical comparators, matched random-search tuning |
| `src/qfront/metrics/` | L7 | predictive metrics; CKA, KTA, effective rank, Var_D[K], geometric difference |
| `src/qfront/pipeline.py` | L0–L7 | one task = one (dataset, seed, DR arm) |
| `src/qfront/cli.py`, `slurm/` | — | task list and the Toubkal array job |
| `analysis/power_h3.py` | — | power of the H3 equivalence test |
| `tests/` | — | identity checks, leakage and split checks, end-to-end smoke test |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,checks,analysis]"        # add ",noisy" for Phase II
pytest                                          # all checks must pass before any run
```

On Toubkal, load the cluster's Python module first and download the datasets once on a login node
(`QFRONT_DATA_HOME` sets the cache location), since compute nodes may have no internet access.

## Running Phase I

```bash
qfront-make-tasks --seeds 1-10 > tasks.csv          # 26 datasets × 10 seeds × 6 DR arms = 1 560 tasks
qfront-run-task tasks.csv 0 --out results           # one task locally
sbatch --array=0-1559%200 slurm/phase1_array.sbatch tasks.csv
```

Each task writes `results/<dataset>__s<seed>__<dr>.parquet`, one row per (R, model, encoding), with the
validation-best settings, test metrics, kernel diagnostics, timings and the SHA-256 of the reduced features.

## Status (2026-11-18)

| Item | Status |
|---|---|
| L0–L7 for the core design | implemented; 76 tests pass locally |
| E2′ and E5 statevectors | verified against a gate-by-gate build and PennyLane (to 1e-10) |
| Closed forms for E1, E2, E3 | verified against simulation (to 1e-8) |
| Gaussian-twin metric | verified against Tekeli's one-layer closed form I + π²Q (LR151, Prop. 1) |
| Pilot on Toubkal (G2) | **next**: replication of LR051, timings, seed SD for the power rule |
| Extra seeds on primary datasets; learning curve; R ∈ {32, 64} block; S1–S6 | to do |
| Attribution audit (parameter-matched control, regularisation sweep) | to do |
| Analysis: H1 decomposition, H3 equivalence test, H4 | to do (`analysis/`) |
| Phase II (noisy simulation) | to do, after Phase I |
| Lock file of software versions | to do at protocol freeze (G3) |
