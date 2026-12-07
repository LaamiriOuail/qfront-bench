# qfront-bench: detailed notes (design, analysis outputs, verification, references)

This is the long reference that used to be the README; the status line below is out of date. Start from the README.

**Which classical front end for a quantum classifier?**
Code for a pre-registered benchmark of dimensionality reduction, target dimension, encoding and quantum kernels,
from noiseless to noisy simulation.

*qfront* stands for *quantum front end*. Classical data reach a quantum classifier through a front end: a
dimensionality-reduction (DR) method compresses the features to a target dimension R, and an encoding maps them to
quantum states. Published studies vary one or two of these stages at a time and rarely train strong classical models
on the same reduced features, so it is not known which stage drives performance, or whether the quantum stage adds
anything once the front end is strong. This repository implements the benchmark that answers those questions.

> Status: protocol v0.16 (pilot done; the core is set up for the Toubkal HPC). Confirmatory scope R ∈ {2, 4, 8}; R = 16 is a later, exploratory extension (§ 0.18). Rules D1–D9 are validated by simulation and adopted by the author. The design is confirmed; the statistical rules D1–D9 added on 2026-12-01 were validated by simulation on 2026-12-02 and adopted by the author (not yet independently reviewed). The
> Phase I core and its analysis are implemented and tested; the pilot is next. No results yet.

## Research questions and hypotheses

| | Hypothesis | Decision rule, fixed before any data |
|---|---|---|
| **H1** | The DR method explains more of the variance in balanced accuracy than the encoding | ω²(DR) − ω²(Enc) > 0, one-sided jackknife test over datasets |
| **H3** | The quantum stage adds nothing over a tuned classical model on the same reduced features | mean gap Δ̄ = Q − C\* below +1 point (one-sided t-test over datasets); the 90 % interval then says "equivalent" or "classical better" |
| **H4** | The best DR family changes with the target dimension R | F test of DR × R against dataset × DR × R (Greenhouse–Geisser), ω²(DR × R) ≥ 0.01, and clear changes of the top arm on ≥ 2 datasets |
| **H7** | (Phase II) The quantum–classical gap does not grow with noise or fewer shots | one-sided slope test on the noisy slice |

H1, H3 and H4 are Holm-adjusted at α = 0.05; H7 is tested on its own. H3 tests against a margin because "no gain"
cannot be shown by a non-significant difference.

## Design

Every configuration passes through eight layers. Layers L1–L3 learn from data and are fitted on the training
subsample only; the test set is scored once.

| Layer | What it does | Module |
|---|---|---|
| L0 Data | 26 datasets; identical rows kept together in one partition; stratified validation and test (20 % each, at most 2 000 rows); training subsample of 1 000 rows | `qfront.data` |
| L1 Preprocess | median imputation, one-hot encoding, standardisation of numeric features | `qfront.preprocess` |
| L2 DR | PCA · kernel PCA · FastICA · NCA · UMAP · autoencoder · random projection · mutual-information selection, to R ∈ {2, 4, 8, 16} | `qfront.dr` |
| L3 Scale | min-max to [−1, 1]; the bandwidth s rescales inputs inside the encoding | `qfront.preprocess` |
| L4 Encode | E1 angle · E2 dense-angle · E2′ entangled dense-angle · E3 padded amplitude · E5 IQP/ZZ · E6 re-uploading | `qfront.encodings` |
| L5 Kernel | fidelity kernel (FQK) and projected kernel (PQK); classical comparators | `qfront.kernels` |
| L6 Classify | SVM on precomputed kernels; linear SVM, RBF-SVM, gradient-boosted trees on the same features; equal random-search budgets | `qfront.models` |
| L7 Evaluate | balanced accuracy (primary), F1, ROC-AUC, MCC; kernel diagnostics | `qfront.metrics` |

The core is a complete, balanced factorial, so the variance decomposition is unique:
**8 DR × 4 R × 6 encodings × 2 kernels = 384 quantum cells**, plus 96 classical cells, per dataset and seed.

**Encodings.** With x ∈ [−1, 1]ᴿ and bandwidth s:

| | State | Qubits | Kernel cost |
|---|---|---:|---|
| E1 | ⊗ᵢ (cos(s xᵢ)\|0⟩ + sin(s xᵢ)\|1⟩) [2] | R | closed form, O(R) |
| E2 | per qubit cos(s x₂ⱼ)\|0⟩ + e^{2is x₂ⱼ₊₁} sin(s x₂ⱼ)\|1⟩ [4] | R/2 | closed form, O(R) |
| E2′ | E2 layer → CNOT ring → E2 layer | R/2 | simulated |
| E3 | (s x, κ, …, κ)/norm, κ = 2⁻ⁿ [11] | log₂R + 1 | closed form, O(R) |
| E5 | [D(sx) H⊗ⁿ]², D(y) = exp(−i[Σ yᵢZᵢ + Σ (π − yᵢ)(π − yⱼ) ZᵢZⱼ]), linear chain [3] | R | simulated |
| E6 | [⊗ᵢ RY(2s xᵢ) → CNOT ring]³ (angle re-uploading, LR035, LR038) | R | simulated |

E1, E2 and E3 give kernels that are classical by construction; only E2′, E5 and E6 can carry a quantum signal. Their
comparators include a tuned RBF kernel, a degree-2 polynomial kernel [8] and the circuit-derived Gaussian
"twin" exp(−s² uᵀGu) of [21].

**Phases.** Phase I runs the full core on 26 datasets in exact statevector simulation (≤ 16 qubits). Phase II repeats
a slice (5 datasets, R ≤ 8, E2′ and E5) under finite shots (10²–10⁴), four noise channels (depolarizing, amplitude
damping, phase damping, readout) at p ∈ {0.001, 0.01, 0.05} [4, 18], and three device-calibrated noise models [17].

**Datasets.** All 22 binary tasks of the OpenML-CC18 suite with at least 17 features, plus the credit-card default
data (UCI id 350) used in [5], Fashion-MNIST shirts vs dresses [9], and two hidden-manifold sets (m = 4 and 12,
D = 256) from the model of [24] with the generator of [11]. The list and the reason for each exclusion are in
`configs/datasets.csv`.

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,checks,analysis]"        # add ",noisy" for Phase II
pytest                                          # all checks must pass before any run
```

Python ≥ 3.10. Datasets are downloaded on first use and cached in `QFRONT_DATA_HOME` (default `./data_cache`).
On a cluster, download them once on a login node, since compute nodes may have no internet access.

## Pilot (before freezing the protocol)

```bash
qfront-replicate --out results/replication_lr051      # Mancilla & Pere 2022 replication grid (minutes, 1 CPU)
qfront-campaign init pilot --pilot                     # the section 11 slice (see below)
qfront-campaign prefetch pilot && qfront-campaign submit pilot
qfront-pilot-report pilot                             # after the pilot: seed count, grid edges, time and memory
scripts/make_lock.sh                                  # in the production environment: write requirements-lock.txt
```

- `qfront-replicate` follows every setting the paper states and runs the three it leaves open (normalisation, ID
  column, where the reduction is fitted) as a pre-registered grid of 8 variants over 5 subsamples. It passes if at
  least one variant lands within 2 SD of all six reported targets (QSVC 49.93 % with PCA and 64.6 % with LDA, plus four
  classical models on the same features). All variants are reported.
- `init --pilot` creates the protocol's pilot slice: credit card and Bioresponse, seeds 101-108 (no core run uses
  them), PCA / NCA / UMAP, R in {2, 8, 16}, E1, E5 and E6, FQK and PQK, and all classical models (48 tasks, 40 trials). The slice is written into the
  campaign's config snapshot. `--R`, `--encodings` and `--quantum-models` restrict any campaign the same way, within
  the protocol's factors.
- `qfront-pilot-report` measures the seed-to-seed spread of the quantum-classical gap and applies the pre-registered
  rule to its 80 % upper bound (10, 20 or 30 seeds), flags tuned values at the edge of their range, tests whether 20
  trials are enough, lists failed cells and lost metrics, and recommends the Slurm time and memory from the measured
  tasks, with the Phase I core-hours. For a slice it extrapolates each task to the full factors (missing R values take
  the cost of the next larger measured R; E2 and E3 take E1's cost, E2' takes E5's), which overestimates on purpose; DR
  arms outside the slice are flagged as not covered. It writes `campaigns/pilot/pilot_report.md`.
- `scripts/make_lock.sh` writes the exact package versions to `requirements-lock.txt`; commit it at the freeze.
  Every campaign also records `pip freeze` in `config_snapshot/environment.txt`.

## Running Phase I on a Slurm cluster

The campaign tool handles job creation, progress tracking and continuation across wall-time limits (built for the
24 h limit on Toubkal).

```bash
qfront-campaign init phase1 --seeds 1-10 --primary-extra-seeds 11-20   # 2 480 tasks + config snapshot + git commit
#   edit campaigns/phase1/campaign.yaml once: partition, account, setup lines (module load, venv)
qfront-campaign prefetch phase1        # on a login node: download all datasets into QFRONT_DATA_HOME
qfront-campaign submit phase1          # submit unfinished tasks + a follow-up job that resubmits what is left
qfront-campaign status phase1          # progress, timings, memory, estimate of time left, Slurm queue
qfront-campaign status phase1 --failures   # failed cells and tasks that used all their attempts
qfront-campaign retry phase1           # set aside every R with a failed cell, so the next submit recomputes it
qfront-campaign resources phase1 --sacct   # time, CPU and memory per pipeline step; Slurm accounting per job
```

How it continues by itself:

- A task (one dataset, seed and DR method) saves each target dimension R as soon as it finishes
  (`results/<task>/R<R>.parquet`, plus the reduced features in `R<R>_features.npz`) and writes `DONE.json` at the end.
- `submit` sends the unfinished tasks as Slurm arrays (time limit 23:50 by default) and a small follow-up job that
  starts when the arrays end, for any reason. The follow-up runs `submit` again, so tasks stopped by the time limit
  are resubmitted and resume at their first unfinished R.
- Each task has at most `max_attempts` submissions (default 4); the chain stops when every task is done or has used
  its attempts. A lock prevents two submissions at once.

For a single task outside the campaign tool: `qfront-make-tasks --seeds 1 > tasks.csv && qfront-run-task tasks.csv 0`
(used by `slurm/phase1_array.sbatch`; it writes the same task folder and resumes per R).

## Running the study on Toubkal (sections 0.18 and 0.19)

On a login node, from a fresh clone:

```bash
bash scripts/toubkal_setup.sh                           # environment, tests, requirements-lock.txt
bash scripts/toubkal_launch.sh <results-folder> --trial # one timing task (seed 999); check status and resources
bash scripts/toubkal_launch.sh <results-folder>         # the core at R = 2, 4, 8
```

Running the last command again only submits what is unfinished and refuses while jobs are queued. Afterwards:

```bash
export QFRONT_CAMPAIGNS=<results-folder>/campaigns
.venv/bin/qfront-campaign status core --failures        # retry core / retry core --exhausted, then launch again
.venv/bin/qfront-analyse $QFRONT_CAMPAIGNS/core --R 2 4 8 --n-core 10     # run inside a job, not on the login node
bash scripts/toubkal_launch.sh <results-folder> --all-R # optional: R = 16, exploratory
```

## Running the confirmatory scope on one machine (section 0.18)

```bash
qfront-campaign init core --seeds 1-10 --primary-extra-seeds 11-20      # the full design is kept in the config
qfront-campaign prefetch core
qfront-run-local core --stop-after-R 8 --jobs 4 --threads 1             # R 2, 4, 8; stop and restart at any time
qfront-analyse campaigns/core --R 2 4 8 --n-core 10                     # confirmatory only for this set of R
```

A later `qfront-run-local core` without `--stop-after-R` adds R = 16 to the same tasks, as an exploratory extension.

## Analysis

```bash
qfront-analyse campaigns/core --R 2 4 8 --n-core 10  # writes campaigns/core/analysis/
```

It first checks the results against the design (every cell present, failures, one configuration, commit and software
version, identical features per cell). The three tests are labelled **confirmatory only for the complete core**; for
anything else every number is labelled exploratory and the reasons are listed.

| Output | Content |
|---|---|
| `report.md` | design check, H1 / H3 / H4 with Holm adjustment, sensitivities, a stage-by-stage summary, secondary analyses |
| `findings.csv` | one claim per line: estimate, interval, test, p, status (confirmatory, sensitivity, secondary, exploratory), conditions |
| `stages.csv` | every metric of stages L0–L7 by factor level: mean over datasets with 95 % interval, spread between datasets and between seeds |
| `gaps.csv`, `per_cell_gaps.csv`, `mcnemar.csv` | the quantum-classical gap by condition, per cell over seeds, per seed on the shared test set |
| `h1_*.csv`, `h3_sensitivities.csv`, `h4_rank_changes.csv` | the detail of each test and its pre-registered variations |
| `rankings.csv`, `pareto.csv`, `stage_to_outcome.csv`, `stability.csv` | Friedman / Nemenyi ranks, accuracy-cost fronts, stage metrics against outcome, Kendall τ between seeds |
| `completeness/` | missing, failed, duplicated and unexpected cells, lost metrics |

`python analysis/calibrate.py h1` and `... h4` reproduce the simulations behind the choice of the H1 and H4 rules.

## Running without Slurm (laptop, rented CPU or GPU)

```bash
qfront-campaign init smoke --config workstation.yaml --seeds 1     # tier W, a smoke test (protocol § 10.2)
qfront-campaign prefetch smoke
qfront-run-local smoke --jobs 3                                    # NumPy; add --device cuda on a GPU machine
```

`qfront-run-local` runs the unfinished tasks of a campaign in worker processes and writes the same files as the Slurm
jobs. Stop it at any time: each task resumes at its first unfinished R. `--threads` sets the BLAS threads per worker.

Before paying for a production run on a rented GPU (protocol § 10.1):

```bash
pytest -q tests/test_v011.py -k torch                              # GPU and NumPy kernels agree to 1e-10
python scripts/bench_cloud.py --device cuda --price-gpu 1.79 --full-task
```

### What each result row holds

| Family | Columns |
|---|---|
| Identification | dataset, seed, dr, R, side (classical / quantum / surrogate), model, encoding, params, status (one row per cell, also when it fails), diag_error (a lost metric) |
| L0, L1 data | openml_data_id, data_source, data_sha256, preprocessed_sha256, n_train, n_val, n_test, class shares, duplicate_rows, conflicting_label_groups, missing_share, column counts |
| L2 DR | trustworthiness, continuity, knn_overlap, qnx_auc, lcmc_auc, label_t, label_c, recon_error, retained_variance, dr_info and dr_* (iterations, convergence, epochs, hold-out loss), dr_warnings |
| L3, L4 | out_of_range_val / _test, n_qubits, two_qubit_gates, logical_depth, encoding_layers, phase_convention, classical_by_construction, expressibility, expressibility_uniform, expressibility_tv, expressibility_uniform_tv, entangling, identity_check_maxdev |
| L5 kernel | var_offdiag, eff_rank, kta, eta_max, negative_eigen_mass (quantum, RBF, polynomial, twin); shots_needed, cka_vs_rbf, g_vs_rbf (four ridges), frobenius_vs_rbf, rbf_/poly2_at_s_*, twin_cka_vs_fqk, twin_frobenius_vs_fqk |
| L6 tuning | n_tied_trials, n_support, n_iter |
| L7 outcome | test_balanced_accuracy (primary), test_/val_/train_ macro_f1, roc_auc, mcc, balanced_accuracy; val_ba |
| Compute | step_* (of the step that produced the row; step_shared_by rows share it), dr_seconds, dr_cpu_s, preservation_s, identity_check_s, diagnostics_s, simulation_seconds (= shared / models + final), seconds (model fitting), peak_rss_gb and gpu_peak_gb (of this task and R), allocated_cpus, host, device |
| Provenance | feature_sha256, config_sha256, git_commit, git_dirty, protocol_version, software versions |

### Resource telemetry

Every pipeline step (data loading, split, preprocessing, DR fit, DR transform, preservation, feature write, each
classical, surrogate and quantum tuning run, identity check, kernel diagnostics, checkpoint write) runs inside a
telemetry step that records wall time, CPU time, CPU efficiency (CPU time / wall time x allocated CPUs), memory at
start and end, and **the step's own peak memory** (sampled every 0.5 s by a background thread). CPU time and memory
include child processes. Attempts are numbered 1, 2, ... per task. Each task folder holds:

| File | Content |
|---|---|
| `telemetry/hardware_<attempt>.json` | host, CPU model, logical and allocated CPUs, RAM, cgroup memory limit, Slurm job / array / node / partition / CPUs / memory, BLAS and OpenMP thread pools at the start |
| `telemetry/thread_pools_<attempt>.json` | thread counts of every maths library the task loaded |
| `telemetry/steps_<attempt>.parquet` | one record per step (above), with dataset, seed, DR, R, encoding, model |
| `telemetry/timeline_<attempt>.parquet` | memory, CPU % and thread count every 5 s for the whole attempt; flushed every 5 min, so an attempt killed at the wall-time limit keeps it |
| `trials/R<R>.parquet` | every tuning trial: hyperparameters, training and validation BA, support vectors, iterations, kernel variance and largest eigenvalue, times (in the pilot, also test BA) |
| `R<R>_features.npz` | split indices, labels, reduced features, scaler bounds |
| `R<R>_predictions.npz` | training, validation and test predictions and scores of every tuned model |
| `R<R>_diagnostics.npz` | Q_NX curve, fidelity histograms, kernel spectra, what the DR arm reports (selected columns, spectrum) |
| `R<R>_kernels.npz` | tuned train and test kernels (primary datasets, seed 1 only) |
| `DONE.json` | the task summary: rows, failures, hardware, time per step, CPU time and efficiency, and **totals over all attempts** (a task resumed after the 24 h limit counts every attempt) |

`qfront-campaign resources NAME` aggregates them (time share, median and maximum per step; quantum tuning time and
peak memory by encoding and R; per-task attempts, wall-hours and CPU-hours) into `state/resources_*.csv`; `--sacct`
adds Slurm's own accounting (MaxRSS, Elapsed, TotalCPU, State, exit code) for every submitted job in
`state/sacct.csv`. The pilot report uses the same tables.

## Verification

`pytest` runs 224 checks, including:

- the E2′ and E5 statevectors against an independent gate-by-gate construction and PennyLane (agreement to 1e-10);
- the E1, E2 and E3 closed-form kernels against simulation (to 1e-8);
- the Gaussian-twin metric against the one-layer closed form I + π²Q of [21, Prop. 1];
- disjoint, stratified splits; identical features for every model in a cell; an end-to-end run;
- batched (memory-bounded) kernel construction equal to the direct computation; one simulation per bandwidth shared
  by FQK and PQK; per-cell random streams; failed cells recorded without stopping the task;
- the variance decomposition against least squares, the jackknife, Holm, TOST and the Nemenyi critical difference
  against independent computations, and the N_train covariate with the software-defect family merged.

Each run also checks the closed-form kernels against simulation (on 50 training points) and stores the largest
deviation, and records the software versions with every result row. A 16-qubit E5 kernel build peaks at about 3 GB
at N_train = 1 000.

**Expressibility.** `expressibility` is the pre-registered KL divergence of the fidelity histogram from the Haar one
(protocol § 6, class E). Its largest possible value is exactly (N − 1)·ln 75 (12.95 at 2 qubits, 64.8 at 4, 1101 at 8),
so from 4 qubits on it is decided by whether a single pair of the 5 000 sampled ones falls in the top bin: it is not
comparable across R and its mean over datasets is not meaningful. It is kept unchanged for the pre-registered record;
`expressibility_tv` (the total variation between the same two histograms, in [0, 1]) is written beside it for every
cell, in `stages.csv` and in the stage-to-outcome correlations, and is the one to read.

## Repository layout

```
configs/      phase1.yaml (factors, splits, seed rule, tuning), datasets.csv, dr_arms.yaml, hidden_manifold.yaml
src/qfront/   data/ · preprocess.py · dr/ · encodings/ · kernels/ · models.py · metrics/ · pipeline.py · cli.py
              campaign.py · pilot.py · selection.py · power.py · analysis/ (the tests, stage and findings reports)
slurm/        array job for Phase I
analysis/     power_h3.py (power of the H3 test), calibrate.py (false-positive rates of H1 and H4)
tests/        identity checks, split and leakage checks, end-to-end smoke test
docs/         the study protocol and the protocol paper
```

Every setting in `configs/` and every module docstring names its source as a reference id (`LRxxx`, listed below)
or is marked `decision` when it is a protocol choice rather than a literature result. Section numbers (§) refer to
the protocol in `docs/`.

## Roadmap

- [x] Phase I core: layers L0–L7, tests
- [x] Analysis: variance decomposition (H1), margin test (H3), DR × R (H4), stage and findings reports
- [ ] Pilot: replication of [5], timings, seed spread; first runs of the UMAP arm, the credit-card loader and the GPU
- [ ] Extra seeds on primary datasets; learning curve; R ∈ {32, 64} block; secondary blocks
- [ ] Attribution audit for any apparent quantum gain
- [ ] Phase II: noisy simulation (H7)

## References

Ids as used in the code and configs.

| Id | Reference |
|---|---|
| LR005 | [1] Cunningham & Ghahramani (2015). Linear dimensionality reduction: survey, insights, and generalizations. *Journal of Machine Learning Research* 16(89):2859–2900. |
| LR033 | [2] Schuld & Killoran (2019). Quantum machine learning in feature Hilbert spaces. *Phys. Rev. Lett.* 122, 040504. [doi](https://doi.org/10.1103/PhysRevLett.122.040504) |
| LR034 | [3] Havlíček et al. (2019). Supervised learning with quantum-enhanced feature spaces. *Nature* 567, 209–212. [doi](https://doi.org/10.1038/s41586-019-0980-2) |
| LR049 | [4] LaRose & Coyle (2020). Robust data encodings for quantum classifiers. *Phys. Rev. A* 102, 032420. [doi](https://doi.org/10.1103/PhysRevA.102.032420) |
| LR051 | [5] Mancilla & Père (2022). A preprocessing perspective for quantum machine learning classification advantage in finance using NISQ algorithms. *Entropy* 24, 1656. [doi](https://doi.org/10.3390/e24111656) |
| LR009 | [6] Huang et al. (2022). Towards a comprehensive evaluation of dimension reduction methods for transcriptomic data visualization. *Commun. Biol.* 5, 719. [doi](https://doi.org/10.1038/s42003-022-03628-x) |
| LR019 | [7] McInnes et al. (2018). UMAP: uniform manifold approximation and projection for dimension reduction. arXiv:1802.03426. [doi](https://doi.org/10.48550/arXiv.1802.03426) |
| LR120 | [8] Flórez-Ablan et al. (2025). On the similarity of bandwidth-tuned quantum kernels and classical kernels. *Quantum Sci. Technol.* 10, 035051. [doi](https://doi.org/10.1088/2058-9565/ade7ad) |
| LR036 | [9] Huang et al. (2021). Power of data in quantum machine learning. *Nat. Commun.* 12, 2631. [doi](https://doi.org/10.1038/s41467-021-22539-9) |
| LR106 | [10] Hubregtsen et al. (2022). Training quantum embedding kernels on near-term quantum computers. *Phys. Rev. A* 106, 042431. [doi](https://doi.org/10.1103/PhysRevA.106.042431) |
| LR130 | [11] Bowles, Ahmed & Schuld (2024). Better than classical? The subtle art of benchmarking quantum machine learning models. arXiv:2403.07059. [doi](https://doi.org/10.48550/arXiv.2403.07059) |
| LR110 | [12] Wang et al. (2021). Towards understanding the power of quantum kernels in the NISQ era. *Quantum* 5, 531. [doi](https://doi.org/10.22331/q-2021-08-30-531) |
| LR117 | [13] Thanasilp et al. (2024). Exponential concentration in quantum kernel methods. *Nat. Commun.* 15, 5200. [doi](https://doi.org/10.1038/s41467-024-49287-w) |
| LR122 | [14] Hashmi et al. (2026). Do quantum kernels improve medical image classification? A leakage-controlled benchmark against classical RBF-SVM. *J. Imaging Inform. Med.* [doi](https://doi.org/10.1007/s10278-026-02270-x) |
| LR140 | [15] Alomari & Kumar (2023). DEQSVC: dimensionality reduction and encoding technique for quantum support vector classifier approach to detect DDoS attacks. *IEEE Access* 11, 110570–110581. [doi](https://doi.org/10.1109/ACCESS.2023.3322723) |
| LR141 | [16] Kölle et al. (2023). Disentangling quantum and classical contributions in hybrid quantum machine learning architectures. arXiv:2311.05559. [doi](https://doi.org/10.48550/arXiv.2311.05559) |
| LR135 | [17] Cirillo, Esposito & Seo (2026). Benchmarking quantum machine learning methods for intrusion detection on noisy quantum computers. *Quantum Mach. Intell.* 8, 27. [doi](https://doi.org/10.1007/s42484-026-00379-4) |
| LR148 | [18] Gillani et al. (2026). How quantum is the advantage? A fair, calibration- and noise-aware benchmark and attribution audit of quantum machine learning for network intrusion detection. arXiv:2608.18155. [doi](https://doi.org/10.48550/arXiv.2608.18155) |
| LR146 | [19] Shinde & Nurminen (2025). Influence of data dimensionality reduction methods on the effectiveness of quantum machine learning models. *IEEE QCE 2025*, 1688–1699. [doi](https://doi.org/10.1109/qce65121.2025.00186) |
| LR147 | [20] Hassan, Zhao & Metawei (2026). Hybrid quantum-classical NLP classification with compact semantic representations. arXiv:2609.10089. [doi](https://doi.org/10.48550/arXiv.2609.10089) |
| LR151 | [21] Tekeli (2026). The ZZ feature map induces a signless Laplacian metric: a closed-form classical surrogate for quantum kernel regression. arXiv:2608.29422. [doi](https://doi.org/10.48550/arXiv.2608.29422) |
| LR149 | [22] Goldberger, Hinton, Roweis & Salakhutdinov (2004). Neighbourhood components analysis. *NeurIPS* 17. [link](https://proceedings.neurips.cc/paper_files/paper/2004/hash/42fe880812925e520249e808937738d2-Abstract.html) |
| LR150 | [23] Odagiu et al. (2025). Learning reduced representations for quantum classifiers. *Quantum Mach. Intell.* 7, 113. [doi](https://doi.org/10.1007/s42484-025-00331-y) |
| LR153 | [24] Goldt, Mézard, Krzakala & Zdeborová (2020). Modeling the influence of data structure on learning in neural networks: the hidden manifold model. *Phys. Rev. X* 10, 041044. [doi](https://doi.org/10.1103/PhysRevX.10.041044) |
| LR152 | [25] Kornblith, Norouzi, Lee & Hinton (2019). Similarity of neural network representations revisited. *ICML 2019*, PMLR 97:3519–3529. [link](https://proceedings.mlr.press/v97/kornblith19a.html) |

## Reproducing the paper

The results of the paper "Before the qubits: benchmarking dimensionality reduction and data encoding for quantum kernels"
were produced as follows (the archive DOIs are in the paper's Data availability section).

| Step | Command | Commit |
|---|---|---|
| Environment on Toubkal | `bash scripts/toubkal_setup.sh` | `8527117` |
| Core campaign, R = 2, 4, 8 and then R = 16 (2 480 tasks: 26 datasets x 10 seeds x 8 reductions, plus 10 extra seeds on 5 datasets) | `bash scripts/toubkal_launch.sh $RESULTS` then `--all-R` | `8527117` |
| Re-run of 18 FastICA tasks (Fashion-MNIST) after the constant-column fix | `qfront-campaign retry core`, then the launch again | `1aa9011` |
| Confirmatory analysis | `qfront-analyse <campaign> --R 2 4 8 --n-core 10 --accept-commits 98e64fd 3a280f4` | `9755e8e` |
| Exploratory R = 16 analysis | the same with `--R 16 --out <campaign>/analysis_R16` | `9755e8e` |
| Attribution audit | `qfront-audit <campaign> --analysis <campaign>/analysis`; corrected from `95de300` | `95de300` |
| Numbers, tables and figures | `python paper/make_numbers.py <campaign> <campaign>/analysis --pilot-seed-sd 0.49 0.59` | this release |

The data rows record the hashes the code had before the history was rewritten in December 2026 (`98e64fd` is now `8527117`, `3a280f4` is now `1aa9011`), which is why `--accept-commits` is given the recorded values.

The per-cell results are archived as one folder (see the archive's own README) that unpacks into a campaign folder; the
analysis and the numbers can be regenerated from it without Slurm. "Pre-registered" in `docs/protocol.md` means fixed in
that document before the data were produced; the protocol was not deposited in a public registry.
Deviations after the core results (the FastICA fix, the accepted commits, the audit settings and its correction) are
listed in section 14 of the protocol.

## Citation

See `CITATION.cff`. If you use this code, please cite the repository release and the paper.

## Licence

Code and documentation: Apache License 2.0 (see `LICENSE`). `src/qfront/data/qml_benchmarks_hidden_manifold.py`
is an unmodified copy of code from [11], also under the Apache License 2.0; see `NOTICE`. The results archive is
released under CC BY 4.0. The datasets used are not redistributed: each keeps its own licence (UCI credit-card data,
CC BY 4.0; Fashion-MNIST, MIT; the OpenML-CC18 tasks are downloaded from OpenML).
