# C1 Protocol: Variance-Decomposition Benchmark of the Classical-to-Quantum Pipeline

*Draft v0.16 · 2026-12-04 · Status: **design decisions confirmed on 2026-11-18 (§ 12); re-validated against the sources twice (§ 0.4, § 0.5); pilot rules pre-registered 2026-11-19 (§ 11); stage review added 2026-11-26 (§ 0.12; decision 7 on compute open); rented-cloud compute plan added 2026-11-30 (§ 0.13, § 10.1–10.2; proposed, not confirmed); implementation review and statistical rules added 2026-12-01 (§ 0.14; decisions D1–D9 proposed, not confirmed); NCA iteration cap raised 2026-12-02 (§ 0.15); statistical rules validated by simulation and adopted by the author 2026-12-02 (§ 0.16); confirmatory scope limited to R ∈ {2, 4, 8} and pilot and core moved to the author's VPS 2026-12-03 (§ 0.18); pending the pilot (§ 15.2)**. Freeze it as v1.0, and register it publicly if you choose to (§ 13), before the first full run. What changed is listed in § 0. v0.3 rests on a second, full-text reading of every paper that defines a mechanism in this protocol (§ 0.2).*

This protocol turns contribution **C1** (`reports/Literature review and gap analysis.md` § 7) into an experiment that can be run and checked. It replaces the staged design in `references/REVIEW_MATRIX.md` § B.1 *for the purpose of the variance decomposition*. The staged design survives only as a separate configuration search (§ 4.5). The protocol also has to work if the quantum stage loses, because that is the outcome the literature predicts (Schnabel & Roth 2025, LR133; Bowles et al. 2024, LR130; Kölle et al. 2023, LR141).

Rules for this document:

* Every design choice cites the paper it comes from (manifest id given).
* A choice that is a protocol decision rather than a literature result is marked **[decision]**.
* Values marked **[pilot]** are placeholders, fixed only after the pilot (§ 11).
* Design decisions are collected in § 12 (confirmed at G1, 2026-11-18).

---

## 0. Changes

### 0.1 From v0.1 to v0.2 (design review)

A critical review of v0.1 found problems, two of which would have made the analysis fail. Each is fixed below.

| # | Problem in v0.1 | Consequence | Fix in v0.2 | § |
|---|---|---|---|---|
| 1 | H3 was tested cell by cell (Wilcoxon + TOST over 5 seeds), with FDR correction across 96 cells | With 5 seeds, the smallest possible one-sided Wilcoxon p-value is 1/2⁵ = 0.031. BH at q = 0.05 over 96 cells needs p ≤ 0.00052 for a single discovery, so **no per-cell result could ever be significant**, and per-cell TOST is just as underpowered | The primary H3 test is now one pooled mixed-model estimate with an equivalence test on its CI. Per-cell results are descriptive, and the seed count rises to ≥ 10 | 7.1, 7.3 |
| 2 | "Best quantum vs best classical" did not say on what data "best" is chosen | If chosen on test scores, Δ is optimistically biased (winner's curse) | "Best" is chosen on the **validation** split only; test is scored once | 3, 7.3 |
| 3 | Bandwidth (feature scale) was to be tuned for every encoding | Amplitude encoding normalises x, so scaling x changes nothing: the "tuned" parameter is inert for E3 | E3 tunes C only, with the same number of trials; each encoding's scale parameter is declared | 4.2 |
| 4 | Inner k-fold CV with the DR refitted per fold | The reduced features change per fold, so every quantum kernel must be rebuilt k × T times per cell; this multiplies compute by k for little gain | Fixed three-way split (train / validation / test) per seed; DR fitted on train only | 3 |
| 5 | Encodings were named but not defined | "Angle", "dense-angle", "IQP" and "PQK" each have several variants in the literature; results would not be reproducible, and the classical-by-construction argument depends on the exact circuit | Exact circuit definitions | 4.2 |
| 6 | No dataset-size constraint | Credit-card data has about 23–25 features, so R = 32/64 is impossible and R = 16 keeps most of the data | Each dataset's feasible R range is declared; the R ∈ {32, 64} block uses only datasets with D ≥ 128 | 5 |
| 7 | The H4 threshold (ω² ≥ 0.01) was to be set by the pilot | A threshold chosen after seeing pilot data is not pre-specified | Fixed now at 0.01 | 1 |
| 8 | Product-state kernels were to be simulated | They have exact closed forms, so simulating them wastes compute | Simulate once per cell as an identity check, then use the closed form | 4.3, 10 |
| 9 | Class imbalance and the DR fitting set were not specified | Silent choices that change results | `class_weight = balanced` for all models; DR fitted on the same N_train subsample as the models | 3 |

### 0.2 From v0.2 to v0.3 (full-text verification of the cited papers)

Every paper that defines a mechanism used here was re-read in full on 2026-11-17: LR034, LR036, LR049, LR051, LR116, LR117, LR120, LR121, LR122, LR123, LR130, LR131, LR133, plus LR151 (Tekeli 2026, arXiv 2608.29422). What the reading changed:

| # | Finding in the source | What v0.2 said | v0.3 |
|---|---|---|---|
| 10 | Bandwidth rescales the **input** before the circuit, x̃ = c·x (LR120 § III; LR151, arXiv 2608.29422, eq. 3) | ZZ pair term written as s²(π − xᵢ)(π − xⱼ) | pair term (π − s·xᵢ)(π − s·xⱼ) (§ 4.2) |
| 11 | Sweke et al.'s necessary-and-sufficient RFF conditions are for **variational PQC models in regression** (LR121 abstract and § 1); RFF also needs a shift-invariant kernel, which the shifted ZZ map is not | RFF on the encoding spectrum used as the kernel surrogate, citing LR121 | kernel surrogates are now a tuned RBF, a degree-2 polynomial kernel (LR120) and a circuit-derived Gaussian "twin" (LR151, arXiv 2608.29422, Prop. 3); RFF (LR121) and MPS (LR116) move to the VQC block S5, where their theory applies (§ 4.3) |
| 12 | The closed form M = I + π²Q holds **for one layer only**; for L layers a quadratic surrogate exists but its metric must be computed from the circuit (LR151, arXiv 2608.29422, Prop. 1 vs Prop. 3); evidence is from regression | closed form stated for the 2-layer E5 | metric G computed numerically from the circuit Jacobian at x = 0 (§ 4.3) |
| 13 | Amplitude embedding pads the vector with a constant 1/2ⁿ (LR130 § "Data preprocessing") | E3 had no scale parameter (x/‖x‖ is scale-free) | E3 pads with the constant, uses one extra qubit, and so has a real scale parameter s (§ 4.2) |
| 14 | Angle-type features are scaled into a bounded range: [−π/2, π/2] (LR130), with the range width tuned (LR133 eq. 9) | standardised (unbounded) features multiplied by s | after DR: train-fitted min-max to [−1, 1], then × s; s = π/2 is on the grid (§ 3) |
| 15 | Huang et al.'s geometric difference g(K_C‖K_Q) bounds how much better a quantum kernel can generalise than a classical one, without labels (LR036 eq. 5–6); LR120 uses g, a Frobenius distance, Var_D[K] and η_max to show tuned quantum kernels sit in RBF-like regimes | not used | pre-registered mechanistic diagnostics and a prediction for H3 (§ 6, § 7.3) |
| 16 | Concentration only becomes fatal under **finite shots**; exact kernels can still train (LR117 Introduction and § "Why exponential concentration is problematic") | concentration logged only as a variance | the exact-statevector core is declared optimistic for the quantum side; the shot count needed to resolve each kernel is reported (§ 6, § 8) |
| 17 | Hashmi et al.'s RBF-SVM was **untuned** (C = 1, γ = "scale"), "matched budgets" means training-set sizes, and the one-sided test direction was chosen after all gaps were seen negative (LR122 § Methods, § Statistical Hypotheses) | matched *tuning* attributed to LR122 | matched tuning attributed to LR130, LR120, LR133; LR122's post-hoc test direction cited as what pre-registration prevents (§ 3, § 7.3) |
| 18 | Mancilla & Pere: 800/200 subsample, 2 qubits, ZZFeatureMap QSVC, LDA by splitting the features into two halves and taking one component from each; QSVC balanced accuracy PCA 49.93 % (1.30), LDA 64.6 % (5.08). Their VQA-LDA row (precision 41.30 %, recall 100 %, BA 92.54 %) is internally inconsistent at 22 % prevalence: those recall and BA values imply 65 % precision | "take the targets from their tables" | concrete replication targets; VQA-LDA declared not reproducible as reported (§ 11) |
| 19 | Schnabel & Roth computed hyperparameter importance with functional ANOVA (Hutter et al. 2014, via Optuna) over **QKM hyperparameters** (LR133 § 4.2) | fANOVA used without anchor; LR133's importance study not distinguished | fANOVA anchored to LR133; C1's novelty restated as a decomposition over **pipeline factors including the classical DR stage** (§ 2, § 7.2) |
| 20 | UMAP was not robust to the number of PCs used as pre-processing (LR009) | not specified | no PCA pre-reduction before any DR arm (§ 3) |
| 21 | Fashion-MNIST "shirts vs dresses" with PCA front-end is the binary task of Huang et al. 2021 (LR036) | task left open | adopted (§ 5) |

### 0.3 From v0.3 to v0.4 (design decisions, 2026-11-17)

The decisions in § 12 are now taken, each sized for maximum statistical validity and for value as a community benchmark. The runs go on the **Toubkal HPC**, not the workstation.

| # | Decision | Chosen | Main reason |
|---|---|---|---|
| 22 | Equivalence margin δ | **1 point** of balanced accuracy, with 0.5 and 2 reported as pre-registered sensitivity margins | δ = 0.5 is unreachable at any feasible design (power ≤ 0.48 even with 26 datasets); δ = 2 is too lax to be a useful claim (§ 7.3) |
| 23 | Dense-angle encoding | **both**: plain E2 (as the field uses it) and entangled E2′; encoding factor has 5 levels | keeps the decomposition faithful to published practice *and* gives a second entangling encoding; E2 costs nothing (closed form) |
| 24 | Datasets | **26**: all 22 binary OpenML-CC18 tasks with D ≥ 17, plus credit-card, Fashion-MNIST shirts vs dresses, and two hidden-manifold sets | the power simulation shows the dataset count, not the seed count, decides whether H3 is testable (§ 5, § 7.1); a public, curated suite with a rule fixed in advance avoids dataset cherry-picking |
| 25 | Seeds | **10** on every dataset (the balanced core), **20** on the 5 primary datasets | at 10 seeds the dataset-level power is near its ceiling; 20 seeds make per-cell tests able to reach FDR-corrected significance on the primary datasets |
| 26 | N_train | **1 000** (capped at the training-partition size), with 250 and 500 as a learning-curve block on the primary datasets | the largest budget of LR122; the learning curve is reported, not pooled |
| 27 | Compute | HPC plan in core-hours and array jobs (§ 10) | runs are embarrassingly parallel over (dataset, seed, DR) |

### 0.4 From v0.4 to v0.5 (deep review against the sources, 2026-11-17)

| # | Finding | Source checked | v0.5 |
|---|---|---|---|
| 28 | **Seed count not robust.** Mancilla & Pere's fold SDs of balanced accuracy reach 7.4 points (Tables A1–A4), not just 1.3–5.1. Power at 26 datasets, 10 seeds, δ = 1 falls from 0.95 (seed SD 3) to 0.66 (SD 5) and 0.23 (SD 7.4) | LR051 Appendix A; `power_h3.py` | pre-registered adaptive rule: the pilot's seed SD of Δ sets the core seed count to 10, 20 or 30 (§ 7.1) |
| 29 | **Mancilla & Pere did run classical models on the same reduced features** (Appendix A): on LDA features naive Bayes 66.25 % (5.07) vs QSVC 64.6 % (5.08); on PCA features CART 54.87 % (4.31) vs QSVC 49.93 % (1.30) | LR051 Tables A2, A4 | added as replication targets and as prior evidence for H3 (Δ = −1.7 and −4.9 points) (§ 11) |
| 30 | QSVC settings confirmed: ZZFeatureMap, 2 repetitions, feature dimension 2, untuned; error bars from 10-fold CV; classical models at default parameters | LR051 §§ 5.5, 7 | replication spec made exact (§ 11) |
| 31 | **E1 range convention was off by a factor 2.** LR130 feeds features in [−π/2, π/2] as rotation *angles*; with RY(2s·x) that is s = π/4, not π/2 | LR130 § "Data preprocessing" | corrected; the s grid includes π/4 (§ 4.2, § 4.4) |
| 32 | Bowles et al. ran the hidden-manifold generator at d = 10 (m = 2–20) and at m = 6 (d = 2–20), not at D = 256 | LR130 dataset list | D = 256 declared as a departure from LR130's settings (§ 5) |
| 33 | Three confirmatory hypotheses had no multiplicity rule | protocol logic | Holm correction across H1, H3, H4 (§ 7) |
| 34 | The H1 bootstrap resampled seeds only, so it was conditional on the 26 datasets | protocol logic | a two-stage bootstrap (datasets, then seeds) added as the generalising interval (§ 7.2) |
| 35 | Q in H3 can be a classical-by-construction kernel (E1, E2, E3) | protocol logic | secondary gap Δ_sim with Q restricted to the simulated encodings (E2′ and E5; E6 added in v0.11) (§ 7.3) |
| 36 | "Classical by construction" was ambiguous: every kernel here is simulable at ≤ 16 qubits | protocol logic | defined as a closed form polynomial in R; E2′ at R = 2 is one qubit and is flagged (§ 4.3) |
| 37 | The Gaussian twin is proved only for diagonal-phase (ZZ-type) maps | LR151 (arXiv 2608.29422), Prop. 3 | its use for E2′ declared as a Taylor-argument extension (§ 4.3) |

### 0.5 From v0.5 to v0.6 (second review: method sources and statistics, 2026-11-17)

| # | Finding | Source checked | v0.6 |
|---|---|---|---|
| 38 | **Gillani et al. misread.** Their 0.841 is the share of variance kept by 8 principal components, not an accuracy. Because one-hot expansion creates sparse columns, standard-scaling before PCA kept only ~27 % of variance on NSL-KDD, so they chose **min-max** scaling | LR148 § 4.2 and Table 2 | scaling rule rewritten: standardise numeric features, leave one-hot columns as 0/1; both alternatives in S1 (§ 3). Manifest and catalogue note for LR148 corrected |
| 39 | CKA is defined by Kornblith et al. 2019 (ICML); arXiv 2605.24324 applies it (against the raw linear representation) and finds angle encoding at CKA ≥ 0.95 on 7 of 10 datasets, and amplitude encoding collapsing to an effective rank of about 1 on Dry Bean | arXiv 2605.24324 (full text, § 4 and results) | CKA attributed to Kornblith et al. and defined; 2605.24324 cited as the QML precedent (§ 6) |
| 40 | Kernel-target alignment assumes balanced classes; for unbalanced data Hubregtsen et al. rescale each label by its class size | LR106 § IV | the class-rescaled alignment is used (§ 6) |
| 41 | The UMAP paper lists adding new points only as a "potential development"; `transform` is a feature of the umap-learn implementation | LR019 § 8 | the out-of-sample map attributed to umap-learn, not the paper (§ 4.1, § 9) |
| 42 | The H3 interval in the protocol (mixed model) and in `power_h3.py` (a t-interval over dataset means) were not stated to be the same | protocol logic | the primary interval is the dataset-means t-interval (df = 25), which equals the mixed-model intercept interval in this balanced design; the mixed model with Kenward–Roger df is the confirmation (§ 7.3) |

Also confirmed in this pass: NCA learns a non-square d × D projection, so it gives supervised DR to any d (LR149 § "Low rank distance metrics"); trustworthiness (LR099), Label-T&C (LR129) and precision–recall retrieval (LR026) are defined as cited; Poppel et al.'s fixed encoding budget E = N·L (LR096).

### 0.6 From v0.6 to v0.7 (library additions and settings fixed from the references, 2026-11-18)

* Three works added to the library because the protocol depends on them: **LR151** Tekeli 2026 (the Gaussian twin; preprint), **LR152** Kornblith et al. 2019 (CKA; ICML), **LR153** Goldt et al. 2020 (the hidden-manifold model; *Physical Review X*, quartile not verified). All earlier citations of arXiv 2608.29422 now carry LR151.
* **Autoencoder settings fixed** from Kölle et al. (LR141), Odagiu et al. (LR150) and Shinde & Nurminen (LR146): § 4.4.1 and `experiments/c1/config/dr_arms.yaml`.
* **Hidden-manifold generator fixed**: Bowles et al.'s own function, vendored unchanged with its Apache-2.0 notice; their seed 3; two declared departures (D = 256, n = 5 000). Generated locally once as a check: both sets have exactly 2 500 / 2 500 classes and are byte-identical on a rerun (§ 5; `experiments/c1/config/hidden_manifold.yaml`).

### 0.7 From v0.7 to v0.8 (design decisions, 2026-11-18)

* All six design decisions in § 12 were confirmed: δ = 1 point; E2 and E2′ both in the core; the 26 datasets; adaptive seeds 10 / 20 / 30; N_train = 1 000; ≈ 27 000 core-hours on Toubkal.
* The first choice of N_train = 2 000 conflicted with the 27 000 core-hour allocation (≈ 66 000 would be needed) and would have left 15 of 26 datasets below 2 000 training rows. Shown this, N_train = 1 000 was chosen.

### 0.8 From v0.8 to v0.9 (Phase II, noisy simulation, 2026-11-18)

* Phase I (noiseless, everything up to § 4.6) is followed by **Phase II** (§ 4.7): finite shots, four noise channels at three strengths, and three IBM fake backends, on a pre-registered slice (5 primary datasets, R ≤ 8, the simulated encodings E2′ and E5).
* Sources: LR049 (channel definitions), LR110 (noisy-kernel and shot model; indefinite kernels), LR117 (noise-induced concentration, Thm. 3), LR135 (fake backends), LR148 (channels, p levels, density-matrix limit), LR065 (low-rank extension).
* New hypotheses: H7 (confirmatory, its own family at α = 0.05) and H8 (secondary).

### 0.9 From v0.9 to v0.10: code review amendments (2026-11-19, before any data)

* **Duplicates:** group-aware split instead of deletion (§ 3, rule 2), confirmed.
* **RBF bandwidth grid:** γ ∈ 10^[−4, 2], matched to the quantum bandwidth s ∈ 10^[−2, 1] through γ ≈ s² (for E1 at small s, ∏ cos²(s·Δᵢ) ≈ exp(−s²‖Δ‖²)), as § 4.4 requires grids of the same size.

### 0.10 v0.10: pilot rules (2026-11-19, before any pilot result)

* **Replication of LR051 as a pre-registered grid.** LR051 does not state its normalisation, whether the ID column was dropped, or how LDA's "split dataset" was formed, and offers its notebooks only on request (Data Availability statement). The replication therefore follows every stated setting (1 000-row subsample, 10-fold CV, PCA to 2 components, one LDA component per half of the columns, ZZFeatureMap with 2 repetitions untuned, scikit-learn defaults without class weights) and runs the three unstated ones as 8 variants: standard or min-max normalisation; ID column dropped or kept; reduction fitted inside each training fold or on the whole subsample. **Pass rule:** a variant reproduces LR051 if all six targets (QSVC-PCA 49.93 %, QSVC-LDA 64.6 %, naive Bayes-LDA 66.25 %, KNN-LDA 62.99 %, CART-PCA 54.87 %, KNN-PCA 54.49 %) lie within 2 of LR051's reported SDs of the variant's mean over 5 subsamples; the replication passes if at least one variant does; every variant is reported. If the authors provide their notebooks, the replication switches to their exact settings and this is logged.
* **Pilot report:** computes the seed SD of Δ and applies the § 7.1 rule; flags tuned s, C or γ within 5 % (log scale) of a range edge in more than 10 % of cells **[decision]**, in which case the range is widened before v1.0; sets the per-task time limit (1.5 × the longest task, capped at the 24 h queue limit less 10 min) and memory (1.25 × the largest peak, at least 16 GB) **[decision]**.
* **Software freeze:** the exact package versions of the production environment are recorded in a lock file at G3; every run also records its environment.

### 0.11 v0.10: compute accounting (2026-11-19, before any pilot result)

* Every pipeline step records wall time, CPU time, CPU efficiency and its own peak memory; every task records its hardware (CPU model, allocated CPUs, cgroup memory limit, Slurm allocation, BLAS threads), a 5-second memory and CPU timeline, every tuning trial, and resource totals summed over all its attempts. The scheduler's own accounting is collected per job. This serves the resources family of § 6 and the rule that classical and quantum costs are reported separately: kernel-construction (simulation) time is separated from model fitting, DR fitting and diagnostics.

### 0.12 From v0.10 to v0.11: review of methods and metrics by stage (2026-11-26, before any pilot result)

The review is in `13_stage_methods_metrics_review.md`. It surveyed, for each pipeline stage, the alternative methods used in the library and in recent work, the metrics that judge each stage on its own, and the shared metrics that compare whole pipelines. Additions chosen:

* **Two DR arms** (§ 4.1), making 8:
  * **random projection**, the null reduction (Halko et al. 2011, LR017);
  * **mutual-information feature selection**, a selection of original columns rather than a projection (LR142, LR145, LR053).
* **One encoding** (§ 4.2), making 6: **E6, angle re-uploading** with L = 3 layers (Pérez-Salinas et al. 2020, LR035; Schuld et al. 2021, LR038). E1 is its one-layer, unentangled case, so the factor now has a depth contrast.
* **Metrics** (§ 6, rewritten as a table of metric classes by stage, with own vs shared use):
  * expressibility and entangling capability computed on the data (Sim et al. 2020, LR074);
  * gate and depth counts for E3;
  * co-ranking quality Q_NX and LCMC (LR124);
  * reconstruction error and retained variance;
  * Label-T&C and the bandwidth-regime label, now computed (both were defined in v0.10 but not computed).
* **Analyses** (§ 7.6, all secondary):
  * Friedman and Nemenyi critical-difference diagrams per factor (Demšar 2006, LR154);
  * a Bayesian signed-rank test with a rope of ±δ beside H3 (Benavoli et al. 2017, LR155);
  * Pareto fronts of accuracy against quantum resources and core-hours;
  * correlations linking stage-local metrics to the shared outcome.
* **Tuning-budget rule replaced** (§ 11). The v0.10 rule ("median gain between trial T/2 and T") cannot fire. For exchangeable random-search trials, the best of T lies among the first T/2 with probability exactly 1/2, so the median gain is 0 however under-tuned a model is. A simulation showed this even where doubling T was worth 5 points. The new rule uses the test score of the trial selected on validation, at budgets 20 and 40, estimated by the unbiased U-form (Dodge et al. 2019, LR156; Dodge et al. 2021, LR157). Its threshold is δ/4.
* **Consequences:**
  * **Cells:** 8 × 4 × 6 × 2 = 384 quantum and 96 classical cells per (dataset, seed).
  * **Tasks:** 2 480 array tasks.
  * **Power:** H3 power is unchanged (0.94 at σ_dataset = 1 point, 0.44 at 2 points; `qfront.power`, 32 DR × R cells).
  * **Compute:** the dominant 16-qubit cost rises by about 2.7×. This conflicts with the 27 000 core-hours confirmed in decision 6, and became **decision 7** (§ 10, § 12).
* **Library:** LR154–LR157 were added for these methods (`QUALITY_AUDIT.md` § 16). LR158 (*Matched but Not Better*, preprint) was added after a G0 recheck, and the closest-work table (§ 2) gained a row. LR124 (Lee & Verleysen 2009) was corrected and read for the co-ranking formulas (§ 6).

---


### 0.13 From v0.11 to v0.11.1: compute and saved artefacts (2026-11-30, before any pilot result)

The design is unchanged. Proposed:

* **Rented GPU as a way to run the v0.11 core** (§ 10.1; decision 7, option d). The kernel work is counted, and priced with dated quotes.
* **Tier W is a smoke test only** (§ 10.2). The 2026-11-26 text presented it as a descriptive tier of the study. With 5 datasets the H3 test has power 0.09 at 10 seeds, so it was the wrong cut. The W-against-core comparison (former § 7.6 item 5) is removed.
* **Artefacts saved at every stage** (§ 9), so a metric added later needs no new cloud run.
* **Two additions to the analysis** (§ 7.2, § 7.3): H1 without the random-projection arm, and sensitivity analyses for related and near-chance datasets.
* **Code:** the v0.11 arms, E6, metrics, the § 11 budget rule and a GPU backend are implemented (§ 9).

### 0.14 From v0.11.1 to v0.12: implementation review (2026-12-01, before any data)

The code was reviewed against this protocol, function by function (`14_implementation_review.md`). The design (factors, datasets, primary outcome, δ) is unchanged. Code defects were fixed. The rules below were missing or wrong; they were **proposed** on 2026-12-01 and validated by simulation on 2026-12-02 (§ 0.16).

| Id | Problem | v0.12 rule | § |
|---|---|---|---|
| D1 | ω² was not defined; with the residual as error term, a factor with more levels gains share from dataset noise | share of the variance within (dataset, seed); error term Dataset × term | 7.2 |
| D2 | H1 and H4 had no p-value for the Holm adjustment, and the bootstrap rule rejected true null hypotheses too often in simulation | H1: one-sided delete-one-dataset jackknife test; H4: F against Dataset × DR × R with Greenhouse–Geisser | 7.2, 7.4 |
| D3 | H3's 90 % interval did not agree with the Holm adjustment | one confirmatory test, mean Δ < +δ; the 90 % interval then labels the result | 7.3 |
| D4 | ties on validation were decided by row order | tied options are averaged; tied trials are chosen at random | 3, 7.3 |
| D5 | no rule for failed cells | rerun; complete case primary, chance-level imputation as sensitivity | 7.5 |
| D6 | the seed SD rested on 4 degrees of freedom | 8 pilot seeds; the rule uses the 80 % upper bound | 7.1, 11 |
| D7 | only the quantum side had a fixed first trial | RBF-SVM's first trial is γ = (π/4)²; the budget estimator conditions on fixed trials | 3, 11 |
| D8 | the GBT in the code differed from § 4.4 | § 4.4 follows the code: L2 penalty, early stopping inside the training subsample | 4.4 |
| D9 | the geometric difference depends strongly on its ridge | four ridges reported; 10⁻⁶·N stays primary | 6 |

Also corrected: the pilot used seeds 1–3, which are core seeds (now 101–108); § 11 gave 54 pilot tasks for a design with 18 (48 with 8 seeds).

### 0.15 From v0.12 to v0.13: NCA iteration cap (2026-12-02, before any pilot or core data)

NCA ran at scikit-learn's default of 50 iterations. NCA and FastICA were each fitted once with a high cap on the training subsample only, so no validation or test row informed the choice (240 fits on credit-card and the two hidden-manifold sets, seeds 201–210, R ∈ {2, 4, 8, 16}; 24 on Bioresponse, seeds 101–103; `15_dr_convergence.csv`).

* **NCA:** 51 of the 120 fits on the three sets needed more than 50 iterations, 6 more than 100 and none more than 125; on Bioresponse the largest need was 85. **`max_iter = 500`** (§ 4.4). **[decision]**, taken by the author; not yet independently reviewed.
* **FastICA:** unchanged at 1 000. 14 of 120 fits did not converge even at 10 000, all with R above the intrinsic dimension of a hidden-manifold set. They stay in the design and are flagged (`dr_converged`).
* **Order of events:** the preliminary study (R ∈ {2, 4, 8}, seeds 201–210, three core datasets) had been run and seen. Its NCA tasks are rerun with the new cap. Hypotheses, margin and thresholds are unchanged.

### 0.16 From v0.13 to v0.14: statistical validation of D1–D9 (2026-12-02, before any pilot or core data)

The rules were tested by simulation against acceptance criteria written down first, and checked against 28 methodological works (`16_statistical_validation.md`, `references/STATS/`, `qfront-bench/analysis/validation_results/`). The statuses below are the **author's**; they have not been independently reviewed.

| Rule | Status | What changed or what is known |
|---|---|---|
| D1 ω² | validated and adopted | none |
| D2 H1 | **changed**, adopted | related datasets are one unit; H1 is decided on logit(balanced accuracy). Known limit: with strongly unequal dataset noise the false-positive rate is about 0.09 at α = 0.05 |
| D2 H4 | validated and adopted | related datasets are one unit. The rank-change condition adds no protection in simulation |
| D3 H3 | **changed**, adopted | related datasets are one unit. Known limit: right-skewed gaps give 0.07–0.10 at α = 0.05 |
| Holm | adopted | with the merge, familywise error 0.03–0.04 |
| D4, D5, D7 | validated and adopted | none |
| D6 | kept as a decision | valid for normal noise only (coverage of the upper bound 0.80; 0.48–0.61 for heavy-tailed or skewed noise). The pilot reports a check of the tails |
| D8 | adopted | code matches § 4.4 |
| D9 | kept as a decision | descriptive; no source fixes the ridge |

* **Related datasets (software-defect family: jm1, kc1, kc2, pc1, pc3, pc4).** Treated as independent, they inflate false positives of H1 (0.106), H3 (up to 0.116), H4 (0.315) and the Holm family (0.232). Averaged into one unit, all four are at the nominal level. This turns the v0.11.1 sensitivity analysis into the primary analysis; the unmerged analysis becomes the sensitivity. Effective number of datasets: 21.
* **Power consequence:** H3 power is computed for 21 units (§ 7.1).
* **Acceptance rule:** a test passes if its false-positive rate is at most α + 2 Monte-Carlo SE; "liberal" up to 1.5 α **[decision; no source found for the bound]**.

### 0.17 Amendment of the LR051 replication (2026-12-03, after its first run, before any pilot or core result)

The pre-registered grid of 8 variants was run on 2026-12-02 and **did not pass**. All four classical targets and the QSVC-PCA target were met by the min-max variants; **QSVC on the LDA halves gave 50.0 % in all 8 variants** (target 64.6 %, SD 5.08): the raw LDA features span about −9 to 7 and the classifier predicted one class. LR051 does not state how reduced features enter the feature map.

* **Amendment (post hoc, logged) [decision], taken by the author:** the grid is crossed with the scaling of the reduced features before the quantum feature map: raw, min-max to [−1, 1], [0, 1] or [0, π], fitted where the reduction is fitted (32 variants). Targets and pass rule are unchanged; every variant is reported; the classical models always see the raw reduced features.
* **Disclosure:** before this amendment, an exploratory check on one preprocessing setting showed 61–62 % for [0, 1] and [0, π]. A pass after the amendment is therefore weaker evidence than a pass of the original grid, and is reported as such. The original failure is reported with it.

* **Result (2026-12-03): the amended replication passes, 12 of 32 variants.** They are the min-max variants (either ID setting, either fitting choice) with any of the three rescalings: QSVC-LDA 61.1–64.0 %, QSVC-PCA 50.0–51.1 %, all four classical targets met. No variant with raw features, and none with standard normalisation, passes (`qfront-bench/analysis/replication_lr051/verdict_v014.csv`).

### 0.18 From v0.14 to v0.15: confirmatory scope R ∈ {2, 4, 8} (2026-12-03, before any pilot or core data)

Taken by the **author**; not yet independently reviewed. At this point the preliminary study (R ∈ {2, 4, 8}, seeds 201–210, three core datasets) and a two-trial timing test at R = 16 had been run and seen; no pilot or core result existed.

* **Confirmatory scope [decision]:** H1, H3 and H4 are tested on **R ∈ {2, 4, 8}** (288 quantum and 72 classical cells per dataset and seed). Reason: compute. On the machine available (6 virtual CPUs, 11 GB), one full pilot task at R = 16 extrapolates to about 9 hours.
* **R = 16 is a later extension of the same tasks, and exploratory.** H1, H3 and H4 are not tested confirmatorily a second time when it is added.
* **What can no longer be claimed:** anything at R ≥ 16. H4 compares three target dimensions, and E1, E5 and E6 use at most 8 qubits.
* **Where it runs:** the pilot and the Phase I core run on the author's virtual private server, not on Toubkal (§ 10, § 11). Results record the git commit of the checkout.
* **Pilot:** the slice runs at R ∈ {2, 8} (§ 11). Every pilot rule is applied unchanged to that slice, and its time estimates are extrapolated to R ∈ {2, 4, 8}. The five DR arms outside the slice are timed on one Bioresponse seed at R = 8.
* **Seed-rule thresholds (§ 7.1), recomputed for the 21 effective datasets** of the family merge (§ 0.16): 10 seeds if the 80 % upper bound of the seed SD of Δ is at most **3.3** points (was 4), 20 up to **4.7** (was 5.5), otherwise 30. The rule itself (smallest n_core with power ≥ 0.8) is unchanged, and the change can only raise the seed count. Disclosure: in the preliminary study the same bound was about 0.3 point on each of its three datasets.
* **Code:** `qfront-run-local --stop-after-R 8` runs a task up to R = 8 without changing its configuration; `qfront-analyse --R 2 4 8` analyses the scope, and any other set of R is labelled exploratory (`analysis.confirmatory_R` in `configs/phase1.yaml`). Each R draws its randomness from (seed, R, dataset, DR), so adding R = 16 later does not change earlier results (tested).
* **Rules re-simulated with three R levels** (2026-12-03, on the VPS, 4 000 replicates, criteria of § 0.16, before any pilot or core result; data in `qfront-bench/analysis/validation_results/R3/`). With the family merged, H1 (0.048 at α = 0.05, 0.018 at 0.0167), H4 with Greenhouse–Geisser (0.020, 0.004) and Holm (0.036) pass. H4's full rule: no rejection rate above 0.005 under a null; power 0.99–1.00 at a true DR × R SD of 1 point, 0.22–0.26 at 0.5 point (0.28–0.33 with four levels). **H1 keeps two known limits:** very unequal dataset noise (0.077 at 0.05, 0.035 at 0.0167; logit scale 0.079, 0.035) and a Dataset × Encoding noise three times larger (0.062, liberal; 0.027 at 0.0167, above the 0.025 bound). The second also failed with four levels (0.066, 0.026) and was left out of the limits listed in § 0.16. H1 with equal effects (0.023) and t₃ interactions (0.057, 0.021) is liberal but acceptable. D6 is unchanged: its 80 % bound covers only for normal noise (0.80; t₃ 0.48, skewed 0.61).

### 0.19 From v0.15 to v0.16: pilot values and where the core runs (2026-12-04, after the pilot, before any core result)

Taken by the **author**; not yet independently reviewed. The pilot (§ 11; 48 tasks, seeds 101–108, no failed cells) had been run and seen; no core result existed. Report: `qfront-bench/analysis/pilot_v015/pilot_report.md`.

* **Seeds (§ 7.1):** seed SD of Δ 0.49 point, 80 % upper bound 0.59: **n_core = 10**.
* **Trials (§ 11 rule):** going from 20 to 40 trials gained more than δ/4 = 0.25 point for the projected kernel with E5 (0.44) and E6 (0.41): **T = 40 for every model**.
* **Ranges (§ 11 rule):** C or γ of the projected kernel lay at an edge in more than 10 % of cells in six (encoding, model, parameter) combinations, mostly at the upper end. The upper ends are raised by one decade: **C to 10⁴** (every SVM) and **γ of the projected kernel to 10²**. The factor of ten is a **[decision]**; the rule does not fix it. The pilot did not tune at R = 4.
* **Where it runs (replaces § 0.18 on this point):** the Phase I core runs on the **Toubkal HPC**, one CPU per task. The pilot ran on the author's VPS; its timings do not transfer exactly. Confirmatory scope (R ∈ {2, 4, 8}), seeds and tests are unchanged; R = 16 stays a later, exploratory extension.

## 1. Research question and hypotheses

**RQ.** In a classical-to-quantum classification pipeline, how much of the variance in downstream performance comes from:

* the **DR method**;
* the **target dimension R**;
* the **encoding**;
* the **quantum model**;
* and their interactions?

And does the quantum stage add anything over strong classical models trained on the **same reduced features**?

| # | Hypothesis (from `REVIEW_MATRIX.md` § B.4) | Operational form, fixed in advance | Test |
|---|---|---|---|
| **H1** | The DR method explains more variance than the encoding | ω²(DR) − ω²(Enc) > 0 in the quantum block, by the one-sided jackknife test over datasets, Holm-adjusted (v0.12) | § 7.2 |
| **H3** | The quantum stage adds nothing over a strong classical model on the same features | the pooled mean gap Δ̄ = Q − C\* is below +δ by a one-sided test, Holm-adjusted; the 90 % CI then says whether the two are equivalent or the classical model is better (v0.12) | § 7.3 |
| **H4** | The best DR family changes with R | ω²(DR × R) ≥ 0.01 **[decision]**, **and** the top-ranked DR arm differs between at least two R levels on ≥ 2 datasets | § 7.4 |

Phase II (§ 4.7) adds **H7**, confirmatory: the quantum–classical gap on the simulated encodings does not increase with noise. **H8**, secondary: readout bit-flip costs the most accuracy of the four noise channels.

H2 (encoding effect size), H5 (trainability, C3) and H6 (surrogates) are measured as secondary outcomes (§ 6). They are not used to decide whether C1 succeeded.

**Why H3 is tested against a margin.** "Adds nothing" cannot be shown by a non-significant difference. It needs a test that the gain is smaller than a margin δ stated before any data are seen (§ 7.3). **[decision]**

**What each outcome would mean.**

* H1 supported: the DR choice is the first-order design variable, and published pipelines that fix PCA are under-specified.
* H1 not supported: the encoding matters as much or more, and DR choice is secondary.
* H3 supported: on these data, the quantum stage is a costly classical kernel. This is the outcome the literature predicts, and it is publishable.
* H3 not supported (a gain that survives the audit): a counter-example that is reported prominently and examined in detail.

---

## 2. What this study must do that the closest work did not

| Closest work | What it did | What C1 adds |
|---|---|---|
| Shinde & Nurminen 2025 (LR146; IEEE QCE25) | PCA / truncated SVD / AE / t-SNE × reduction level (QNN 16→8 qubits, QSVC 8→4) × angle / amplitude / IQP × ansätze × QNN/QSVC, PennyLane, noiseless. **Synthetic data only**, ≤ 16 features; one 80/20 split with a fixed random state; optimiser settings fixed, no tuning; the only classical model is a 1-D CNN on the full features | realistic data (§ 5); seeds and tuning; tuned RBF-SVM / GBT on the identical reduced features; surrogates; DR methods that can transform test data; variance decomposition |
| Hassan, Zhao & Metawei 2026 (LR147; preprint) | MiniLM sentence embeddings → PCA (3 … 384 dims) / LDA, NCA (**R = 5 only**) → 5-qubit angle-encoded VQC; TREC. Showed that fitting DR on all data inflates accuracy by 4.6–7.8 points. No seeds reported; the classical comparator is an MLP on the full 384-d features | all four axes crossed; matched classical models on the same reduced features, which the authors themselves call for |
| Odagiu et al. 2025 (LR150; *QMI*, Q1) | 11 DR arms (PCA, ICA, LLE, spectral embedding, NMF, RBM, 5 autoencoders) → R = 16 → one QSVM with one feature map; LHC data with 67 features; only C tuned; no classical model on the reduced features | R, encoding and model varied; matched classical models; seeds over splits, not only test subsets |
| Hashmi et al. 2026 (LR122) | leakage-controlled QSVM vs RBF-SVM; train-only standardisation; MD5 duplicate audit; PCA-4/8; 3 seeds; matched *training-set* budgets (250 / 500 / 1 000); RBF-SVM left at scikit-learn defaults; seed-level paired tests with the direction chosen after the gaps were seen | adopts its leakage control as the rigour floor; adds tuned baselines, a pre-registered test, and DR method, R and encoding as factors |
| Schnabel & Roth 2025 (LR133; *QMI*, Q1) | large QKM benchmark; PCA as a dimensionality generator; functional-ANOVA importance of **QKM hyperparameters** (C, bandwidth, qubits, layers, outer kernel) for the CV score; entanglement-free circuits do as well or better | importance decomposed over **pipeline design factors**, including the classical DR family and R, with matched classical models on the same features |
| Siraj B, Habib & S 2026 (LR158; arXiv 2611.05442, preprint; read in full 2026-11-26) | a 4-qubit ZZ-map QSVM (tuned bandwidth) and a VQC against five tuned classical models, all on the **same four PCA components** fitted within folds; six clinical datasets; 5 seeds × 5-fold CV; paired corrected t-tests and Holm-adjusted TOST on AUROC (only the ±0.05 margin fixed before results); product-state ablation; shots and depolarising noise. DR, encoding and R are fixed or secondary | DR, R and encoding as crossed factors; one margin and every test fixed before data; 26 datasets; variance decomposition |
| Gillani et al. 2026 (LR148; preprint) | four intrusion-detection datasets; same-budget view (every model on the identical PCA-8 input); attribution audit with parameter-matched classical controls, a random-feature kernel (a Nyström / RBF-sampler approximation of an RBF kernel, i.e. an approximated classical baseline rather than an encoding-derived surrogate) and a regularisation sweep; BH-FDR. Two narrow quantum effects survive FDR (QSVM > its random-feature kernel on AUPRC/ROC-AUC; one 4-qubit hybrid at 1 % FPR on NSL-KDD). DR is fixed | the audit is run in every cell where a gain appears, with DR, R and encoding as factors |

The table rests on the full methods sections (read 2026-11-17; `references/QUALITY_AUDIT.md` § 14).

---

## 3. Pipeline, splits and leakage control

For each (dataset, seed):

```
raw data ──► duplicate audit ──► stratified split:  TRAIN 60 % │ VALIDATION 20 % │ TEST 20 %   [decision]
TRAIN ──► stratified subsample of N_train rows (shared by every model in this seed)
   ┌──────────── fitted on the N_train subsample ONLY ─────────────────────────────┐
   │ impute (median) → one-hot → standardise numeric only → DR to R dims          │
   │ (NCA uses training labels only)                                                │
   │ → min-max to [−1, 1] (fitted here) → × s inside the encoding (§ 4.2)          │
   └────────────────────────────────────────────────────────────────────────────────┘
   apply the fitted transform to VALIDATION and TEST (no refit)
   ──► encoding + quantum model    |    classical models on the SAME reduced matrix
tuning: each model's T trials are fit on TRAIN-subsample, scored on VALIDATION
final:  the validation-best setting is scored once on TEST
```

Rules (leakage control after Hashmi et al. 2026, LR122; other sources as stated):

1. **Imputation, scaling and DR are fitted on training data only**, as one `sklearn.pipeline.Pipeline`.
   * Hassan et al. 2026 (LR147) measured what happens otherwise: fitting DR on all the data inflated accuracy by 4.6 (LDA) to 7.8 (NCA) points.
   * This is also why t-SNE is kept out of the core. It is non-parametric: it builds no map f(x) from the data space to the embedding. New points can only be placed by a nearest-neighbour heuristic (Kobak & Berens 2019, LR028, "Positioning new points"), which assumes every new point has close neighbours in the reference set. openTSNE's `transform` is used in S4 instead.
2. **Duplicates never cross partitions** (after LR122). Rows with identical features form a group, and a whole group goes to one partition; no row is deleted, and groups whose copies disagree on the label stay in as label noise. The number of duplicate rows and of conflicting-label groups is recorded with every result. **[decision, confirmed 2026-11-19]**: deleting duplicates would have removed 7–48 % of the rows of 10 of the 22 OpenML-CC18 tasks (PhishingWebsites 48 %, kc1 44 %, kc2 29 %).
3. **Scaling is fixed in two places.** Before DR: numeric features are standardised; one-hot columns are left as 0/1. After DR: min-max to [−1, 1] fitted on the training subsample, so that angle encodings see a bounded range, as in LR130 ([−π/2, π/2]) and LR133 (tuned range width); validation and test values outside [−1, 1] are kept, not clipped, and their share is logged. **No PCA pre-reduction** precedes any DR arm: Huang et al. 2022 (LR009) found UMAP not robust to the number of PCs used as pre-processing.
   * **Why:** standardisation before PCA is the usual choice in the closest QML benchmarks (LR120, LR122). Gillani et al. 2026 (LR148, § 4.2) showed the problem with mixed data: standard-scaling sparse one-hot columns let them dominate, so 8 principal components kept only ~27 % of variance on NSL-KDD against 84.1 % with min-max scaling. Leaving one-hot columns unscaled avoids that while keeping numeric features standardised. Both alternatives, standardise-all and min-max-all, are sensitivity analyses in S1 (§ 4.5). **[decision]**
4. **One validation split, not inner k-fold CV.** **[decision]**
   * The DR is fitted on the training part, so k-fold tuning would refit the DR and rebuild every quantum kernel k times per trial.
   * A single validation split, identical for every model, keeps the comparison matched at 1/k of the cost.
   * Seeds (§ 7.1) supply the replication that k-fold would have added.
5. **Identical reduced features.** Every model in a (dataset, seed, DR, R) cell receives the *same* fitted reduced matrix, cached and hashed (SHA-256) so equality can be checked.
6. **Matched tuning budgets.**
   * Each model gets the same number of hyper-parameter trials, T = 20 **[pilot]**, drawn by the same random-search procedure over the space in § 4.4. Bowles et al. 2024 (LR130) show that a wide enough search lets baselines match the state of the art, so unequal tuning would bias the comparison.
   * The feature-scale (bandwidth) parameter s is tuned exactly as the RBF γ is, because untuned bandwidth is the main confound in quantum-kernel comparisons (Flórez-Ablan, Roth & Schnabel 2025, LR120; Schnabel & Roth 2025, LR133).
   * This is stricter than LR122, whose RBF-SVM ran at scikit-learn defaults (C = 1, γ = "scale") and still won.
   * **Fixed first trial on both sides (v0.12, D7):** the first quantum trial is s = π/4 (§ 4.4), and the first RBF-SVM trial is the matching γ = (π/4)². **[decision]**
   * **Tied trials (v0.12, D4):** among trials with the same best validation score, one is chosen at random, with a generator of its own. The random streams of all draws depend on the seed, R, **dataset**, DR arm, encoding and model, so no two datasets try the same settings.
   * LR130 and LR133 tuned by 5-fold CV. C1 uses one validation split instead (rule 4); that departure is declared.
7. **Training-set size (decision 26).** Kernel methods cost O(N²) kernel entries, so training uses a stratified subsample of N_train = min(1 000, available) rows, fixed per seed and shared by every model *and by the DR fit*. N_train ∈ {250, 500} is a learning-curve block on the primary datasets only.
   * The levels follow LR122 (250, 500, 1 000).
   * Fitting DR on the full training partition is a sensitivity analysis in S1 (Odagiu et al. 2025, LR150, fitted DR on far more data than the classifier saw).
8. **Class imbalance.** Every classifier uses balanced class weights (`class_weight = "balanced"` or the equivalent sample weights for GBT). No resampling (SMOTE etc.). **[decision]**
9. **The test set is scored once** per final model. No selection of any kind uses it.

---

## 4. Design

### 4.1 Core balanced block (the variance decomposition uses this block only)

**Why balanced.** In a complete, balanced factorial, the ANOVA sums of squares are orthogonal, so the split of variance between factors is unique. Once cells are selected (e.g. "keep the 4 best DR arms") or missing, the split depends on the order in which terms enter the model, and the selected factor's share is inflated. The staged design in `REVIEW_MATRIX.md` § B.1 selected winners between stages, so it cannot support H1. **[decision]**

| Factor | Levels | Count | Notes |
|---|---|---:|---|
| **DR** | PCA · kernel PCA (RBF) · FastICA · NCA (supervised) · UMAP (umap-learn `transform` for new points; the UMAP paper, LR019, lists out-of-sample embedding only as a potential development) · autoencoder · **random projection** (v0.11) · **mutual-information feature selection** (v0.11) | 8 | One arm per family: linear-variance, kernel, independent components, supervised, graph/manifold, learned, random (the null reduction), selection of original columns. Anchors: Cunningham & Ghahramani 2015, LR005 (PCA); Alomari & Kumar 2023, LR140 (FastICA, the arm that replaced PCA in their QSVC pipeline); Hassan 2026, LR147 (NCA); Goldberger et al. 2004, LR149 (NCA); McInnes 2018, LR019 (UMAP); Bengio 2013, LR018 (AE); Halko et al. 2011, LR017 (random projection); LR142, LR145 and LR053 (feature selection in QML pipelines) |
| **R** | 2 · 4 · 8 · 16 | 4 | Powers of two, so the padded amplitude state (§ 4.2) has exactly 2R amplitudes. Truncated at 16 for exact simulation (§ 4.6). R must be < D for every dataset (§ 5) |
| **Encoding** | E1 · E2 · E2′ · E3 · E5 · **E6** (defined in § 4.2) | 6 | E2 (plain, as published) and E2′ (entangled) both kept (decision 23); E6 added in v0.11 for a depth contrast |
| **Quantum model** | FQK-SVM (fidelity kernel) · PQK-SVM (projected kernel) | 2 | Kernel methods only: a convex fit, so no optimiser variance enters the decomposition. VQC moves to the C3 block (S5). PQK: Huang et al. 2021, LR036 |

Size: 8 × 4 × 6 × 2 = **384 quantum cells** per (dataset, seed); v0.10 had 240. The confirmatory scope (v0.15, § 0.18) is R ∈ {2, 4, 8}: **288 quantum** and 72 classical cells.

**The two v0.11 DR arms** (not tuned, like every arm; § 4.4):

* **Random projection**: a Gaussian matrix with N(0, 1/R) entries, drawn once per seed and applied to the standardised features.
  * Its distance-preservation guarantee is the Johnson–Lindenstrauss argument behind the randomized range finder (LR017).
  * It is the **null** reduction: an arm that does not beat it has learned nothing useful for the task, and H1's DR share is then a dimension effect.
* **Mutual-information feature selection**: the R preprocessed columns with the largest estimated mutual information with the label, fitted on the training subsample.
  * scikit-learn `mutual_info_classif` defaults (3 neighbours), with the seed as `random_state` **[decision]**.
  * It keeps original, interpretable columns, as in the tree- and ANOVA-based selection of LR142 and LR145 and the learned sparse selection of LR053.
  * It is the only arm that selects rather than projects.

**Classical comparators, on the same reduced features** (crossed with DR × R; they have no encoding):

* **C0** linear SVM, as a floor;
* **C1** RBF-SVM (γ and C tuned);
* **C2** gradient-boosted trees.

That is 3 × 32 = **96 cells** per (dataset, seed).

### 4.2 Encoding definitions **[decision]**

Notation:

* x ∈ [−1, 1]ᴿ is the reduced feature vector after the train-fitted min-max step (§ 3);
* s > 0 is the feature-scale (bandwidth) parameter, tuned per § 4.4. It rescales the **input** before the circuit, as in LR120 (x̃ = c·x) and LR151 (arXiv 2608.29422) (eq. 3);
* the gate conventions are RY(θ) = exp(−iθY/2), RZ(θ) = exp(−iθZ/2), RZZ(θ) = exp(−iθZ⊗Z/2), and P(φ) = diag(1, e^{iφ}).

| Code | State or circuit | Qubits | Source | Entangling? |
|---|---|---:|---|---|
| **E1** angle | ⊗ᵢ RY(2s·xᵢ)\|0⟩ = ⊗ᵢ [cos(s·xᵢ)\|0⟩ + sin(s·xᵢ)\|1⟩] | R | Schuld & Killoran 2019 (LR033); range as in LR130, whose rotation angles lie in [−π/2, π/2]: here 2s·x, so s = π/4 | no: product state |
| **E2** dense-angle | qubit j: cos(s·x₂ⱼ)\|0⟩ + e^{2i·s·x₂ⱼ₊₁} sin(s·x₂ⱼ)\|1⟩, i.e. P(2s·x₂ⱼ₊₁)·RY(2s·x₂ⱼ)\|0⟩ | R/2 | LaRose & Coyle 2020 (LR049), Definition 2; s = π reproduces their form | no: product state |
| **E2′** dense-angle, entangled (option b) | E2 layer → ring of CNOTs (j → j+1 mod n; omitted when n = 1) → E2 layer again (same x) | R/2 | protocol construction from LR049 plus a re-uploading layer **[decision]** | yes (for n ≥ 2) |
| **E3** amplitude, padded | \|ψ⟩ ∝ (s·x₁, …, s·x_R, κ, …, κ), a 2R-vector with R copies of κ = 1/2ⁿ, normalised | log₂R + 1 | LR130 (pads with the constant 1/2ⁿ). The padding makes s meaningful: it sets the ratio of data to constant | n/a (state preparation) |
| **E5** IQP / ZZ | L = 2 repetitions of [H⊗ⁿ, then D(s·x)] with D(y) = exp(−i[Σᵢ yᵢZᵢ + Σ₍ᵢ,ⱼ₎∈E (π − yᵢ)(π − yⱼ) ZᵢZⱼ]); E = linear chain; gates RZ(2yᵢ) and RZZ(2(π − yᵢ)(π − yⱼ)) | R | Havlíček et al. 2019 (LR034): φᵢ = xᵢ, φᵢⱼ = (π − xᵢ)(π − xⱼ), two layers; same as Qiskit `ZZFeatureMap` (reps = 2, linear); matches LR151 (arXiv 2608.29422) eq. 1–4 | yes |
| **E6** angle re-uploading (v0.11) | L = 3 repetitions of [⊗ᵢ RY(2s·xᵢ), then a ring of CNOTs (i → i+1 mod R; omitted when R = 1)] applied to \|0⟩ⁿ, the same x in every layer | R | data re-uploading, Pérez-Salinas et al. 2020 (LR035); repeating the encoding widens the frequency spectrum the model can reach (Schuld et al. 2021, LR038). L = 3 **[decision]**: one more layer than E2′ and E5, so depth varies across the factor. With L = 1 and no CNOTs it is E1 | yes |

Notes:

* **The ZZ phase convention is fixed** as the shifted Qiskit form above. LR151 (arXiv 2608.29422) (Props. 1–2) proves that this shift alone makes the small-bandwidth kernel anisotropic, while the unshifted product yᵢyⱼ gives an isotropic Gaussian. The convention is recorded in every results row.
* **Models built on each encoding:**
  * **FQK** k(x, x′) = \|⟨ψ(x)\|ψ(x′)⟩\|² (LR036, "quantum kernel").
  * **PQK** k(x, x′) = exp(−γ Σ_q ‖ρ_q(x) − ρ_q(x′)‖²_F), with ρ_q the one-qubit reduced density matrix (LR036, eq. for k^PQ; checked against the full text). γ is tuned.
* **Qubit counts at R = 2:** E1, E5 and E6 use 2 qubits, E3 uses 2, E2 and E2′ use 1. A single qubit has nothing to trace out, so its PQK is a function of the same state as its FQK. These cells are kept for balance and flagged.

### 4.3 What is classical by construction, and the surrogates

**Classical by construction (closed forms).** Every kernel in the core can be simulated at ≤ 16 qubits; "classical by construction" here means a closed form whose cost is **polynomial in R**, so it stays classical at any size. E2′, E5 and E6 have no such form in general.

* **E1, E2 (product states).** The fidelity kernel is a product of single-qubit overlaps, and each ρ_q depends on one or two features. Both FQK and PQK cost O(R) per pair. In the language of Shin, Sweke & Jeong 2026 (LR123), every embedding quantum kernel is an "entangled tensor kernel"; with no entanglement it reduces to an ordinary product kernel.
* **E3 (padded amplitude).** The state *is* the normalised 2R-vector, so it can be written down classically in O(R).
  * FQK = (s²·x·x′ + Rκ²)² / ((s²‖x‖² + Rκ²)(s²‖x′‖² + Rκ²)).
  * Each ρ_q is a partial trace of a 2R-vector, which costs O(R) per qubit.
  * So **both E3 kernels are classical** at any R used here.
* **Handling.** Each of these kernels is simulated **once per (dataset, seed)** and compared with the closed form; the two must agree to within 1e-8. The closed form is then used for all tuning trials. The identity check is a reported result, because published pipelines use exactly these encodings.

**Kernels that need simulation: E5, E2′ and E6.** (At R = 2, E2′ is a single qubit and is classical trivially; those cells are flagged.) Their classical comparators, all with the same tuning budget:

1. **Tuned RBF-SVM** on the same features (C1, already in the core). LR120 shows that bandwidth-tuned fidelity kernels approach RBF kernels.
2. **Degree-2 polynomial kernel**, the second-order Taylor truncation of the RBF that LR120 uses as the comparator for PQKs in the small-bandwidth regime.
3. **Circuit-derived Gaussian "twin"**, k_twin(x, x′) = exp(−s²·uᵀGu) with u = x − x′.
   * G is the real part of the quantum geometric tensor of the encoding at x = 0: G = Re[Jᴴ(I − \|ψ₀⟩⟨ψ₀\|)J], where J is the Jacobian of \|φ(s·x)⟩ with respect to s·x at the origin.
   * LR151 (arXiv 2608.29422), Prop. 3, proves that 1 − K = s²·Δwᴴ(I − \|ψ₀⟩⟨ψ₀\|)Δw + O(s³) for any depth L, which is this quadratic form. For L = 1 it reduces to the closed form M = I + π²Q (Q the signless Laplacian of the entanglement graph; Prop. 1). E5 has L = 2, so G is computed numerically, once per (R, graph).
   * Scope note: that paper's evidence is regression on two spectroscopy datasets; using the twin for classification is an extension tested here. Its proof covers diagonal-phase (ZZ-type) maps. For E2′ and E6 the same first-order Taylor argument (the encoded state is smooth in s·x, with a fixed state at x = 0) gives the same quadratic form; that is a protocol extension, **[decision]**, checked numerically in the pilot.
4. **Bandwidth regime.** Each tuned quantum kernel is placed in the small, intermediate or large regime of LR120. The method is to compare its Var_D[K] and largest eigenvalue η_max with the RBF and polynomial kernels at the same s.

**Not used for the kernel cells, and why.**

* *RFF on the encoding spectrum* (Sweke et al. 2025, LR121). Its necessary-and-sufficient conditions are proved for variational PQC models in regression. Standard RFF also approximates shift-invariant kernels (Bochner's theorem), and the shifted ZZ kernel is not shift-invariant: its phase difference contains a term s²·h(x, x′) that depends on x and x′ separately, not only on u = x − x′ (LR151, arXiv 2608.29422, eqs. 8–10).
* *MPS dequantization* (Shin et al. 2024, LR116). It is developed for variational models; for kernels the paper only "hints at a possible way".
* Both belong to the VQC block S5, where their theory applies.
* *A random-feature (Nyström / RBF-sampler) kernel*, used by Gillani et al. (LR148), approximates a classical RBF. Beating it is weaker evidence than beating the exact tuned RBF-SVM that C1 already includes.

**Decision 23: both E2 and E2′ are in the core.** Three of the six encodings (E1, E2, E3) are classical by construction and three (E2′, E5, E6) entangle. The encoding factor therefore spans what the field uses and what could carry a quantum signal. § 7.2 also reports the decomposition restricted to the simulated encodings E2′, E5 and E6.

### 4.4 Hyper-parameter spaces (declared now, frozen at v1.0)

| Model | Tuned (T trials, random search) | Fixed |
|---|---|---|
| FQK-SVM (all encodings) | s on a log grid that includes π/4 (LR130's default angle range, § 4.2) and reaches down to the small-bandwidth regime of LR120 **[pilot range]**; C ∈ 10^[−2, 3] | encoding per § 4.2 |
| PQK-SVM (all encodings) | s; γ; C | 1-RDMs of all qubits |
| C0 linear SVM | C | — |
| C1 RBF-SVM | γ, C (log grids of the same size as s, C) | — |
| C2 GBT | learning rate, depth, n_estimators, L2 penalty (v0.12, D8) | `HistGradientBoostingClassifier`; early stopping on an internal 10 % of the training subsample, so that the validation split is used only for selection (v0.12, D8) **[decision]** |
| Degree-2 polynomial kernel SVM | scale, C | degree 2 (LR120) |
| Gaussian twin SVM | C (s is inherited from the tuned quantum kernel it shadows; G is fixed by the circuit) | G from § 4.3 |
| DR arms | **not tuned**: fixed in `experiments/c1/config/dr_arms.yaml`, every value sourced (kernel-PCA γ by the median heuristic; UMAP n_neighbors = 15, min_dist = 0.1; NCA with at most 500 iterations (v0.13) and FastICA with at most 1 000; the autoencoder as in § 4.4.1; random projection and feature selection as in § 4.1) | tuning DR would add a fifth factor; DR sensitivity is block S2 |

#### 4.4.1 Autoencoder settings (fixed 2026-11-18 from the reference papers)

| Setting | Value | Source |
|---|---|---|
| Type | deterministic ("vanilla") undercomplete autoencoder, reconstruction loss only | Odagiu et al. 2025 (LR150, App. B1), the vanilla AE in front of a QSVM; Kölle et al. 2023 (LR141). Not variational or classifier-augmented: NCA is already the supervised arm, and LR150's Sinkclass AE adds a supervised loss |
| Encoder widths | halving rule D → ⌊D/2⌋ → ⌊D/4⌋ → … until the next width would be ≤ R; last layer = R. E.g. 784 → 392 → 196 → 98 → 49 → 24 → 12 → 6 → 3 → 2; 256 → 128 → 64 → 32 → 16; 20 → 16 | LR141 § 4.1.1 ("each layer halves the dimension of the preceding layer"; LR141 stops at the number of classes, C1 at R **[decision]**) |
| Decoder | mirror of the encoder | LR141 § 4.1.2; LR150 App. B1 |
| Activations | ReLU on hidden layers; linear latent and output layers | ReLU: LR141 § 4.1.1; LR146 (linear activations reduce an AE to PCA). Linear latent and output **[decision]**: inputs are standardised, whereas LR141's sigmoid assumed inputs in [0, 1], and the min-max step follows the latent layer |
| Loss | mean squared reconstruction error | LR150 eq. B1; LR141; LR146 |
| Optimiser, learning rate, batch | Adam, 1e-3, 128 | Adam: LR141 § 5.3.1. lr and batch: LR150 (vanilla 0.0012 / 128; Sinkclass 0.001 / 128), both inside LR141's grid |
| Epochs, stopping | at most 500 epochs (LR141 § 5.3.1); early stopping with patience 10 (LR150 App. B3) on an internal 10 % hold-out of the training subsample | hold-out **[decision]**: the C1 validation partition is reserved for model tuning and must not enter the DR fit |
| Known limitation | LR150 § 3: autoencoders "require a large amount of data for training"; at N_train = 1 000 the AE is data-poor | measured by S1 (DR fitted on the full training partition) |
| Sensitivity (S2) | LR150-style gradual taper instead of halving; learning rate 1e-2 and 1e-4 | — |

### 4.5 Secondary blocks (reported, but not part of the decomposition)

| Block | Contents | Purpose / anchor |
|---|---|---|
| **S1 Reference arms and sensitivity** | no reduction (classical models on the full D features); full-dimensional MPS loading for Fashion-MNIST using the public PennyLane low-depth loading circuits of Kiwit et al. 2025 (LR131), following Dilip et al. 2022 (LR069); min-max instead of standardisation before DR; DR fitted on the full training partition | what the DR step buys; the "no classical DR" quantum alternative; how much two silent choices matter |
| **S2 Cost-control and DR sensitivity** | randomized PCA (Halko et al. 2011); truncated SVD; UMAP n_neighbors ∈ {5, 50}; kernel-PCA γ × {0.1, 10} | randomized PCA and truncated SVD are expected to match PCA (tested as equivalence); they are the cheap baseline any quantum-native DR must beat |
| **S3 LDA** | LDA at R ≤ C − 1 only | LDA gives at most C − 1 components, so it **cannot be crossed with R** on binary tasks. Kept because it is the arm Mancilla & Pere (LR051) found decisive |
| **S4 Exploratory DR** | openTSNE with `transform`; MPS / tensor-network truncation; quantum-native DR (qPCA / QAE / VQSVD) | G-NL and the quantum-native question; out of the core because they are unstable or not comparable at equal R |
| **S5 C3 trainability and VQC dequantization** | VQC on DR × R × {E1, E5}, with gradient variance, effective rank and DQFIM; optional R × re-uploading depth L at a fixed budget R·L (Poppel et al. 2026, LR096, preprint); RFF dequantization (LR121) and MPS dequantization (LR116), whose theory covers variational models | feeds C3; VQC training noise kept out of the core decomposition |
| **S6 Configuration search** | the staged search of `REVIEW_MATRIX.md` § B.1, run *after* the core, choosing configurations for C5 | finds the best configuration; its numbers are never mixed into the § 7 statistics |
| **S7 Shots and noise** | replaced by **Phase II** (§ 4.7): finite shots, noise channels and device-calibrated fake backends on a pre-registered slice | C5; the core is exact statevector (no shot noise), a stated scope decision |

### 4.6 Why R stops at 16 in the core

* E1 and E5 use R qubits. R = 32 or 64 would mean 32–64-qubit statevectors, which cannot be simulated exactly at this scale.
* Simulating them with tensor networks would change the error model between R levels, so R would be confounded with the simulator.
* **R ∈ {32, 64} therefore runs in a separate block:** the classical comparators, the product-state closed forms (E1, E2) and padded amplitude encoding E3 (6–7 qubits). It uses only datasets with D ≥ 128 and is analysed descriptively for H4 and for the question "does the gap shrink as R grows" (Schnabel & Roth 2025, LR133).

---

### 4.7 Phase II: noisy simulation (after the noiseless core)

The study runs in two phases. **Phase I** is everything above: exact, noiseless statevector simulation. **Phase II** then repeats a pre-registered slice of the design on noisy simulators, adding one source of error at a time to the noiseless baseline, so that each source's effect is measured on its own. Phase II replaces block S7. Hardware runs (C5) come after Phase II and are not part of this protocol.

**Slice.** Phase II covers:
* the 5 primary datasets and seeds 1–10;
* the 6 DR arms of v0.10 and R ∈ {2, 4, 8}. Random projection and feature selection are not repeated under noise **[decision, v0.11]**;
* the two simulated encodings E2′ and E5. E6 is not repeated under noise **[decision, v0.11]**: it is the deepest circuit, and Phase II's hypotheses do not concern depth;
* both kernels (FQK and PQK);
* the classical comparators C0–C2, unchanged and noise-free, so that Δ measures what noise costs the quantum side.

E1, E2 and E3 are left out: under local (single-qubit) noise a product state stays a product state, so those kernels remain classical by construction.

**Why at most 8 qubits.** Noisy simulation tracks a 2ⁿ × 2ⁿ density matrix instead of a 2ⁿ vector. Gillani et al. (LR148) capped noisy runs at 12 qubits for this reason. With about 5 000 states per kernel (training, validation and test), 8 qubits is the largest size that keeps every state in memory (4⁸ = 65 536 entries per state) **[decision]**. That restricts E5 to R ≤ 8 and E2′ to R ≤ 16 (8 qubits), and the slice uses R ≤ 8 for both. Low-rank density-matrix simulation (Chen et al. 2021, LR065) is the route to larger noisy circuits; it is kept as an extension.

**Noisy kernel.** With noisy states ρ̃(x), the fidelity kernel is k̃(x, x′) = Tr[ρ̃(x) ρ̃(x′)], the quantity a SWAP test estimates. This is the noisy-kernel model of Wang et al. 2021 (LR110). The PQK uses the 1-RDMs of ρ̃(x). Each state is simulated once, so the cost stays linear in the number of points.

**Three noise axes, each applied alone to the noiseless baseline:**

| Axis | Levels | Source |
|---|---|---|
| **N1 Finite shots** (exact states) | m ∈ {100, 1 000, 10 000} shots per kernel entry. Each entry is sampled as a SWAP-test outcome: acceptance probability (1 + k)/2, estimate k̂ = 2·(accepts/m) − 1 | LR110 simulated shot counts printed as m ∈ {10, 100, 500, 100} (the last value is evidently a typo); LR117 shows the shot cost is what makes concentration fatal. 10 000 extends the range **[decision]** |
| **N2 Noise channels** (m = 1 000) | depolarizing, amplitude damping, phase damping (dephasing), and readout bit-flip; each at p ∈ {0.001, 0.01, 0.05}, applied to every qubit after every gate layer (layerwise, as in LR117 eq. 28 and LR110's per-layer rate) | channel definitions: LaRose & Coyle 2020 (LR049, Def. 6 and its special cases; measurement noise, Def. 17). The four channels and p ∈ {0.01, 0.05}: Gillani et al. 2026 (LR148). p = 0.001 added as a near-term-hardware level **[decision]** |
| **N3 Device-calibrated** (m = 1 000) | IBM fake backends FakeLagosV2, FakeNairobiV2 and FakePerth, each with its calibrated T1, T2, gate and readout errors; circuits transpiled to the 7-qubit coupling map at a fixed optimisation level, with SWAP counts reported | Cirillo et al. 2026 (LR135) used these three backends. Being 7-qubit devices, they allow E5 at R ≤ 4 and E2′ at R ≤ 8 |

**Handling indefinite kernels.** Noise and finite shots can make the kernel matrix indefinite (LR110). Negative eigenvalues of the training Gram matrix are clipped to zero before the SVM fit **[decision]**; LR110 treats such spectral corrections. The negative-eigenvalue mass before clipping is reported.

**Phase II outcomes (in addition to § 6):**
* balanced accuracy and Δ_sim as functions of m, of p per channel, and per backend;
* Var_D[K] against Thanasilp et al.'s noise-induced concentration bound (LR117, Thm. 3): the fidelity kernel concentrates toward 1/2ⁿ, and the PQK toward 1, as noise and depth grow;
* the negative-eigenvalue mass of the noisy Gram matrix;
* logical and transpiled depth, two-qubit gate count and SWAP count (N3).

**Phase II hypotheses:**
* **H7 (confirmatory):** Δ_sim does not increase with noise. Concretely, the slope of Δ_sim on log p (per channel) is ≤ 0, and Δ_sim at m = 100 is ≤ Δ_sim at m = 10 000. Tested with a one-sided mixed-model contrast at α = 0.05. H7 is the only confirmatory test of Phase II, so it forms its own family, separate from Phase I's Holm family (§ 7.5). The prediction follows LR110 (Thm. 1: more noise and fewer measurements make the advantage inconclusive) and LR117 (Thm. 3).
* **H8 (secondary):** at equal p, readout bit-flip costs the most balanced accuracy of the four channels. This is LR148's single-study finding, so it is reported but not confirmatory.

**Compute, Phase II.** 5 datasets × 10 seeds × 6 DR × 3 R × 2 encodings × 18 noise conditions (3 shot levels + 12 channel settings + 3 backends). Each condition needs one density-matrix simulation per point at ≤ 8 qubits. The cost is measured in the pilot and requested as a separate allocation once Phase I is done.

## 5. Datasets (decision 24)

**Why 26 datasets.** The dataset is the unit across which H3 must generalise.
* The power simulation (§ 7.1) shows that 4 datasets cannot support the pooled H3 test, while about 26 can when the gap varies by up to about 1.5 points between datasets.
* Bowles et al. 2024 (LR130) and Schnabel & Roth 2025 (LR133) show that conclusions change with the dataset pool.
* A 2026 bioRxiv study found a +0.032 quantum edge for UMAP under repeated CV that reversed to −0.030 on 10 independently generated datasets (recency search 2026-11-17; not in the library).

**Selection rule (fixed in advance; no dataset is added or removed after results are seen).**

1. **Core suite:** every **binary** task of the **OpenML-CC18** curated classification benchmark (OpenML study 99, 72 tasks) with **D ≥ 17**, so that R = 16 is a real reduction.
   * Of the 35 binary CC18 tasks, 22 qualify; the other 13 have D ≤ 16.
   * The list, with OpenML ids, sizes and the reason for each exclusion, is in `experiments/c1/config/datasets.csv` (retrieved from the OpenML API 2026-11-17).
   * The OpenML data id is recorded with every result, so others can rerun on the same data.
2. **Primary datasets** (all blocks, 20 seeds), chosen for the regimes in `REVIEW_MATRIX.md` § B.3:

| Role | Dataset | Features D | Feasible R | Anchor |
|---|---|---:|---|---|
| Replication anchor, tabular | UCI *Default of Credit Card Clients* (UCI id 350); 30 000 rows, 22 % defaulters | 23 (UCI API, 2026-11-18: 23 features plus ID and target; LR051 reports 25 columns) | core (R ≤ 16) | Mancilla & Pere 2022 (LR051) |
| Image | Fashion-MNIST, **shirts vs dresses** | 784 | core + {32, 64} | Huang et al. 2021 (LR036); Dilip 2022 (LR069); Thanasilp 2024 (LR117) |
| High-dimensional | **Bioresponse** (OpenML 4134; 3 751 rows), part of the CC18 suite | 1 776 | core + {32, 64} | the regime where DR choice should matter most (Huang 2022, LR009) |
| Known manifold (×2) | **hidden-manifold model** (Goldt et al. 2020, LR153, Sec. II, eq. 4) with intrinsic dimension m = 4 and m = 12, embedded in D = 256; 5 000 samples each; exactly balanced classes | 256 | core + {32, 64} | generated with Bowles et al.'s own `generate_hidden_manifold_model` (LR130; qml-benchmarks commit f06e20c, vendored unchanged in `experiments/c1/data/`) and their seed 3. Departures from LR130's settings, declared: D = 256 instead of d = 10, so that R ∈ {32, 64} is a reduction; 5 000 samples instead of 300, for validation and test of 1 000 each. Settings in `experiments/c1/config/hidden_manifold.yaml`. Tests R below vs above m (Venna 2010, LR026) |

**Total: 26 datasets** (22 CC18 tasks, including Bioresponse, plus credit-card, Fashion-MNIST and the two hidden-manifold sets).

* **R ∈ {32, 64} block (§ 4.6):** the datasets with D ≥ 128, namely Fashion-MNIST, Bioresponse, madelon (500), Internet-Advertisements (1 558) and both hidden-manifold sets. nomao (118) falls just short.
* **Categorical features** (e.g. PhishingWebsites, kr-vs-kp are fully categorical) are one-hot encoded with the encoder fitted on the training subsample; the one-hot columns are not standardised (§ 3, rule 3) **[decision]**. The D ≥ 17 rule is applied to the raw feature count, as listed by OpenML.
* **Partitions.** Validation and test are each min(20 % of the rows, 2 000), stratified. N_train = min(1 000, the remaining rows) **[decision]**. Small datasets (e.g. kc2 with 522 rows, climate-model-simulation-crashes with 540) therefore train on fewer than 1 000 rows; their N_train is recorded and enters the analysis as a covariate in a sensitivity fit.
* Multiclass sources (Fashion-MNIST) are reduced to the fixed binary task above.

## 6. Outcomes

**Primary outcome (one, fixed): test balanced accuracy.** It is the only **shared** outcome: every comparison that ranks or selects pipelines uses it, or the gap Δ built from it (§ 7).

**Secondary outcomes** are reported, not used for the hypotheses. Each belongs to a **metric class** and is measured after a given **stage**:

* a metric is *own* (stage-local) when it judges a method within its stage and explains why a pipeline behaves as it does;
* it is *shared* when it compares whole pipelines.

Stage-local metrics never select a winner. DR metric classes do not match how methods behave empirically (Jeon et al. 2024, LR129), and model rankings change with the metric (Bowles et al. 2024, LR130). They enter the analysis only as explanatory variables (§ 7.6). The classes and their sources are reviewed in `13_stage_methods_metrics_review.md` § A.

| Class | Stage | Metrics | Use | Source |
|---|---|---|---|---|
| **P** performance | L7 | **test balanced accuracy** (primary); macro-F1, ROC-AUC, MCC | shared | LR051; `REVIEW_MATRIX.md` § B.2 family 1 |
| **G** generalisation | L6–L7 | validation–test gap of the selected model; seed SD | own | LR083 |
| **S** structure preservation | L2 | trustworthiness and continuity (k = 10); co-ranking Q_NX(K) with its area under the curve over K, and LCMC (**v0.11**); kNN overlap; Label-T&C (computed from v0.11); reconstruction error and retained variance (**v0.11**) | own | LR099; LR124; LR026; LR129; LR139, LR148 |
| **E** encoding expressivity | L4 | expressibility and entangling capability on the data (**v0.11**) | own | LR074; LR134 |
| **K** kernel geometry and dequantisation | L5 | CKA vs RBF; class-rescaled KTA; effective rank; Var_D[K]; geometric difference g; Frobenius distance; η_max; bandwidth regime (computed from v0.11); shots needed | own; log g has a pre-registered link to Δ (§ 7.3) | LR152; LR106; LR117; LR036; LR120 |
| **R** quantum resources | L4–L5 | qubits, logical 2-qubit gates, logical depth (E3 included from v0.11); transpiled depth and SWAPs in Phase II | own; the cost axis of § 7.6 | LR132; LR131; LR135 |
| **H** hardware and compute | every stage | wall time, CPU time, CPU efficiency, peak memory per step; hardware record; core-hours | own; classical and quantum costs reported apart | `REVIEW_MATRIX.md` § B.2 family 4; LR140 |
| **B** tuning effort | L6 | every trial's validation score, and its test score in the pilot; budget curves | shared (a fairness check) | LR156; LR157; LR130 |
| **N** noise robustness | L5–L7 | Phase II only (§ 4.7) | shared within Phase II | LR117; LR135 |
| **Rp** provenance | L0–L7 | feature SHA-256; duplicate groups; versions and lock file; seeds | own | LR122; LR148 |
| **St** stability | analysis | Kendall's τ of each factor's ordering between seeds | shared | LR009; LR028 |

**Definitions of the v0.11 metrics** (all computed on at most 2 000 test rows for class S, and on the training Gram matrix of the tuned model for classes E and K):

* **Co-ranking quality.** Q_NX(K) is the share of the K nearest neighbours of each point that stay among its K nearest neighbours after reduction. LCMC(K) = Q_NX(K) − K/(N − 1) removes the chance level. Both are reported for K = 1…50 and summarised by the area under Q_NX over that range **[decision]**. With ρᵢⱼ and rᵢⱼ the ranks of xⱼ among the neighbours of xᵢ in the original and reduced spaces, the co-ranking matrix is Q = [q_kl], q_kl = |{(i, j): ρᵢⱼ = k, rᵢⱼ = l}| (Lee & Verleysen 2009, LR124, eq. 2). LCMC(K) = (1/(NK)) Σᵢ |νᵢᴷ ∩ nᵢᴷ| − K/(N − 1) (eq. 13), and Q_NX(K) = LCMC(K) + K/(N − 1) (§ 4), the mean fraction of K nearest neighbours kept. The definitions were read on 2026-11-26 in the copy posted on the second author's web page; the record stays metadata-only (`QUALITY_AUDIT.md` § 17).
* **Reconstruction error** ‖X − X̂‖²_F / ‖X‖²_F on test rows, for the arms that have an inverse or decoder:
  * PCA;
  * random projection, through its pseudo-inverse;
  * the autoencoder;
  * kernel PCA, through scikit-learn's learned pre-image (`fit_inverse_transform`, an extra kernel-ridge fit that does not change the embedding) **[decision]**.

  The other arms report none. **Retained variance** is reported for PCA, and for feature selection as the share of total variance in the selected columns (LR148 uses it for PCA).
* **Expressibility on data** (after Sim et al. 2020, LR074, which samples circuit parameters; for a data encoding the parameters are the data):
  * draw 5 000 pairs of training rows (LR074's number of pairs) and take their fidelities from the FQK Gram matrix;
  * bin them into 75 bins (LR074);
  * Expr = D_KL(P̂(F) ‖ P_Haar(F)), with P_Haar(F) = (N − 1)(1 − F)^{N−2} and N = 2ⁿ.

  A reference value with x drawn uniformly on [−1, 1]ᴿ is also reported. Both are computed at the tuned s **[decision]**.
* **Entangling capability on data:** the mean Meyer–Wallach measure Q = 2(1 − (1/n) Σⱼ tr ρⱼ²) over the same training rows (LR074). It uses the one-qubit reduced density matrices the PQK already computes, and is 0 for the product-state encodings E1 and E2.
* **E3 resources:** the qubit count, 2-qubit gate count and depth of the standard uniformly controlled rotation state-preparation circuit for a 2R-amplitude real vector. v0.10 recorded None.

**Definitions carried over from v0.10:**

* **Quantum preservation (feeds C2):**
  * **centred kernel alignment** (CKA; Kornblith et al. 2019, ICML, LR152, eqs. 3–4) between the quantum kernel and the tuned RBF kernel on the same reduced features: CKA(K, L) = HSIC(K, L) / √(HSIC(K, K)·HSIC(L, L)), with HSIC(K, L) = tr(K H L H) and H the centring matrix. arXiv 2605.24324 is the QML precedent: it found angle encoding at CKA ≥ 0.95 against the raw linear representation on 7 of 10 datasets;
  * kernel-target alignment with labels rescaled by class size, the variant Hubregtsen et al. 2022 (LR106, § IV) give for unbalanced classes;
  * kernel effective rank;
  * off-diagonal kernel variance Var_D[K], as a concentration check (Thanasilp 2024, LR117).
* **Mechanistic diagnostics (pre-registered; computed on the training Gram matrices of the tuned models):**
  * the **geometric difference** g(K_C‖K_Q) = √‖√K_Q · K_C⁻¹ · √K_Q‖_∞, with both matrices trace-normalised to N, between the tuned RBF kernel and each tuned quantum kernel (Huang et al. 2021, LR036, eq. 5). A small g means the classical model's complexity bound is at least as good (LR036, eq. 6). K_C is regularised with a ridge of 1e-6·N before inversion **[decision]**;
  * the Frobenius distance ‖K_C − K_Q‖_F / ‖K_Q‖_F (Flórez-Ablan et al. 2025, LR120, eq. 9), the largest eigenvalue η_max of K_Q, and the quantities LR120 uses to describe the bandwidth regimes (Var_D[K] and η_max, against the RBF and degree-2 polynomial kernels at the same s). No regime label is assigned: LR120 gives no threshold (v0.12);
  * **(v0.12, D9)** g is also reported at ridges 10⁻⁸·N, 10⁻⁴·N and 10⁻²·N. On synthetic data it ran from 1 to 140 across these four, so the prediction of § 7.3 is read at the primary ridge with the others beside it;
  * the **shot count needed to resolve the kernel**, N_shots\* = ⌈0.25 / Var_D[K]⌉. This is the number of shots at which the standard error of a single kernel-entry estimate (at most 0.5/√shots) equals the spread of the kernel values **[decision]**. It makes visible the cost that the exact-statevector core hides (LR117: concentration is fatal only under finite shots).
* **Resources:** qubits, depth and 2-qubit gates (logical), plus the classical DR wall-clock and memory reported **separately** (§ B.2 family 4).
  * **Compute accounting (v0.10):** every pipeline stage (data loading, split, preprocessing, DR fit and transform, preservation metrics, each classical, surrogate and quantum tuning run, identity check, kernel diagnostics) records wall time, CPU time, CPU efficiency and its own peak memory. Quantum kernel construction (simulation) is timed apart from model fitting, so the cost of the quantum stage is never mixed with that of the classifier or the DR. Each task also records the hardware it ran on and its totals over all attempts, including attempts stopped by the queue's time limit **[decision]**.
* **Stability:** Kendall's τ of the DR-arm ordering between seeds (Huang 2022, LR009; Kobak & Berens 2019, LR028), and the same for the encoding and model orderings.
* **Records by stage (v0.12).** Each row also keeps: the data source and hashes of the data, the preprocessed matrix and the reduced features; the DR arm's own report (selected columns, spectrum, epochs, iterations, convergence) and its warnings; the encoding's phase convention and a classical-by-construction flag; the class-K metrics for the RBF, polynomial and twin kernels as well as the quantum ones, the negative eigenvalue mass (the degree-2 polynomial is not positive semi-definite), and how close each twin is to the kernel it shadows (CKA, distance); training, validation and test scores and predictions; support vectors and solver iterations; per tuning trial, the training score and, for kernel models, Var_D[K] and η_max; configuration hash and git commit. A metric that fails is named in `diag_error` and loses only itself.

---

## 7. Analysis plan (fixed before data)

### 7.1 Unit of analysis and number of seeds

* One observation = the test balanced accuracy for one (dataset, seed, cell).
* A seed changes the split, the N_train subsample, the DR randomness (ICA, UMAP, AE) and the tuning draws together.
* **Seeds (decision 25, made adaptive in v0.5).** The core seed count n_core is set by the pilot through a rule fixed now. The pilot estimates the seed-level SD of Δ on its two datasets over 8 seeds (14 degrees of freedom), and n_core is the smallest of {10, 20, 30} with power ≥ 0.8 at σ_dataset = 1 point. **(v0.12, D6)** The rule is applied to the **80 % upper confidence bound** of that SD, and power is that of the confirmatory H3 test at the strictest Holm level (α = 0.05/3). **(v0.15)** The thresholds are computed for the **21 effective datasets** of the family merge (§ 0.16), with a cell SD of 3 points:

  | 80 % upper bound of the pilot σ̂_seed of Δ | n_core | Power at 21 units, δ = 1, σ_dataset = 1, true gap 0 |
  |---|---:|---:|
  | ≤ 3.3 points | 10 | 0.80–0.98 |
  | 3.3–4.7 points | 20 | 0.80–0.91 |
  | > 4.7 points | 30 | 0.87 at 4.7 points; 0.78 at 6; 0.67 at 7.4 |

  * The 5 primary datasets (credit-card, Fashion-MNIST, Bioresponse, hidden-manifold m = 4 and m = 12) always get n_core + 10 seeds.
  * The variance decomposition and the pooled H3 test use seeds 1…n_core on all 26 datasets, so the design stays balanced.
  * The extra seeds on the primary datasets feed only the per-dataset and per-cell analyses.
  * Basis for the planning values: Mancilla & Pere's fold SDs of balanced accuracy, 1.30–7.37 points (LR051, Tables 3 and A1–A4). These are SDs of single-model scores; the SD of a *paired* gap Δ may be smaller, so the rule is conservative.
* **Why the dataset count matters more than the seed count.** Power simulation of the H3 test (`qfront.power`). Planning values: seed and cell SDs of 3 points (the adaptive rule above covers larger values). Power when the true gap is 0, for the v0.12 confirmatory test (mean Δ < +δ at α = 0.05/3):

  | Design (effective datasets) | σ_dataset = 1 pt | σ_dataset = 2 pt |
  |---|---:|---:|
  | 4 datasets, 10 seeds, δ = 1 | 0.12 | 0.07 |
  | 4 datasets, 20 seeds, δ = 1 | 0.16 | 0.07 |
  | 16 datasets, 10 seeds, δ = 1 | 0.70 | 0.32 |
  | **21 units (26 datasets), 10 seeds, δ = 1 (chosen)** | **0.83** | **0.43** |
  | 21 units, 10 seeds, δ = 0.5 | 0.29 | 0.13 |

  The probability of also calling the two *equivalent* (90 % CI inside ±δ) is a separate, descriptive quantity; the values printed up to v0.14 were for 26 independent datasets and are not repeated here.

  With 4 datasets, H3 cannot be tested, which is why v0.3's 4-dataset design was replaced. The between-dataset spread σ_dataset is unknown. If it turns out near 2 points, an "inconclusive" result is likely, and § 7.3 reports it as such.
* **Per-cell tests.** With n seeds, the smallest one-sided Wilcoxon p is 1/2ⁿ: 0.001 at n = 10 and about 1e-6 at n = 20. At 20 seeds, per-cell results on the primary datasets can survive BH-FDR. Seeds re-split the same data, so their test sets overlap and these p-values are optimistic: they are descriptive.
* Observations within a (dataset, seed) share a split and are therefore correlated. Every model below includes seed within dataset.

### 7.2 H1: variance decomposition

* **Model** (linear model, fixed effects):
  * score ~ DR × R × Enc × QModel, with interactions up to 3-way and the 4-way pooled into the residual;
  * + Dataset + Dataset × {each main effect} + Seed(Dataset).
* **Fit.** On the confirmatory block (288 quantum cells, R ∈ {2, 4, 8}; § 0.18), seeds 1…n_core of all 26 datasets together. Repeated per dataset as a sensitivity check (with all 20 seeds on the primary datasets).
* **Effect size (v0.12, D1).** ω² of a term T = (SS_T − df_T·MS_err) / (SS_within + MS_res), where SS_within = SS_total − SS_Dataset − SS_Seed(Dataset) is the variation among pipelines inside one (dataset, seed), and MS_err is the mean square of **Dataset × T** for the four main effects and DR × R (otherwise the residual). Datasets are what a claim generalises over; with the residual as MS_err, the 8-level DR factor gains share over the 6-level encoding factor from dataset-specific noise alone (§ 0.14). ω² against SS_total and the raw share of the sum of squares are reported beside it. The model also includes Dataset × DR × R (needed by § 7.4).
* **Units and scale (v0.14).** The six software-defect datasets (jm1, kc1, kc2, pc1, pc3, pc4) are averaged into one unit, and H1 is decided on logit(balanced accuracy) (§ 0.16).
* **Test of H1 (v0.12, D2).** Delete-one-dataset **jackknife** of ω²(DR) − ω²(Enc): from the pseudo-values, a one-sided t-test with (datasets − 1) degrees of freedom and a 95 % interval. Datasets are the units, so the test generalises beyond these 26.
  * Chosen by simulation before any data (`qfront-bench/analysis/calibrate.py`; 26 datasets, 3 seeds, 4 000 replicates per null scenario). At α = 0.05 it rejected a true null in at most **6.3 %** of replicates (2.7 % at α = 0.0167), the worst case being a much noisier dataset × encoding interaction; in the other scenarios at most 5.3 %. Power was 0.99 for DR and encoding effects of 2 and 1 points.
  * In the same scenarios (400 replicates), the two-stage bootstrap's percentile interval of v0.11 rejected in up to 13 %, its bias-corrected form in up to 11 %, and the percentile rule with the residual as error term in 99.5 %.
* **Uncertainty reported beside it.** Two bootstraps, B = 2 000 each, as percentile intervals for every ω² and for ω²(DR) − ω²(Enc):
  * two-stage (resample datasets, then seeds within each);
  * seeds within datasets only: conditional on these datasets.
* **Robustness.**
  * Repeat on logit(balanced accuracy), because the outcome is bounded.
  * Repeat with a functional-ANOVA split of the cell-mean table (Hutter et al. 2014, the method Schnabel & Roth 2025, LR133, used through Optuna for QKM hyperparameter importance). For a balanced design it should agree with ANOVA, and any disagreement is reported.
  * Repeat restricted to the simulated encodings (E2′, E5 and E6), to show how much of the "encoding" share is classical kernel choice (§ 4.3).
  * **Repeat without random projection (v0.11.1).** A deliberately uninformed arm adds between-arm variance and so raises ω²(DR). H1 is called robust only if the decision is the same with and without it. The primary H1 model is the 8-arm one until a later decision changes it **[decision, open]**.
  * Repeat on the six v0.10 DR arms only, so that the H1 result can be compared with a design without the null and selection arms.
* **Decision (v0.12, D2).** H1 is supported if the one-sided jackknife p-value for ω²(DR) − ω²(Enc) ≤ 0, Holm-adjusted (§ 7.5), is at most 0.05. The interaction shares (DR × Enc, R × Enc) are reported whatever the outcome.

### 7.3 H3: quantum vs matched classical

**Selecting the arms.** For each (dataset, seed, DR, R):

* Q = test score of the quantum model (over Enc × QModel, 12 options) with the best **validation** score;
* C\* = test score of the classical model (over C0–C2) with the best **validation** score;
* Δ = Q − C\*.
* **Ties (v0.12, D4):** when several options share the best validation score, their test scores are averaged. Row order never decides.

Giving the quantum side 12 options (6 encodings × 2 models) against 3 favours it. That is deliberate: it is the conservative direction for a claim of "no advantage". Per-encoding gaps are also reported.

**Primary test (pooled).**

* **Primary interval:** average Δ over cells and seeds within each dataset, average the six software-defect datasets into one unit (v0.14), then a t-interval over the 21 unit means (df = 20). In this balanced design it equals the intercept interval of the mixed model Δ ~ 1 + (1 | Dataset) + (1 | Dataset:Seed), and it is exactly what `power_h3.py` simulates.
  * Confirmation: that mixed model, fitted on seeds 1…n_core of all 26 datasets, with Kenward–Roger degrees of freedom; and a fixed-dataset fit as a sensitivity check.
* Margin **δ = 1 percentage point of balanced accuracy (decision 22)**. The same analysis is reported at δ = 0.5 and δ = 2 as pre-registered sensitivity margins; the decision uses δ = 1 only.
* **Confirmatory test (v0.12, D3):** one-sided t-test of H₀: Δ̄ ≥ +δ against Δ̄ < +δ; its p-value enters the Holm adjustment (§ 7.5). Rejecting H₀ **supports H3**: the quantum stage gains less than δ.
* **Label of a supported result**, from the 90 % CI (the two one-sided tests, TOST, at α = 0.05):
  * inside (−δ, +δ): **equivalent**;
  * below −δ: **classical better**;
  * reaching below −δ but not entirely: **no quantum gain beyond δ, direction undetermined**.
* **If H₀ is not rejected:** a 90 % CI above +δ is a **quantum gain** (H3 rejected; go to the audit); otherwise **inconclusive**, reported as such.
* The Holm-adjusted interval is reported beside the 90 % interval.

**Secondary gap on the simulated encodings.** Δ_sim uses Q restricted to E2′, E5 and E6 (6 options), because the best of all 12 options can be a classical-by-construction kernel. It is tested the same way and reported beside the primary result.

**Secondary (descriptive, not used for the decision).**

* Per-cell mean Δ with 95 % CIs, shown as a DR × R heat map per dataset.
* Per-cell one-sided Wilcoxon (Q > C\*) with BH-FDR at q = 0.05 across all cells, reported knowing its power floor (§ 7.1).
* Per-seed McNemar tests on the shared test set (as in LR148).
* **Bayesian signed-rank test (v0.11)** on the unit-mean Δ, with a region of practical equivalence (rope) of ±δ (Benavoli et al. 2017, LR155). It reports P(classical better), P(practically equivalent) and P(quantum better). Their worked examples use a rope of ±0.01 on accuracy, which equals δ here. The primary test above stays the decision; the Bayesian result is reported beside it, and any disagreement is discussed.

**Sensitivity analyses on the datasets (v0.11.1, descriptive).** v0.12 adds imputation of failed cells at chance level (§ 7.5).

* *Related datasets.* jm1, kc1, kc2, pc1, pc3 and pc4 are software-defect datasets. Since v0.14 they are one unit in the primary analysis (§ 0.16); H3 and H1 are repeated without the merge.
* *Near-chance datasets.* Where no model beats chance, Δ ≈ 0 carries no information and favours equivalence. H3 is repeated on the (dataset, DR, R) cells where the mean validation balanced accuracy of C\* over seeds is at least 0.55 **[decision]**. Validation scores are used so that the test scores do not choose the cells.

**Pre-registered mechanistic prediction (secondary).** Across quantum cells, Δ should increase with g(K_C‖K_Q): cells with g near 1 should not show Δ > δ (LR036, eq. 6). It is tested with the Spearman correlation between log g and the per-cell mean Δ. A large Δ at small g would point to an error in the pipeline and is investigated before anything is reported.

**Why the test direction is fixed now.** Hashmi et al. 2026 (LR122) chose a one-sided test toward a classical advantage *after* seeing that every gap was negative. The test above, its direction and its labels are fixed before any data.

**Attribution audit** (after Gillani et al. 2026, LR148), run in every cell where the per-cell mean Δ > δ. The gain must survive all four checks to count as *quantum-attributable*:

1. a parameter-matched classical control;
2. the tuned RBF and degree-2 polynomial kernels on the same features (§ 4.3, LR120);
3. the circuit-derived Gaussian twin (§ 4.3), and whether the tuned s lies in the small-bandwidth regime where the twin is accurate;
4. a regularisation sweep.

*Operational definitions (2026-12-07, deviation log § 14; `qfront.analysis.audit`).* In each (dataset, seed) of the cell, Q is the validation-best quantum option (ties averaged). Check 1: a linear SVM on random Fourier features of an RBF kernel (RBFSampler) with 2^n_qubits features, tuned with the RBF-SVM's budget and ranges (LR148 pairs each QSVM with "an RBF-SVM and a random-feature kernel approximation") **[decision]**. Check 2: of the tuned RBF SVM and the degree-2 polynomial kernel, the one with the better validation score in each seed. Check 3: the Gaussian twin of the selected encoding; a closed-form encoding (E1, E2, E3) is classical by construction. It is reported two ways: strict (a closed form selected in any seed fails the cell) and per seed (gain over the twin averaged over the seeds that selected a simulated encoding). Check 4: an RBF SVM over a fixed C × γ grid one decade wider than the tuning ranges on each side, chosen on validation (LR148 varies "SVM bandwidth") **[decision]**. A check is passed when the mean over seeds of Q minus the control exceeds δ = 1 point **[decision]**.

### 7.4 H4: DR × R

* **Scope (v0.15, § 0.18):** R ∈ {2, 4, 8}.
* The ω² of DR × R comes from § 7.2 (within-(dataset, seed) share). The decision threshold is 0.01, the conventional "small" effect for η²-type measures **[decision]**, fixed in § 1.
* **Test (v0.12, D2):** F = MS(DR × R) / MS(Dataset × DR × R), with the **Greenhouse–Geisser** correction; the corrected p-value is Holm-adjusted (§ 7.5). In simulation without any DR × R effect, the uncorrected F rejects at α = 0.05 in 14–19 % of replicates when one DR arm is 4–10 times noisier across datasets than the others; the corrected test in 4 %.
* **H4 is supported** when the adjusted test passes, ω² ≥ 0.01 and the rank change below occurs on at least 2 datasets.
* **Best-arm-by-R curves** per dataset, with seed CIs.
* **Rank changes:** pairs of R levels with a different top DR arm (mean over seeds, encodings and models). A change counts only when it holds in both directions beyond the seed-level 95 % CI of the paired difference: arm A above arm B at one R, and B above A at the other.
* The R ∈ {32, 64} block (§ 4.6) extends the curves for the classical models, E1/E2 closed forms and E3, clearly marked.

### 7.5 Multiplicity, and things that are not allowed

* **Multiplicity.** H1, H3 and H4 are the three confirmatory tests. Their p-values (H1: § 7.2; H3: the one-sided test of § 7.3; H4: § 7.4) are Holm-adjusted at a familywise α = 0.05 **[decision]**. Everything else in § 7 is secondary or descriptive and says so.
* **Failed cells (v0.12, D5).** A failed cell is rerun (`qfront-campaign retry`). If it still fails: H1 and H4 use the datasets whose core array is complete, and H3 uses the (dataset, seed, DR, R) cells in which every quantum and classical option is available (**complete case**, primary); every analysis of H3 is repeated with failed options set to 0.5 (chance). Dropped datasets are named.
* **Confirmatory only when complete.** `qfront-analyse` labels every result exploratory unless the campaign is the full core: 26 datasets, no missing cell, one configuration, one code commit, one set of package versions, identical reduced features within each cell, and n_core fixed.

* No selecting datasets, seeds or DR settings after seeing results.
* No reporting only the best cells.
* Every cell goes into the released results table, including failures, together with the reason for the failure.
* Any deviation goes into § 14.

### 7.6 Secondary analyses added in v0.11 (descriptive; not confirmatory)

1. **Rankings across datasets, per factor** (Demšar 2006, LR154).
   * For each factor (DR, R, encoding, quantum model, and the classical models), each level is ranked within each dataset by its mean test balanced accuracy over seeds and the other factors.
   * A Friedman test is run on the ranks, followed by the Nemenyi post-hoc test, shown as a critical-difference diagram.
   * Separate diagrams are drawn for the quantum block and for the classical models, and at each R.
   * This is what a reader who has to pick one DR arm or one encoding needs. It complements H1, which says *how much* a factor matters, by saying *which level* wins and whether the winners can be told apart.
2. **Pareto fronts of accuracy against cost.**
   * Per dataset and pooled, the quantum cells are plotted twice:
     * mean test balanced accuracy against quantum resources (qubits × logical 2-qubit gates);
     * the same against measured core-hours (§ 6, class H).
   * The cells on the non-dominated front are listed.
   * The classical comparators on the same DR × R are drawn on the core-hours plot.
   * "Best architecture" in the write-up always means a point on these fronts, together with its cost.
3. **From stage-local metrics to the shared outcome.**
   * Each own metric of classes S, E and K is correlated with the per-cell mean Δ and with the per-cell mean test balanced accuracy, by Spearman correlation and by a mixed model, outcome ~ metric + (1 | dataset). The metrics are trustworthiness, area under Q_NX, reconstruction error, expressibility, entangling capability, log g, Var_D[K] and CKA.
   * Only log g has a pre-registered direction (§ 7.3). The others are exploratory, labelled so, and BH-FDR adjusted among themselves.
   * The purpose is to find which cheap, local measurement predicts a good front end.
4. **Tuning budget.** The budget curves of § 11 are reported per model family, for the pilot.

---

## 8. Validity threats and mitigations

| Threat | Mitigation |
|---|---|
| Leakage through the scaler or DR | train-only fitting inside the `Pipeline` (§ 3); feature-hash check |
| Winner's curse in "best of" comparisons | selection on validation only; test scored once (§ 3, § 7.3) |
| Unequal tuning effort | equal T trials; bandwidth tuned on both sides (LR120, LR133); E3 padded so that its scale parameter is real (§ 4.2); budget sufficiency tested on test scores of the validation-selected trial, with an unbiased estimator (§ 11; LR156, LR157) |
| Selection bias in the decomposition | balanced core, no stage selection (§ 4.1) |
| Underpowered per-cell tests | pooled primary test; per-cell tests descriptive; ≥ 10 seeds (§ 7.1, § 7.3) |
| Simulator confounding R | statevector everywhere in the core; R ≤ 16 (§ 4.6) |
| "Quantum" kernels that are classical by construction (E1, E2, E3) | identified analytically, verified numerically, reported as such; decomposition repeated on the simulated encodings only (§ 4.3, § 7.2) |
| Exact statevector kernels hide the shot cost, so the core is optimistic for the quantum side (LR117) | N_shots\* reported per cell (§ 6); finite-shot runs in S7 |
| Surrogates used outside the setting their theory covers | RFF (LR121) and MPS (LR116) kept to the VQC block; the Gaussian twin (LR151, arXiv 2608.29422, regression evidence) is tested for classification and its fit is reported (§ 4.3) |
| Bounded-range scaling hides outliers | share of validation/test values outside [−1, 1] logged per cell (§ 3) |
| Too few datasets to generalise | dataset as a block; extended dataset set (§ 5) |
| Kernel concentration at larger R making SVMs trivial | Var_D[K] and N_shots\* logged per cell (LR117); concentrated cells flagged, not dropped |
| Silent preprocessing choices | scaler, imputation, class weights and DR fitting set declared (§ 3); alternatives in S1 |
| Proxy metric mismatch | one primary metric; stage-local metrics (§ 6, classes S, E, K) never used to pick winners, only to explain them (§ 7.6; LR129, LR130) |
| A learned DR arm that only reflects the target dimension | random projection as the null arm (§ 4.1); H1 repeated on the v0.10 arms (§ 7.2) |
| "Best" stated without its cost | Pareto fronts against resources and core-hours (§ 7.6) |

---

## 9. Software and reproducibility

These are protocol decisions; versions are pinned in a lock file at v1.0.

* `scikit-learn` pipelines; PennyLane or Qiskit for statevector kernels, with a GPU backend if available; `statsmodels` for the linear and mixed models.
* `umap-learn` (its `transform` places validation and test points; an implementation feature, not part of the UMAP paper); `openTSNE` for S4.
* One YAML config per run. Results go to a long, tidy table, one row per (dataset, seed, DR, R, encoding, model, trial), with config hash, feature hash, wall-clock and resource counts.
* Code and the results table are released with the thesis chapter.
* **Implementation:** the git repository `qfront-bench/` (package `qfront`, "quantum front end"), started 2026-11-18. Layers L0–L7 of the core and, from 2026-12-01, the analyses of §§ 7.2–7.6 (`qfront-analyse`, which writes a stage-by-stage report and a findings table) are implemented. The E2′, E5 and E6 statevectors are verified against PennyLane, the E1–E3 closed forms against simulation, the twin metric against Tekeli's one-layer closed form, the variance decomposition against least squares, and the decision rules by simulation (`analysis/calibrate.py`).
* **Not implemented:** the attribution audit of § 7.3, the learning-curve and R ∈ {32, 64} blocks, S1–S6 and Phase II. **Never executed:** the UMAP arm (not installed on the development machine), the credit-card loader, and the GPU backend on a GPU. All must run in the pilot.
* **GPU backend (v0.11.1).** E2′, E5 and E6 can be built with PyTorch in complex128 (`QFRONT_DEVICE=cuda`); NumPy stays the reference, with agreement to 1e-10 required by the tests. The tests have passed on PyTorch's CPU device; they must pass on the rented GPU before any data. Every row records its device.
* **Saved per (task, R) (v0.11.1, extended in v0.12) [decision]:** split indices, labels, reduced features and scaler bounds; every tuning trial; training, validation and test predictions and scores of every tuned model; what each DR arm reports about its fit; Q_NX curves, fidelity histograms and kernel spectra; telemetry per step. The tuned train and test kernels are kept for the 5 primary datasets at seed 1 only, about 23 GB uncompressed; any other kernel can be rebuilt from the saved features and the tuned s and γ.

---

## 10. Compute plan for the Toubkal HPC (decision 27)

**v0.15 (§ 0.18).** The pilot and the confirmatory core (R ∈ {2, 4, 8}) run on the author's VPS. From the preliminary timings (0.24 core-hour per task, 20 trials, 4 workers), the core at n_core = 10 takes about 600 core-hours, 5–8 days; at 20 seeds 10–14 days; at 30 seeds 15–21 days (estimates). The rest of this section is the plan for the full design including R = 16.

**Where the runs go.** All production runs, and the pilot timings, go on the **Toubkal HPC**. The workstation is used only for writing code and for small checks. No Toubkal hardware specification is assumed here; the plan is stated in core-hours and memory per task, so it can be mapped onto whichever partition is allocated.

**Work units.**
* (dataset, seed) pairs: 26 × 10 + 5 primary × 10 extra = **310**.
* One Slurm array task per (dataset, seed, DR arm): **2 480 tasks** (1 860 in v0.10), independent of each other.
* Inside a task: all R, encodings, models, tuning trials and classical comparators for that DR arm.
* Each task writes one results file; a final job assembles the tidy table (§ 9).

**What dominates.**
* Only E5 and E6 (2–16 qubits) and E2′ (1–8 qubits) need simulation (§ 4.3), and the 16-qubit E5 and E6 kernels dominate.
* There are 8 DR × 20 bandwidth values × 2 encodings = 320 such builds per pair, so **99 200** in total (v0.10: 6 × 20 = 120 per pair, 37 200). FQK and PQK share the same statevectors.
* Per build: ≤ 5 000 states (N_train + validation + test), and a 1 000 × 5 000 Gram block over 2¹⁶ amplitudes.

**Estimate, to be replaced by the Toubkal pilot.**
* Basis: one workstation measurement (2026-11-17, numpy, 8 cores). A 1 500 × 1 500 Gram matrix of 16-qubit states took 18.5 s, i.e. ≈ 150 core-seconds.
* Extrapolated: ≈ 330 core-seconds per 16-qubit build, so **≈ 3 400 core-hours** for all 16-qubit E5 builds.
* The rest is minor by comparison:
  * E5 and E2′ at ≤ 8 qubits (cost falls by 2⁸ or more);
  * the classical comparators, surrogates and closed-form kernels;
  * the DR fits (autoencoder training is the largest of these);
  * the learning-curve and R ∈ {32, 64} blocks.
* **Request (decision 6, confirmed 2026-11-18): ≈ 27 000 CPU core-hours**, the expected n_core = 20 case for the core and blocks S1–S4 and S6, with a margin of about 3 for overheads, reruns and the pilot. For reference: ≈ 15 000 at n_core = 10 and ≈ 40 000 at n_core = 30. If the pilot selects n_core = 30, a top-up of ≈ 13 000 is requested then. The VQC block S5 (C3) and the noise block S7 (C5) are budgeted separately, after the pilot times them.

**v0.11 scope and decision 7 (open).** The v0.11 additions raise the dominant cost and conflict with the allocation confirmed in decision 6:

* **E6** doubles the number of 16-qubit builds. Its state is built by L = 3 layers of single-qubit rotations and a CNOT ring, O(L·n·2ⁿ) per state, the same order as E5. The pilot measures it.
* **The two new DR arms** add a third to everything else. Their own fits are cheap.
* **Estimate:** the 16-qubit term rises from ≈ 3 400 to ≈ 9 100 core-hours at 310 pairs. Applying § 10's margin and seed scaling gives **≈ 60 000–72 000 core-hours at n_core = 20**, against the 27 000 requested.
  * The lower end scales only the 16-qubit share (about two-thirds of the v0.10 estimate) by 2.7 and the rest by 8/6.
  * The upper end scales everything by 2.7.
* **Options:**
  * (a) request a top-up to cover the v0.11 core;
  * (b) move E6 and the two new arms into a balanced secondary block, S8: the full v0.11 crossing on the 5 primary datasets and the 10 core seeds, analysed with § 7.6, while the core keeps v0.10's factors;
  * (c) keep the v0.11 core and reduce N_train or the seed count, which decision 5 and the § 7.1 power rule argue against.
* The pilot measures the real costs before the choice is made. Until then the v0.11 core is the plan of record.

**Memory.** 5 000 sixteen-qubit statevectors in complex64 take 2.6 GB. With batching of the Gram blocks, **16 GB per task** is enough.

**State simulation.** E5 is a diagonal phase layer between Hadamard layers (§ 4.2), so states are built exactly with element-wise phases and a fast Walsh–Hadamard transform, O(n·2ⁿ) per state, without a general circuit simulator. A general simulator (PennyLane `default.qubit`, as in LR120 and LR122) is used for the once-per-cell identity checks.

**Cost savings that do not change the design.**
* Statevectors are cached per s and reused across C and γ trials.
* Gram blocks are computed in batches.
* Classical-by-construction kernels use their closed forms (§ 4.3).

### 10.1 Rented cloud (decision 7, option d; proposed 2026-11-30)

**Why a GPU.** The dominant work is the 16-qubit fidelity matrix products, which are dense and regular. Counted from the design at n_core = 20 (26 × 20 + 5 × 10 = 570 pairs, 4 560 tasks, 182 400 builds of E5 and E6), with one 1 000 × 1 000 and at most one 2 000 × 1 000 block per build plus the test blocks, they are ≈ 306 × 10¹⁵ floating-point operations. At an *assumed* 5 TFLOP/s in double precision on one NVIDIA A100 this is ≈ 17 hours. State building, the RDMs and transfers come on top and have not been measured on a GPU: **50–200 GPU-hours** is the planning range. 10 seeds is 0.54 × and 30 seeds 1.46 × these figures.

**Method unchanged.** The A100 runs complex128 at full speed. A consumer card such as the RTX 4090 would need complex64, which would be a protocol change.

**Prices** (third-party pages read 2026-11-30, which partly disagree; before tax and storage; recheck on the day):

| Option | Price | Amount at 20 seeds | Cost |
|---|---|---|---:|
| A100 80 GB (RunPod) + own machine for the rest | $1.19–1.79 per hour | 50–200 GPU-h | $60–360 |
| **A100 + rented CPU for the rest (proposed)** | + ≈ $0.051 per core-hour | + ≈ 2 000–5 000 core-h (guess) | **$160–620** |
| CPU only, AWS c7a.48xlarge, on demand | $9.85 per hour, 192 cores | 60 000–72 000 core-h | $3 080–3 700 |
| the same, spot (old quote) | ≈ $2.64–3.12 per hour | 313–375 h | ≈ $830–1 170 |
| CPU only, Hetzner CCX63 | €1.368 per hour, 48 vCPU | 2 500–3 000 h | ≈ €3 420–4 100 |
| Toubkal | allocation | as requested | 0 |

The CPU-only rows use the § 10 estimate, which includes a margin of about 3 but leaves out E5 state construction; they are uncertain in both directions.

**Beyond the core** (low confidence): the pilot (8 seeds from v0.12), under $40; Phase II, ≈ 72 000 builds on 8-qubit density matrices (arrays the size of a 16-qubit state) plus channel simulation, $50–350; S1–S3 and R ∈ {32, 64}, untimed; S4–S6, not specified enough to price.

**Go / no-go.** Before production money is spent, `scripts/bench_cloud.py` is run on the rented machine (2–5 hours, about $10). It times E5 and E6 builds and one complete task and prints the cost per seed count. If the core and pilot come out above **$1 000**, the rented GPU is dropped and spot CPU and Toubkal are compared. Spending is capped with prepaid credit. `qfront-run-local` resumes at the first unfinished R, so an interrupted machine loses at most one R per running task.

### 10.2 Tier W: smoke test on one machine

`configs/workstation.yaml` (R ≤ 8, 5 primary datasets) exercises the whole code path on a laptop. It supports no result of the study.

**Measured** (laptop: AMD Ryzen 5 3500U, 4 cores / 8 threads, 13 GB RAM, no GPU, shared with other work; hidden-manifold m = 4, seed 1, R ≤ 8, the v0.10 encodings):
* One task at a time with 8 BLAS threads (2026-11-26): PCA 5.1 min, autoencoder 4.9 min, NCA 7.9 min; peak memory 0.50, 0.75 and 0.50 GB.
* Three tasks in parallel, one thread each (2026-11-30): 19.0 min in total.
* v0.11 code, all 6 encodings, every § 6 metric and artefact, two tasks in parallel (2026-11-30): mutual information 15.5 min, random projection 16.6 min, ≈ 0.45 CPU-hours each, peak 0.86 GB, 57 of 57 rows valid in each. At 4 560 tasks this alone is ≈ 2 050 CPU-hours for R ≤ 8 on this slow CPU, inside § 10.1's guess. Saved files per task: ≈ 1 MB, plus ≈ 240 MB of kernels where kernels are kept.
* E5 at 14 qubits, 5 000 states and a 1 000 × 5 000 block: 153 s in complex128, in one run under load, most of it in state construction. The § 10 estimate counts the Gram product only.

## 11. Pilot (before freezing v1.0)

Run **on the author's VPS** (v0.15, § 0.18; before that, planned on Toubkal), on the credit-card dataset plus one large CC18 task (Bioresponse), with 8 seeds (101–108). **Pilot data are not reused** in the final analysis.

1. **Replication of Mancilla & Pere 2022 (LR051), using their own design** (read in full 2026-11-17):
   * 1 000-row subsample of the credit-card data, 800 train / 200 test, 10-fold CV;
   * R = 2, by PCA (two components) or by their LDA construction (features split into two halves, one LDA component from each half);
   * QSVC with Qiskit's ZZFeatureMap, 2 repetitions, feature dimension 2, not tuned; classical models at default parameters (LR051 § 7).
   * **Quantum targets** (Table 3 = Tables A2, A4; balanced accuracy, mean (SD) over 10 CV folds): **QSVC-PCA 49.93 % (1.30)** and **QSVC-LDA 64.6 % (5.08)**.
   * **Matched classical targets** (Appendix A, same reduced features): on LDA, naive Bayes **66.25 % (5.07)** and KNN 62.99 % (6.6); on PCA, CART **54.87 % (4.31)** and KNN 54.49 % (3.98).
   * LR051 does not state its normalisation, whether the ID column was dropped, or how the LDA halves were formed, and offers its notebooks only on request. The three unstated settings are therefore run as a **pre-registered grid of 8 variants** (§ 0.10): standard or min-max normalisation × ID dropped or kept × reduction fitted inside each training fold or on the whole subsample, each over 5 random 1 000-row subsamples. If the authors provide their notebooks, their exact settings replace the grid and this is logged.
   * **(Amended 2026-12-03, § 0.17):** the 8 variants are crossed with four scalings of the features entering the quantum feature map.
   * **Pass rule:** a variant reproduces LR051 if all six targets (the two quantum and four classical values below) lie within 2 of LR051's reported SDs of the variant's mean over the 5 subsamples. The replication passes if at least one variant does. Every variant is reported, whichever passes.
   * These rows already give a matched gap of Δ = −1.65 points (LDA, QSVC vs naive Bayes) and −4.94 points (PCA, QSVC vs CART): prior evidence in the direction of H3, from the very paper whose LDA result motivated the DR question.
   * **Not targets:** their VQA rows are single values without spread; and VQA-LDA (precision 41.30 %, recall 100 %, BA 92.54 %) is internally inconsistent at the 22 % default rate, since those recall and BA values imply 65 % precision.
   * The replication also re-runs their classical baselines *with* balanced class weights. In their Table 2, logistic regression and SVM predicted only the majority class (BA 50 %), which is the failure the class-weight rule in § 3 prevents.
   * A failed replication is investigated and documented before going further.
2. **Identity checks:** the E1, E2 and E3 closed forms against simulation; the E5 Gaussian-twin metric G against the L = 1 closed form M = I + π²Q when the circuit is cut to one layer (§ 4.3).
3. **Core slice (v0.15: R ∈ {2, 8}; the R = 16 part is deferred with the extension, § 0.18):** {PCA, NCA, UMAP} × {2, 8} × {E1, E5, E6} × {FQK, PQK}, plus C0–C2: 2 datasets × 8 seeds × 3 DR arms = 48 tasks. The seeds are **101–108**, which no core run uses, so no pilot split or draw recurs in the study (v0.12). E6 is in the slice because it now carries half of the dominant cost (§ 10).
   * **(v0.15)** Estimates are extrapolated to the confirmatory scope R ∈ {2, 4, 8}, and the five arms below are timed at R = 8.
   * Because the slice omits R = 4, E2, E2′, E3 and three DR arms, full-task times are extrapolated conservatively **[decision]**: a missing R takes the cost of the next larger measured R; E2 and E3 take E1's cost (closed forms); E2′ takes E5's (simulated on fewer qubits). Kernel PCA, FastICA, the autoencoder, random projection and feature selection are **not covered** by the slice; their fit time is checked separately, on one seed of Bioresponse at R = 16, before the time limit is fixed.
4. **The pilot fixes, each by a rule stated now:**

   | Value | Rule |
   |---|---|
   | Core seed count n_core | the 80 % upper bound of the seed-level SD of Δ, pooled over the two pilot datasets, mapped to 10, 20 or 30 seeds by § 7.1; power is recomputed with that bound and the measured cell-level SD (the between-dataset SD cannot be estimated from two datasets) |
   | Tuning ranges of s, C and γ | a parameter whose tuned value lies within 5 % (log scale) of either end of its range in more than 10 % of cells has its range widened before v1.0 **[decision]** |
   | Trials per model, T = 20 | The pilot runs **2T = 40 trials** per model and records each trial's validation **and test** balanced accuracy. Pilot data are never reused, so scoring the pilot test set per trial is allowed. For each tuning run, the expected test balanced accuracy of the validation-best trial among n random trials is computed exactly for n = 1…40. This is the U-form of Dodge et al. 2021 (LR157), which averages over all n-subsets of the 40 trials; V_n^B is reported beside it. Sorted by validation score, the trial ranked i of 40 is the validation-best of a random n-subset with probability C(i−1, n−1)/C(40, n), and ties share it. **(v0.12, D7)** For the families with a fixed first trial (quantum kernels, RBF-SVM), the expectation is over that trial plus n − 1 of the others. **Rule:** T is doubled to 40 for every model alike if, for any model family that can define Q or C\*, the mean expected-test gain from n = 20 to n = 40 exceeds **δ/4 = 0.25 points** **[decision]**. Under-tuning biases Δ by the *difference* of the two sides' gains, and δ/4 keeps that bias within a quarter of the margin. The curves are reported (§ 7.6). Pilot timings are rescaled to the chosen T. The v0.10 rule was replaced because it cannot fire (§ 0.12) |
   | Whether N_train = 1 000 fits | from the extrapolated full-task time; tasks resume after the queue's time limit, so a long task costs core-hours but does not fail |
   | Per-task time limit | 1.5 × the longest extrapolated task, at most the 24 h queue limit less 10 min **[decision]** |
   | Per-task memory | 1.25 × the largest measured peak, at least 16 GB **[decision]** |
   | Core-hours for Phase I | measured cost per task × task count at n_core, which replaces the § 10 estimate and feeds check V6 |

   A failed identity check, a failed replication or an unexplained failure of any cell stops the pilot until it is understood and documented.
5. **After the pilot (G3):** the values above are written into this protocol with a dated changelog entry; software versions are frozen in a lock file in the production environment; the protocol is tagged v1.0 and optionally registered publicly (§ 13). From then on every change goes to the deviation log (§ 14). Pilot data are not reused.

---

## 12. Design decisions (confirmed 2026-11-18)

Each decision below was put forward with its options and the recommended choice. All six were confirmed; for N_train, 2 000 was first chosen, and then, after it was shown that 2 000 conflicts with the chosen allocation, 1 000 was chosen (see the note under the table).

| # | Decision | Chosen | Alternatives considered and why not |
|---|---|---|---|
| 1 | Equivalence margin δ (§ 7.3) | **1 point** of balanced accuracy; 0.5 and 2 reported as sensitivity margins | 0.5: power ≤ 0.48 even at 26 datasets. 2: easily reached but too lax a claim. δ is fixed before the pilot, so the margin is not tuned to the noise |
| 2 | Dense-angle encoding (§ 4.2–4.3) | **both E2 and E2′** in the core (5 encodings) | E2 only: three of four encodings classical by construction. E2′ only: departs from published practice. Both: E2 costs nothing |
| 3 | Datasets (§ 5) | **26**: 22 binary OpenML-CC18 tasks with D ≥ 17, plus credit-card, Fashion-MNIST shirts vs dresses, and hidden-manifold m = 4 and m = 12 | 4 datasets: H3 untestable (power ≤ 0.11). scRNA-seq: needs custom preprocessing; Bioresponse (D = 1 776) covers the high-dimensional regime from a public suite. HIGGS / SUSY: 28 / 18 features |
| 4 | Seeds (§ 7.1) | **adaptive**: n_core ∈ {10, 20, 30} set by the pilot's seed SD of Δ (rule fixed now); primary datasets get n_core + 10 | fixed 10: power falls to 0.66 if the seed SD is 5 points. Fixed 30: triples compute when it may not be needed. 5: per-cell tests impossible |
| 5 | Training size | **N_train = 1 000** (or fewer when a dataset is smaller); 250 / 500 as a learning curve on the primary datasets | 2 000: each 16-qubit build costs ≈ 2.4× more (≈ 66 000 core-hours at 20 seeds), only 11 of 26 datasets reach 2 000 training rows (17 of 26 reach 1 000), and it lies outside LR122's tested range. 500: weakens the autoencoder arm (LR150 § 3) |
| 6 | Compute | **Toubkal HPC, ≈ 27 000 CPU core-hours requested** (the expected 20-seed case, for the v0.10 scope; the v0.11 scope is decision 7); 1 860 independent array tasks, 16 GB each (§ 10); top-up of ≈ 13 000 if the pilot selects 30 seeds | ≈ 40 000 up front: covers the worst case but may leave hours unused. ≈ 15 000: only the 10-seed case. GPU: not assumed; can be added if a GPU partition is allocated |

**N_train conflict, resolved 2026-11-18.** N_train = 2 000 and a 27 000 core-hour allocation could not both hold. The allocation and N_train = 1 000 were kept.

**Decision 7 (open, 2026-11-26): compute for the v0.11 scope.** Adding random projection, feature selection and E6 (§ 0.12) raises the estimate to ≈ 60 000–72 000 core-hours at n_core = 20 (§ 10). The options are (a) a top-up, (b) a secondary block S8 on the 5 primary datasets, or (c) cutting N_train or seeds. It is decided after the pilot measures E6.

**Decision 7, option (d) (2026-11-30, proposed): rented GPU** for the simulated encodings, with a CPU server or an own machine for the rest, under the go / no-go of § 10.1. It keeps the v0.11 design whole. It needs a budget (proposed ceiling: $1 000 for core, pilot and Phase II together) and confirmation.

**Decision 28 (2026-11-26) withdrawn 2026-11-30:** tier W is a smoke test, not a tier of the study (§ 0.13).

**Decisions D1–D9 (2026-12-01 proposed; 2026-12-02 validated and adopted by the author, § 0.16):** the statistical and tuning rules of § 0.14, with the changes of § 0.16. They have not been independently reviewed.

**Decision of 2026-12-03 (author, § 0.18):** confirmatory scope R ∈ {2, 4, 8}, pilot and core on the VPS.

**Still open:** hardware access for C5, compute for the R = 16 extension (decision 7), and whether the primary H1 model includes random projection (§ 7.2; the 8-arm model stands until changed).

## 13. Gates and order of work

| Gate | Content | Status |
|---|---|---|
| **G0 Novelty** | recency search (V4) and the closest competitors in the library, read in full | **done 2026-11-17**; rechecked 2026-11-26 (LR158, narrowing in method only) on arXiv + OpenAlex + Semantic Scholar: 0 closing, 0 new narrowing hits (`REVIEW_MATRIX.md` § B.0.5). LR146–LR150 added. Optional: Scopus/WoS rerun before submission |
| **G1 Protocol agreed** | the decisions in § 12 | **done 2026-11-18**: all six confirmed; Toubkal grant (≈ 27 000 core-hours requested) and C5 hardware access open |
| **G2 Pilot** | § 11 | open |
| **G3 Freeze v1.0** | fill every **[pilot]** and **[G1]** value; optional public preregistration (e.g. OSF) | open |
| **G4 Core run** | § 4.1 at R ∈ {2, 4, 8} on 26 datasets (v0.15, § 0.18): 2 480 tasks at n_core = 10, on the VPS | — |
| **G5 Secondary blocks** | S1–S6 | — |
| **G5b Phase II, noisy simulation** | § 4.7; separate Toubkal allocation after Phase I | — |
| **G6 Write-up** | chapter: decomposition → H3 test and audit → H4 curves → secondary results | — |

## 14. Deviation log

Any change after v1.0 is logged here with its date, the reason, and whether it happened before or after any core-run result was seen.

| Date | Change | Reason | Before/after results |
|---|---|---|---|
| 2026-12-06 | `ICAArm` (FastICA): when the plain fit fails, it is repeated on the training columns that are not constant (`dr_ica_dropped_constant_columns` records how many). Fits that worked are unchanged, bit for bit. The 18 core tasks that failed (Fashion-MNIST shirt vs dress, FastICA, 18 of 20 seeds, 1,368 cells) are re-run with the new commit; their first attempt stays in `failed_attempts/` | Pixels that are blank in every training image are constant after standardising; scikit-learn 1.8 `FastICA(whiten="unit-variance")` then returns sources of zero variance and stops with `ValueError: A has a NaN entry`, at every R and with either whitening solver. Reproduced offline; the fix uses no outcome | After the core run (the failure was seen in its results). The change uses only training-column variances, no accuracy or score |
| 2026-12-06 | `qfront-analyse --accept-commits 98e64fd 3a280f4`: the "one code commit" consistency check passes when the rows carry only these two commits and fails for any other. The core analyses of 2026-12-06 use it | The 18 re-run tasks above carry `3a280f4`, the other 2,462 carry `98e64fd`; between them only `ICAArm` changed (`git diff 98e64fd 3a280f4 -- src configs`). Without the option every analysis is labelled exploratory | After seeing the core analyses labelled exploratory because of this check. The check compares commit hashes only and uses no result; the labels in the first reports were the trigger |
| 2026-12-07 | Attribution audit (§ 7.3) made operational and run: the four checks defined in § 7.3 | § 7.3 named the checks but not their settings, and the audit had not been implemented (§ 15) | After the core results. The settings use no score: feature count from the qubit count, ranges from the tuning configuration, margin from H3. Checks 2 and 3 were computed before checks 1 and 4 were run |
| 2026-12-07 | Audit correction: check 2 takes the control with the better **validation** score instead of the better test score; check 3 is reported strict and per seed | The first run chose the control of check 2 on the test set, which favoured the classical control (3 of 41 cells passed; 22 with the correct rule), and its any-seed twin rule failed all 41 cells by construction, so no gain could have survived. Found in a self-review of the manuscript | After the results and after the first audit run. Result changes from 0 surviving cells to 0 (strict) or 5 (per seed) of 41. Checks 1 and 4 are unchanged |
| 2026-12-07 | H1 repeated without NCA and mutual-information selection, and also without random projection (exploratory) | A review of the core results found that the H1 difference could rest on the two reductions that use the labels | After the results. All eight reductions remain the confirmatory H1 model; the two repeats are reported as post hoc (difference 0.183 for all eight, 0.068 and 0.010 without) |
| 2026-12-08 | Fresh-seed replication of the audit: the 12 datasets of the 41 audited cells were re-run on seeds 301-310 (R = 2, 4, 8, same configuration, `toubkal_launch.sh --fresh`) and `qfront-audit --cells --seeds 301-310` audited the same cells | The 41 cells were chosen by their test gains on seeds 1-10, so their gains are biased upwards and a new draw is the direct test | After the audit. Mean gain 1.76 -> -0.32 points; 7 of 41 cells above 1 point; 1 cell (pc1, NCA, R = 4) above 1 point and passing all four checks (0 under the strict twin rule). Reported as a replication, not as a confirmatory test |
| 2026-12-08 | Three descriptive additions after an internal review: a 95 % two-stage bootstrap interval for omega2(DR x R) (0.013 to 0.040), the between-unit SD of the gap (0.45 points) and an end-to-end comparison in which each side also selects its reduction and R on validation (288 quantum against 72 classical configurations) | A review asked for an interval for the H4 effect size, the achieved spread against the planning value, and the comparison a practitioner faces | After the results; none changes a decision. End-to-end gap +0.41 points (90 % CI -0.04 to 0.86), inside the margin and in favour of the side with more options |
| 2026-12-08 | Matched-options control of the end-to-end comparison: the quantum side keeps 3 of its 12 options per cell (20 random draws, fixed seeds), so both sides choose among 72 configurations per dataset and seed | A second review asked whether the end-to-end gap (+0.41) is an effect of the quantum side's four times as many options | After the results, descriptive. Gap +0.26 points (90 % CI -0.13 to 0.65): the option count explains part of the difference; both intervals include zero and lie inside the margin |
| 2026-12-12 | Exposition only: a problem-formulation section in the paper (pipeline as a composition; Proposition 1, the reduction sets a balanced-error ceiling shared by every downstream model, so the gap on matched features isolates the model stage; Remark 1, the Johnson-Lindenstrauss condition gives no guarantee at R <= 8; Proposition 2, closed forms of E1, E2, E3 and the second-order small-bandwidth expansion; the hypotheses written as estimands) and a table setting each formal expectation against the results; the figures redrawn (a matched-accuracy scatter of Q against C* per cell and a forest of every reported gap estimate, both descriptive views of existing results) | A review found the paper framed as purely applied, without a mathematical foundation | After the results. Standard facts specialised to the design, proved in the supplement and checked numerically against the code; no test, estimate, rule or decision changes |
| 2026-12-12 | Deep review of the paper: (1) a check that the 95 % bootstrap interval of the H4 effect size belongs to its estimator (balanced accuracy over the 21 merged units: confirmed, 0.021; Figure 3 shows the logit scale, 0.016); (2) a descriptive check of the selected quantum option: its bandwidth (median s = 0.45; 24 % in the small-bandwidth regime of Proposition 2(b)) and the mean gap by its centred alignment with the tuned RBF kernel (-1.06 points below 0.6, -0.01 above 0.95); (3) wording corrections (the small-bandwidth limit is a Gaussian kernel with metric G(0), isotropic only for E1, E3 and E6) | An internal review questioned whether the H4 point and interval came from the same array, and found the theory presented as explaining the equivalence beyond the regime it covers | After the results. The H4 decision is unchanged (it rests on the F-test, omega2 >= 0.01 and the rank condition); the alignment check is descriptive and post hoc |
| 2026-12-12 | Protocol block S1 reference arm run after the results: the three classical models tuned and scored on the full preprocessed features (scaled to [-1, 1] on the training subsample), same split, budget and selection rule as the core tasks (`qfront-reference`, seeds 1-10, 26 datasets) | A full audit found the paper's framing (the reduction's loss, Proposition 1) without a measured counterpart; the arm was planned in the protocol but not run | After the results; descriptive. Measures C*_full - C*_reduced per reduction and R; changes no confirmatory test |
| 2026-12-13 | Extension protocol `docs/protocol_extension.md` v1.0 frozen before any extension run: X1 (label supervision: NCA on permuted labels, PLS), X2 (classical separability against the gap), X3 (classical simulability of the entangled encodings as matrix-product states), and exploratory blocks (extended classical baselines, Bloch-feature ablation of the projected kernel, orientation, kernel diagnostics, statistical robustness) | A review of the manuscript asked why the reduction dominates, whether the entangled encodings are classically cheap, and whether the classical baselines are strong enough | After the core results; a separate family (Holm within X1, X2). No core test, estimate, rule or decision changes |

## 15. Source verification status and readiness for v1.0

### 15.1 How each load-bearing source was checked

| Source | Used for | Checked against |
|---|---|---|
| LR034 Havlíček 2019 | E5 circuit (φᵢ = xᵢ, φᵢⱼ = (π − xᵢ)(π − xⱼ), two layers) | full text, feature-map definition |
| LR036 Huang 2021 | PQK formula; geometric difference g; Fashion-MNIST shirts vs dresses | full text, eqs. 3–6 and Methods |
| LR049 LaRose & Coyle 2020 | E2 dense-angle definition | full text, Definition 2 |
| LR051 Mancilla & Pere 2022 | replication design and targets; matched classical targets; fold-SD range | full text, §§ 3, 5.5, 7, Tables 2–3 and A1–A4; VQA-LDA inconsistency checked by arithmetic |
| LR117 Thanasilp 2024 | concentration is fatal only under finite shots | full text, Introduction and "Why exponential concentration is problematic" |
| LR120 Flórez-Ablan 2025 | input-rescaling definition of bandwidth; three regimes; comparator kernels; g and Frobenius diagnostics | full text, §§ II–III |
| LR121 Sweke 2025 | scope of RFF dequantization (variational, regression) | abstract, § 1, and the paper's summary of its necessary conditions |
| LR116 Shin 2024; LR123 Shin 2026 | MPS scope; product-kernel argument | abstract and introduction |
| LR122 Hashmi 2026 | leakage control; untuned RBF; post-hoc test direction; budgets | full text, Methods and Statistical Hypotheses |
| LR130 Bowles 2024 | angle range [−π/2, π/2] (as rotation angles); amplitude padding 1/2ⁿ; 5-fold grid search; hidden-manifold settings | full text, model and tuning sections |
| LR133 Schnabel & Roth 2025 | range-width hyperparameter; fANOVA importance; conclusions | full text, §§ 3, 4.2, 6 |
| LR146–LR148, LR150 | closest-work table (§ 2) | full methods sections (`QUALITY_AUDIT.md` § 14) |
| LR028 Kobak & Berens 2019 | t-SNE positioning of new points | full text, "Positioning new points" |
| LR009 Huang 2022 | UMAP sensitivity to PCA pre-processing; scRNA-seq dataset type | full text, robustness section |
| LR131 Kiwit 2025 | public low-depth loading circuits for image datasets | abstract |
| LR141 Kölle 2023; LR150 Odagiu 2025 (App. B); LR146 Shinde 2025 | autoencoder settings (§ 4.4.1) | full text of the AE sections and the AE optimisation section |
| LR153 Goldt 2020; LR130's code (`hidden_manifold.py`, `generate_hidden_manifold.py`) | hidden-manifold model and generator settings | Sec. II and eq. 4; the source code read in full |
| LR152 Kornblith 2019 | CKA definition | § 3, eqs. 3–4, bandwidth discussion |
| LR151 Tekeli 2026 (arXiv 2608.29422) | ZZ scaling convention; Gaussian twin (Props. 1–3); scope = regression | full text, §§ 1–2 and Props. 1–3 |
| arXiv 2605.24324 (not in library) | CKA precedent; amplitude rank collapse | full text, methods and results |
| LR149, LR019, LR099, LR129, LR026, LR106, LR096 | NCA any-d projection; UMAP out-of-sample status; metric definitions; class-rescaled KTA; encoding budget | full text, the relevant sections |
| UCI repository | HIGGS 28, SUSY 18, Poker 10 features | dataset descriptions via the UCI API |
| LR074 Sim 2020 | expressibility (KL to Haar, 5 000 pairs, 75 bins) and entangling capability (mean Meyer–Wallach) | full text (local arXiv file), Secs. II–III and the sample-size appendix, 2026-11-26 |
| LR017 Halko 2011; LR035 Pérez-Salinas 2020; LR038 Schuld 2021 | random projection; re-uploading; frequency spectrum | catalogue quotations; method sources |
| LR154 Demšar 2006; LR155 Benavoli 2017 | Friedman/Nemenyi CD diagrams; Bayesian signed-rank with rope | full text, abstract and recommendations (LR154); rope definition and examples (LR155), 2026-11-26 |
| LR156 Dodge 2019; LR157 Dodge 2021 | budget curves; estimators V, U, W | full text; LR157 Secs. 1–3 (estimator definitions, bias and variance), 2026-11-26 |

**Cited for a method or metric only, not re-read for v0.3:**
* LR005 (PCA), LR018 (AE), LR019 (UMAP), LR149 (NCA): method sources.
* LR026, LR099, LR129: metric definitions; the metric names were checked in each abstract.
* LR096 (Poppel): abstract.
* LR106 (KTA definition): § IV.
* **Abstract only, not held locally:** the 2026 bioRxiv trabecular-bone study (motivation only, § 5). Kornblith et al. 2019 (LR152), the CKA definition, was read on 2026-11-18; its eqs. 3–4 match the formula used here.

### 15.2 Readiness checklist for v1.0

| Item | Status |
|---|---|
| Hypotheses operationalised, with decision rules and the meaning of each outcome | done (§ 1, § 7) |
| Leakage, splits, scaling, imbalance and tuning rules declared and sourced | done (§ 3) |
| Encodings and kernels defined exactly, conventions fixed | done (§ 4.2) |
| Classical-by-construction cells identified; surrogates matched to their theory | done (§ 4.3) |
| Statistical plan feasible at the planned seed count | done (§ 7.1, § 7.3) |
| Mechanistic diagnostics pre-registered | done (§ 6, § 7.3) |
| Replication targets concrete | done (§ 11) |
| Replication of LR051: unstated settings run as a pre-registered 8-variant grid, pass rule fixed | **done 2026-11-19** (§ 11, § 0.10) |
| Pilot decision rules (seed count, grid edges, time and memory limits, extrapolation of the slice) | **done 2026-11-19** (§ 11) |
| Compute accounting per pipeline stage | **done 2026-11-19** (§ 6) |
| Design decisions (δ, encodings, datasets, seeds, N_train, compute) | **confirmed 2026-11-18** (§ 12) |
| Toubkal allocation (≈ 27 000 core-hours requested) | **open** (grant pending) |
| Pilot values on Toubkal (T, s grid, timings, SDs for the power script) | **open (G2, § 11)** |
| Stage review: alternative methods and metric classes per stage | **done 2026-11-26** (`13_stage_methods_metrics_review.md`; § 0.12) |
| v0.11 additions (random projection, feature selection, E6, class-S/E metrics, § 7.6 analyses, budget rule) | **implemented** 2026-11-30 and 2026-12-01 |
| Implementation review: code against protocol, analysis code, calibration of the tests | **done 2026-12-01** (`14_implementation_review.md`) |
| Decisions D1–D9 (§ 0.14) | **open**: confirmation pending |
| UMAP arm, credit-card loader, GPU backend executed | **open** (pilot) |
| Decision 7: compute for the v0.11 scope (§ 10) | **open**: choice among (a), (b) and (c) pending the pilot timings |
| Add Demšar 2006, Benavoli et al. 2017, Dodge et al. 2019 and 2021 to the library | **done 2026-11-26** (LR154–LR157) |
| Read Lee & Verleysen 2009 (LR124) for the co-ranking formulas | **done 2026-11-26** (Secs. 2–4; authors and DOI corrected in the library, `QUALITY_AUDIT.md` § 17) |
| G0 recheck after the stage review: arXiv 2611.05442 read in full | **done 2026-11-26**: narrowing in method, not closing (LR158; § 2; `REVIEW_MATRIX.md` § B.0.5) |
| Add arXiv 2608.29422 to the library | **done 2026-11-18** (LR151, preprint) |
| Read arXiv 2605.24324 (CKA metric) in full | done 2026-11-17 (§ 0.5) |
| Add Kornblith et al. 2019 (CKA) to the library | **done 2026-11-18** (LR152, ICML conference paper) |
| Add Goldt et al. 2020 (hidden-manifold model) to the library | **done 2026-11-18** (LR153, *Physical Review X*; quartile not verified) |
| Fix the autoencoder architecture and the manifold generator in the config | **done 2026-11-18** from LR141, LR146, LR150 and LR130's code (§ 4.4.1, § 5); configs in `experiments/c1/config/` |
| Lock file of software versions | **open** (G3); the procedure is in place, the file is written in the production environment |
