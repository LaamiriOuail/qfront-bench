# C1 extension protocol: attribution of the quantum–classical gap

*v1.0 · 2026-12-13 · Frozen when this file is first committed, before any extension output exists. Every result it
governs is reported as **extension**: it was planned after the core results (H1, H3, H4) had been seen. Nothing here
changes, replaces or re-labels a core result.*

## 0. Why this extension, and what was already known when it was written

The core study (`docs/protocol.md`, v0.16; results archived at 10.5281/zenodo.24970973) found that the reduction
explains more variance than the encoding (H1), that the quantum stage is equivalent to, or slightly worse than, the
matched classical models (H3), and that the best reduction changes with R (H4). A review of the manuscript
(2026-12-13) raised four questions the core cannot answer:

1. Is the reduction's share driven by the use of labels? Known from the core when this was written: without the two
   supervised reductions (NCA, mutual information) the ω² difference falls from 0.183 to 0.068 (p = 0.054), and to
   0.010 (p = 0.328) without random projection as well.
2. Are the entangled encodings (E2′, E5, E6) classically cheap, like E1, E2 and E3?
3. What explains the size of the gap Δ = Q − C\* from cell to cell?
4. Are the three classical models of the design (linear SVM, RBF SVM, gradient-boosted trees) strong enough?

**What had been seen.** All core outputs had been analysed (H1, H3, H4, the attribution audit, the alignment check of
2026-12-12). The correlation between the classical separability of a cell and its gap (X2 below) had **not** been
computed. The extension runs (NCA-perm, PLS, new baselines, Bloch features, orientation) did not exist.

## 1. Hypotheses

The extension family is X1 and X2, Holm-adjusted at α = 0.05 within the family. X3 is a verification. Everything else
is exploratory and says so.

| Id | Statement | Test | Unit |
|---|---|---|---|
| **X1** | Label information is what gives NCA its lead | one-sided paired t-test of mean A(NCA) − A(NCA-perm) > 0 | the 6 subset datasets |
| **X2** | Cells whose reduced features are more classically separable have a smaller (more negative) gap | one-sided t-test of mean Fisher-z(ρ_u) < 0 | the 21 units of the core |
| **X3** | The entangled encodings as implemented are matrix-product states of bond dimension ≤ 2^m (Proposition 3) | exact check: MPS and statevector kernels agree to 1e-10; the measured bond dimension never exceeds the bound | n = 2 … 32 qubits |

### X1: label supervision
* **Arms.** `nca` (the core arm), `nca_perm` (the same arm, iteration cap and initialisation, fitted on the training
  labels permuted once by a random stream of its own, `_rng(seed, R, dataset, "nca_perm", "labels")`; every model
  downstream is trained and scored on the true labels), `pls` (partial least squares, `sklearn.cross_decomposition.
  PLSRegression(n_components=R, scale=False)`, fitted on the training subsample with y in {0, 1}; a second supervised
  linear reduction), and `pca` (the core arm, unsupervised reference). [decision]
* **Outcome.** A(arm, d) = mean over seeds 1–10 and R ∈ {2, 4, 8} of the test balanced accuracy of C\* (the
  validation-best of linear SVM, RBF SVM and GBT, ties averaged as in the core).
* **Test.** Over the six datasets, one-sided paired t-test (df = 5) of A(nca) − A(nca_perm) > 0.
* **Reported with it (descriptive):** the share of NCA's lead over PCA that survives permutation,
  [A(nca_perm) − A(pca)] / [A(nca) − A(pca)], per dataset and pooled; the same quantities for Q (the best quantum
  option) and for `pls`.
* **Core re-analysis (exploratory, all 21 units, no new runs).** The reduction factor is nested in three groups,
  supervised {nca, mutual_info}, null {random_projection} and unsupervised {pca, kernel_pca, fastica, umap,
  autoencoder}. ω² of the group factor is reported beside ω² of the reduction within groups, with the H1 estimator
  and its jackknife.

### X2: classical separability and the gap
* **Separability S** of a cell (dataset, seed, reduction, R) is the **validation** balanced accuracy of the tuned
  linear SVM on that cell's reduced features (a column of the core results). Δ uses **test** scores, so the noise of
  the two is independent.
* **Statistic.** For each of the 21 units, ρ_u = Spearman correlation between S and Δ over the unit's cells (seeds
  1–10, 8 reductions, R ∈ {2, 4, 8}; for the merged software-defect unit, all six datasets' cells). The test is a
  one-sided one-sample t-test (df = 20) on the Fisher-z values.
* **Pre-stated checks (reported, not tested):** the same with cells whose C\* validation accuracy is ≤ 0.95 (to rule
  out a ceiling); with S replaced by the validation accuracy of C\*; and a linear mixed model
  Δ ~ S + log s\* + (1 | unit), where s\* is the selected bandwidth of the best quantum option, fitted with statsmodels
  MixedLM (REML) and reported with its convergence status.

### X3: classical simulability (verification)
* **Claim (Proposition 3).** For a circuit of gates acting on a chain of n qubits, the Schmidt rank of the state across
  any cut between qubits k and k + 1 is at most 2^m, where m is the number of two-qubit gates acting across that cut,
  since a CNOT and a diagonal two-qubit phase each have operator Schmidt rank 2. As implemented
  (`encodings/states.py`): E2′ has m ≤ 2 (the gate k → k + 1 and the closing gate n − 1 → 0 of its CNOT ring), E5 has
  m ≤ L = 2 (one ZZ phase per layer on a linear chain), E6 has m ≤ 2L = 6 (two ring gates per layer, L = 3). The bond
  dimension is therefore at most 4, 4 and 64, for every n.
* **Check.** `qfront.kernels.mps` builds each state as an exact MPS (SVD after each two-qubit gate, no truncation
  beyond a relative singular-value cut of 1e-14), computes the fidelity kernel as an MPS overlap and the projected
  kernel from one-site reduced density matrices. Pass: maximum absolute difference to the statevector kernels
  ≤ 1e-10 for n ≤ 16 on 50 random inputs per encoding, and measured bond dimension ≤ bound for n = 2 … 32.
* **Cost (descriptive).** Wall time and peak memory of the 200 × 200 fidelity Gram matrix by MPS and by statevector,
  n ∈ {4, 8, 16, 24, 32}; the statevector is run while it fits in 64 GB.

## 2. Exploratory blocks (no hypothesis; reported with intervals over units)

* **B. Extended classical baselines** (all 26 datasets, seeds 1–10, all 8 reductions, R ∈ {2, 4, 8}), each tuned by
  the core's 40-trial random search on the core's saved reduced features (`R<R>_features.npz`), with the core's
  class weights and tie rule [decision for the ranges]:
  * polynomial SVM: degree ∈ {2, 3, 4}, γ and C on the core's RBF ranges, coef0 ∈ U[0, 1];
  * anisotropic RBF SVM: a γ_j per feature, log-uniform on the core's RBF range, C on the core's range;
  * k-nearest neighbours: k log-uniform on [1, 100] (integer), weights uniform or distance, p ∈ {1, 2};
  * logistic regression (L2): C on the core's range;
  * random Fourier features + linear SVM: 512 features of the RBF kernel (`RBFSampler`), γ and C on the core ranges;
  * MLP: one or two hidden layers of 16–128 units, α log-uniform on [1e-5, 1e-1], initial learning rate log-uniform
    on [1e-4, 1e-2], early stopping on 10 % of the training subsample.
  Reported: the gap to an extended C\*\* (validation-best of the core three and these six) beside the core Δ; the
  share of cells in which C\*\* is a new model. **Check:** the RBF SVM refitted on the saved features with the core's
  random stream reproduces the core's validation and test scores.
* **C. Projected kernel as a Gaussian on Bloch features** (6 subset datasets; seeds 1–10; R ∈ {2, 4, 8}; E2′, E5,
  E6, and E1 as the product-state control). Features Φ(x) ∈ ℝ^{3n} (the Bloch vectors of every qubit at the
  validation-selected s of the core's PQK); classifiers: linear SVM and RBF SVM on Φ (the latter equals the PQK up to
  γ), each tuned with 40 trials; control: 3n random Fourier features of the reduced input, RBF SVM.
* **D. Orientation** (6 subset datasets; seeds 1–5; pca, nca, umap, random_projection; R ∈ {4, 8}). After the final
  scaling, the reduced features are transformed by a random permutation of the coordinates (for E5 this is a different
  chain order), random sign flips, or a random orthogonal rotation (QR of a Gaussian matrix), each drawn from its own
  stream; there is no rescaling afterwards. E1, E5 and E6 (both kernels) and the RBF SVM are tuned on each version.
  Reported: the change in balanced accuracy against the untransformed features, per encoding. The RBF SVM is invariant
  to all three transforms, which checks the code.
* **E. Kernel diagnostics** (6 subset datasets; seeds 1–10; all reductions; R ∈ {2, 4, 8}; the six encodings, both
  kernels, at the validation-selected hyper-parameters): on the **training** subsample, kernel–target alignment, CKA
  with the RBF kernel at the selected γ, effective dimension d_eff(λ) = Tr K(K + λI)⁻¹ with λ = 1/C\*, geometric
  difference g (core definition), and the fourth-moment term s⁴ Σ_j (z_j − z′_j)⁴ averaged over training pairs
  (Proposition 2(b)). Model: Δ ~ standardised diagnostics + (1 | dataset); predictive check by leave-one-dataset-out
  R² against the dataset-mean predictor.
* **F. Statistical robustness of the core (no new runs).** Leave-one-unit-out and leave-one-family-out (software
  defect; hidden manifold) estimates of H1 and H3; a cluster bootstrap over units (B = 2000); the alternative grouping
  in which the two hidden-manifold sets are also merged (20 units); both one-sided TOST statistics at ±1 and ±0.5
  points, to three decimals; ω² per dataset (its distribution); a percentile bootstrap of each reduction's rank at
  each R (H4); the H3 gap after model selection at matched pipeline budget (the 12 quantum options subsampled to 3,
  repeated 1000 times, already in the paper) and with 10, 20 and 40 trials per model (from the saved tuning trials).

## 3. Data and compute

* **Subset (6 datasets):** default-of-credit-card-clients, fashion-mnist-shirt-vs-dress, Bioresponse,
  hidden-manifold-m4-D256, hidden-manifold-m12-D256 (the five primary datasets of the core) and pc1 (the one cell that
  passed the fresh-seed audit). [decision]
* Splits, preprocessing, scaling, tuning budget and selection rules are those of the core (`configs/phase1.yaml`).
  Blocks B–E read the core's saved reduced features, so their features are bit-identical to the core's.
* Runs on Toubkal (one Slurm job per block and dataset), code `qfront-extension`; the commit of each run is recorded in
  every output row.

## 4. Deviation log

| Date | Change | Why |
|---|---|---|
| 2026-12-13 | Block B and the block C control: the new kernel SVMs (polynomial, anisotropic RBF, RFF + RBF) stop libsvm at 10^5 iterations, and the RFF + linear SVM uses the primal liblinear solver (`dual=False`, 5 000 iterations); the number of trials that did not converge is written in every row. k-NN and the MLP have no class-weight option in scikit-learn and are fitted unweighted (the selection still uses balanced accuracy) | Smoke test on kc2 (one seed, two reductions, before any extension run on Toubkal): unbounded polynomial SVMs with large γ and C took up to 12 s per fit and RFF + dual LinearSVC 121 s per cell; with the bounds, 9 of 10 sampled polynomial settings gave the same validation score, 27 times faster |
| 2026-12-13 | Block F, budget curves: the core saved validation scores of every trial but test scores only for the selected setting, so the gap at 10, 20 and 40 trials per model is obtained by refitting the validation-best setting among the first k trials on the saved features and scoring it on test (block `budget`, all 26 datasets; tied settings averaged, at most 5). At 10 trials per quantum option the quantum side has 12 × 10 = 120 trials, the classical side's 3 × 40: this is the equal pipeline-level budget | The protocol text said "from the saved tuning trials", which hold no test scores; discovered while writing the code, before any extension run |
