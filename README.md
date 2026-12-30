# qfront-bench

Code for the paper **"Before the qubits: benchmarking dimensionality reduction and data encoding for quantum kernels"**.
Archived release: v1.0.0, [doi:10.5281/zenodo.24960449](https://doi.org/10.5281/zenodo.24960449).

Quantum classifiers receive classical data through a *front end*: a dimensionality-reduction (DR) method compresses the
features to a target dimension R, and an encoding maps them to quantum states. This benchmark varies all of these at
once and compares each quantum kernel with tuned classical models (linear, RBF, boosted trees) on the **same reduced
features**. It asks three questions, each with a decision rule fixed before the data (`docs/protocol.md`):

| | Question | Test |
|---|---|---|
| H1 | Does the DR method explain more of the variance in balanced accuracy than the encoding? | ω² difference, jackknife |
| H3 | Does the quantum stage add anything over the best classical model? | equivalence test, margin 1 point |
| H4 | Does the best DR method depend on R? | DR × R F-test, Greenhouse–Geisser |

**Design:** 26 binary datasets, 10 seeds, 8 reductions, R = 2, 4, 8 (R = 16 exploratory), 6 encodings, exact
noiseless simulation of at most 8 qubits. 2 480 tasks in total. Layers and metrics are described in `docs/details.md`.

**Result in one line:** the reduction matters more than the encoding, and the quantum kernels gain nothing beyond the
classical models on the same features. Numbers and caveats are in the paper.

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,checks,analysis]"
pytest                      # must pass before any run
```

Python ≥ 3.10. Datasets download on first use into `QFRONT_DATA_HOME` (default `./data_cache`); on a cluster, download
them once on a login node.

## Run the experiments

**On one machine** (stop and restart at any time):

```bash
qfront-campaign init core --seeds 1-10 --primary-extra-seeds 11-20
qfront-campaign prefetch core
qfront-run-local core --stop-after-R 8 --jobs 4 --threads 1     # R = 2, 4, 8
qfront-analyse campaigns/core --R 2 4 8 --n-core 10
```

**On a Slurm cluster** (as on Toubkal, where the paper's results were produced):

```bash
bash scripts/toubkal_setup.sh                          # environment and tests
bash scripts/toubkal_launch.sh <results-folder> --trial   # one timing task
bash scripts/toubkal_launch.sh <results-folder>           # the core, R = 2, 4, 8
bash scripts/toubkal_launch.sh <results-folder> --all-R   # optional: R = 16
export QFRONT_CAMPAIGNS=<results-folder>/campaigns
qfront-campaign status core --failures                    # retry core, then launch again
```

Launching again only submits what is unfinished. Run `qfront-analyse` and `qfront-audit` inside a job, not on a login
node. Account and partition are set by the variables at the top of `scripts/toubkal_launch.sh`.

## Analyse

```bash
qfront-analyse <campaign> --R 2 4 8 --n-core 10 --accept-commits <hash> ...   # report.md, findings.csv, tables
qfront-audit   <campaign> --analysis <campaign>/analysis                     # four classical controls on the gains
python paper/make_numbers.py <campaign> <campaign>/analysis --pilot-seed-sd 0.49 0.59
```

`qfront-analyse` first checks the results against the design and labels every test confirmatory only for the complete
core. `--accept-commits` lists code versions that the deviation log (protocol section 14) declares equivalent. The data
of the paper record the hashes `98e64fd` and `3a280f4`, from before the git history was rewritten (now `8527117` and
`1aa9011`), so those two values are the ones to pass.

`bash scripts/toubkal_launch.sh <results-folder> --fresh` re-runs the audited cells on new seeds (301–310) as a
replication; `qfront-audit ... --cells per_cell_gaps.csv --seeds 301-310` audits them.

## Data and results

The per-cell results of the paper (CC BY 4.0) are deposited on Zenodo,
[doi:10.5281/zenodo.24970973](https://doi.org/10.5281/zenodo.24970973). The extension results, the reference arm and
the matrix product state scaling (protocol extension, `docs/protocol_extension.md`) are version 2 of that record,
[doi:10.5281/zenodo.25757163](https://doi.org/10.5281/zenodo.25757163). Unpack the archive into a
campaign folder and run the analysis commands above; no Slurm is needed. `scripts/make_results_archive.sh` builds it.

## Layout

```
configs/    factors, splits, datasets, DR settings        scripts/   Toubkal setup, launch, results archive
src/qfront/ pipeline, DR, encodings, kernels, models,      docs/      protocol, protocol paper, details.md
            metrics, campaign manager, analysis            paper/     make_numbers.py (numbers, tables, figures)
tests/      identity, leakage and end-to-end checks
```

## Citation and licence

Cite the paper and the release (`CITATION.cff`). Code and documentation: Apache-2.0 (`LICENSE`, `NOTICE`). The
results archive is CC BY 4.0. Datasets are not redistributed and keep their own licences.
