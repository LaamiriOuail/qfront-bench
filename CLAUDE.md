# CLAUDE.md

Code for the qfront study (see README.md). The protocol in `docs/protocol.md` (a copy of the study protocol kept in
the author's research workspace) is the source of truth: when code and protocol disagree, the protocol wins, and any change after the protocol freeze
goes into its deviation log (§ 14).

- Run `PYTHONPATH=src python3 -m pytest -q` (or `pytest` after `pip install -e .`) before any change is considered done.
- Every setting in `configs/` and every module docstring names its protocol section and its library source (LRxxx),
  or is marked `decision`. Keep that convention; never add an unsourced setting silently.
- Fit everything that learns from data on the training subsample only (`Split.train`); the test set is scored once.
- Keep `src/qfront/data/qml_benchmarks_hidden_manifold.py` unmodified (Apache-2.0, see NOTICE).
- Confirmatory runs (R 2/4/8, protocol § 0.18) go on the author's VPS; the R = 16 extension is planned for a larger
  machine. Keep local runs to tests and small checks.
