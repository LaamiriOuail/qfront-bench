# CLAUDE.md

Code for contribution C1 (see README.md). The protocol in `../research_notes/Quantum DR literature review/12_C1_protocol.md`
is the source of truth: when code and protocol disagree, the protocol wins, and any change after the protocol freeze
goes into its deviation log (§ 14).

- Run `PYTHONPATH=src python3 -m pytest -q` (or `pytest` after `pip install -e .`) before any change is considered done.
- Every setting in `configs/` and every module docstring names its protocol section and its library source (LRxxx),
  or is marked `decision`. Keep that convention; never add an unsourced setting silently.
- Fit everything that learns from data on the training subsample only (`Split.train`); the test set is scored once.
- Keep `src/c1bench/data/qml_benchmarks_hidden_manifold.py` unmodified (Apache-2.0, see NOTICE).
- Production runs go on the Toubkal HPC; keep local runs to tests and small checks.
