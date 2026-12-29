# Regenerating the numbers, tables and figures of the paper

`make_numbers.py` reads a finished campaign and its analysis folder and writes `numbers.tex` (one macro per quoted
number), the tables (`tables/`) and the figures (`figures/`) used by the manuscript and its supplement.

    python paper/make_numbers.py <campaign folder> <analysis folder> --pilot-seed-sd 0.49 0.59

* `<campaign folder>`: the unpacked results archive of the paper (it holds `results/`, `tasks.csv`, `config_snapshot/`).
* `<analysis folder>`: its `analysis/` folder (the confirmatory analysis; `report.md` must say "confirmatory"); the
  exploratory R = 16 analysis is read from `analysis_R16/` next to it.
* Run it inside the project environment (`pip install -e ".[dev,analysis]"`). The manuscript text is not part of this
  repository; only what produces its numbers is.

Since v1.1.0 (extension and reference arm):

* `make_extension_numbers.py` writes `numbers_ext.tex` from the extension outputs (`qfront-extension`, protocol
  `docs/protocol_extension.md` v1.0).
* `make_results_numbers.py` writes `numbers_res.tex`, Tables S7-S8 and the reference-arm, supervision, MPS and heatmap
  figures from the reference-arm cells (`s8_cells.parquet`) and the extension folder:

      EXT=<unpacked extension folder> PYTHONPATH=src python paper/make_results_numbers.py

* `figstyle.py` is the shared figure style (IOP sizes: 8.5 cm or 15 cm wide, no text below 8 pt).
* `python paper/make_numbers.py --figs-only results/figs_core.pkl` redraws the core figures alone.

The input data are the Zenodo results archive (core) and its v2 (extension, reference arm, MPS scaling).
