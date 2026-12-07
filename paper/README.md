# Regenerating the numbers, tables and figures of the paper

`make_numbers.py` reads a finished campaign and its analysis folder and writes `numbers.tex` (one macro per quoted
number), the tables (`tables/`) and the figures (`figures/`) used by the manuscript and its supplement.

    python paper/make_numbers.py <campaign folder> <analysis folder> --pilot-seed-sd 0.49 0.59

* `<campaign folder>`: the unpacked results archive of the paper (it holds `results/`, `tasks.csv`, `config_snapshot/`).
* `<analysis folder>`: its `analysis/` folder (the confirmatory analysis; `report.md` must say "confirmatory"); the
  exploratory R = 16 analysis is read from `analysis_R16/` next to it.
* Run it inside the project environment (`pip install -e ".[dev,analysis]"`). The manuscript text is not part of this
  repository; only what produces its numbers is.
