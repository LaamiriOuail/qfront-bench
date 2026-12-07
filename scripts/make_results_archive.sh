#!/bin/bash
# Build the results archive of the paper from a finished campaign (what is deposited on Zenodo).
#
#   bash scripts/make_results_archive.sh <campaign folder> <output folder>
#
# <campaign folder> is e.g. $RESULTS/campaigns/core and holds results/, tasks.csv, config_snapshot/ and the analysis
# folders analysis/ and analysis_R16/ (written by qfront-analyse and qfront-audit). The archive keeps only what the
# analysis and the paper's numbers need: the per-cell parquet files of every task (R2, R4, R8, R16), the telemetry
# (hardware and per-step records), the first failed attempts of re-run tasks (parquet only), the task list, the campaign
# and configuration snapshot, and the analysis outputs. Large arrays (kernels, predictions, tuning trials, logs) are left out.
set -euo pipefail
SRC=${1:?usage: make_results_archive.sh <campaign folder> <output folder>}
OUT=${2:?usage: make_results_archive.sh <campaign folder> <output folder>}
NAME=qfront-core-results-v1
DEST=$OUT/$NAME
for f in results tasks.csv config_snapshot campaign.yaml analysis analysis_R16; do
  [ -e "$SRC/$f" ] || { echo "missing $SRC/$f"; exit 1; }
done
mkdir -p "$DEST"
rsync -a --prune-empty-dirs \
  --exclude='trials/' \
  --include='*/' --include='R[0-9]*.parquet' \
  --include='telemetry/hardware_*.json' --include='telemetry/steps_*.parquet' \
  --exclude='*' \
  "$SRC/results/" "$DEST/results/"
cp -r "$SRC/tasks.csv" "$SRC/campaign.yaml" "$SRC/config_snapshot" "$DEST/"
mkdir -p "$DEST/analysis" "$DEST/analysis_R16"
rsync -a "$SRC/analysis/" "$DEST/analysis/"
rsync -a "$SRC/analysis_R16/" "$DEST/analysis_R16/"
cat > "$DEST/README.md" <<'EOF'
# qfront core results (paper: "Before the qubits: benchmarking dimensionality reduction and data encoding for quantum kernels")

Per-cell results of the core campaign: 2 480 tasks (26 datasets x 10 seeds x 8 reductions, plus seeds 11-20 for five
primary datasets), target dimensions R = 2, 4, 8 (confirmatory) and 16 (exploratory), run on the Toubkal supercomputer
(Intel Xeon Platinum 8276, one core per task). Licence: CC BY 4.0. Code: see the code archive (Apache-2.0).

* `results/<dataset>__s<seed>__<reduction>/R<R>.parquet`: one row per cell (dataset, seed, reduction, R, side, model,
  encoding): selected hyper-parameters, validation and test scores, stage measurements, cost and provenance columns.
* `results/.../telemetry/`: `hardware_<attempt>.json` (host, CPU model, cores) and `steps_<attempt>.parquet` (wall and
  CPU time and peak memory of every step).
* `results/.../failed_attempts/<k>/R<R>.parquet`: first attempts of the 18 Fashion-MNIST FastICA tasks that failed
  before the constant-column fix (kept for transparency; not used in any analysis).
* `tasks.csv`, `campaign.yaml`, `config_snapshot/`: the task list, the campaign settings and the configuration used.
* `analysis/`: the confirmatory analysis (R = 2, 4, 8) with `report.md`, `findings.csv`, the tables, `audit.csv` and
  `audit_units.csv`. `analysis_R16/`: the exploratory R = 16 analysis.
* `SHA256SUMS`: checksums of every file.

Regenerate the analysis and the paper's numbers with the code archive (`qfront-analyse`, `qfront-audit`,
`paper/make_numbers.py`). Two code versions produced the data (commits 8527117 for 2 462 tasks and 1aa9011 for 18
tasks; the data record their earlier hashes 98e64fd and 3a280f4, from before the history was rewritten); they differ only in the FastICA fallback.
EOF
( cd "$DEST" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )
( cd "$OUT" && zip -qr "$NAME.zip" "$NAME" )
echo "files: $(find "$DEST" -type f | wc -l); archive: $(du -h "$OUT/$NAME.zip" | cut -f1) -> $OUT/$NAME.zip"
