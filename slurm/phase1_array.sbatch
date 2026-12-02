#!/bin/bash
# Phase I array job for the Toubkal HPC (protocol section 10): one array task per (dataset, seed, DR arm).
# Fill in the partition and account that Toubkal allocates to the project; nothing here assumes Toubkal's hardware.
#
# Usage:
#   qfront-make-tasks --seeds 1-10 > tasks.csv            # 26 datasets x 10 seeds x 8 DR = 2 080 tasks (+ extra seeds)
#   mkdir -p logs                                          # Slurm opens the log files before the job starts
#   N=$(($(wc -l < tasks.csv) - 2))
#   sbatch --array=0-$N%200 slurm/phase1_array.sbatch tasks.csv
#
#SBATCH --job-name=qfront-phase1
#SBATCH --partition=CHANGE_ME
#SBATCH --account=CHANGE_ME
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00                 # set from the pilot's measured wall-time per task
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# Each task runs in results/<task>/ with its rows, artefacts, trials and telemetry, resumes at its first unfinished R
# when resubmitted, and writes results/<task>.parquet when complete. `qfront-campaign` adds automatic resubmission.

set -euo pipefail
TASKS=${1:?usage: sbatch ... phase1_array.sbatch tasks.csv}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export QFRONT_DATA_HOME=${QFRONT_DATA_HOME:-$HOME/qfront_data_cache}   # pre-download datasets once on a login node
mkdir -p logs results
qfront-run-task "$TASKS" "$SLURM_ARRAY_TASK_ID" --out results
