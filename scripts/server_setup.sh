# Runs ON the server: sets up /opt/cmq and starts the preliminary experiment in the background.
# Everything it writes stays inside /opt/cmq. No system package is installed and no service is touched.
# Safe to run again: finished steps are skipped and the experiment resumes at the first unfinished target dimension.
set -eu
mkdir -p /opt/cmq && cd /opt/cmq
test -d qfront-bench/src || { echo "code missing in /opt/cmq/qfront-bench"; exit 1; }
# anchored at the start of the command line: the shell that carries this script mentions the job too and must not match
if pgrep -f '^bash /opt/cmq/job\.sh' >/dev/null; then echo "the experiment is already running"; exit 0; fi

cat > job.sh <<'JOB'
set -eu
cd /opt/cmq
export UV_CACHE_DIR=/opt/cmq/.uvcache UV_PYTHON_DOWNLOADS=never
export NUMBA_NUM_THREADS=1      # umap-learn runs on numba, which the BLAS / OpenMP limits do not reach
if [ ! -x bin/uv ]; then
  mkdir -p bin tmp && cd tmp
  base=https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz
  curl -fsSL -O "$base" && curl -fsSL -O "$base.sha256" && sha256sum -c uv-x86_64-unknown-linux-gnu.tar.gz.sha256
  tar xzf uv-x86_64-unknown-linux-gnu.tar.gz && cp uv-x86_64-unknown-linux-gnu/uv ../bin/uv && cd .. && rm -rf tmp
fi
[ -x .venv/bin/python ] || bin/uv venv --python /usr/bin/python3 .venv
# the versions of the development machine, so every result row records the same environment
bin/uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.7.0
bin/uv pip install --python .venv/bin/python numpy==2.5.2 scipy==1.17.1 scikit-learn==1.8.0 pandas==3.0.1 \
  pyarrow==23.0.1 umap-learn==0.6.0 numba==0.68.1 ucimlrepo psutil threadpoolctl pyyaml

cd qfront-bench
export PYTHONPATH=src QFRONT_CAMPAIGNS=/opt/cmq/campaigns QFRONT_DATA_HOME=/opt/cmq/data_cache PYTHONWARNINGS=ignore
py=/opt/cmq/.venv/bin/python
[ -d /opt/cmq/campaigns/prelim ] || $py -m qfront.campaign init prelim --seeds 201-210 \
  --datasets default-of-credit-card-clients hidden-manifold-m4-D256 hidden-manifold-m12-D256 --R 2 4 8
# a campaign created with seeds 201-205 is extended to 201-210: new rows go at the END of tasks.csv, so the task numbers
# and the results of the finished tasks do not change (idempotent)
$py - <<'PY'
import os, pandas as pd, json
root = os.path.join(os.environ["QFRONT_CAMPAIGNS"], "prelim")
t = pd.read_csv(f"{root}/tasks.csv", index_col="task")
drs = list(dict.fromkeys(t.dr)); ds = list(dict.fromkeys(t.dataset))
new = [(d, s, x) for d in ds for s in range(201, 211) for x in drs
       if not ((t.dataset == d) & (t.seed == s) & (t.dr == x)).any()]
if new:
    t = pd.concat([t, pd.DataFrame(new, columns=["dataset", "seed", "dr"])], ignore_index=True)
    t.to_csv(f"{root}/tasks.csv", index_label="task")
    pj = f"{root}/config_snapshot/provenance.json"
    m = json.load(open(pj)); m["n_tasks"] = len(t); m["extended"] = "seeds 206-210 added 2026-12-02"
    json.dump(m, open(pj, "w"), indent=2)
print("tasks:", len(t), "(added", len(new), ")")
PY
$py -m qfront.campaign prefetch prelim
echo "== experiment starts $(date)"
# As many workers as the cores and the free memory allow. Memory is the tighter limit: a worker has peaked at 1.4 GB,
# the server has no swap, and an out-of-memory kill stops the whole run (and could hit another process). 1 GB is spare.
cores=$(nproc); mem_kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
jobs=$(( (mem_kb - 1048576) / 1468006 ))
if [ "$jobs" -gt "$cores" ]; then jobs=$cores; fi
if [ "$jobs" -lt 1 ]; then jobs=1; fi
echo "workers: $jobs (cores: $cores, free memory: $(( mem_kb / 1048576 )) GB)"
$py -u -m qfront.campaign run-local prelim --jobs "$jobs" --threads 1
echo "== experiment finished $(date)"
JOB

setsid nohup bash /opt/cmq/job.sh >> /opt/cmq/job.log 2>&1 < /dev/null &
sleep 5; echo "started; log: /opt/cmq/job.log"; tail -n 5 /opt/cmq/job.log
