#!/bin/bash
# Run once on a Toubkal LOGIN node (it needs internet access): builds a Python 3.12 environment inside the repository
# with the pinned versions, runs the tests and writes requirements-lock.txt. Safe to run again.
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR=$PWD/.uv/cache UV_PYTHON_INSTALL_DIR=$PWD/.uv/python
if [ ! -x .uv/bin/uv ]; then
  mkdir -p .uv/bin .uv/tmp
  ( cd .uv/tmp
    base=https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz
    curl -fsSL -O "$base" && curl -fsSL -O "$base.sha256" && sha256sum -c uv-x86_64-unknown-linux-gnu.tar.gz.sha256
    tar xzf uv-x86_64-unknown-linux-gnu.tar.gz && cp uv-x86_64-unknown-linux-gnu/uv ../bin/uv )
  rm -rf .uv/tmp
fi
[ -x .venv/bin/python ] || .uv/bin/uv venv --python 3.12 --seed .venv
.uv/bin/uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.7.0
.uv/bin/uv pip install --python .venv/bin/python -c requirements-pins.txt -e ".[dev,checks,analysis]"
echo "running the tests (this takes a while)"
OMP_NUM_THREADS=4 .venv/bin/python -m pytest -q
PATH=$PWD/.venv/bin:$PATH scripts/make_lock.sh
# the lock is written on the cluster: keep it from marking the checkout (and every result row) as modified
grep -qx requirements-lock.txt .git/info/exclude 2>/dev/null || echo requirements-lock.txt >> .git/info/exclude
echo "setup finished. Next: bash scripts/toubkal_launch.sh <results-folder> --trial"
