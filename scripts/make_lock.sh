#!/bin/bash
# Write requirements-lock.txt: the exact package versions of the environment that runs the study (gate G3).
# Run it inside the production virtual environment on the cluster, after `pip install -e .` and a passing `pytest`,
# then commit the file. Later installs reproduce it with:  pip install -e . -c requirements-lock.txt
set -euo pipefail
cd "$(dirname "$0")/.."
{
  echo "# qfront-bench lock file, $(date '+%Y-%m-%d %H:%M'), host $(hostname)"
  echo "# python $(python -c 'import sys; print(sys.version.split()[0])'), commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  python -m pip freeze --exclude-editable
} > requirements-lock.txt
echo "wrote requirements-lock.txt ($(grep -vc '^#' requirements-lock.txt) packages)"
