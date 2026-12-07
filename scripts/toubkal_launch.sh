#!/bin/bash
# Launch (or continue) the study on Toubkal from a login node. Everything is written under <results-folder>.
#
#   bash scripts/toubkal_launch.sh <results-folder> --trial    one timing task on a seed no study run uses (999)
#   bash scripts/toubkal_launch.sh <results-folder>            the core at R = 2, 4, 8: create, download data, submit
#   bash scripts/toubkal_launch.sh <results-folder> --all-R    afterwards: add R = 16 to the same tasks (exploratory)
#   bash scripts/toubkal_launch.sh <results-folder> --fresh    replication: 12 datasets of the audited cells, 8 reductions,
#                                                              fresh seeds 301-310, R = 2, 4, 8 (campaign "fresh")
#
# Safe to run again: finished target dimensions are never recomputed, and nothing is submitted while jobs of the
# campaign are still queued. Account, partition and limits can be overridden by the variables below.
set -euo pipefail
OUT=${1:?usage: toubkal_launch.sh <results-folder> [--trial | --all-R]}
MODE=${2:-core}
ACCOUNT=${ACCOUNT:-OCP_SOL-KIQBQGQFHK8-DEFAULT-CPU}
PARTITION=${PARTITION:-compute}
MAX_CONCURRENT=${MAX_CONCURRENT:-200}
ARRAY_MAX=${ARRAY_MAX:-1000}
repo=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
[ -x "$repo/.venv/bin/qfront-campaign" ] || { echo "run scripts/toubkal_setup.sh first"; exit 1; }
if [ -n "$(git -C "$repo" status --porcelain --untracked-files=no -- . ':!requirements-lock.txt')" ]; then
  echo "the code has uncommitted changes: every result must name the commit that produced it"; exit 1
fi
cd "$repo"
export PATH=$repo/.venv/bin:$PATH QFRONT_CAMPAIGNS=$OUT/campaigns QFRONT_DATA_HOME=$OUT/data_cache

case "$MODE" in
  core|--all-R) name=core; init=(--seeds 1-10 --primary-extra-seeds 11-20) ;;
  --trial)      name=trial; init=(--seeds 999 --datasets Bioresponse --dr pca) ;;
  --fresh)      name=fresh   # the 12 datasets that hold the 41 audited cells (protocol deviation log, 2026-12-07)
                init=(--seeds ${FRESH_SEEDS:-301-310} --datasets churn climate-model-simulation-crashes credit-g
                      cylinder-bands kc1 kr-vs-kp ozone-level-8hr pc1 pc3 pc4 qsar-biodeg sick) ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac
if [ "$MODE" = --all-R ]; then
  [ -d "$QFRONT_CAMPAIGNS/core" ] || { echo "no core campaign in $OUT yet"; exit 1; }
  STOP=null; MEM=${MEM:-8G}; TIME=${TIME:-35:50:00}
elif [ "$MODE" = --fresh ]; then
  STOP=8; MEM=${MEM:-3G}; TIME=${TIME:-06:00:00}
elif [ "$MODE" = --trial ]; then
  STOP=${STOP:-8}; MEM=${MEM:-8G}; TIME=${TIME:-35:50:00}
else
  STOP=8; MEM=${MEM:-3G}; TIME=${TIME:-23:50:00}
fi
[ -d "$QFRONT_CAMPAIGNS/$name" ] || qfront-campaign init "$name" "${init[@]}"

STOP=$STOP MEM=$MEM TIME=$TIME ACCOUNT=$ACCOUNT PARTITION=$PARTITION MAX_CONCURRENT=$MAX_CONCURRENT \
ARRAY_MAX=$ARRAY_MAX REPO=$repo OUT=$OUT "$repo/.venv/bin/python" - "$QFRONT_CAMPAIGNS/$name/campaign.yaml" <<'PY'
import os, sys, yaml
e, path = os.environ, sys.argv[1]
c = yaml.safe_load(open(path))
c["slurm"].update(partition=e["PARTITION"], account=e["ACCOUNT"], time=e["TIME"], mem=e["MEM"], cpus_per_task=1,
                  max_concurrent=int(e["MAX_CONCURRENT"]), array_max=int(e["ARRAY_MAX"]))
c["setup"] = [f'export PATH="{e["REPO"]}/.venv/bin:$PATH"']
c["data_home"] = f'{e["OUT"]}/data_cache'
c["stop_after_R"] = None if e["STOP"] == "null" else int(e["STOP"])
yaml.safe_dump(c, open(path, "w"), sort_keys=False)
PY
qfront-campaign prefetch "$name"
qfront-campaign submit "$name"
echo
echo "progress:   QFRONT_CAMPAIGNS=$QFRONT_CAMPAIGNS .venv/bin/qfront-campaign status $name"
echo "results in: $QFRONT_CAMPAIGNS/$name/results/"
