# Runs ON the server: stops the preliminary experiment (its own process group only; nothing else is touched).
# Finished target dimensions are kept; running server_setup.sh again resumes from them.
pid=$(pgrep -f '^bash /opt/cmq/job\.sh' | head -1)
[ -n "$pid" ] || { echo "not running"; exit 0; }
pkill -TERM -g "$pid"; sleep 5
if pgrep -g "$pid" >/dev/null; then pkill -KILL -g "$pid"; sleep 2; fi
pgrep -g "$pid" >/dev/null && echo "some processes are still running" || echo "stopped"
