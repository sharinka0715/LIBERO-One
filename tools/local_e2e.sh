#!/usr/bin/env bash
# Local end-to-end smoke test: the simulator plus your own model client, over a
# few episodes, to validate the whole loop.
#
# Usage: local_e2e.sh <bench> <output-dir> <port> -- <client command...>
#   Arguments before -- go to run.py; everything after it is the full command
#   that starts the model side. The script appends --master-addr-file and
#   --model-port to the client command automatically.
#
# Example:
#   tools/local_e2e.sh libero_orig /tmp/t1 6101 \
#     --suites libero_spatial --task-ids 0 --num-trials 1 \
#     -- python -u models/client_example.py --exec-steps 10 --horizon 10
#
# Note: the client command runs in **your current shell environment**; this
# script does not activate conda for it, because the model side usually lives in
# a different environment from the simulator (models want GPU torch/jax, the
# simulator wants robosuite). So either activate your model environment first,
# or spell out the full path to python in the command. To run the bundled
# models/client_example.py, use the simulation env's python (it needs pyzmq).
set -uo pipefail
BENCH=${1:?bench name required}; OUT=${2:?output directory required}; PORT=${3:?model-port required}; shift 3
# Use -- to separate run.py's arguments from the client command
SIM_ARGS=(); CLIENT_CMD=()
while [ $# -gt 0 ]; do
  if [ "$1" = "--" ]; then shift; CLIENT_CMD=("$@"); break; fi
  SIM_ARGS+=("$1"); shift
done
[ ${#CLIENT_CMD[@]} -eq 0 ] && { echo "missing -- <client command>"; exit 2; }
# Repo root: derived from the script location by default; override with LIBERO_ONE_ROOT
R="${LIBERO_ONE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
mkdir -p "$OUT"
# Gotcha: the master binds two ports -- env-ROUTER (workers connect there, from
# MASTER_PORT, default 5557) and model-ROUTER (the model side connects there,
# i.e. $PORT here). Running several tests locally, changing only $PORT is not
# enough: MASTER_PORT must change too, or the second master exits with
# "Address already in use" while the client still connects to a dead port and
# never receives an obs -- which looks like no progress after "first observation
# sent to the model".
ENV_PORT=${MASTER_PORT:-$((PORT - 1))}
rm -f "$OUT/master_addr.txt"
SIM=""
cleanup() {
  if [ -n "$SIM" ] && kill -0 "$SIM" 2>/dev/null; then
    kill -- -"$SIM" 2>/dev/null || kill "$SIM" 2>/dev/null || true
    wait "$SIM" 2>/dev/null || true
  fi
}
trap cleanup INT TERM
echo "[$(date +%T)] starting simulator: bench=$BENCH env-port=$ENV_PORT model-port=$PORT -> $OUT/sim.log"
setsid env MASTER_PORT="$ENV_PORT" SIM_WORKERS="${SIM_WORKERS:-4}" \
    bash "$R/cloud/sim_server.sh" "$BENCH" "$OUT" "$PORT" "${SIM_ARGS[@]+"${SIM_ARGS[@]}"}" \
    > "$OUT/sim.log" 2>&1 &
SIM=$!
echo "$SIM" > "$OUT/sim.pid"
for _ in $(seq 1 60); do
  [ -s "$OUT/master_addr.txt" ] && break
  kill -0 "$SIM" 2>/dev/null || { echo "simulator exited early; see $OUT/sim.log"; exit 1; }
  sleep 1
done
if [ ! -s "$OUT/master_addr.txt" ]; then
  echo "ERROR: $OUT/master_addr.txt did not appear within 60s; see $OUT/sim.log" >&2
  cleanup
  exit 1
fi
echo "[$(date +%T)] starting model side: ${CLIENT_CMD[*]} -> $OUT/client.log"
( cd "$R" && "${CLIENT_CMD[@]}" \
    --master-addr-file "$OUT/master_addr.txt" --model-port "$PORT" ) \
  > "$OUT/client.log" 2>&1
CRC=$?
echo "[$(date +%T)] client exit code $CRC"
if [ "$CRC" -ne 0 ]; then
  echo "[$(date +%T)] client failed; stopping simulator"
  cleanup
  exit "$CRC"
fi
wait "$SIM"; SRC=$?
echo "[$(date +%T)] simulator exit code $SRC"
echo "=== results ==="
grep -E "success|round finished|per suite" "$OUT/sim.log" | tail -12 || true
echo "=== results.jsonl lines: $(wc -l < "$OUT/results.jsonl" 2>/dev/null || echo 0)"
exit "$SRC"
