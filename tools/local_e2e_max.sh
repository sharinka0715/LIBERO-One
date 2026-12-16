#!/usr/bin/env bash
# Local end-to-end smoke test for LIBERO-MAX (paired protocol: one case runs
# both the control and intervention arms).
#
# Usage: local_e2e_max.sh <plus|pro> <manifest> <output-dir> <port> -- <client command...>
#
# Example:
#   tools/local_e2e_max.sh plus repos/LIBERO-MAX/benchmark/lite/libero_max_lite.json /tmp/m1 6101 \
#     --max-cases 1 --instruction strip -- python -u models/client_example.py --exec-steps 5 --horizon 5
#
# Note: the client command runs in **your current shell environment**; this
# script does not activate conda for it, because the model side usually lives in
# a different environment from the simulator (models want GPU torch/jax, the
# simulator wants robosuite). So either activate your model environment first,
# or spell out the full path to python in the command. To run the bundled
# models/client_example.py, use the simulation env's python (it needs pyzmq).
set -uo pipefail
GROUP=${1:?plus or pro required}; MANIFEST=${2:?manifest required}; OUT=${3:?output directory required}; PORT=${4:?model-port required}; shift 4
SIM_ARGS=(); CLIENT_CMD=()
while [ $# -gt 0 ]; do
  if [ "$1" = "--" ]; then shift; CLIENT_CMD=("$@"); break; fi
  SIM_ARGS+=("$1"); shift
done
[ ${#CLIENT_CMD[@]} -eq 0 ] && { echo "missing -- <client command>"; exit 2; }
# Repo root: derived from the script location by default; override with LIBERO_ONE_ROOT
R="${LIBERO_ONE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
mkdir -p "$OUT"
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
echo "[$(date +%T)] starting simulator: group=$GROUP env-port=$ENV_PORT model-port=$PORT"
setsid env MASTER_PORT="$ENV_PORT" SIM_WORKERS="${SIM_WORKERS:-2}" \
    bash "$R/cloud/sim_server_max.sh" "$GROUP" "$MANIFEST" "$OUT" "$PORT" "${SIM_ARGS[@]+"${SIM_ARGS[@]}"}" \
    > "$OUT/sim.log" 2>&1 &
SIM=$!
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
echo "[$(date +%T)] starting model side: ${CLIENT_CMD[*]}"
( cd "$R" && "${CLIENT_CMD[@]}" \
    --master-addr-file "$OUT/master_addr.txt" --model-port "$PORT" ) \
  > "$OUT/client.log" 2>&1
CRC=$?
echo "[$(date +%T)] client exit code $CRC"
if [ "$CRC" -ne 0 ]; then
  cleanup
  exit "$CRC"
fi
wait "$SIM"; SRC=$?
echo "[$(date +%T)] simulator exit code $SRC"
echo "=== results ==="
grep -E "Base |paired|trigger_unreached|round finished|regression" "$OUT/sim.log" | tail -10 || true
echo "=== results.jsonl lines: $(wc -l < "$OUT/results.jsonl" 2>/dev/null || echo 0)"
exit "$SRC"
