#!/usr/bin/env bash
# Simulation-side entrypoint for a CPU cluster.
# Usage: sim_server.sh <bench> <output-dir> <model-port> [extra run.py args...]
#
# Multi-node grouping relies on WORLD_SIZE / RANK / MASTER_ADDR injected by the
# scheduler. Rank 0 starts the master and writes its reachable address to
# <output-dir>/master_addr.txt, which the model side reads to connect.
set -uo pipefail

BENCH=${1:?bench name required, e.g. libero_orig}
OUT=${2:?output directory required}
PORT=${3:?model-port required}
shift 3

# Repo root: derived from the script location by default; override with LIBERO_ONE_ROOT
R="${LIBERO_ONE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
# conda install location: override with LIBERO_ONE_CONDA; env name with LIBERO_ONE_ENV
CONDA="${LIBERO_ONE_CONDA:-$HOME/miniforge3}"
WORKERS=${SIM_WORKERS:-}

mkdir -p "$OUT/logs"
# robosuite 1.4.0's log_utils unconditionally opens
# logging.FileHandler("/tmp/robosuite.log"), and the macros_private override
# mechanism does not affect it (it reads the robosuite.macros module). On some
# containers /tmp does not exist, so importing robosuite raises
# FileNotFoundError outright.
mkdir -p /tmp 2>/dev/null || true
echo "[$(date +%T)] sim_server starting: bench=$BENCH out=$OUT port=$PORT rank=${RANK:-0}/${WORLD_SIZE:-1}"

# shellcheck disable=SC1091
source "$CONDA/bin/activate" "${LIBERO_ONE_ENV:-liberofam}" || { echo "failed to activate the conda env"; exit 1; }
cd "$R" || exit 1

# CPU nodes have no GPU, so robosuite's egl falls back to Mesa llvmpipe
# software rendering. Measured: the default render thread count beats
# LP_NUM_THREADS=1, so leave it alone.
export MUJOCO_GL=${MUJOCO_GL:-egl}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export PYTHONUNBUFFERED=1

# Worker count defaults to the container's core count, without oversubscribing
# (measured: 41 workers on a 41-core container is already near saturation).
# Note that nproc can return 1 inside a container (cgroup CPU quota), so real
# jobs must pass SIM_WORKERS explicitly; the nproc here is only a local-debug
# fallback.
if [ -z "$WORKERS" ]; then
  WORKERS=$(nproc 2>/dev/null || echo 8)
  if [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ] && [ -r /sys/fs/cgroup/cpu/cpu.cfs_period_us ]; then
    _q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null || echo -1)
    _p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null || echo 100000)
    if [ "${_q:-0}" -gt 0 ] && [ "${_p:-0}" -gt 0 ]; then
      _cg=$(( _q / _p ))
      [ "$_cg" -ge 1 ] && [ "$_cg" -lt "$WORKERS" ] && WORKERS="$_cg"
    fi
  fi
  [ "$WORKERS" -gt 20 ] && WORKERS=20
  if [ "$WORKERS" -le 2 ]; then
    echo "[$(date +%T)] warning: nproc=$WORKERS looks like a cgroup limit rather than the real core count;" \
         "set SIM_WORKERS explicitly or throughput will be very low"
  fi
fi
echo "[$(date +%T)] workers-per-node=$WORKERS  MUJOCO_GL=$MUJOCO_GL"

RANK_VAL="${RANK:-0}"
WORLD_VAL="${WORLD_SIZE:-1}"
RUN_TAG="${SIM_RUN_ID:-w${WORLD_VAL}_${MASTER_ADDR:-local}_${MASTER_PORT:-5557}}"
DONE_DIR="$OUT/.done/${RUN_TAG}"
BARRIER_TIMEOUT="${SIM_BARRIER_TIMEOUT_S:-1800}"
mkdir -p "$DONE_DIR"
rm -f "$DONE_DIR/rank_${RANK_VAL}.done"
[ "$RANK_VAL" = "0" ] && rm -f "$OUT/master_addr.txt"

PUB_PID=""
cleanup() {
  [ -n "$PUB_PID" ] && kill "$PUB_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

if [ -n "${SIM_ADDR_PUBLISH:-}" ] && [ "$RANK_VAL" = "0" ]; then
  mkdir -p "$(dirname "$SIM_ADDR_PUBLISH")"
  (
    while true; do
      if [ -s "$OUT/master_addr.txt" ]; then
        cur=$(cat "$OUT/master_addr.txt")
        if [ "$(cat "$SIM_ADDR_PUBLISH" 2>/dev/null || true)" != "$cur" ]; then
          tmp="${SIM_ADDR_PUBLISH}.tmp.$$"
          printf '%s' "$cur" > "$tmp" && mv -f "$tmp" "$SIM_ADDR_PUBLISH"
          echo "[$(date +%T)] published master address to $SIM_ADDR_PUBLISH: $cur"
        fi
      fi
      sleep 5
    done
  ) &
  PUB_PID=$!
fi

python -u simulation/run.py --env libero_bench \
  --bench "$BENCH" \
  --output-dir "$OUT" \
  --model-port "$PORT" \
  --workers-per-node "$WORKERS" \
  "$@"
RC=$?
cleanup
printf '%d\n' "$RC" > "$DONE_DIR/rank_${RANK_VAL}.done.tmp.$$"
mv -f "$DONE_DIR/rank_${RANK_VAL}.done.tmp.$$" "$DONE_DIR/rank_${RANK_VAL}.done"
if [ "$WORLD_VAL" -gt 1 ]; then
  echo "[$(date +%T)] waiting for exact ranks 0..$((WORLD_VAL - 1)) in $DONE_DIR (timeout ${BARRIER_TIMEOUT}s)..."
  waited=0
  while true; do
    missing=0
    for r in $(seq 0 $((WORLD_VAL - 1))); do
      [ -f "$DONE_DIR/rank_${r}.done" ] || { missing=1; break; }
    done
    [ "$missing" -eq 0 ] && break
    if [ "$waited" -ge "$BARRIER_TIMEOUT" ]; then
      echo "[$(date +%T)] ERROR: barrier timed out after ${BARRIER_TIMEOUT}s" >&2
      exit 124
    fi
    sleep 2; waited=$((waited + 2))
  done
  for r in $(seq 0 $((WORLD_VAL - 1))); do
    r_rc=$(cat "$DONE_DIR/rank_${r}.done" 2>/dev/null || echo 1)
    if [ "${r_rc:-1}" -ne 0 ] && [ "$RC" -eq 0 ]; then
      echo "[$(date +%T)] rank $r failed with exit code $r_rc" >&2
      RC="$r_rc"
    fi
  done
fi
echo "[$(date +%T)] sim_server exit code $RC"
exit $RC
