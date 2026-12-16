#!/usr/bin/env bash
# LIBERO-MAX simulation side. Differences from sim_server.sh:
#   1. --env libero_max, plus a manifest and a source group
#   2. MAX's overlay environment is mandatory (the top-level `libero` name must
#      point at this group's source tree)
# Usage: sim_server_max.sh <plus|pro> <manifest> <output-dir> <model-port> [extra args...]
set -uo pipefail
GROUP=${1:?plus or pro required}
MANIFEST=${2:?manifest path required}
OUT=${3:?output directory required}
PORT=${4:?model-port}
shift 4

# Repo root: derived from the script location by default; override with LIBERO_ONE_ROOT
R="${LIBERO_ONE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
# conda install location: override with LIBERO_ONE_CONDA; env name with LIBERO_ONE_ENV
CONDA="${LIBERO_ONE_CONDA:-$HOME/miniforge3}"
MAX=$R/repos/LIBERO-MAX
mkdir -p "$OUT/logs" /tmp 2>/dev/null || true

# shellcheck disable=SC1091
source "$CONDA/bin/activate" "${LIBERO_ONE_ENV:-liberofam}" || { echo "failed to activate the conda env"; exit 1; }
cd "$R" || exit 1

export PYTHONPATH="$MAX/scripts/libero_source_overlay:$MAX/src:$R${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=${MUJOCO_GL:-egl}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export PYTHONUNBUFFERED=1
case "$GROUP" in
  plus) export LIBERO_SOURCE_PACKAGE_ROOT="$R/repos/LIBERO-Plus/libero_plus" ;;
  pro)  export LIBERO_SOURCE_PACKAGE_ROOT="$R/worktrees/libero-pro-max/libero"
        export LIBERO_CONFIG_PATH="$R/worktrees/libero-pro-config" ;;
  *) echo "group must be plus or pro"; exit 1 ;;
esac

if [ ! -f "$MANIFEST" ] && [ -f "$MAX/$MANIFEST" ]; then
  MANIFEST="$MAX/$MANIFEST"
fi

WORKERS=${SIM_WORKERS:-}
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
fi
echo "[$(date +%T)] libero_max group=$GROUP workers=$WORKERS manifest=$MANIFEST"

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
        fi
      fi
      sleep 5
    done
  ) &
  PUB_PID=$!
fi

python -u simulation/run.py --env libero_max \
  --manifest "$MANIFEST" --source-group "$GROUP" \
  --output-dir "$OUT" --model-port "$PORT" --workers-per-node "$WORKERS" "$@"
RC=$?
cleanup
printf '%d\n' "$RC" > "$DONE_DIR/rank_${RANK_VAL}.done.tmp.$$"
mv -f "$DONE_DIR/rank_${RANK_VAL}.done.tmp.$$" "$DONE_DIR/rank_${RANK_VAL}.done"
if [ "$WORLD_VAL" -gt 1 ]; then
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
      RC="$r_rc"
    fi
  done
fi
echo "[$(date +%T)] sim_server_max exit code $RC"
exit $RC
