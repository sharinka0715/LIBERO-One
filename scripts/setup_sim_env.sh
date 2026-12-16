#!/usr/bin/env bash
# Create the simulation-side conda env and install shared dependencies.
# Run `bash scripts/install_all.sh` afterwards to clone, rename, install, and
# patch the 11 upstream LIBERO repositories.
#   bash scripts/setup_sim_env.sh
set -euo pipefail
CONDA_BASE="${LIBERO_ONE_CONDA:-$HOME/miniforge3}"
ENV_NAME="${LIBERO_ONE_ENV:-liberofam}"
R="${LIBERO_ONE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="$CONDA_BASE/envs/$ENV_NAME/bin/python"

echo "[$(date +%T)] step 1/3: creating conda env $ENV_NAME (python 3.10)"
if [ -x "$PY" ]; then
  echo "    already exists, skipping creation"
else
  "$CONDA_BASE/bin/conda" create -y -n "$ENV_NAME" python=3.10
fi
[ -x "$PY" ] || { echo "env creation failed, exiting"; exit 1; }

echo "[$(date +%T)] step 2/3: installing simulation dependencies"
"$PY" -m pip install -q --upgrade pip
"$PY" -m pip install -q \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -r "$R/requirements-sim.txt" -r "$R/requirements-sim-extra.txt"

echo "[$(date +%T)] step 3/3: core dependency import self-check"
"$PY" -u -c "
import importlib, sys
bad = []
for m in ['zmq', 'msgpack', 'imageio', 'imageio_ffmpeg', 'mujoco', 'robosuite', 'bddl', 'torch', 'cv2', 'wand']:
    try:
        importlib.import_module(m)
        print('    ok  ', m)
    except Exception as e:
        bad.append(m)
        print('    FAIL', m, type(e).__name__, str(e)[:120])
if bad:
    print('self-check failures:', bad)
    sys.exit(1)
"
echo "[$(date +%T)] done. Next run: bash scripts/install_all.sh"
