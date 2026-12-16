#!/bin/bash
# Run a command under a given source group's environment.
# Usage: bash tools/run_max_group.sh <plus|pro> <command...>
#
# MAX's overlay points the top-level `libero` name at
# LIBERO_SOURCE_PACKAGE_ROOT. The two groups have different registries and data
# roots and must run in separate processes.
set -euo pipefail
# Repo root: derived from the script location by default; override with LIBERO_ONE_ROOT
R="${LIBERO_ONE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MAX=$R/repos/LIBERO-MAX
group=$1; shift

export PYTHONPATH="$MAX/scripts/libero_source_overlay:$MAX/src:$R${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=${MUJOCO_GL:-egl}
case "$group" in
  plus)
    # Our renamed libero_plus already carries in-package bddl/init/assets paths
    export LIBERO_SOURCE_PACKAGE_ROOT="$R/repos/LIBERO-Plus/libero_plus"
    ;;
  pro)
    export LIBERO_SOURCE_PACKAGE_ROOT="$R/worktrees/libero-pro-max/libero"
    export LIBERO_CONFIG_PATH="$R/worktrees/libero-pro-config"
    ;;
  *) echo "group must be plus or pro"; exit 1 ;;
esac
exec "$@"
