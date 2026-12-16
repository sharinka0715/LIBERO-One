#!/bin/bash
# Prerequisites for LIBERO-MAX: a PRO branch worktree plus path configuration
# for the two source groups.
#
# Why a worktree: of MAX's 2400 PRO-derived cases, 1440 fall into the six new
# categories 01/02/04/05/06/07_*, whose bddl files all contain
# :perturbation_config. Only branch 2b910b5b (codex/pr1-bddl-robustness) has the
# envs/{perturbation_config,robustness_perturbations}.py that can parse it.
# On master (eafdb80, which is what libero_pro installs), encountering that
# group merely prints "not recognized" and then silently loads the unperturbed
# scene -- no error, but wrong results.
set -euo pipefail
# Repo root: derived from the script location by default; override with LIBERO_ONE_ROOT
R="${LIBERO_ONE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PRO_REV=2b910b5b5f53016bef9907632f6f840f1ce2229c
WT=$R/worktrees/libero-pro-max

if [ ! -d "$WT" ]; then
  git -C "$R/repos/LIBERO-PRO" worktree add "$WT" "$PRO_REV"
else
  CUR_REV="$(git -C "$WT" rev-parse HEAD)"
  if [ "$CUR_REV" != "$PRO_REV" ]; then
    echo "ERROR: $WT is at $CUR_REV, expected $PRO_REV" >&2
    exit 1
  fi
fi
PKG=$WT/libero/libero
for f in assets envs/perturbation_config.py envs/robustness_perturbations.py; do
  [ -e "$PKG/$f" ] || { echo "worktree is missing $f"; exit 1; }
done
CONDA_BASE="${LIBERO_ONE_CONDA:-$HOME/miniforge3}"
ENV_NAME="${LIBERO_ONE_ENV:-liberofam}"
PY="${LIBERO_ONE_PYTHON:-$CONDA_BASE/envs/$ENV_NAME/bin/python}"
[ -x "$PY" ] || PY="$(command -v python3 || command -v python)"
"$PY" -u "$R/scripts/fix_torch_load.py"
"$PY" -u "$R/scripts/fix_env_wrapper_reset.py"

# PRO group: bddl/init come from the downloaded and merged copy
# (HF zhouxueyang/LIBERO-Pro), while the runtime code comes from the branch
# worktree.
PRO_DATA=$R/repos/LIBERO-PRO/libero_pro/libero
CFG=$R/worktrees/libero-pro-config
mkdir -p "$CFG"
cat > "$CFG/config.yaml" << YAML
benchmark_root: $PKG
bddl_files: $PRO_DATA/bddl_files
init_states: $PRO_DATA/init_files
datasets: $PRO_DATA
assets: $PKG/assets
YAML

echo "PRO worktree : $WT ($(git -C "$WT" rev-parse --short HEAD))"
echo "PRO config   : $CFG/config.yaml"
echo "The Plus group needs no config: the renamed libero_plus already defaults to in-package paths"
