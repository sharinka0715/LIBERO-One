#!/usr/bin/env bash
# End-to-end installer for all 11 upstream LIBERO repositories:
#   1. Clone & checkout pinned commits from scripts/repos.tsv into repos/
#   2. Rename the 10 libero packages via scripts/unify_libero.py
#   3. Editable-install (--no-deps) into the target simulation Python env
#   4. Apply code-level patches (fix_torch_load.py, setup_libero_max.sh)
#   5. Verify all 10 renamed packages import cleanly
# Note: external asset patches (fix_pro2_asset_paths.py, fix_recover_*.py) must
# run AFTER downloading external data (see docs/running.md).
set -euo pipefail

R0="${LIBERO_ONE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CONDA_BASE="${LIBERO_ONE_CONDA:-$HOME/miniforge3}"
ENV_NAME="${LIBERO_ONE_ENV:-liberofam}"
PY="${LIBERO_ONE_PYTHON:-$CONDA_BASE/envs/$ENV_NAME/bin/python}"
if [ ! -x "$PY" ]; then
  echo "ERROR: target python not found: $PY" >&2
  echo "       Run scripts/setup_sim_env.sh or set LIBERO_ONE_CONDA / LIBERO_ONE_ENV / LIBERO_ONE_PYTHON." >&2
  exit 1
fi
R="$R0/repos"
mkdir -p "$R"

echo "[$(date +%T)] step 1/5: cloning pinned upstream repositories from scripts/repos.tsv"
while IFS=$'\t' read -r dir slug commit pkg_root alias; do
  [[ -z "${dir:-}" || "$dir" == \#* ]] && continue
  if [ ! -d "$R/$dir/.git" ]; then
    echo "    cloning $slug -> repos/$dir ($commit)"
    git clone "https://github.com/$slug.git" "$R/$dir"
    git -C "$R/$dir" checkout "$commit"
  else
    cur_head="$(git -C "$R/$dir" rev-parse HEAD)"
    if [ "$cur_head" != "$commit" ]; then
      echo "ERROR: repos/$dir HEAD=$cur_head does not match pinned $commit in scripts/repos.tsv" >&2
      exit 1
    fi
    echo "    exists repos/$dir ($commit ok)"
  fi
done < "$R0/scripts/repos.tsv"

echo "[$(date +%T)] step 2/5: renaming top-level libero packages"
"$PY" -u "$R0/scripts/unify_libero.py" --all

echo "[$(date +%T)] step 3/5: editable-installing 10 renamed packages (--no-deps)"
while IFS=$'\t' read -r dir slug commit pkg_root alias; do
  [[ -z "${dir:-}" || "$dir" == \#* || "$alias" == "-" ]] && continue
  echo "    installing $alias ($dir/$pkg_root)"
  "$PY" -m pip install -q --no-deps -e "$R/$dir/$pkg_root"
done < "$R0/scripts/repos.tsv"

echo "[$(date +%T)] step 4/5: applying code-level patches (torch.load + env_wrapper reset + MAX worktree)"
bash "$R0/scripts/setup_libero_max.sh"
"$PY" -u "$R0/scripts/fix_torch_load.py"
"$PY" -u "$R0/scripts/fix_env_wrapper_reset.py"

echo "[$(date +%T)] step 5/5: import & init-state self-check"
"$PY" -u -c "
import importlib, os
root = os.path.realpath('$R')
aliases = ['libero_orig','libero_plus','libero_pro','libero_pro2','libero_cf',
           'libero_dyn','libero_para','libero_tl','libero_rec','libero_safe']
for a in aliases:
    mod = importlib.import_module(a + '.libero.benchmark')
    mod_path = os.path.realpath(mod.__file__)
    assert mod_path.startswith(root + os.sep), f'{a} imported from unexpected path: {mod_path}'
    print('    ok  ', a, '->', os.path.relpath(mod_path, root))
import libero_orig.libero.benchmark as bm
s = bm.get_benchmark_dict()['libero_spatial']()
st = s.get_task_init_states(0)
assert len(st) > 0
print('    ok   init_state torch.load verified (n=%d)' % len(st))
"
echo "[$(date +%T)] install_all completed successfully."
