#!/usr/bin/env bash
# Download external evaluation assets for LIBERO-PRO and LIBERO-Pro2.0, unpack
# them into their corresponding package directories, and run Pro2.0 asset path
# patching. For LIBERO-Plus (6.4 GB) use scripts/copy_plus_assets.sh; for
# LIBERO-RECOVER download ModelScope ataier/LIBERO_Recovery_FailureScenes and
# run scripts/fix_recover_{bddl,regions,targets}.py --apply.
set -euo pipefail

R0="${LIBERO_ONE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CONDA_BASE="${LIBERO_ONE_CONDA:-$HOME/miniforge3}"
ENV_NAME="${LIBERO_ONE_ENV:-liberofam}"
PY="${LIBERO_ONE_PYTHON:-$CONDA_BASE/envs/$ENV_NAME/bin/python}"
if [ ! -x "$PY" ]; then
  echo "ERROR: target python not found: $PY" >&2
  exit 1
fi
export HF_HOME="${HF_HOME:-$R0/.hf_cache}"
R="$R0/repos"
D="$R0/hf_downloads"
mkdir -p "$D"

hf_dl() {
  local repo_id="$1" dst="$2"
  "$PY" -u -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='$repo_id', repo_type='dataset', local_dir='$dst')"
}

echo "[$(date +%T)] === 1/2 downloading & deploying zhouxueyang/LIBERO-Pro (~11 MB)"
hf_dl "zhouxueyang/LIBERO-Pro" "$D/LIBERO-Pro"
if [ -f "$D/LIBERO-Pro/SHA256SUMS.txt" ]; then
  (cd "$D/LIBERO-Pro" && sha256sum -c SHA256SUMS.txt >/dev/null) \
    || { echo "ERROR: LIBERO-Pro SHA256SUMS verification failed" >&2; exit 1; }
fi
PRO_PKG="$R/LIBERO-PRO/libero_pro/libero"
for sub in bddl_files init_files; do
  [ -d "$D/LIBERO-Pro/$sub" ] || { echo "ERROR: missing $D/LIBERO-Pro/$sub" >&2; exit 1; }
  mkdir -p "$PRO_PKG/$sub"
  cp -a "$D/LIBERO-Pro/$sub/." "$PRO_PKG/$sub/"
done

echo "[$(date +%T)] === 2/2 downloading & deploying zhouxueyang/LIBERO-Pro2.0-Eval (~462 MB)"
hf_dl "zhouxueyang/LIBERO-Pro2.0-Eval" "$D/LIBERO-Pro2.0-Eval"
PRO2_ROOT="$R/LIBERO-Pro2.0"
PRO2_ASSETS_DST="$PRO2_ROOT/simulator-source/libero_pro2/libero/assets"
[ -f "$D/LIBERO-Pro2.0-Eval/assets.zip" ] || { echo "ERROR: missing assets.zip" >&2; exit 1; }
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
# assets.zip has top-level assets/... ; strip the leading assets/ layer
unzip -qo "$D/LIBERO-Pro2.0-Eval/assets.zip" -d "$STAGE/a"
[ -d "$STAGE/a/assets" ] || { echo "ERROR: unexpected assets.zip layout" >&2; exit 1; }
mkdir -p "$PRO2_ASSETS_DST"
cp -a "$STAGE/a/assets/." "$PRO2_ASSETS_DST/"
# Keep the Git-pinned task_manifest.json, split & BDDLs in $PRO2_ROOT/assets/
# (HF evaluation.zip uses older server D20/D21 numbering vs Git paper D19/D20).
[ -f "$PRO2_ROOT/assets/task_manifest.json" ] && [ -d "$PRO2_ROOT/assets/bddl" ] || {
  echo "ERROR: missing Git-pinned Pro2.0 manifest/bddl under $PRO2_ROOT/assets" >&2; exit 1;
}
"$PY" -u "$R0/scripts/fix_pro2_asset_paths.py" --apply
"$PY" -u -c "
import hashlib, json, pathlib
root = pathlib.Path('$PRO2_ROOT') / 'assets'
m = json.loads((root / 'task_manifest.json').read_text(encoding='utf-8'))
items = m['tasks']
assert len(items) == 1688, f'expected 1688 Pro2.0 tasks, got {len(items)}'
bad = []
for it in items:
    p = root / it['bddl_path']
    if not p.is_file():
        bad.append(('missing', it['bddl_path']))
    elif it.get('bddl_sha256') and hashlib.sha256(p.read_bytes()).hexdigest() != it['bddl_sha256']:
        bad.append(('sha256', it['bddl_path']))
assert not bad, f'Pro2.0 manifest check failed ({len(bad)}): {bad[:3]}'
print(f'verified {len(items)} Pro2.0 Git-pinned manifest BDDL files & SHA-256 digests')
"
echo "[$(date +%T)] DOWNLOAD_AND_DEPLOY_DONE"
