"""Add weights_only=False to the torch.load calls that read init_states inside
the libero packages.

As of torch 2.6, torch.load's weights_only default flipped from False to True,
and LIBERO's .pruned_init files are numpy pickles, so the new default raises
UnpicklingError. libero_dyn / libero_para / libero_rec already did this
themselves upstream; this script brings the rest in line with those three.

Note that weights_only=False executes code inside the pickle. These files ship
with the benchmarks and are trusted in this setting; re-evaluate if you point
the loader at init files from elsewhere.

Usage: python -u scripts/fix_torch_load.py [--dry-run]
"""

import argparse
import os
import re
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPOS = os.path.join(ROOT_DIR, "repos")
SPECS = [
    ("libero_orig", "LIBERO", "."), ("libero_plus", "LIBERO-Plus", "."),
    ("libero_pro", "LIBERO-PRO", "."), ("libero_pro2", "LIBERO-Pro2.0", "simulator-source"),
    ("libero_cf", "LIBERO-CF", "."), ("libero_dyn", "LIBERO-Dynamic", "."),
    ("libero_para", "LIBERO-Para", "."),
    ("libero_tl", "LIBERO-OOD", "third_party/modified_libero"),
    ("libero_rec", "LIBERO-RECOVER", "LIBERO"), ("libero_safe", "SafeLIBERO", "safelibero"),
]
EXTRA_DIRS = [
    ("pro_max_wt", os.path.join(ROOT_DIR, "worktrees", "libero-pro-max", "libero")),
]

# Only patch loads related to init_states, never those loading model weights
PAT = re.compile(r"torch\.load\(\s*(init_states_path|init_state_path|load_path|in_path|out_path)\s*\)")


def patch_file(path, dry):
    try:
        src = open(path, encoding="utf-8").read()
    except OSError:
        return 0
    out, n = PAT.subn(lambda m: f"torch.load({m.group(1)}, weights_only=False)", src)
    if n and not dry:
        open(path, "w", encoding="utf-8").write(out)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    total = 0
    targets = [(alias, os.path.join(REPOS, repo, root, alias)) for alias, repo, root in SPECS]
    targets.extend((name, path) for name, path in EXTRA_DIRS if os.path.isdir(path))
    for alias, base in targets:
        hits = []
        for dp, dns, fns in os.walk(base):
            dns[:] = [d for d in dns if d not in (".git", "__pycache__", "assets")]
            for fn in fns:
                if not fn.endswith(".py"):
                    continue
                p = os.path.join(dp, fn)
                n = patch_file(p, a.dry_run)
                if n:
                    hits.append(f"{os.path.relpath(p, base)}({n})")
                    total += n
        tag = "[dry-run] " if a.dry_run else ""
        print(f"{tag}{alias:13s} patched {len(hits)} files: {', '.join(hits) or 'nothing to change'}", flush=True)
    print(f"\n{total} call sites in total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
