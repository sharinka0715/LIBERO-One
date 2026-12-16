"""Fix the asset relative paths in LIBERO-Pro2.0 that the package rename broke.

Background: `perturbation_assets/adapted/**/*.xml` references vendor meshes by
walking 7 levels up to `simulator-source/` and then appending
`libero/libero/...` -- i.e. it **hardcodes the package directory being named
libero**. Once `simulator-source/libero` is renamed to `libero_pro2`, that path
points at a directory that does not exist and MuJoCo fails on load. Measured:
this crashed 96 of the 1688 episodes (the S10/D03/S11/S06 object-swap cases).

The fix is not to replace `libero` with `libero_pro2` (which would break again
on the next rename) but to make the path **relative to each xml's own
location**: from `adapted/<set>/<object>/x.xml` back up to
`perturbation_assets/` and then into `vendor/`, independent of any ancestor
directory name.

Usage:
    python -u scripts/fix_pro2_asset_paths.py            # dry run
    python -u scripts/fix_pro2_asset_paths.py --apply    # write changes
"""
from __future__ import annotations

import argparse
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(
    REPO, "repos/LIBERO-Pro2.0/simulator-source/libero_pro2/libero/assets",
    "perturbation_assets")

# Of the form ../../../../../../../libero/libero/assets/perturbation_assets/
PAT = re.compile(r'(?:\.\./)+libero/libero/assets/perturbation_assets/')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    if not os.path.isdir(ASSETS):
        sys.exit(f"asset directory not found: {ASSETS}")

    changed = total_hits = 0
    missing_after = []
    for root, _dirs, files in os.walk(ASSETS):
        for fn in files:
            if not fn.endswith(".xml"):
                continue
            path = os.path.join(root, fn)
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
            if not PAT.search(text):
                continue
            # Relative prefix from this xml's directory back to perturbation_assets/
            rel = os.path.relpath(ASSETS, root)
            prefix = rel.replace(os.sep, "/") + "/"
            new, n = PAT.subn(prefix, text)
            total_hits += n
            changed += 1
            print(f"  {os.path.relpath(path, ASSETS)}: {n} sites -> {prefix}")
            # Verify the referenced files really exist after substitution
            for m in re.finditer(r'file="([^"]+)"', new):
                tgt = os.path.normpath(os.path.join(root, m.group(1)))
                if not os.path.exists(tgt):
                    missing_after.append(os.path.relpath(tgt, REPO))
            if args.apply:
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(new)

    print(f"\n{'applied' if args.apply else 'dry run'}: {changed} xml files, {total_hits} references")
    if missing_after:
        print(f"WARNING: {len(missing_after)} target files still missing after substitution:")
        for p in missing_after[:10]:
            print("   ", p)
    else:
        print("OK: every referenced file exists after substitution")


if __name__ == "__main__":
    main()
