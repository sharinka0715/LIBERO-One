"""Correct malformed `(:target ...)` entries in LIBERO-RECOVER scene bddl files.

libero_object scenes use the problem `libero_floor_manipulation` (the work
surface is the floor), but the released recovery scenes write every region's
target as `main_table` (the tabletop default) where the original writes
`floor`. The floor problem's `mapping_inv` has no `main_table`, so
`bddl_base_domain.py:620` raises `KeyError: 'main_table'`.

Rule: take the target used by **the upstream original bddl of the same task**
as ground truth -- when the original uses exactly one target and the scene uses
one the original does not, substitute throughout the file. Only
`(:target ...)` is touched; everything else is left byte for byte.

Results go to `<scenes_root>/scenes_fixed/`, layered on top of the previous two
fixes.

Usage: python -u -I scripts/fix_recover_targets.py [--apply]
"""
import argparse
import re
from collections import Counter
import os
from pathlib import Path

ROOT = Path(
    os.environ.get("LIBERO_RECOVER_SCENES")
    or os.environ.get("LIBERO_REC_SCENES_ROOT")
    or (Path(__file__).resolve().parents[1] / "hf_downloads" / "recover_scenes")
)
SRC = ROOT / "scenes"
DST = ROOT / "scenes_fixed"
ORIG = (Path(__file__).resolve().parents[1]
        / "repos" / "LIBERO" / "libero_orig" / "libero" / "bddl_files")
TARGET = re.compile(r"\(:target\s+(\w+)\s*\)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    if not SRC.is_dir():
        raise SystemExit(f"ERROR: recover scenes directory not found: {SRC}")
    pairs = Counter()
    nscene = nfail = 0
    pending: list[tuple[Path, str]] = []
    for p in SRC.rglob("*.bddl"):
        cur = DST / p.relative_to(SRC)
        txt = (cur if cur.exists() else p).read_text(encoding="utf-8")
        used = set(TARGET.findall(txt))
        rel = p.relative_to(SRC)
        orig = ORIG / rel.parts[0] / f"{rel.parts[1]}.bddl"
        if not orig.exists():
            nfail += 1
            continue
        want = set(TARGET.findall(orig.read_text(encoding="utf-8")))
        wrong = used - want      # targets the scene uses that the original does not
        absent = want - used     # targets the original uses that the scene does not
        if len(wrong) != 1:
            continue
        w = next(iter(wrong))
        if len(absent) == 1:
            good = next(iter(absent))
        elif w == "main_table" and "floor" in want:
            good = "floor"
        else:
            continue
        new, n_sub = re.subn(rf"\(:target\s+{re.escape(w)}\s*\)", f"(:target {good})", txt)
        new = re.sub(rf"\b{re.escape(w)}_([a-z0-9_]+_region)\b", rf"{good}_\1", new)
        if not n_sub and new == txt:
            continue
        pairs[f"{w} → {good}"] += 1
        nscene += 1
        pending.append((cur, new))
    if nfail > 0:
        raise SystemExit(f"ERROR: {nfail} scenes missing upstream reference BDDL; aborted without writing")
    if args.apply:
        for cur, new in pending:
            cur.parent.mkdir(parents=True, exist_ok=True)
            tmp = cur.with_suffix(".bddl.tmp")
            tmp.write_text(new, encoding="utf-8")
            os.replace(tmp, cur)
    print(f"scenes with targets corrected: {nscene}"
          f"{', written to ' + str(DST) if args.apply else ', not written (pass --apply)'}")
    for k, v in pairs.most_common(): print(f"   {v:5d}  {k}")


if __name__ == "__main__":
    main()
