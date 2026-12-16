"""Normalise the `:objects` block of LIBERO-RECOVER scene bddl files.

The released recovery scenes split same-category objects one per line::

    plate_1 - plate
    plate_2 - plate

but LIBERO's parser (`bddl_utils.robosuite_parse_problem`) builds a dict keyed
by **category**, so a second occurrence of a category overwrites the first ->
`objects` ends up as `{'plate': ['plate_2']}`, and env construction raises
`KeyError: 'plate_1'` from `objects_dict['plate_1']`. The upstream original
writes `plate_1 plate_2 - plate` on one line, which is why it is unaffected.

This script merges same-category entries back onto one line, matching upstream
semantics, and writes the result to
`<scenes_root>/scenes_fixed/<same relative path>` without touching the
original data.

Usage: python -u -I scripts/fix_recover_bddl.py [--apply]
"""
import argparse
import re
import sys
from collections import OrderedDict
import os
from pathlib import Path

ROOT = Path(
    os.environ.get("LIBERO_RECOVER_SCENES")
    or os.environ.get("LIBERO_REC_SCENES_ROOT")
    or (Path(__file__).resolve().parents[1] / "hf_downloads" / "recover_scenes")
)
SRC = ROOT / "scenes"
DST = ROOT / "scenes_fixed"
OBJ_LINE = re.compile(r"^\s*([A-Za-z0-9_ ]+?)\s+-\s+(\S+)\s*$")


def normalize(text: str):
    """Return (new text, whether changed). Only the `(:objects ...)` block is touched."""
    lines = text.splitlines(keepends=True)
    try:
        i = next(k for k, l in enumerate(lines) if l.strip().startswith("(:objects"))
    except StopIteration:
        return text, False
    try:
        j = next(k for k in range(i + 1, len(lines)) if lines[k].strip() == ")")
    except StopIteration:
        return text, False
    groups = OrderedDict()
    extras = []
    indent = "    "
    for l in lines[i + 1:j]:
        stripped = l.strip()
        if not stripped or stripped.startswith(";"):
            extras.append(l)
            continue
        m = OBJ_LINE.match(l)
        if not m:
            return text, False
        names, cat = m.group(1).split(), m.group(2)
        indent = l[:len(l) - len(l.lstrip())]
        bucket = groups.setdefault(cat, [])
        for nm in names:
            if nm not in bucket:
                bucket.append(nm)
    body = [f"{indent}{' '.join(v)} - {k}\n" for k, v in groups.items()] + extras
    if body == lines[i + 1:j]:
        return text, False
    return "".join(lines[:i + 1] + body + lines[j:]), True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="actually write scenes_fixed/")
    args = ap.parse_args()
    if not SRC.is_dir():
        raise SystemExit(f"ERROR: recover scenes directory not found: {SRC}")
    total = changed = 0
    for p in SRC.rglob("*.bddl"):
        total += 1
        out = DST / p.relative_to(SRC)
        txt = (out if out.exists() else p).read_text(encoding="utf-8")
        new, did = normalize(txt)
        if not did:
            continue
        changed += 1
        if args.apply:
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".bddl.tmp")
            tmp.write_text(new, encoding="utf-8")
            os.replace(tmp, out)
        if changed <= 2:
            print(f"--- sample {p.relative_to(SRC)}", flush=True)
            print("    corrected :objects block:")
            for l in new.splitlines():
                if " - " in l and l.startswith("    "):
                    print("      " + l.strip())
    if total == 0:
        raise SystemExit(f"ERROR: scanned 0 bddl files under {SRC}")
    print(f"scanned {total} bddl files, {changed} need correction"
          f" ({100.0 * changed / max(total, 1):.1f}%)"
          f"{', written to ' + str(DST) if args.apply else ', not written (pass --apply)'}")


if __name__ == "__main__":
    main()
