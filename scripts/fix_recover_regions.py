"""Restore region definitions missing from LIBERO-RECOVER scene bddl files.

In 108 of 4803 scenes (2.2%) the `:regions` block was regenerated and lost
regions the original declared, while `:goal` / `:init` still reference them, so
env construction raises things like
`KeyError: 'living_room_table_plate_right_region'`.

The reference name is `<fixture>_<region>` while the original declares
`<region>` in `:regions`, and the block format is identical on both sides, so
the block is copied straight from **the upstream original bddl of the same
task**. The geometry comes from the authoritative original, not from us.

Results go to `<scenes_root>/scenes_fixed/` (the same directory as the objects
fix from the previous step, appending to it when a corrected copy already
exists). The original data is untouched.

Usage: python -u -I scripts/fix_recover_regions.py [--apply]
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


def regions_section(txt: str):
    """Return (start, close_pos, set of declared region names) via balanced parens."""
    m = re.search(r"\(:regions\b", txt)
    if not m:
        return None
    start = m.start()
    depth = 0
    close_pos = None
    decl: set[str] = set()
    i = start
    n = len(txt)
    while i < n:
        ch = txt[i]
        if ch == ";":
            nl = txt.find("\n", i)
            i = n if nl < 0 else nl + 1
            continue
        if ch == "(":
            depth += 1
            if depth == 2:
                nm = re.match(r"\s*([A-Za-z0-9_]+)", txt[i + 1:i + 96])
                if nm and not nm.group(1).startswith(":"):
                    decl.add(nm.group(1))
        elif ch == ")":
            depth -= 1
            if depth == 0:
                close_pos = i
                break
        i += 1
    if close_pos is None:
        return None
    # Insert at the beginning of the closing ')' line so indentation stays clean
    line_start = txt.rfind("\n", start, close_pos)
    insert_pos = (line_start + 1) if line_start >= 0 else close_pos
    return start, insert_pos, decl


def missing_refs(txt: str, decl):
    body = txt[txt.find("(:init"):] if "(:init" in txt else ""
    refs = set(re.findall(r"\b([a-z0-9_]+_region)\b", body))
    return [r for r in refs if not any(r == d or r.endswith("_" + d) for d in decl)]


def extract_block(orig_txt: str, name: str):
    """Extract the whole `(name ... )` block from the original by balancing parens."""
    m = re.search(r"^(\s{6})\(" + re.escape(name) + r"\b", orig_txt, re.M)
    if not m:
        return None
    i = m.start(1) + len(m.group(1))
    depth = 0
    for j in range(i, len(orig_txt)):
        if orig_txt[j] == "(":
            depth += 1
        elif orig_txt[j] == ")":
            depth -= 1
            if depth == 0:
                return orig_txt[m.start(1):j + 1] + "\n"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    if not SRC.is_dir():
        raise SystemExit(f"ERROR: recover scenes directory not found: {SRC}")
    fixed = Counter()
    nscene = nfail = 0
    pending: list[tuple[Path, str]] = []
    for p in SRC.rglob("*.bddl"):
        cur = DST / p.relative_to(SRC)
        txt = (cur if cur.exists() else p).read_text(encoding="utf-8")
        sec = regions_section(txt)
        if not sec:
            continue
        _s, end, decl = sec
        miss = missing_refs(txt, decl)
        if not miss:
            continue
        rel = p.relative_to(SRC)
        orig = ORIG / rel.parts[0] / f"{rel.parts[1]}.bddl"
        if not orig.exists():
            nfail += 1
            continue
        otxt = orig.read_text(encoding="utf-8")
        blocks = []
        for ref in miss:
            cand = [ref]
            parts = ref.split("_")
            cand += ["_".join(parts[k:]) for k in range(1, len(parts) - 1)]
            blk = next((b for b in (extract_block(otxt, c) for c in cand) if b), None)
            if blk:
                blocks.append(blk)
                fixed[ref] += 1
            else:
                nfail += 1
        if not blocks:
            continue
        new = txt[:end] + "".join(blocks) + txt[end:]
        nscene += 1
        pending.append((cur, new))
    if nfail > 0:
        raise SystemExit(f"ERROR: {nfail} region references could not be matched; aborted without writing")
    if args.apply:
        for cur, new in pending:
            cur.parent.mkdir(parents=True, exist_ok=True)
            tmp = cur.with_suffix(".bddl.tmp")
            tmp.write_text(new, encoding="utf-8")
            os.replace(tmp, cur)
    print(f"scenes with regions restored: {nscene}, unmatched: {nfail}"
          f"{', written to ' + str(DST) if args.apply else ', not written (pass --apply)'}")
    for k, v in fixed.most_common(): print(f"   {v:5d}  {k}")


if __name__ == "__main__":
    main()
