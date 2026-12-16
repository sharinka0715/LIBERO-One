"""Probe the three possible sources of `language` for every (bench, suite), to
design the unified resolution strategy.

Writes logs/lang_probe.json, recording for two sampled tasks per (bench, suite):
  - problem_folder / bddl_file (the filename)
  - task.language (each package's own derivation)
  - the (:language ...) field inside the bddl file
  - the instruction derived from the filename with perturbation suffixes stripped
  - the bddl :language of the same-named vanilla libero task (the baseline, used
    to decide whether the language was perturbed)
"""
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from integration import libero_one as LF  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(ROOT, "logs")

# Plus's perturbation suffixes: _add_N / _table_N / _tb_N / _view_... . PRO's
# _lan and friends live in the directory name rather than the filename
_SUFFIX_RE = re.compile(
    r"(?:_(?:add|table|tb)_\d+|_view_[\d_\-]+|_initstate_\d+)+$"
)


def strip_suffix(stem):
    """Strip perturbation suffixes from the end of a bddl filename stem; there
    may be several layers."""
    prev = None
    out = stem
    while prev != out:
        prev = out
        out = _SUFFIX_RE.sub("", out)
    return out


def bddl_language(path):
    """Read the (:language ...) field from a bddl file; None if absent."""
    if not path or not os.path.exists(path):
        return None
    try:
        txt = open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return None
    m = re.search(r"\(:language\s+(.*?)\)", txt, re.S)
    if not m:
        return None
    return " ".join(m.group(1).split()).strip('"')


def lang_from_filename(stem):
    """Reimplement LIBERO's grab_language_from_filename: strip the scene prefix
    and turn underscores into spaces."""
    i = stem.find("SCENE")
    if i >= 0:
        rest = stem[i + 5:]
        # SCENE is followed by a 1-2 digit scene number and then an underscore
        rest = re.sub(r"^\d{1,2}_", "", rest)
    else:
        rest = stem
    return " ".join(rest.split("_"))


def build_baseline():
    """Vanilla libero's {bddl filename stem: bddl :language}, the baseline for
    deciding whether the language was perturbed."""
    import libero_orig.libero as L
    import libero_orig.libero.benchmark as bm
    root = L.get_libero_path("bddl_files")
    base = {}
    bd = bm.get_benchmark_dict()
    for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"):
        try:
            ts = bd[s]()
        except Exception:
            continue
        for tid in range(int(ts.n_tasks)):
            t = ts.get_task(tid)
            p = os.path.join(root, t.problem_folder, t.bddl_file)
            stem = os.path.splitext(t.bddl_file)[0]
            base[stem] = {"bddl_lang": bddl_language(p), "task_lang": t.language}
    return base


def probe_suite(alias, suite, baseline, n_sample=2):
    L, bm = LF._mods(alias)[:2]
    root = L.get_libero_path("bddl_files")
    ts = bm.get_benchmark_dict()[suite]()
    n = int(ts.n_tasks)
    ids = sorted({0, n // 2} & set(range(n))) or [0]
    out = []
    for tid in ids[:n_sample]:
        t = ts.get_task(tid)
        stem = os.path.splitext(t.bddl_file)[0]
        try:
            p = ts.get_task_bddl_file_path(tid)
        except Exception:
            p = os.path.join(root, t.problem_folder, t.bddl_file)
        base_stem = strip_suffix(stem)
        b = baseline.get(base_stem) or {}
        out.append({
            "task_id": tid,
            "problem_folder": t.problem_folder,
            "bddl_stem": stem,
            "base_stem": base_stem,
            "task_language": t.language,
            "bddl_language": bddl_language(p),
            "stripped_filename_language": lang_from_filename(base_stem),
            "orig_bddl_language": b.get("bddl_lang"),
            "orig_task_language": b.get("task_lang"),
            "bddl_exists": bool(p and os.path.exists(p)),
        })
    return {"n_tasks": n, "samples": out}


def main():
    t0 = time.time()
    baseline = build_baseline()
    print(f"baseline tasks: {len(baseline)} ({time.time()-t0:.1f}s)", flush=True)
    out = {"baseline_size": len(baseline), "benches": {}}
    for alias in LF.PACKAGES:
        t1 = time.time()
        rec = {}
        try:
            suites = LF.list_suites(alias, only_usable=True)
        except Exception as e:
            out["benches"][alias] = {"error": f"{type(e).__name__}: {e}"}
            print(f"[{alias}] list_suites failed: {e}", flush=True)
            continue
        for s, _declared in suites:
            try:
                rec[s] = probe_suite(alias, s, baseline)
            except Exception as e:
                rec[s] = {"error": f"{type(e).__name__}: {e}"}
        out["benches"][alias] = rec
        print(f"[{alias}] probed {len(rec)} suites ({time.time()-t1:.1f}s)", flush=True)
    path = os.path.join(LOGS, "lang_probe.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(f"wrote {path} (total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
