"""Check suite by suite whether each registered suite's bddl / init files really
exist in the repository.

This check was missing from an earlier audit, which tested only one suite per
package before drawing conclusions -- and so failed to notice that the bddl for
LIBERO-PRO's five main perturbation suites is not in the repository at all.

Usage: python -u tools/audit_suite_coverage.py [--json out.json]
"""

import argparse
import json
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

ALIASES = ["libero_orig", "libero_plus", "libero_pro", "libero_pro2", "libero_cf",
           "libero_dyn", "libero_para", "libero_tl", "libero_rec",
           "libero_safe"]


# Do not reimplement path resolution: each package's Benchmark class has its own
# multi-level fallback rules (_view_ truncation, _table_\d+ regex stripping, ...)
# and reimplementing them is guaranteed to be wrong. Always call their own API.


def audit(alias):
    mod = __import__(f"{alias}.libero", fromlist=["libero"])
    bm = __import__(f"{alias}.libero.benchmark", fromlist=["benchmark"])
    broot = mod.get_libero_path("bddl_files")
    iroot = mod.get_libero_path("init_states")
    d = bm.get_benchmark_dict()
    rows = []
    for name in sorted(d):
        r = {"suite": name}
        try:
            s = d[name]()
        except Exception as e:
            r.update(n_tasks=None, status=f"instantiation failed ({type(e).__name__})")
            rows.append(r)
            continue
        n = s.n_tasks
        r["n_tasks"] = n
        if n == 0:
            r["status"] = "empty suite"
            rows.append(r)
            continue
        # Sample check: for large suites only the first 20, which is enough to
        # detect a wholly missing suite
        k = min(n, 20)
        okb = oki = 0
        err = None
        for i in range(k):
            # Resolve the bddl path with the package's own API
            try:
                if os.path.exists(s.get_task_bddl_file_path(i)):
                    okb += 1
            except Exception as e:
                err = err or f"bddl:{type(e).__name__}"
            # Actually load init_states with the package's own API
            try:
                st = s.get_task_init_states(i)
                if st is not None and len(st) > 0:
                    oki += 1
            except Exception as e:
                err = err or f"init:{type(e).__name__}"
        r.update(sampled=k, bddl_ok=okb, init_ok=oki, err=err)
        if okb == 0:
            r["status"] = f"all bddl missing{'/'+err if err else ''}"
        elif okb < k:
            r["status"] = f"some bddl missing ({okb}/{k})"
        elif oki == 0:
            r["status"] = f"bddl present but init load failed{'('+err+')' if err else ''}"
        elif oki < k:
            r["status"] = f"some init missing ({oki}/{k})"
        else:
            r["status"] = "complete"
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    allres = {}
    for alias in ALIASES:
        print(f"\n{'='*72}\n### {alias}", flush=True)
        try:
            rows = audit(alias)
        except Exception as e:
            print(f"  !! {type(e).__name__}: {e}")
            continue
        allres[alias] = rows
        ok = [r for r in rows if r.get("status") == "complete"]
        bad = [r for r in rows if r.get("status") not in ("complete",)]
        print(f"  {len(rows)} registered suites: {len(ok)} complete, {len(bad)} with problems")
        for r in ok:
            print(f"    OK   {r['suite']:34s} {r['n_tasks']:5d} tasks")
        for r in bad:
            print(f"    FAIL {r['suite']:34s} {str(r.get('n_tasks')):>5} tasks  {r['status']}")
    if a.json:
        json.dump(allres, open(a.json, "w"), ensure_ascii=False, indent=1)
        print(f"\nwrote {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
