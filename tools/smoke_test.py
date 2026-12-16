"""Smoke test: can all libero variants coexist in one environment and actually
construct a simulator?

Usage: python -u tools/smoke_test.py [--steps 5] [--no-env]
"""

import argparse
import os
import sys
import time
import traceback

ALIASES = ["libero_orig", "libero_plus", "libero_pro", "libero_pro2", "libero_cf",
           "libero_dyn", "libero_para", "libero_tl",
           "libero_rec", "libero_safe"]

os.environ.setdefault("MUJOCO_GL", "egl")


def check(alias, steps, make_env):
    t0 = time.time()
    row = {"alias": alias}
    mod = __import__(f"{alias}.libero", fromlist=["libero"])
    row["pkg_dir"] = os.path.dirname(mod.__file__)
    # 1) is the config inside the package?
    row["cfg"] = mod.config_file
    row["cfg_in_pkg"] = mod.config_file.startswith(row["pkg_dir"])
    row["cfg_exists"] = os.path.exists(mod.config_file)
    # 2) are path lookups working?
    row["bddl_dir"] = mod.get_libero_path("bddl_files")
    row["bddl_ok"] = os.path.isdir(row["bddl_dir"])
    # 3) task suite registration
    bm = __import__(f"{alias}.libero.benchmark", fromlist=["benchmark"])
    d = bm.get_benchmark_dict()
    row["n_suites"] = len(d)
    # Pick a suite whose bddl files really exist (some repos register suites
    # without shipping the standard suite data)
    bddl_root = mod.get_libero_path("bddl_files")
    prefer = ["libero_spatial", "safelibero_spatial"] + sorted(d)
    suite = None
    for name in prefer:
        if name not in d:
            continue
        try:
            cand = d[name]()
            if cand.n_tasks == 0:
                continue
            t = cand.get_task(0)
        except Exception:
            continue  # some registry entries raise outright when data is missing
        if os.path.exists(os.path.join(bddl_root, t.problem_folder, t.bddl_file)):
            suite, row["suite"], row["n_tasks"] = cand, name, cand.n_tasks
            break
    if suite is None:
        # Some repos decouple their registry from the shipped data and load by
        # path themselves. Fall back to building an env from any bddl the
        # package actually ships, to verify the package itself works.
        found = None
        for dp, _dns, fns in os.walk(bddl_root):
            for fn in sorted(fns):
                if fn.endswith(".bddl"):
                    found = os.path.join(dp, fn)
                    break
            if found:
                break
        if not found:
            raise RuntimeError(f"{alias}: no bddl files under {bddl_root}")
        row["suite"] = f"(loaded directly: {os.path.relpath(found, bddl_root)})"
        row["n_tasks"] = sum(len([f for f in fns if f.endswith('.bddl')])
                             for _d, _s, fns in os.walk(bddl_root))
        row["direct_bddl"] = found
    row["t_import"] = round(time.time() - t0, 1)
    # 4) actually start a mujoco env and step it
    if make_env:
        te = time.time()
        if row.get("direct_bddl"):
            bddl = row["direct_bddl"]
        else:
            task = suite.get_task(0)
            bddl = os.path.join(mod.get_libero_path("bddl_files"),
                                task.problem_folder, task.bddl_file)
        ew = __import__(f"{alias}.libero.envs", fromlist=["envs"])
        env = ew.OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=84,
                                    camera_widths=84)
        env.seed(0)
        obs = env.reset()
        import numpy as np
        for _ in range(steps):
            obs, _r, _d, _i = env.step(np.zeros(7))
        env.close()
        row["obs_keys"] = sorted(k for k in obs if "image" in k)
        row["img_shape"] = tuple(obs[row["obs_keys"][0]].shape) if row["obs_keys"] else None
        row["t_env"] = round(time.time() - te, 1)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--no-env", action="store_true")
    a = ap.parse_args()
    ok, bad = [], []
    for i, alias in enumerate(ALIASES, 1):
        print(f"[{i}/{len(ALIASES)}] {alias} ...", flush=True)
        try:
            r = check(alias, a.steps, not a.no_env)
            ok.append(r)
            print(f"    config={'in-package' if r['cfg_in_pkg'] else 'OUTSIDE!!'} "
                  f"bddl={'ok' if r['bddl_ok'] else 'MISSING!!'} "
                  f"suites={r['n_suites']} {r.get('suite')}={r.get('n_tasks')} tasks "
                  f"import={r['t_import']}s"
                  + (f" env={r.get('t_env')}s image={r.get('img_shape')}"
                     if "t_env" in r else ""), flush=True)
        except Exception as e:
            bad.append((alias, repr(e)))
            print(f"    failed: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc(limit=3)
    print(f"\n=== succeeded {len(ok)}/{len(ALIASES)}")
    for alias, err in bad:
        print(f"  failed {alias}: {err}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
