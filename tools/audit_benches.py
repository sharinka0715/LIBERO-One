"""Audit each libero variant's language source, episode length, and other things
that resist unification.

Read-only plus runtime introspection; no repository file is modified.

Usage: python -u tools/audit_benches.py [--no-env] [--tasks 3]
"""

import argparse
import json
import os
import re
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")

REPOS = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/repos"
# (package name, repository directory, relative root of the package)
SPECS = [
    ("libero_orig", "LIBERO", "."), ("libero_plus", "LIBERO-Plus", "."),
    ("libero_pro", "LIBERO-PRO", "."), ("libero_pro2", "LIBERO-Pro2.0", "simulator-source"),
    ("libero_cf", "LIBERO-CF", "."), ("libero_dyn", "LIBERO-Dynamic", "."),
    ("libero_para", "LIBERO-Para", "."), ("libero_tl", "LIBERO-OOD", "third_party/modified_libero"),
    ("libero_rec", "LIBERO-RECOVER", "LIBERO"), ("libero_safe", "SafeLIBERO", "safelibero"),
]


def pkg_path(alias, repo, root):
    return os.path.join(REPOS, repo, root, alias, "libero")


def bddl_language(path):
    """Read the (:language ...) field from a bddl file."""
    try:
        txt = open(path, encoding="utf-8", errors="ignore").read()
    except OSError:
        return None
    m = re.search(r"\(:language\s+(.*?)\)", txt, re.S)
    return " ".join(m.group(1).split()) if m else None


def static_lang_source(alias, repo, root):
    """Statically determine where language comes from."""
    f = os.path.join(pkg_path(alias, repo, root), "benchmark", "__init__.py")
    src = open(f, encoding="utf-8", errors="ignore").read()
    has_fn = "grab_language_from_filename" in src
    # Is it actually called when the Task is constructed?
    called = bool(re.search(r"language\s*=\s*grab_language_from_filename", src))
    reads_bddl = bool(re.search(r"problem_info\[.language_instruction.\]", src))
    cond = None
    if has_fn:
        m = re.search(r'if\s+"([^"]+)"\s+not\s+in\s+x\s*:', src)
        if m:
            cond = m.group(1)
    return {"has_grab_fn": has_fn, "assigns_from_filename": called,
            "reads_bddl": reads_bddl, "bddl_only_when": cond}


def horizon_info(alias, repo, root):
    """The horizon default in env_wrapper and its related parameters."""
    f = os.path.join(pkg_path(alias, repo, root), "envs", "env_wrapper.py")
    src = open(f, encoding="utf-8", errors="ignore").read()
    out = {}
    for key in ("horizon", "control_freq", "ignore_done", "camera_heights"):
        hits = re.findall(rf"\b{key}\s*=\s*([^,)\n]+)", src)
        if hits:
            out[key] = sorted({h.strip() for h in hits})[:3]
    return out


def repo_max_steps(repo, root):
    """Search the repository for max-step tables and constants (the episode
    budgets set in evaluation scripts)."""
    base = os.path.join(REPOS, repo)
    pats = [r"TASK_MAX_STEPS", r"max_steps\s*=\s*\d+", r"num_steps_wait",
            r"horizon\s*=\s*\d+", r"MAX_EPISODE", r"max_episode_steps\s*=\s*\d+"]
    found = {}
    for dp, dns, fns in os.walk(base):
        dns[:] = [d for d in dns if d not in (".git", "__pycache__", "node_modules", "assets")]
        for fn in fns:
            if not fn.endswith((".py", ".sh", ".yaml", ".yml", ".md", ".json")):
                continue
            p = os.path.join(dp, fn)
            try:
                txt = open(p, encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            for pat in pats:
                for m in re.findall(pat, txt):
                    key = m if isinstance(m, str) else str(m)
                    found.setdefault(key, []).append(os.path.relpath(p, base))
    return {k: (len(v), v[0]) for k, v in sorted(found.items())[:12]}


def pick_suite(alias, bm, bddl_root):
    """Pick a suite whose bddl files really exist."""
    d = bm.get_benchmark_dict()
    for name in ["libero_spatial", "safelibero_spatial"] + sorted(d):
        if name not in d:
            continue
        try:
            s = d[name]()
            if s.n_tasks == 0:
                continue
            t = s.get_task(0)
            if os.path.exists(os.path.join(bddl_root, t.problem_folder, t.bddl_file)):
                return name, s
        except Exception:
            continue
    return None, None


def runtime_audit(alias, repo, root, n_tasks, make_env):
    mod = __import__(f"{alias}.libero", fromlist=["libero"])
    bm = __import__(f"{alias}.libero.benchmark", fromlist=["benchmark"])
    bddl_root = mod.get_libero_path("bddl_files")
    name, suite = pick_suite(alias, bm, bddl_root)
    out = {"suite": name, "n_suites": len(bm.get_benchmark_dict())}
    if suite is None:
        out["note"] = "no usable suite (registry decoupled from the shipped data)"
        return out
    # language comparison: task.language vs the :language inside the bddl
    rows = []
    for i in range(min(n_tasks, suite.n_tasks)):
        t = suite.get_task(i)
        p = os.path.join(bddl_root, t.problem_folder, t.bddl_file)
        rows.append({"task_lang": t.language, "bddl_lang": bddl_language(p),
                     "bddl_file": t.bddl_file})
    out["lang_rows"] = rows
    out["lang_mismatch"] = sum(1 for r in rows if r["task_lang"] != r["bddl_lang"])
    # Mismatch ratio over the whole suite (capped at 200 tasks to stay fast)
    mm = tot = 0
    for i in range(min(suite.n_tasks, 200)):
        t = suite.get_task(i)
        p = os.path.join(bddl_root, t.problem_folder, t.bddl_file)
        bl = bddl_language(p)
        if bl is None:
            continue
        tot += 1
        if t.language != bl:
            mm += 1
    out["lang_scan"] = f"{mm}/{tot} mismatched"
    if make_env:
        ew = __import__(f"{alias}.libero.envs", fromlist=["envs"])
        t = suite.get_task(0)
        bddl = os.path.join(bddl_root, t.problem_folder, t.bddl_file)
        env = ew.OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=84, camera_widths=84)
        inner = getattr(env, "env", env)
        out["env_horizon"] = getattr(inner, "horizon", None)
        out["env_ignore_done"] = getattr(inner, "ignore_done", None)
        out["control_freq"] = getattr(inner, "control_freq", None)
        env.seed(0)
        obs = env.reset()
        out["obs_keys"] = sorted(obs.keys())
        out["action_dim"] = getattr(getattr(inner, "action_spec", [None, None])[0], "shape", None)
        # Probe the semantics of done: step to the horizon and see whether it
        # terminates by itself
        import numpy as np
        steps, done = 0, False
        for _ in range(int(out["env_horizon"] or 0) + 5 if (out["env_horizon"] or 0) < 60 else 60):
            _o, _r, done, _i = env.step(np.zeros(7))
            steps += 1
            if done:
                break
        out["done_after"] = f"{steps} steps: {'done' if done else 'not done'}"
        env.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-env", action="store_true")
    ap.add_argument("--tasks", type=int, default=2)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    results = {}
    for i, (alias, repo, root) in enumerate(SPECS, 1):
        print(f"\n{'='*70}\n[{i}/{len(SPECS)}] {alias}  ({repo})", flush=True)
        r = {"alias": alias, "repo": repo}
        try:
            r["static_lang"] = static_lang_source(alias, repo, root)
            r["horizon_src"] = horizon_info(alias, repo, root)
            r["repo_max_steps"] = repo_max_steps(repo, root)
            s = r["static_lang"]
            src = ("filename" if s["assigns_from_filename"] else "?")
            if s["reads_bddl"]:
                src += f" + BDDL (only when {s['bddl_only_when']!r} is in the name)" if s["bddl_only_when"] else " + BDDL"
            print(f"  language source (static): {src}", flush=True)
            t0 = time.time()
            r["runtime"] = runtime_audit(alias, repo, root, a.tasks, not a.no_env)
            rt = r["runtime"]
            print(f"  suite: {rt.get('suite')} ({rt.get('n_suites')} registry entries)", flush=True)
            if "lang_scan" in rt:
                print(f"  task.language vs BDDL: {rt['lang_scan']}", flush=True)
                for row in rt.get("lang_rows", [])[:2]:
                    mark = "≠" if row["task_lang"] != row["bddl_lang"] else "="
                    print(f"    [{mark}] task={row['task_lang']!r}")
                    print(f"        bddl={row['bddl_lang']!r}")
            if "env_horizon" in rt:
                print(f"  env: horizon={rt['env_horizon']} ignore_done={rt['env_ignore_done']} "
                      f"control_freq={rt['control_freq']} {rt['done_after']}", flush=True)
                print(f"  obs keys: {rt['obs_keys']}", flush=True)
            print(f"  ({time.time()-t0:.1f}s)", flush=True)
        except Exception as e:
            r["error"] = f"{type(e).__name__}: {e}"
            print(f"  !! {r['error']}", flush=True)
        results[alias] = r
    if a.json:
        json.dump(results, open(a.json, "w"), ensure_ascii=False, indent=1, default=str)
        print(f"\nwrote {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
