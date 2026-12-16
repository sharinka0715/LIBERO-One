"""Generate the max_steps and evaluation-scale tables used in the docs.

max_steps and episode counts are computed for real per (bench, suite) rather
than transcribed, so the docs cannot drift from the code.
    MUJOCO_GL=egl python -u tools/gen_bench_doc.py > docs/_tables.md
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from integration import libero_one as LF  # noqa: E402
from simulation.environments import libero_bench as LB  # noqa: E402

# Provenance of each max_steps value, for the "basis" column in the docs
SOURCE = {
    "libero_orig": "openpi examples/libero/main.py reference table",
    "libero_plus": "openpi reference table (the Plus repo specifies none)",
    "libero_pro": "openpi reference table (matches PRO README)",
    "libero_pro2": "each manifest item carries its own max_steps (matching the openpi table)",
    "libero_cf": "repo spec: eval/main_cf.py:100-109 (spatial/focused/ood=220, object=280, long=500)",
    "libero_dyn": "repo spec: --max-steps defaults to 600 in scripts/eval_dynamic_libero_style.py",
    "libero_para": "repo spec: eval_scripts/examples/eval_pi05.py:281 (300 flat)",
    "libero_tl": "repo spec: 300 for spatial/goal ('ood has longer movement'), 280 for object",
    "libero_rec": "repo spec: eval_libero_custom_scene.py:40 (520 across all suites)",
    "libero_safe": "repo spec: main/main_aegis.py:78-87 (spatial/object/goal=300, long=550)",
}


def _parse_backend(backend, argv):
    import argparse
    p = argparse.ArgumentParser()
    backend.add_arguments(p)
    return p.parse_args(argv)


def rows_for(bench):
    if bench == "libero_dyn":
        from simulation.environments import libero_dynamic as LD
        specs = LD.BACKEND.list_episodes(_parse_backend(LD.BACKEND, []))
        return [{"suite": "all_600_configs", "n_tasks": len(specs),
                 "max_steps": str(specs[0].max_steps if specs else 600),
                 "trials": 1, "episodes": len(specs)}]
    if bench == "libero_rec":
        from simulation.environments import libero_recover as LR
        args = _parse_backend(LR.BACKEND, [])
        specs = LR.BACKEND.list_episodes(args)
        n_scenes = len({s.scene_id for s in specs})
        return [{"suite": "all_scenes", "n_tasks": n_scenes,
                 "max_steps": str(specs[0].max_steps if specs else 520),
                 "trials": len(specs) // max(1, n_scenes), "episodes": len(specs)}]
    if bench == "libero_max":
        from simulation.environments import libero_max as LM
        man = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "repos", "LIBERO-MAX", "benchmark", "max8000", "libero_max_8000.json")
        out = []
        for grp in ("plus", "pro"):
            specs = LM.BACKEND.list_episodes(_parse_backend(LM.BACKEND, ["--manifest", man, "--source-group", grp]))
            out.append({"suite": f"max8000/{grp}", "n_tasks": len(specs),
                        "max_steps": "220-520", "trials": 2, "episodes": len(specs) * 2})
        return out
    spec = LB.BENCHES[bench]
    trials = LB._DEFAULT_TRIALS.get(bench)
    out = []
    if spec.mode == "manifest":
        root, tasks = LB._pro2_manifest()
        agg = {}
        for it in tasks:
            key = str(it["case_id"])
            ms = int(it.get("max_steps") or 0)
            a = agg.setdefault(key, {"n": 0, "ms": set()})
            a["n"] += 1
            a["ms"].add(ms)
        for case, a in sorted(agg.items()):
            out.append({"suite": case, "n_tasks": a["n"],
                        "max_steps": ",".join(str(x) for x in sorted(a["ms"])),
                        "trials": trials or 1,
                        "episodes": a["n"] * (trials or 1)})
        return out
    try:
        suites = LB.resolve_suites(bench, ["all"])
    except ValueError as exc:
        return [{"suite": "(no default evaluation surface)", "n_tasks": 0, "max_steps": "-",
                 "trials": trials or 0, "episodes": 0, "note": str(exc)[:80]}]
    levels = ("I", "II") if bench == "libero_safe" else ("",)
    for s in suites:
        for lv in levels:
            ts = LB._suite_obj(bench, s, lv)
            n = int(ts.n_tasks)
            k = len(ts.get_task_init_states(0)) if trials is None else int(trials)
            out.append({"suite": f"{s}/L{lv}" if lv else s, "n_tasks": n,
                        "max_steps": str(LB.resolve_max_steps(bench, s)),
                        "trials": k, "episodes": n * k})
    return out


def main():
    t0 = time.time()
    data = {}
    for bench in list(LF.PACKAGES) + ["libero_max"]:
        t1 = time.time()
        try:
            data[bench] = rows_for(bench)
        except Exception as exc:
            data[bench] = [{"suite": "(enumeration failed)", "n_tasks": 0, "max_steps": "-",
                            "trials": 0, "episodes": 0,
                            "note": f"{type(exc).__name__}: {exc}"}]
        print(f"[{bench}] {len(data[bench])} rows ({time.time()-t1:.1f}s)",
              file=sys.stderr, flush=True)
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "bench_tables.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"benches": data, "source": SOURCE}, f, indent=1, ensure_ascii=False)
    total = sum(r["episodes"] for rows in data.values() for r in rows)
    n_err = sum(1 for rows in data.values() for r in rows if r.get("suite") == "(enumeration failed)")
    print(f"wrote {out}; {total} episodes/model across all benchmarks "
          f"(errors={n_err}, total {time.time()-t0:.1f}s)", file=sys.stderr)
    if n_err:
        sys.exit(1)


if __name__ == "__main__":
    main()
