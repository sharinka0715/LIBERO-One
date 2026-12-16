"""Count raw registry suite / task / init-state scale across renamed packages.

Scope: raw upstream benchmark registries only (does NOT enumerate manifest /
snapshot / config-driven plugins like libero_pro2, libero_dyn, libero_rec, or
libero_max; use tools/bench_tables.py for full official evaluation surfaces).
"""
import json, os, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from integration import libero_one as LF

out = {}
for alias in LF.PACKAGES:
    t0 = time.time()
    rec = {"suites": [], "n_suites": 0, "n_tasks": 0, "n_init": 0, "error": None}
    try:
        suites = LF.list_suites(alias, only_usable=True)
        bm = LF._mods(alias)[1]
        bd = bm.get_benchmark_dict()
        for s, declared in suites:
            try:
                ts = bd[s]()
                n_tasks = int(ts.n_tasks)
                n_init = 0
                for tid in range(n_tasks):
                    try:
                        n_init += len(ts.get_task_init_states(tid))
                    except Exception:
                        pass
                rec["suites"].append({"suite": s, "n_tasks": n_tasks, "n_init": n_init,
                                      "max_steps": LF.max_steps_for(alias, s)})
                rec["n_tasks"] += n_tasks
                rec["n_init"] += n_init
            except Exception as e:
                rec["suites"].append({"suite": s, "n_tasks": int(declared), "n_init": None,
                                      "error": f"{type(e).__name__}: {e}"})
                rec["n_tasks"] += int(declared)
        rec["n_suites"] = len(suites)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    rec["elapsed_s"] = round(time.time() - t0, 1)
    out[alias] = rec
    print(f"[{alias}] suites={rec['n_suites']} tasks={rec['n_tasks']} init={rec['n_init']} "
          f"({rec['elapsed_s']}s) err={rec['error']}", flush=True)

out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs")
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "scale.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1, ensure_ascii=False)
n_err = sum(1 for v in out.values() if v.get("error"))
print(f"wrote {out_path} (errors={n_err})")
if n_err:
    sys.exit(1)
