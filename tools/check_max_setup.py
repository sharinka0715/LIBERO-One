"""Reset-time setup for obstacle_insertion / distractor_burst: the object is
first removed to (-2,0,-5) off-world, then teleported back into the scene when
the event fires. Both arms must run this setup, or they would already differ
before the event."""
import json
import sys

from libero.libero import benchmark
from libero_max.substrate import load_case_task
import simulation.environments.libero_max as LM


def main() -> int:
    cases = json.load(open(sys.argv[1]))["cases"]
    want = sys.argv[2] if len(sys.argv) > 2 else "obstacle_insertion"
    c = next(x for x in cases
             if x["scenario"]["change_type"] == want and not x.get("substrate_variant"))
    spec = LM.MaxEpisodeSpec(
        case_id=c["case_id"], group="plus", suite=c["task_suite_name"],
        change_type=c["scenario"]["change_type"],
        substrate_category=str(c["substrate_category"]), case=c)
    task, init = load_case_task(c, benchmark, {})
    print("case :", c["case_id"])
    print("setup:", json.dumps(c["scenario"].get("setup"), ensure_ascii=False))
    print("event:", json.dumps(c["scenario"]["change"], ensure_ascii=False)[:160])
    for arm in ("control", "intervention"):
        env = LM._build_inner_env(spec, task, arm, 256)
        env.configure_episode(task_suite_name=spec.suite,
                              policy_seed=int(c["policy_seed"]),
                              query_interval=5, max_policy_steps=spec.max_steps)
        env.reset()
        env.set_init_state(init[c["init_state_index"]])
        ev = env.setup_events
        print(f"  {arm:13s} setup_events={len(ev)}"
              + (f"  first={json.dumps(ev[0]['change'], ensure_ascii=False)[:90]}"
                 if ev else "  (none)"))
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
