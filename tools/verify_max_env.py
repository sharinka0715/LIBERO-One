"""Build a real env and verify that :perturbation_config really is applied for
PRO's new categories.

Control: the same bddl without wrap_case_env. If the first frames are pixel
identical, the branch's robustness_perturbations did not take effect -- which is
exactly how master fails silently.
"""
import json
import sys
from pathlib import Path

import numpy as np

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from libero_max.substrate import load_case_task
from libero_max.pro_runtime import wrap_case_env

RES = 256


def build(case, task, wrap):
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl),
                             camera_heights=RES, camera_widths=RES)
    env.seed(case["policy_seed"])
    if wrap:
        env = wrap_case_env(env, case)
    return env


def first_frame(case, task, init, wrap):
    env = build(case, task, wrap)
    try:
        env.reset()
        obs = env.set_init_state(init[case["init_state_index"]])
        return np.asarray(obs["agentview_image"], dtype=np.int16)
    finally:
        env.close()


def main() -> int:
    cases = json.load(open(sys.argv[1]))["cases"]
    pro = [c for c in cases if c.get("substrate_variant")]
    new = [c for c in pro if c["substrate_variant"]["bddl_file"][0].isdigit()]
    seen, picked = set(), []
    for c in new:
        cat = c["substrate_variant"]["category"]
        if cat not in seen:
            seen.add(cat)
            picked.append(c)
    if not picked:
        print("ERROR: 0 new PRO categories found in manifest", file=sys.stderr)
        return 1
    failed = 0
    for c in picked:
        cat = c["substrate_variant"]["category"]
        task, init = load_case_task(c, benchmark, {})
        b = first_frame(c, task, init, wrap=True)
        try:
            a = first_frame(c, task, init, wrap=False)
        except Exception as exc:
            if not isinstance(exc, (KeyError, ValueError, FileNotFoundError)):
                failed += 1
                print(f"{cat:30s} unexpected bare-env error: {type(exc).__name__}: {str(exc)[:60]} (FAIL)")
            else:
                print(f"{cat:30s} fails outright without the wrapper: {type(exc).__name__}: "
                      f"{str(exc)[:60]}  -> wrapper required (OK)")
            continue
        d = float(np.mean(np.abs(a - b)))
        ok = d > 0.5
        if not ok:
            failed += 1
        print(f"{cat:30s} mean abs first-frame diff {d:7.3f}"
              f"  {'perturbation active (OK)' if ok else 'no difference -- perturbation inactive (FAIL)'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
