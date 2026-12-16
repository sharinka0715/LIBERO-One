"""object_shape: upstream modifies model.mesh_scale after set_init_state
(`mesh_scale[mesh_id] *= scale` at robustness_perturbations.py:816). mesh_scale
is a compile-time field, and the mesh_vert vertices were already baked at the
original scale during compilation. This verifies whether the vertices actually
move.
"""
import json
import sys
from pathlib import Path

import numpy as np

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from libero_max.substrate import load_case_task
from libero_max.pro_runtime import wrap_case_env


def snapshot(env):
    m = getattr(env, "env", env).sim.model
    verts = np.asarray(m.mesh_vert)
    return np.asarray(m.mesh_scale).copy(), verts.copy()


def main() -> int:
    cases = json.load(open(sys.argv[1]))["cases"]
    c = next(x for x in cases if (x.get("substrate_variant") or {}).get(
        "category") == "object_shape")
    task, init = load_case_task(c, benchmark, {})
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    print("case:", c["case_id"])
    env = OffScreenRenderEnv(bddl_file_name=str(bddl),
                             camera_heights=256, camera_widths=256)
    env.seed(c["policy_seed"])
    env = wrap_case_env(env, c)
    env.reset()
    s0, v0 = snapshot(env)
    env.set_init_state(init[c["init_state_index"]])
    s1, v1 = snapshot(env)
    print("  applied_components:", env.substrate_info["applied_components"])
    ds = np.abs(s1 - s0).max()
    dv = np.abs(v1 - v0).max()
    print(f"  model.mesh_scale max change : {ds:.6f}  ({'changed' if ds>1e-9 else 'unchanged'})")
    print(f"  model.mesh_vert  max change : {dv:.6f}  ({'changed' if dv>1e-9 else 'unchanged'})")
    print("  conclusion:", "mesh_scale changed but vertices not recomputed -> visually a no-op"
          if ds > 1e-9 and dv < 1e-9 else "needs further investigation")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
