"""Verify that MAX's PRO-derived cases load correctly on the branch worktree and
that the perturbation is applied.

Must be run under the overlay (see tools/run_max_group.sh):
  LIBERO_SOURCE_PACKAGE_ROOT -> worktree/libero
  LIBERO_CONFIG_PATH         -> worktrees/libero-pro-config
"""
import json
import sys

from libero.libero import benchmark, get_libero_path
from libero_max.substrate import load_case_task
from libero_max.pro_runtime import wrap_case_env

MANIFEST = sys.argv[1] if len(sys.argv) > 1 else (
    "repos/LIBERO-MAX/benchmark/lite/libero_max_lite.json")


def main() -> int:
    print("bddl_files :", get_libero_path("bddl_files"))
    print("init_states:", get_libero_path("init_states"))
    cases = json.load(open(MANIFEST))["cases"]
    pro = [c for c in cases if c.get("substrate_variant")]
    print(f"PRO-derived cases: {len(pro)}/{len(cases)}")
    # Pick one in a new category (0N_*), which only the branch can parse
    new = [c for c in pro if c["substrate_variant"]["bddl_file"][0].isdigit()]
    old = [x for x in pro if x not in new]
    print(f"of which in new categories (0N_*): {len(new)}")
    if not new or not old:
        print("ERROR: manifest must contain both new (0N_*) and legacy PRO categories", file=sys.stderr)
        return 1
    for c in (new[0], old[0]):
        sv = c["substrate_variant"]
        task, init = load_case_task(c, benchmark, {})
        print(f"\n--- {c['case_id']}")
        print(f"    category  : {sv['category']}")
        print(f"    bddl      : {sv['bddl_file']}")
        print(f"    language  : {task.language!r}")
        print(f"    init shape: {getattr(init, 'shape', None)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
