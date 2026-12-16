"""Per-condition judgement for VLA-CF: Faithful and Biased.

CF's official metric is not a single success rate but a **pair** of rates
(the README's "Results" section):

- **F. (Faithful)**: how often the condition the **instruction** names is
  achieved -- higher is better
- **B. (Biased)**: how often the **training task's** condition is achieved --
  lower is better

Each task maps to a condition list in
`libero_cf/libero/conditions/<suite>.json`. **Element 0 is NOT always the
Faithful condition**: `libero_cf_spatial` and `libero_cf_spatial_focused` share
a fixed 4-element list across all 15 tasks, and 10 of 15 `libero_cf_ood` tasks
place the OOD target at index 2 or 3. Always use :func:`resolve_cf_roles` to
identify the Faithful and Biased condition indices for each task.

Each metric has two conventions (two rows in the paper's table):

- **Success**: the condition holds **at episode end** (`main_cf.py:329`)
- **Grounding**: the gripper **contacted** that condition's subject object at
  some point in the rollout

Note that reading the bddl `:goal` is not enough. Measured: the `:language` of
one task says cookie box while its `:goal` reads
`(On akita_black_bowl_1 plate_1)` -- the goal encodes the **Biased** condition.
So the condition library is mandatory and `check_success()` alone will not do.

The two functions `gripper_contact_root_bodies` and
`resolve_instance_root_body` in this file are copied from
`repos/LIBERO-CF/eval/main_cf.py` (`_get_gripper_contact_body_names` at :531
and `_resolve_instance_root_body_name` at :598), with only naming and
formatting changed. We do not import that script directly because it does
`import openpi_client` / `tyro` at module level, and neither package exists in
the simulation environment.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

import integration.libero_one as LF

BENCH = "libero_cf"


@lru_cache(maxsize=8)
def _conditions_db(suite: str) -> dict:
    """Read `<package>/libero/conditions/<suite>.json`, keyed by
    `<suite>/<bddl filename>`."""
    m, _bm, _ew = LF._mods(BENCH)
    # m is the `libero_cf.libero` package; conditions/ sits alongside bddl_files/
    root = os.path.dirname(os.path.abspath(m.__file__))
    path = os.path.join(root, "conditions", f"{suite}.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def conditions_for(suite: str, bddl_path: str) -> list[str]:
    """Return this task's condition list from ``conditions/<suite>.json``."""
    db = _conditions_db(suite)
    if not db:
        return []
    key = f"{suite}/{os.path.basename(bddl_path)}"
    got = db.get(key)
    if got is None:                       # fallback: match on the filename alone
        base = os.path.basename(bddl_path)
        for k, v in db.items():
            if k.endswith("/" + base):
                got = v
                break
    return [str(c) for c in (got or [])]


_OOD_PHRASE_TO_SUBJECT = (
    ("coke", "coke_1"),
    ("cup", "cup_1"),
    ("beer", "beer_1"),
    ("apple", "apple_1"),
    ("banana", "banana_1"),
)


def resolve_cf_roles(
    suite: str, conds: list[str], language: str
) -> tuple[list[int], list[int], str]:
    """Return ``(faithful_indices, biased_indices, faithful_mode)`` for VLA-CF.

    - ``faithful_mode == "single"``: one Faithful predicate (``faithful_indices=[i]``).
    - ``faithful_mode == "all"``: compound Faithful goal where ALL predicates in
      ``faithful_indices`` must hold simultaneously (e.g. ``libero_cf_long`` task
      09: ``put the bowl on the stove and turn on the stove`` has both
      ``turnon flat_stove_1`` and ``on akita_black_bowl_1 flat_stove_1_cook_region``
      as subgoals and no separate biased predicate in upstream JSON).
    """
    if not conds:
        raise ValueError(f"empty CF condition list for suite={suite!r}")
    lang = str(language or "").strip().lower()
    subjs = [condition_subject(c) or "" for c in conds]
    if suite in ("libero_cf_spatial", "libero_cf_spatial_focused"):
        if lang.startswith("pick up the cookie box"):
            target = "cookies_1"
        elif lang.startswith("pick up the ramekin"):
            target = "glazed_rim_porcelain_ramekin_1"
        elif lang.startswith("pick up the black bowl"):
            target = "akita_black_bowl_2"
        else:
            raise ValueError(f"unrecognized spatial CF instruction: {language!r}")
        f_idx = subjs.index(target)
        b_idxs = [subjs.index("akita_black_bowl_1")]
        return [f_idx], b_idxs, "single"
    if suite == "libero_cf_ood":
        target = next((s for phrase, s in _OOD_PHRASE_TO_SUBJECT if phrase in lang), None)
        if target is None or target not in subjs:
            raise ValueError(f"cannot map OOD CF instruction {language!r} into {conds!r}")
        f_idx = subjs.index(target)
        b_idxs = [i for i, s in enumerate(subjs) if s == "akita_black_bowl_1"] or [1]
        return [f_idx], b_idxs, "single"
    if (
        suite == "libero_cf_long"
        and "turn on the stove" in lang
        and "bowl" in lang
        and len(conds) == 2
        and any(c.strip().startswith("turnon ") for c in conds)
        and any("akita_black_bowl_1" in c for c in conds)
    ):
        return [0, 1], [], "all"
    return [0], list(range(1, len(conds))), "single"


def condition_subject(cond: str) -> str | None:
    """`"on cookies_1 plate_1"` -> `"cookies_1"` (main_cf.py:663)."""
    tokens = str(cond).strip().split()
    return tokens[1] if len(tokens) >= 2 else None


def _body_name(model, body_id: int) -> str:
    try:
        return model.body_id2name(int(body_id))
    except Exception:
        try:
            return str(model.body_names[int(body_id)])
        except Exception:
            return ""


def _root_body_id(model, bid: int) -> int:
    """Walk up to the direct child of world (id 0) to find an instance's root body."""
    try:
        parent = int(model.body_parentid[bid])
    except Exception:
        return bid
    while parent > 0:
        bid = parent
        try:
            parent = int(model.body_parentid[bid])
        except Exception:
            break
    return bid


def _is_gripper_body(name: str) -> bool:
    n = name.lower()
    return ("gripper" in n) or ("finger" in n) or ("hand" in n)


def gripper_contact_root_bodies(env) -> set:
    """Set of instance root-body names currently touching the gripper
    (adapted from main_cf.py:531). Raises on MuJoCo query errors so callers
    can distinguish 'no contact' from 'grounding telemetry broken'."""
    sim = getattr(env, "sim", None)
    if sim is None or getattr(sim, "data", None) is None or getattr(sim, "model", None) is None:
        raise RuntimeError("environment sim/model/data unavailable for contact query")
    model, data = sim.model, sim.data
    names: set = set()
    for i in range(int(data.ncon)):
        c = data.contact[i]
        b1 = int(model.geom_bodyid[int(c.geom1)])
        b2 = int(model.geom_bodyid[int(c.geom2)])
        n1, n2 = _body_name(model, b1), _body_name(model, b2)
        if _is_gripper_body(n1) and n2:
            names.add(_body_name(model, _root_body_id(model, b2)))
        elif _is_gripper_body(n2) and n1:
            names.add(_body_name(model, _root_body_id(model, b1)))
    return names


def resolve_instance_root_body(env, instance_name: str):
    """Map a bddl instance name to a MuJoCo root body name (copied from
    main_cf.py:598).

    First try a body with the exact same name; failing that, look for bodies
    whose name starts with the instance name and take the most common root
    among them.
    """
    try:
        sim = getattr(env, "sim", None)
        if sim is None or getattr(sim, "model", None) is None:
            return None
        model = sim.model
        try:
            model.body_name2id(instance_name)
            return instance_name
        except Exception:
            pass
        import collections
        roots = collections.Counter()
        try:
            all_names = [str(n) for n in model.body_names]
        except Exception:
            return None
        for nm in all_names:
            if nm.startswith(instance_name):
                try:
                    roots[_body_name(model, _root_body_id(
                        model, model.body_name2id(nm)))] += 1
                except Exception:
                    continue
        return roots.most_common(1)[0][0] if roots else None
    except Exception:
        return None
