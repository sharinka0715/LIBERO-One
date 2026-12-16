"""LIBERO-One unification layer: 11 variants share one set of conventions for
observations, instructions and step budgets.

Design goal: callers only deal in `<package>:<suite>:<task_id>`; every
difference between the variants is flattened here. The justification for each
convention is in docs/conventions.md.
"""

import os
import re

import numpy as np

# The 10 renamed packages handled here; LIBERO-MAX, the 11th benchmark, has its
# own environment plugin. Dropped: LIBERO-Agent (evaluates an LLM agent, not
# comparable) and LIBERO-Industry (zero signal for zero-shot LIBERO
# checkpoints: SR was exactly 0 for every model we ran).
PACKAGES = [
    "libero_orig", "libero_plus", "libero_pro", "libero_pro2", "libero_cf",
    "libero_dyn", "libero_para", "libero_tl", "libero_rec", "libero_safe",
]

# --- Episode length: the reference table (from openpi examples/libero/main.py) ---
CANON_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}
# Benchmarks that specify their own value, where the table does not apply
OVERRIDE_MAX_STEPS = {
    "libero_dyn": 600,            # the --max-steps default in eval_dynamic_libero_style.py
    # main_aegis.py:78-87 hardcodes per suite: spatial/object/goal 300, long 550
    "libero_safe": {"safelibero_spatial": 300, "safelibero_object": 300,
                    "safelibero_goal": 300, "safelibero_long": 550},
    "libero_tl": {"libero_spatial": 300, "libero_spatial_ood": 300},  # "ood has longer movement"
    # The next two benchmarks have suite names without a base-suite prefix, so
    # the table cannot be applied by name. Classified by measured task origin:
    # Para's 10 eval tasks were diffed against bddl :language one by one and all
    # come from libero_goal.
    "libero_para": {"libero_para": 300},
    # CF's suites were diffed the same way: the spatial family -> libero_spatial,
    # object -> libero_object. long and ood are recombined or new tasks.
    # The repo hardcodes these at eval/main_cf.py:100-109. Note that ood is 220
    # (not the 520 you would get by treating it as long) and long is 500 (not the
    # table's 520). Both contradict intuition -- read the code, do not infer.
    "libero_cf": {
        "libero_cf_spatial": 220, "libero_cf_spatial_focused": 220,
        "libero_cf_ood": 220, "libero_cf_object": 280, "libero_cf_long": 500,
    },
    # LIBERO-RECOVER (eval_libero_custom_scene.py:40): global MAX_STEPS = 520
    # across all suites because recovery tasks start from a failure state.
    "libero_rec": 520,
}
DEFAULT_MAX_STEPS = 520           # fallback for an unknown suite: the table maximum

# Per-benchmark settling lengths after reset (never counted against max_steps).
# Each benchmark follows its own evaluation script; see docs/conventions.md.
SETTLE_STEPS = {
    "libero_orig": 10,
    "libero_plus": 10,
    "libero_pro": 10,
    "libero_pro2": 10,
    "libero_cf": 10,
    "libero_para": 10,
    "libero_tl": 10,
    "libero_max": 10,
    "libero_safe": 20,            # main_aegis.py:53
    "libero_dyn": 10,             # apply_reviewed_old_physics_profile num_steps_wait
    "libero_rec": 0,              # NUM_STEPS_WAIT=0 (+ 20-step gripper drive)
}
NUM_STEPS_WAIT = 10               # default for standard VLA suites
DUMMY_ACTION = np.array([0.0] * 6 + [-1.0], dtype=np.float32)
FLIP_MODES = ("rot180", "vflip")

# Skipped when walking the registry (upstream leftovers that raise on
# instantiation or have no data)
SKIP_SUITES = {"libero_100", "libero_mix"}

# LIBERO-Plus concatenates perturbation parameters into task.language; they
# must be stripped before use (see docs/conventions.md). Enumerating all 10030
# tasks shows exactly these 8 suffix forms, one per task, no exceptions:
#   view <h> <v> <scale> <rot> <vert> initstate <k> [noise <n>]  camera / robot init / sensor noise
#   light <n>                                                    lighting
#   table <n> / tb <n>                                           background texture
#   add <n> / [moved] level<n> sample<m>                         object layout
# The match must be anchored at the end of the string and require digits: a base
# task name can itself contain "table" (e.g.
# pick_up_the_black_bowl_from_table_center_...), so truncating at the first
# occurrence of a marker would cut the sentence in half.
_PLUS_SUFFIX = re.compile(
    r"(?: view \d+ \d+ \d+ \d+ \d+ initstate \d+(?: noise \d+)?"
    r"| light \d+| add \d+| table \d+| tb \d+"
    r"|(?: moved)? level\d+ sample\d+)$"
)

# Suites whose perturbation lives only in the BDDL body while the filename is
# unchanged -- task.language still returns the original instruction, so the
# BDDL (:language) must be read instead. Basis: LIBERO-PRO issues #14 and #27,
# reproduced by measurement (libero_spatial_task's BDDL says "...not
# between...", while task.language is unchanged).
_BDDL_LANG_SUITE = re.compile(r"_(?:lan|task)$")
_BDDL_LANG_BENCHES = {"libero_pro", "libero_pro2"}

# These packages changed task.language to read the BDDL, which disagrees with
# vanilla's filename derivation. Using the BDDL is correct for their own suites
# (that is where the rewritten instruction lives), but the base suites must be
# reverted to filename derivation or the numbers are not comparable to vanilla
# LIBERO.
_BASE_SUITES = {"libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"}
_FILENAME_LANG_BENCHES = {"libero_para"}

_SCENE_PREFIX = re.compile(r"^\d{1,2}_")
_NUM_PREFIX = re.compile(r"^\d+[-_]")


def preprocess_image(img, mode="rot180"):
    """Orient a raw MuJoCo render buffer (bottom-left origin).

    Supported modes (see ``FLIP_MODES``):

    * ``rot180`` (default): ``img[::-1, ::-1]``. Matches mainstream LIBERO
      training data (``lerobot/libero``) and OpenVLA / openpi / FastWAM eval
      scripts. Composed with MuJoCo's bottom-left origin, this produces an
      upright, horizontally mirrored view (``raw[::-1, ::-1] == T[:, ::-1]``).
    * ``vflip``: ``img[::-1, :]``. Upright, geometrically unmirrored camera
      view (``T``), for models trained on vertically-flipped frames.

    Only the pixel array is transformed; world coordinates, proprioception,
    action space, and success predicates are never flipped.
    """
    arr = np.asarray(img)
    if mode == "rot180":
        return np.ascontiguousarray(arr[::-1, ::-1])
    if mode == "vflip":
        return np.ascontiguousarray(arr[::-1, :])
    raise ValueError(f"unknown image flip mode: {mode!r} (choose from {FLIP_MODES})")


def get_images(obs, flip="rot180"):
    """Return the processed third-person and wrist frames using the unified
    keys ``agentview`` and ``robot0_eye_in_hand``."""
    return {
        "agentview": preprocess_image(obs["agentview_image"], mode=flip),
        "robot0_eye_in_hand": preprocess_image(obs["robot0_eye_in_hand_image"], mode=flip),
    }


def lang_from_filename(stem):
    """Reimplement LIBERO's grab_language_from_filename: strip the scene prefix
    and turn underscores into spaces.

    Additionally strips index prefixes added by derived benchmarks (VLA-CF's
    ``01-``).
    """
    stem = _NUM_PREFIX.sub("", str(stem))
    i = stem.find("SCENE")
    rest = _SCENE_PREFIX.sub("", stem[i + 5:]) if i >= 0 else stem
    return " ".join(rest.split("_")).strip()


def bddl_language(path):
    """Read the (:language ...) field from a bddl file; None if absent."""
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            txt = fh.read()
    except OSError:
        return None
    m = re.search(r"\(:language\s+(.*?)\)", txt, re.S)
    return " ".join(m.group(1).split()).strip('"') if m else None


def get_language(alias, task, suite=None, bddl_path=None):
    """Return the instruction handed to the policy.

    The baseline is **filename derivation**: that is what vanilla LIBERO's
    task.language returns, and what the openpi / FastWAM / OpenVLA harnesses use
    for both training and evaluation. Three classes of exception:

    1. ``libero_plus``: perturbation parameters are mixed into the tail of
       task.language (``... table 1``) and are stripped. But for tasks whose
       name contains ``_language_`` (the language-rewrite axis), the Plus
       registry already returns the rewritten BDDL text, which is returned
       verbatim -- that text is exactly what the axis tests.
    2. ``libero_pro`` / ``libero_pro2``, suites ``*_lan`` / ``*_task``: the
       perturbation is written only into the BDDL body while the filename is
       unchanged, so task.language still returns the original instruction
       (upstream issues #14 / #27). The BDDL (:language) is read instead;
       without this, neither axis tests anything.
    3. ``libero_para``, base suites: this package changed task.language to read
       the BDDL, whose phrasing differs from vanilla, so it is reverted to
       filename derivation for comparability. Its own ``libero_para`` suite
       keeps reading the BDDL (the rewritten instruction lives there, and the
       filename ``act_lexical_..._ver0`` carries no semantics).
    """
    lang = str(task.language).strip()
    if alias == "libero_plus":
        if "_language_" in str(getattr(task, "name", "")):
            return lang
        return _PLUS_SUFFIX.sub("", lang).strip()
    if alias in _BDDL_LANG_BENCHES and suite and _BDDL_LANG_SUITE.search(suite):
        if not bddl_path or not os.path.exists(bddl_path):
            raise FileNotFoundError(
                f"{alias}/{suite}: BDDL file required for language extraction is missing: {bddl_path!r}"
            )
        got = bddl_language(bddl_path)
        if not got:
            raise ValueError(
                f"{alias}/{suite}: failed to parse non-empty (:language ...) from {bddl_path}"
            )
        return got
    if alias in _FILENAME_LANG_BENCHES and suite in _BASE_SUITES:
        return lang_from_filename(os.path.splitext(str(task.bddl_file))[0])
    return lang


def max_steps_for(alias, suite):
    """Episode step budget for this benchmark/suite (excluding settle steps)."""
    ov = OVERRIDE_MAX_STEPS.get(alias)
    if isinstance(ov, int):
        return ov
    if isinstance(ov, dict) and suite in ov:
        return ov[suite]
    for base, n in CANON_MAX_STEPS.items():
        if suite == base or suite.startswith(base + "_"):
            return n
    return DEFAULT_MAX_STEPS


def settle_steps_for(alias):
    """Per-benchmark post-reset settling steps (never counted in max_steps)."""
    return int(SETTLE_STEPS.get(alias, NUM_STEPS_WAIT))


def is_reset_only_suite(alias, suite):
    """Suites whose official protocol uses env.reset() without init files."""
    return alias == "libero_tl" and str(suite).endswith("_ood")


def _bddl_exists(alias, bddl_path):
    """Check whether a task's BDDL file exists (resolving Plus virtual paths)."""
    p = str(bddl_path)
    if alias == "libero_plus" and "_view_" in p and "_initstate_" in p:
        p = p.split("_view_")[0] + ".bddl"
    return os.path.exists(p)


def get_task_init_states(alias, suite_obj, suite, task_id):
    """Load initial states for ``(alias, suite, task_id)``.

    For ``libero_para``, bypasses the upstream registry bug that hardcodes
    ``eval0.pruned_init`` for all 4,092 tasks (matching official eval scripts
    which load ``eval{id}.pruned_init`` from the task filename).
    """
    if alias == "libero_para" and suite == "libero_para":
        import torch
        m, _bm, _ew = _mods(alias)
        task = suite_obj.get_task(task_id)
        match = re.search(r"eval(\d+)", str(task.bddl_file))
        if not match:
            raise ValueError(f"cannot parse eval id from libero_para bddl: {task.bddl_file}")
        path = os.path.join(
            m.get_libero_path("init_states"), "libero_para", f"eval{match.group(1)}.pruned_init"
        )
        return torch.load(path, weights_only=False)
    return suite_obj.get_task_init_states(task_id)


def _mods(alias):
    m = __import__(f"{alias}.libero", fromlist=["libero"])
    bm = __import__(f"{alias}.libero.benchmark", fromlist=["benchmark"])
    ew = __import__(f"{alias}.libero.envs", fromlist=["envs"])
    return m, bm, ew


def list_suites(alias, only_usable=True):
    """List the usable suites of a package. With only_usable, filter out those
    with no data or that fail to instantiate."""
    _m, bm, _ew = _mods(alias)
    d = bm.get_benchmark_dict()
    out = []
    for name in sorted(d):
        if name in SKIP_SUITES:
            continue
        try:
            s = d[name]()
            if s.n_tasks == 0:
                continue
            if only_usable and not _bddl_exists(alias, s.get_task_bddl_file_path(0)):
                continue
        except Exception:
            continue
        out.append((name, s.n_tasks))
    return out


def make_env(alias, suite, task_id, camera_size=256, use_init_state=True,
             init_index=0, seed=0, flip="rot180", safety_level="I",
             max_placement_retries=5):
    """Build and reset an environment under the unified conventions.
    Returns ``(env, obs, info)``.

    ``use_init_state``: only ``libero_tl`` OOD suites skip ``set_init_state``
    (per their official reset-only protocol). Any init-state load failure on
    other benchmarks raises instead of silently falling back to ``reset()``.
    """
    _m, bm, ew = _mods(alias)
    suite_cls = bm.get_benchmark_dict()[suite]
    s = suite_cls(safety_level=safety_level) if alias == "libero_safe" else suite_cls()
    task = s.get_task(task_id)
    bddl_path = s.get_task_bddl_file_path(task_id)
    env = None
    for attempt in range(max_placement_retries):
        np.random.seed((int(seed) + 1_000_003 * int(task_id) + 7919 * int(init_index) + 1009 * attempt) % (2 ** 31))
        try:
            env = ew.OffScreenRenderEnv(
                bddl_file_name=bddl_path,
                camera_heights=camera_size, camera_widths=camera_size,
            )
            break
        except Exception as exc:
            if "Cannot place all objects" not in str(exc) or attempt + 1 >= max_placement_retries:
                raise
    reset_only = is_reset_only_suite(alias, suite)
    ep_seed = int(seed) + 1_000_003 * int(task_id) + 7919 * int(init_index)
    env.seed(ep_seed if reset_only else int(seed))
    obs = env.reset()
    used_init = False
    if use_init_state and not reset_only:
        states = get_task_init_states(alias, s, suite, task_id)
        obs = env.set_init_state(states[init_index])
        used_init = True
    info = {
        "task_uid": f"{alias}:{suite}:{task_id}",
        "language": get_language(alias, task, suite=suite, bddl_path=bddl_path),
        "raw_language": task.language,
        "max_steps": max_steps_for(alias, suite),
        "num_steps_wait": settle_steps_for(alias),
        "used_init_state": used_init,
        "images": get_images(obs, flip=flip),
    }
    return env, obs, info


def settle(env, obs, alias=None, steps=None):
    """Send per-benchmark dummy actions to let objects settle; return obs."""
    n = settle_steps_for(alias) if steps is None else int(steps)
    act = np.zeros(7, dtype=np.float32) if alias == "libero_dyn" else DUMMY_ACTION
    for _ in range(n):
        obs, _r, _d, _i = env.step(act)
    return obs
