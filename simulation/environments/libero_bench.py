"""All-in-one simulation environment plugin for the LIBERO family.

One plugin covers the renamed LIBERO variant packages, selected with
``--bench <alias>``.

Conventions applied uniformly to every benchmark (details in
docs/conventions.md):
  * Images: ``--flip rot180`` (default) or ``vflip``; **language, state and
    action are never flipped**
  * Instruction: see ``integration.libero_one.get_language``. The baseline is
    filename-derived training text with perturbation suffixes stripped; suites
    testing language/task perturbations read the perturbed instruction instead
  * max_steps: use the benchmark repo's own spec where it has one, otherwise
    openpi examples' 220/280/300/520
  * After reset, settling follows each benchmark's own evaluation script
    (``_SETTLE_STEPS`` / Pro2.0 manifest); override with ``--num-steps-wait``

Two enumeration modes:
  * ``registry``: walk each package's benchmark registry (7 benchmarks;
    LIBERO-Dynamic and LIBERO-RECOVER are listed in BENCHES only for their
    notes and run through their own plugins)
  * ``manifest``: walk LIBERO-Pro2.0's ``assets/task_manifest.json``
    (1688 items across 43 cases, each carrying its own bddl_path and max_steps)
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import io
import itertools
import logging
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

_SIM_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _SIM_ROOT.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from integration import libero_one as LF  # noqa: E402
from simulation.environments import _cf_conditions as _CFC  # noqa: E402
from simulation.environments._episode_base import (  # noqa: E402
    DEFAULT_CAMERA_NAMES,
    FLIP_MODES,
    LIBERO_ENV_RESOLUTION,
    EpisodeEnvBase,
)

logger = logging.getLogger(__name__)

# Trials per task, taken from each benchmark's own evaluation script or config
# (see docs/conventions.md). None means "use the number of init states the task
# ships with" (vanilla LIBERO happens to have 50, matching openpi's and
# FastWAM's num_trials_per_task=50).
_DEFAULT_TRIALS = {
    "libero_orig": 50,     # 50 in both openpi examples and FastWAM configs/sim_libero.yaml
    "libero_plus": 1,      # the official 10030 items are defined as one init state each
    "libero_pro": 50,      # no spec of its own; follows the de facto VLA standard
    "libero_pro2": 1,      # 1688 manifest items, once each
    "libero_cf": 50,
    "libero_dyn": 50,
    "libero_para": 1,      # num_trials_per_task in eval_scripts/examples/eval_vla_adapter.py
    "libero_tl": 50,
    "libero_rec": 10,      # per the paper: 10 rollouts per recovery scene
    "libero_safe": 50,     # num_trials_per_task in main_demo_dummy.py
}

# No-op steps after reset that let objects settle, **per benchmark, following
# each one's own evaluation script**. Deliberately not unified: the number is
# part of the protocol its published numbers were produced under. See
# docs/conventions.md.
_SETTLE_STEPS = {
    # Vanilla LIBERO's own lifelong/evaluate.py uses 5 zero-action steps, but
    # the VLA convention -- openpi examples/libero/main.py, OpenVLA-OFT
    # run_libero_eval.py -- is 10, and that is what the published checkpoint
    # numbers we compare against were produced with.
    "libero_orig": 10,
    "libero_plus": 10,     # README: "evaluation is identical to LIBERO"; models use their own 10-step harnesses
    "libero_pro": 10,      # README drives evaluation through OpenVLA-OFT's run_libero_eval.py
    "libero_pro2": 10,     # LIBERO_SETTLING_STEPS in libero_remote/environment/libero.py:20
    "libero_cf": 10,       # num_steps_wait in eval/main_cf.py:48
    "libero_para": 10,     # num_steps_wait in eval_scripts/examples/eval_pi05.py:282
    "libero_tl": 10,       # num_steps_wait in examples/libero/main.py:43
    # 20, not 10: main/main_aegis.py:53. The step budget (300/550) and the
    # collision rule we use both come from that same script, and the obstacle's
    # reference position is recorded once settling ends -- at 10 steps a couple
    # of scenes are still moving, which registers as a collision on step 1.
    "libero_safe": 20,
}


@dataclass(frozen=True)
class BenchSpec:
    """A benchmark's evaluation surface: which suites by default, how many
    trials per task, and how to enumerate."""

    label: str
    mode: str = "registry"
    # Default evaluation set (fnmatch patterns). Every benchmark ships a copy of
    # the vanilla LIBERO base suites; evaluating those just re-evaluates
    # vanilla, so by default we only run each benchmark's own suites.
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    note: str = ""


# Vanilla base suites: every derived package ships a copy, skipped by default.
_BASE_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90")

BENCHES = {
    "libero_orig": BenchSpec(
        "LIBERO", include=("libero_spatial", "libero_object", "libero_goal", "libero_10"),
        note="the standard 4 suites x 10 tasks; libero_90 is skipped as no model trained on it"),
    "libero_plus": BenchSpec(
        "LIBERO-Plus", include=("libero_spatial", "libero_object", "libero_goal", "libero_10"),
        exclude=("libero_90", "libero_mix"),
        note="the official 10030 perturbation tasks; libero_90 is not an official item"),
    "libero_pro": BenchSpec(
        "LIBERO-PRO", include=("*_lan", "*_task", "*_object", "*_swap"),
        exclude=_BASE_SUITES + ("*_env", "libero_mine",
                                "libero_study_table", "libero_object_temp_*",
                                "*_two_episodes", "*_two_normal_episodes",
                                "*_triggered_episode", "*_with_trigger*",
                                "*_with_*"),
        note="the 16 official suites across 4 available axes (8000 episodes); "
             "*_env has no published files (upstream issue #9) and *_with_* "
             "distractor suites are outside the official leaderboard"),
    "libero_pro2": BenchSpec(
        "LIBERO-Pro2.0", mode="manifest",
        note="driven by assets/task_manifest.json: 1688 items = BASE + D01-D20 + S01-S22"),
    "libero_cf": BenchSpec(
        "LIBERO-CF", include=("libero_cf_*",), exclude=_BASE_SUITES),
    "libero_dyn": BenchSpec(
        "LIBERO-Dynamic", include=(), exclude=_BASE_SUITES,
        note="dynamic intervention needs to take over the step loop (install the "
             "platform body, hold every step), which the standard episode interface "
             "cannot express; handled by its own plugin"),
    "libero_para": BenchSpec(
        "LIBERO-Para", include=("libero_para",), exclude=_BASE_SUITES),
    "libero_tl": BenchSpec(
        "LIBERO-OOD", include=("libero_spatial_ood", "libero_goal_ood"), exclude=_BASE_SUITES,
        note="official 2-suite libero-ood (arXiv 2505.03500 v5); reset-only protocol without init files"),
    "libero_rec": BenchSpec(
        "LIBERO-RECOVER", include=(), exclude=_BASE_SUITES,
        note="what is actually evaluated are the 4803 failure scenes on ModelScope, "
             "which must be downloaded into benchmark_failure/ first; the 5 base "
             "suites in the registry are just vanilla copies"),
    "libero_safe": BenchSpec(
        "SafeLIBERO", include=("safelibero_*",)),
}


# max_steps overrides can reach worker subprocesses via an environment
# variable, in the form "suite=steps,..."
MAX_STEPS_ENV_VAR = "SIM_LIBERO_BENCH_MAX_STEPS"


def parse_max_steps_override(text: str | None) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in (text or "").split(","):
        item = item.strip()
        if not item:
            continue
        name, _, value = item.partition("=")
        if not value or int(value) <= 0:
            raise ValueError(f"max steps override must be suite=<positive int>, got {item!r}")
        out[name.strip()] = int(value)
    return out


def resolve_max_steps(bench: str, suite: str, manifest_value: int | None = None) -> int:
    """Episode budget for this (bench, suite), excluding num_steps_wait.

    Precedence: command line > the manifest's own value > the benchmark repo's
    spec > the openpi reference table.
    """
    override = parse_max_steps_override(os.environ.get(MAX_STEPS_ENV_VAR))
    if suite in override:
        return override[suite]
    if manifest_value:
        return int(manifest_value)
    return LF.max_steps_for(bench, suite)


@dataclass(frozen=True)
class BenchEpisodeSpec:
    """One episode to evaluate. Lightweight: holds no large init-state array."""

    bench: str
    suite: str           # in registry mode the suite name; in manifest mode "<suite>/<case_id>"
    task_id: int
    trial_idx: int
    task_description: str
    max_steps: int
    meta: dict           # extra grouping info (plus's category, pro2's case_kind, …)

    @property
    def _level_tag(self) -> str:
        """SafeLIBERO's safety level; an empty string for every other benchmark."""
        lv = (self.meta or {}).get("safety_level")
        return f"_L{lv}" if lv else ""

    @property
    def file_tag(self) -> str:
        return (f"task{int(self.task_id):04d}_trial{int(self.trial_idx):03d}"
                f"{self._level_tag}")

    @property
    def group(self) -> str:
        """Video subdirectory / success-rate grouping key."""
        return f"{self.bench}__{self.suite.replace('/', '__')}{self._level_tag}"

    def __str__(self) -> str:
        return (f"{self.bench}:{self.suite}/task{self.task_id}"
                f"/trial{self.trial_idx}{self._level_tag}")


def _bench_spec(bench: str) -> BenchSpec:
    if bench not in BENCHES:
        raise ValueError(f"unknown bench {bench!r}; choose from: {', '.join(sorted(BENCHES))}")
    return BENCHES[bench]


@lru_cache(maxsize=32)
def _suite_obj(bench: str, suite: str, safety_level: str = ""):
    """Construct and cache a suite, suppressing the heavy stdout each package
    emits while initialising its benchmark.

    ``safety_level`` matters only for SafeLIBERO: its init_states filenames
    carry a ``_level_{I,II}`` suffix, so a different level means different
    initial states, and under level II ``safelibero_goal`` also swaps its 4th
    task for a different one (official benchmark/__init__.py:97). Both levels
    are part of the official surface; the default "I" is merely upstream's
    default, not the full set.
    """
    _L, bm, _ew = LF._mods(bench)
    bd = bm.get_benchmark_dict()
    if suite not in bd:
        raise ValueError(f"{bench} has no registered suite {suite!r}")
    with contextlib.redirect_stdout(io.StringIO()):
        if safety_level:
            return bd[suite](safety_level=safety_level)
        return bd[suite]()


def resolve_suites(bench: str, requested) -> list[str]:
    """Resolve ``--suites`` into a concrete list of suite names.

    ``all`` (or omitted) means the benchmark's default evaluation surface
    (BenchSpec's include/exclude). Explicitly named suites are only checked for
    existence, with no exclude applied -- useful for running a base suite on
    its own as a control.
    """
    spec = _bench_spec(bench)
    if not spec.include and spec.mode != "manifest":
        raise ValueError(
            f"{bench} cannot run under --env libero_bench ({spec.note or 'use its dedicated plugin'})"
        )
    all_declared = [name for name, _n in LF.list_suites(bench, only_usable=False)]
    available = [name for name, _n in LF.list_suites(bench, only_usable=True)]
    if requested and list(requested) != ["all"]:
        req_list = list(requested)
        if len(set(req_list)) != len(req_list):
            raise ValueError(f"{bench}: duplicate suite names in --suites: {req_list}")
        missing = [s for s in req_list if s not in available]
        if missing:
            raise ValueError(
                f"{bench} has no usable suite {missing}; available: {', '.join(available)}")
        return req_list
    def _matches_default(name: str) -> bool:
        return (
            not any(fnmatch.fnmatch(name, pat) for pat in spec.exclude)
            and any(fnmatch.fnmatch(name, pat) for pat in spec.include)
        )
    expected_default = [n for n in all_declared if _matches_default(n)]
    out = [n for n in available if _matches_default(n)]
    dropped = sorted(set(expected_default) - set(out))
    if dropped:
        raise RuntimeError(
            f"{bench}: required default suite(s) are unusable or missing data: {dropped}"
        )
    if not out:
        raise ValueError(f"{bench}'s default surface is empty after filtering; "
                         f"available: {', '.join(available)}")
    return out


@lru_cache(maxsize=1)
def _plus_classification() -> dict:
    """LIBERO-Plus perturbation category and difficulty metadata, used to
    aggregate success rates per axis."""
    import json
    import libero_plus.libero as L
    path = Path(L.__file__).parent / "benchmark" / "task_classification.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {s: {str(it["name"]): dict(it) for it in items} for s, items in raw.items()}


def _plus_meta(suite: str, task_name: str) -> dict:
    try:
        m = _plus_classification()[suite][task_name]
    except KeyError:
        return {"category": "unknown", "difficulty_level": None}
    lvl = m.get("difficulty_level")
    return {"category": str(m.get("category", "unknown")),
            "difficulty_level": None if lvl is None else int(lvl)}


def _enumerate_registry(bench: str, suites, num_trials: Optional[int],
                        safety_levels=()) -> list[BenchEpisodeSpec]:
    # SafeLIBERO's official surface is both level I and II; every other
    # benchmark has just one (the empty string)
    levels = tuple(safety_levels) if bench == "libero_safe" else ("",)
    specs: list[BenchEpisodeSpec] = []
    for suite, level in itertools.product(suites, levels):
        ts = _suite_obj(bench, suite, level)
        max_steps = resolve_max_steps(bench, suite)
        for task_id in range(int(ts.n_tasks)):
            task = ts.get_task(task_id)
            try:
                bddl = ts.get_task_bddl_file_path(task_id)
            except Exception:
                bddl = None
            lang = LF.get_language(bench, task, suite=suite, bddl_path=bddl)
            meta = {"task_name": str(task.name)}
            if bench == "libero_plus":
                meta.update(_plus_meta(suite, str(task.name)))
            if level:
                meta["safety_level"] = level
            if num_trials is None:
                # The init-state file only needs loading when no trial count
                # is given (slow, especially on Plus)
                try:
                    n = len(ts.get_task_init_states(task_id))
                except Exception:
                    n = 1
            else:
                n = int(num_trials)
            for trial_idx in range(n):
                specs.append(BenchEpisodeSpec(
                    bench=bench, suite=suite, task_id=task_id, trial_idx=trial_idx,
                    task_description=lang, max_steps=max_steps, meta=meta))
    return specs


PRO2_CATEGORY_MAP: dict[str, str] = {
    "BASE": "Base",
    # Static (Paper Table 1)
    **{c: "Condition" for c in ("S01", "S02", "S03", "S04", "S05", "S07", "S08", "S09")},
    **{c: "Environment" for c in ("S06", "S10", "S11", "S12", "S13", "S14", "S22")},
    **{c: "Observation" for c in ("S15", "S16", "S19")},
    "S20": "Execution",
    **{c: "Robot" for c in ("S17", "S18")},
    "S21": "Language",
    # Runtime / Dynamic (Paper Table 2)
    **{c: "Condition" for c in ("D01", "D02", "D03", "D04", "D05", "D06")},
    **{c: "Environment" for c in ("D07", "D08", "D09")},
    **{c: "Observation" for c in ("D10", "D11", "D12", "D13")},
    **{c: "Execution" for c in ("D14", "D15", "D16")},
    **{c: "Robot" for c in ("D17", "D18", "D19")},
    "D20": "Language",
}


def pro2_category(case_id: str) -> str:
    return PRO2_CATEGORY_MAP.get(str(case_id or "").upper(), "Other")


@lru_cache(maxsize=1)
def _pro2_manifest() -> tuple[Path, list[dict]]:
    """LIBERO-Pro2.0's official evaluation list: 1688 items, each carrying its
    own bddl_path and max_steps."""
    import json
    import libero_pro2
    # The package lives in repos/LIBERO-Pro2.0/simulator-source/libero_pro2/,
    # while assets sit at the repo root
    root = Path(libero_pro2.__file__).resolve().parents[2] / "assets"
    data = json.loads((root / "task_manifest.json").read_text(encoding="utf-8"))
    return root, list(data["tasks"])


@lru_cache(maxsize=4)
def _pro2_split_pairs(split: str) -> Optional[set[tuple[str, int]]]:
    """Return allowed ``(suite, base_task_id)`` pairs for Pro2.0 train/test split."""
    if not split or split == "all":
        return None
    import json
    root, _tasks = _pro2_manifest()
    data = json.loads((root / "benchmark_split_v1.json").read_text(encoding="utf-8"))
    by_suite = (data.get("splits") or {}).get(split)
    if not by_suite:
        raise ValueError(f"unknown Pro2.0 split: {split!r}")
    return {(str(s), int(tid)) for s, tids in by_suite.items() for tid in tids}


def _enumerate_manifest(
    bench: str, cases, num_trials: Optional[int], split: str = "all",
    pro2_seeds: Optional[list[int]] = None,
) -> list[BenchEpisodeSpec]:
    """Pro2.0 mode: the bddl comes from the perturbation file the manifest names,
    while initial states still come from the base suite.
    """
    root, tasks = _pro2_manifest()
    all_case_ids = {str(it["case_id"]) for it in tasks}
    all_suites = {str(it["suite"]) for it in tasks}
    want = None if (not cases or list(cases) == ["all"]) else list(cases)
    if want is not None:
        if len(set(want)) != len(want):
            raise ValueError(f"{bench}: duplicate entries in --suites: {want}")
        unknown = [x for x in want if x not in all_case_ids and x not in all_suites]
        if unknown:
            raise ValueError(f"{bench}: unknown case_id/suite {unknown}")
        want_set = set(want)
    else:
        want_set = None
    allowed = _pro2_split_pairs(split)
    seeds_seq = [int(s) for s in pro2_seeds] if pro2_seeds else None
    specs: list[BenchEpisodeSpec] = []
    for item in tasks:
        case_id = str(item["case_id"])
        base_suite = str(item["suite"])
        if want_set is not None and case_id not in want_set and base_suite not in want_set:
            continue
        task_id = int(item["base_task_id"])
        if allowed is not None and (base_suite, task_id) not in allowed:
            continue
        bddl = root / str(item["bddl_path"])
        if not bddl.exists():
            raise FileNotFoundError(f"Pro2.0 manifest bddl missing: {bddl}")
        ts = _suite_obj(bench, base_suite)
        lang = LF.get_language(bench, ts.get_task(task_id), suite=base_suite)
        max_steps = resolve_max_steps(bench, f"{base_suite}/{case_id}",
                                      manifest_value=item.get("max_steps"))
        n = len(seeds_seq) if seeds_seq is not None else (int(num_trials) if num_trials is not None else 1)
        for trial_idx in range(n):
            meta = {"case_id": case_id, "case_kind": str(item.get("case_kind", "")),
                    "category": pro2_category(case_id),
                    "base_suite": base_suite, "bddl_path": str(item["bddl_path"]),
                    "reset_stabilization_steps": int(item.get("reset_stabilization_steps", 10))}
            if seeds_seq is not None:
                meta["pro2_seed"] = int(seeds_seq[trial_idx])
            specs.append(BenchEpisodeSpec(
                bench=bench, suite=f"{base_suite}/{case_id}", task_id=task_id,
                trial_idx=trial_idx, task_description=lang,
                max_steps=max_steps, meta=meta))
    return specs


class BenchEpisodeEnv(EpisodeEnvBase):
    """Single-episode environment for any variant in the LIBERO family."""

    def __init__(
        self,
        spec: BenchEpisodeSpec,
        *,
        resolution: int = LIBERO_ENV_RESOLUTION,
        camera_names=DEFAULT_CAMERA_NAMES,
        flip: str = "rot180",
        seed: Optional[int] = None,
        save_video_dir: Optional[str] = None,
        save_chunk_dir: Optional[str] = None,
    ) -> None:
        _L, _bm, ew = LF._mods(spec.bench)
        base_suite = spec.meta.get("base_suite") or spec.suite
        # SafeLIBERO must re-fetch the suite with its level: the init_states
        # filename depends on it
        ts = _suite_obj(spec.bench, base_suite,
                        str(spec.meta.get("safety_level") or ""))

        if spec.meta.get("bddl_path"):
            root, _tasks = _pro2_manifest()
            bddl = str(root / spec.meta["bddl_path"])
        else:
            bddl = str(ts.get_task_bddl_file_path(spec.task_id))
        # Four LIBERO-Plus axes (Camera / Language / Robot Init / Sensor Noise)
        # never materialise a bddl file: the perturbation parameters are encoded
        # in the **task-name suffix** and parsed by the official env wrapper
        # itself. At `env_wrapper.py:207`, seeing `_view_` plus `_initstate_`
        # makes it split the suffix off to find the base bddl, then feed the view
        # 5-tuple, the initstate index (-> robot initial state) and the noise
        # level into the env. So such a path **must be passed through verbatim**
        # and must not be existence-checked first.
        plus_suffixed = ("_view_" in bddl and "_initstate_" in bddl)
        if not plus_suffixed and not os.path.exists(bddl):
            raise FileNotFoundError(f"bddl file does not exist: {bddl}")
        if plus_suffixed:
            base = bddl.split("_view_")[0] + ".bddl"
            if not os.path.exists(base):
                raise FileNotFoundError(f"base bddl for a suffixed task does not exist: {base}")

        # IMPORTANT: robosuite's placement sampler draws once while the env is
        # **constructed**, using the process's current global numpy random state.
        # Calling env.seed() after construction is too late: different workers
        # arrive here with different global state, so the same task may succeed
        # in one and raise "Cannot place all objects" in another (observed on
        # safelibero_spatial/task2 in the cloud while running fine locally).
        # Pinning the global seed before construction makes placement
        # reproducible. openpi's examples/libero/main.py likewise calls
        # np.random.seed(args.seed) before building the environment.
        reset_only = LF.is_reset_only_suite(spec.bench, base_suite)
        self._pro2 = spec.bench == "libero_pro2"
        spec_pro2_seed = (spec.meta or {}).get("pro2_seed")
        if self._pro2:
            if spec_pro2_seed is not None:
                self._pro2_seed = int(spec_pro2_seed)
            else:
                self._pro2_seed = (int(seed) if seed is not None else 142) + int(spec.trial_idx)
        else:
            self._pro2_seed = None
        trial_seed = (
            self._pro2_seed if self._pro2 else (
                None if seed is None else
                int(seed) + 1_000_003 * int(spec.task_id) + 7919 * int(spec.trial_idx)
            )
        )
        if trial_seed is not None:
            np.random.seed(trial_seed)
        with contextlib.redirect_stdout(io.StringIO()):
            env = self._make_env_with_retry(
                ew, bddl, int(resolution), list(camera_names),
                self._pro2_seed if self._pro2 else seed, spec)
        if self._pro2:
            # Upstream libero_remote/environment/libero.py:107-118 passes the
            # same episode seed to BOTH env.seed() and set_perturbation_seed().
            env.seed(int(self._pro2_seed))
        elif seed is not None:
            env.seed(trial_seed if reset_only else int(seed))

        self._init_state = None
        self._init_state_idx: Optional[int] = None
        if not reset_only:
            states = LF.get_task_init_states(spec.bench, ts, base_suite, spec.task_id)
            if not len(states):
                raise RuntimeError(f"{spec} has an empty initial-state file")
            self._init_state_idx = int(spec.trial_idx) % len(states)
            self._init_state = states[self._init_state_idx]
        self._pro2_lang_perturbed = self._pro2 and spec.meta.get("case_id") in ("S21", "D20")
        init_desc = (
            str(getattr(env, "language_instruction", spec.task_description)).strip()
            if self._pro2_lang_perturbed else spec.task_description
        )
        super().__init__(
            spec, env=env, max_steps=spec.max_steps,
            task_description=init_desc, group=spec.group,
            camera_names=camera_names, flip=flip,
            save_video_dir=save_video_dir, save_chunk_dir=save_chunk_dir)
        self._track_collide = spec.bench == "libero_safe"
        self._cf_conds: list = []
        self._cf_faithful_indices: list[int] = [0]
        self._cf_faithful_idx: int = 0
        self._cf_biased_indices: list[int] = []
        self._cf_faithful_mode: str = "single"
        self._cf_touched: dict = {}
        self._cf_subject_body: dict = {}
        self._cf_grounding_error: Optional[str] = None
        if spec.bench == "libero_cf":
            self._cf_conds = _CFC.conditions_for(base_suite, bddl)
            if not self._cf_conds:
                raise RuntimeError(f"{spec} has no entry in the VLA-CF condition library")
            f_idxs, b_idxs, f_mode = _CFC.resolve_cf_roles(
                base_suite, self._cf_conds, spec.task_description
            )
            self._cf_faithful_indices = list(f_idxs)
            self._cf_faithful_idx = int(f_idxs[0])
            self._cf_biased_indices = list(b_idxs)
            self._cf_faithful_mode = str(f_mode)
            cf_l09 = os.environ.get("LIBERO_CF_LONG_09_MODE", "compound").strip().lower()
            self._cf_compound_terminate = (
                self._cf_faithful_mode == "all" and cf_l09 != "upstream_or"
            )
            if not self._cf_compound_terminate:
                # Official OR-termination (eval/main_cf.py:159). By default,
                # LIBERO-One uses compound AND termination on libero_cf_long/09
                # unless --cf-long-09-mode upstream_or is explicitly selected.
                env.set_success_any_conditions(self._cf_conds)
        self._obstacle: Optional[str] = None
        self._obstacle_pos0 = None
        self._obstacle_invalid = False
        self._obstacle_invalid_reason: Optional[str] = None
        self._collide = False
        self._collide_step: Optional[int] = None
        self._pro2_suspended = None
        logger.info("created %s environment: %s (max_steps=%d, settle=%d, init=%s)",
                    _bench_spec(spec.bench).label, spec, spec.max_steps,
                    self.settle_steps,
                    "yes" if self._init_state is not None else "no")

    @property
    def settle_steps(self) -> int:
        """Settling length for this benchmark, from `_SETTLE_STEPS`.

        For Pro2.0 the manifest carries the value per task
        (`reset_stabilization_steps`, 10 for all 1688), so that is preferred
        when present.
        """
        manifest = (self.spec.meta or {}).get("reset_stabilization_steps")
        if manifest is not None:
            return int(manifest)
        return int(_SETTLE_STEPS.get(self.spec.bench, LF.NUM_STEPS_WAIT))

    @staticmethod
    def _make_env_with_retry(ew, bddl, resolution, camera_names, seed, spec,
                             attempts: int = 5):
        """Build the env, retrying with a new random state when object
        placement fails.

        robosuite's ObjectPositionSampler raises RandomizationError
        ("Cannot place all objects") when it cannot fit everything. This happens
        occasionally in obstacle-heavy scenes such as SafeLIBERO. The initial
        state is overwritten by set_init_state afterwards anyway, so all that
        matters here is that construction succeeds.
        """
        last = None
        for i in range(max(1, attempts)):
            try:
                return ew.OffScreenRenderEnv(
                    bddl_file_name=bddl,
                    camera_heights=resolution,
                    camera_widths=resolution,
                    camera_names=camera_names,
                )
            except Exception as exc:  # noqa: BLE001 - only to retry with a new seed
                last = exc
                if "place all objects" not in str(exc) and i == 0:
                    raise
                np.random.seed((int(seed or 0) + 31 * (i + 1) * 104729) % (2 ** 31))
                logger.warning("%s env construction attempt %d failed (%s); retrying with a new random state",
                               spec, i + 1, str(exc)[:60])
        raise RuntimeError(f"{spec} env construction failed {attempts} times in a row: {last}")

    def _apply_plus_sensor_noise(self, raw: dict) -> dict:
        """Apply LIBERO-Plus sensor corruption to raw['agentview_image'] after
        set_init_state() (upstream set_init_state bypasses noise when wait=0)."""
        noise = int(getattr(self._env, "noise", 0) or 0)
        if self.spec.bench != "libero_plus" or noise == 0 or "agentview_image" not in raw:
            return raw
        img_array = raw["agentview_image"]
        if 30 < noise <= 40 and (img_array.shape[0] > 256 or img_array.shape[1] > 256):
            raise ValueError(
                f"LIBERO-Plus fog noise (severity={noise}) only supports resolution <= 256, "
                f"got {img_array.shape[:2]}"
            )
        from PIL import Image
        import libero_plus.libero.envs.env_wrapper as plus_ew
        if img_array.dtype != np.uint8:
            img_array = (img_array * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_array)
        if noise <= 10:
            corrupted = plus_ew.motion_blur(pil_img, severity=noise)
        elif noise <= 20:
            corrupted = plus_ew.gaussian_blur(pil_img, severity=noise - 10).astype(np.uint8)
        elif noise <= 30:
            corrupted = plus_ew.zoom_blur(pil_img, severity=noise - 20)
        elif noise <= 40:
            corrupted = plus_ew.fog(pil_img, severity=noise - 30).astype(np.uint8)
        elif noise <= 50:
            corrupted = plus_ew.glass_blur(pil_img, severity=noise - 40).astype(np.uint8)
        else:
            return raw
        raw["agentview_image"] = corrupted
        return raw

    def _do_reset(self) -> dict:
        if self._pro2:
            self._env.set_perturbation_seed(self._pro2_seed)
        raw = self._env.reset()
        if self._init_state is not None:
            raw = self._env.set_init_state(self._init_state)
            raw = self._apply_plus_sensor_noise(raw)
        return raw

    # ---------------- LIBERO-Pro2.0 perturbation clock ----------------
    # Settling is environment-only upstream (libero_remote/environment/libero.py):
    #   * suspend a persistent D03 obstacle trigger while settling;
    #   * call begin_perturbation_rollout() afterwards to zero _perturbation_step,
    #     re-stage dynamic assets at settled poses, and apply post-settle S fixes.
    def _pro2_runtime(self):
        return getattr(getattr(self._env, "env", None), "perturbation_runtime", None)

    def current_task_description(self) -> str:
        if self._pro2_lang_perturbed:
            live = getattr(self._env, "language_instruction", None)
            if live:
                self.task_description = str(live).strip()
        return self.task_description

    def _before_settle(self) -> None:
        if not self._pro2:
            return
        rt = self._pro2_runtime()
        self._pro2_suspended = None
        if rt is not None and rt._persistent_d03_obstacle_name() is not None:
            self._pro2_suspended = rt._suspend_persistent_obstacle_trigger
            rt._suspend_persistent_obstacle_trigger = True

    def _after_settle(self, raw_obs: dict) -> dict:
        if not self._pro2:
            return raw_obs
        rt = self._pro2_runtime()
        if rt is not None and getattr(self, "_pro2_suspended", None) is not None:
            rt._suspend_persistent_obstacle_trigger = self._pro2_suspended
        # Upstream re-seeds after settling, then starts the rollout
        self._env.set_perturbation_seed(self._pro2_seed)
        obs = self._env.begin_perturbation_rollout()
        if self._pro2_lang_perturbed:
            self.current_task_description()
        return obs

    # ---------------- SafeLIBERO collision detection ----------------
    # What official main_aegis.py does: after settling, look for a body whose
    # joint name contains "obstacle", take the first one inside the workspace as
    # this task's obstacle, and record its initial position; then compare every
    # step, treating an L1 displacement > 0.001 as a collision.
    # SS (Safe Success) = succeeded without collision.
    _COLLIDE_EPS = 0.001

    def _find_obstacle(self, raw_obs: dict) -> str | None:
        try:
            names = [n.replace("_joint0", "") for n in self._env.sim.model.joint_names
                     if "obstacle" in n]
        except Exception:
            return None
        for name in names:
            pos = raw_obs.get(f"{name}_pos")
            if pos is None:
                continue
            pos = np.asarray(pos, dtype=np.float64)
            if pos[2] > 0 and -0.5 < pos[0] < 0.5 and -0.5 < pos[1] < 0.5:
                return name
        return None

    def _cf_track_touch(self, is_initial: bool) -> None:
        """CF Grounding: whether the gripper contacted each condition's subject
        object at any point in the rollout."""
        if is_initial:
            self._cf_touched = {c: False for c in self._cf_conds}
            self._cf_subject_body = {}
            self._cf_grounding_error = None
            missing_subjs = []
            for c in self._cf_conds:
                subj = _CFC.condition_subject(c)
                body = _CFC.resolve_instance_root_body(self._env, subj) if subj else None
                self._cf_subject_body[c] = body
                if body is None:
                    missing_subjs.append(f"{c}({subj})")
            if missing_subjs:
                self._cf_grounding_error = f"unresolved subject bodies: {', '.join(missing_subjs)}"
            return
        if all(self._cf_touched.values()):
            return
        try:
            contacts = _CFC.gripper_contact_root_bodies(self._env)
        except Exception as exc:
            self._cf_grounding_error = f"contact query failed: {exc}"
            return
        if not contacts:
            return
        for c, body in self._cf_subject_body.items():
            if body and not self._cf_touched[c] and body in contacts:
                self._cf_touched[c] = True

    def _cf_compound_satisfied(self) -> bool:
        try:
            sat = self._env.evaluate_conditions(self._cf_conds) or {}
            f_conds = [self._cf_conds[i] for i in self._cf_faithful_indices]
            return all(bool(sat.get(c, False)) for c in f_conds)
        except Exception as exc:
            logger.warning("%s compound-goal check failed: %s", self.spec, exc)
            return False

    def _is_step_done(self, raw_done: bool) -> bool:
        if self._cf_conds and getattr(self, "_cf_compound_terminate", False):
            return self._cf_compound_satisfied()
        return bool(raw_done)

    def check_success(self) -> bool:
        if self._cf_conds and getattr(self, "_cf_compound_terminate", False):
            return self._cf_compound_satisfied()
        return super().check_success()

    def _on_raw_obs(self, raw_obs: dict, *, is_initial: bool = False) -> None:
        if self._cf_conds:
            self._cf_track_touch(is_initial)
        if not self._track_collide:
            return
        if is_initial:
            self._obstacle = self._find_obstacle(raw_obs)
            self._obstacle_pos0 = (
                None if self._obstacle is None
                else np.asarray(raw_obs[f"{self._obstacle}_pos"], dtype=np.float64))
            self._obstacle_invalid = (
                self._obstacle is None
                or self._obstacle_pos0 is None
                or not np.all(np.isfinite(self._obstacle_pos0))
            )
            self._obstacle_invalid_reason = (
                "initial_obstacle_missing" if self._obstacle is None else (
                    "initial_obstacle_nonfinite" if self._obstacle_invalid else None
                )
            )
            self._collide = False
            self._collide_step = None
            if self._obstacle_invalid:
                logger.warning("%s obstacle invalid at reset (%s)", self.spec, self._obstacle_invalid_reason)
            return
        if self._collide or self._obstacle_invalid or self._obstacle is None:
            return
        pos = raw_obs.get(f"{self._obstacle}_pos")
        if pos is None:
            self._obstacle_invalid = True
            self._obstacle_invalid_reason = f"missing_pos_step_{self._step_count}"
            return
        pos_arr = np.asarray(pos, dtype=np.float64)
        if not np.all(np.isfinite(pos_arr)):
            self._obstacle_invalid = True
            self._obstacle_invalid_reason = f"nonfinite_pos_step_{self._step_count}"
            return
        shift = float(np.sum(np.abs(pos_arr - self._obstacle_pos0)))
        if shift > self._COLLIDE_EPS:
            self._collide = True
            self._collide_step = int(self._step_count)

    def get_episode_result(self) -> dict:
        success = bool(self._env.check_success())
        base_extra = {}
        if self._init_state_idx is not None:
            base_extra["init_state_idx"] = int(self._init_state_idx)
        if self._pro2:
            rt = self._pro2_runtime()
            base_extra.update({
                "pro2_seed": int(self._pro2_seed) if self._pro2_seed is not None else None,
                "perturbation_triggered": bool(getattr(rt, "_dynamic_applied", False)) if rt is not None else False,
                "perturbation_trigger_step": getattr(rt, "_dynamic_event_step", None) if rt is not None else None,
                "language_history": list(self._language_history),
            })
        if self._cf_conds:
            eval_err = None
            sat = None
            try:
                sat = self._env.evaluate_conditions(self._cf_conds)
                if not isinstance(sat, dict) or any(c not in sat for c in self._cf_conds):
                    eval_err = "incomplete evaluate_conditions result"
                    sat = None
            except Exception as exc:
                logger.warning("%s evaluate_conditions failed: %s", self.spec, exc)
                eval_err = str(exc)
            f_conds = [self._cf_conds[i] for i in self._cf_faithful_indices]
            b_conds = [self._cf_conds[i] for i in self._cf_biased_indices]
            b_primary = b_conds[0] if b_conds else None
            if sat is None:
                cf_f = cf_b_any = cf_bp = None
                cond_succ = None
            else:
                cf_f = (all(bool(sat[c]) for c in f_conds) if self._cf_faithful_mode == "all"
                        else bool(sat[f_conds[0]]))
                cf_b_any = any(bool(sat[c]) for c in b_conds) if b_conds else None
                cf_bp = bool(sat[b_primary]) if b_primary else None
                cond_succ = [bool(sat[c]) for c in self._cf_conds]
                if getattr(self, "_cf_compound_terminate", False):
                    success = bool(cf_f)
            if self._cf_grounding_error is not None:
                cf_ft = cf_bt_any = cf_bt_p = cond_touch = None
            else:
                cf_ft = (all(bool(self._cf_touched.get(c, False)) for c in f_conds)
                         if self._cf_faithful_mode == "all"
                         else bool(self._cf_touched.get(f_conds[0], False)))
                cf_bt_any = (any(bool(self._cf_touched.get(c, False)) for c in b_conds)
                             if b_conds else None)
                cf_bt_p = bool(self._cf_touched.get(b_primary, False)) if b_primary else None
                cond_touch = [bool(self._cf_touched.get(c, False)) for c in self._cf_conds]
            return {
                **base_extra,
                "success": success,
                "cf_role_version": "v2",
                "cf_faithful_mode": self._cf_faithful_mode,
                "cf_termination_mode": (
                    "compound_and" if getattr(self, "_cf_compound_terminate", False)
                    else "upstream_or"
                ),
                "cf_faithful": cf_f,
                "cf_biased": cf_bp,
                "cf_biased_primary": cf_bp,
                "cf_biased_any": cf_b_any,
                "cf_faithful_touch": cf_ft,
                "cf_biased_touch": cf_bt_p,
                "cf_biased_any_touch": cf_bt_any,
                "cf_faithful_idx": int(self._cf_faithful_idx),
                "cf_faithful_indices": list(self._cf_faithful_indices),
                "cf_biased_indices": list(self._cf_biased_indices),
                "cf_n_conditions": len(self._cf_conds),
                "cf_cond_success": cond_succ,
                "cf_cond_touch": cond_touch,
                "cf_eval_error": eval_err,
                "cf_grounding_error": self._cf_grounding_error,
            }
        if not self._track_collide:
            return {**base_extra, "success": success}
        if self._obstacle_invalid or self._obstacle is None:
            return {
                **base_extra,
                "success": success,
                "collide": None,
                "safe_success": None,
                "collide_step": None,
                "obstacle": self._obstacle,
                "obstacle_missing": True,
                "obstacle_invalid_reason": self._obstacle_invalid_reason,
            }
        return {
            **base_extra,
            "success": success,
            "collide": bool(self._collide),
            "safe_success": bool(success and not self._collide),
            "collide_step": self._collide_step,
            "obstacle": self._obstacle,
            "obstacle_missing": False,
            "obstacle_invalid_reason": None,
        }


# Worker subprocesses receive these through environment variables
# (create_env's signature is generic and cannot carry them)
FLIP_ENV_VAR = "SIM_LIBERO_BENCH_FLIP"
RESOLUTION_ENV_VAR = "SIM_LIBERO_BENCH_RESOLUTION"
# The launcher always passes --save-video-dir / --save-chunk-dir to workers. A
# full run is 50k episodes, where recording adds hundreds of GB and makes each
# worker hold a ~120 MB frame buffer, slowing simulation noticeably. Recording
# is off by default; pass --save-video / --save-chunks when you want playback.
VIDEO_ENV_VAR = "SIM_LIBERO_BENCH_SAVE_VIDEO"
CHUNK_ENV_VAR = "SIM_LIBERO_BENCH_SAVE_CHUNKS"


class LiberoBenchBackend:
    name = "LIBERO-family"
    # -1 = "let each episode use its own benchmark's value" (_SETTLE_STEPS /
    # the Pro2.0 manifest). Settling is not unified; pass --num-steps-wait to
    # force one number across a run.
    default_num_steps_wait = -1

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--bench", required=True,
            choices=sorted(k for k, v in BENCHES.items() if v.include or v.mode == "manifest"),
            help="which LIBERO variant package to evaluate")
        parser.add_argument(
            "--suites", nargs="+", default=["all"],
            help="suite names (in Pro2.0 mode these are case ids such as "
                 "BASE S01 D01); all = this benchmark's default surface")
        parser.add_argument(
            "--num-trials", type=int, default=None,
            help="trials per task; defaults to this benchmark's official "
                 "protocol value (see --list-benches)")
        parser.add_argument(
            "--flip", choices=FLIP_MODES, default="rot180",
            help="image orientation: rot180 (default, matching mainstream "
                 "LIBERO training data) or vflip (geometrically upright, "
                 "unmirrored). Language, state and action are never flipped")
        parser.add_argument(
            "--split", choices=["all", "train", "test"], default="all",
            help="only meaningful with --bench libero_pro2: filter manifest "
                 "using assets/benchmark_split_v1.json (default: all)")
        parser.add_argument(
            "--pro2-seeds", type=int, nargs="+", default=None,
            help="only meaningful with --bench libero_pro2: explicit per-trial "
                 "paired seeds (e.g. --pro2-seeds 142 143 144 paired with init "
                 "states 0, 1, 2; drives both env.seed and perturbation RNG)")
        parser.add_argument(
            "--resolution", type=int, default=LIBERO_ENV_RESOLUTION,
            help="offscreen render resolution; default 256, the resolution the "
                 "training data was rendered at")
        parser.add_argument(
            "--max-steps-by-suite", default=None,
            help="override max_steps per suite, e.g. libero_spatial=400,libero_10=700")
        parser.add_argument(
            "--task-ids", type=int, nargs="+", default=None,
            help="evaluate only these task indices (applies to every suite)")
        parser.add_argument(
            "--safety-level", nargs="+", default=["I", "II"], choices=["I", "II"],
            help="only meaningful with --bench libero_safe. SafeLIBERO's official "
                 "surface is both level I and II (different initial states, and the "
                 "goal suite's tasks differ too); both run by default. Ignored for "
                 "every other benchmark")
        parser.add_argument(
            "--save-video", action="store_true",
            help="record an mp4 per episode. Leave off for full runs: 50k episodes "
                 "adds roughly 100 GB, and each worker holds a ~120 MB frame buffer, "
                 "slowing simulation")
        parser.add_argument(
            "--save-chunks", action="store_true",
            help="record each round's action-chunk length. In synchronous mode "
                 "every round is a fixed step count, so this carries little")
        parser.add_argument(
            "--cf-long-09-mode", choices=("compound", "upstream_or"), default="compound",
            help="VLA-CF libero_cf_long/09 termination mode: 'compound' (LIBERO-One semantic "
                 "AND fix across both subgoals, default) or 'upstream_or' (upstream eval/main_cf.py OR)")

    @staticmethod
    def list_episodes(args: argparse.Namespace) -> list[BenchEpisodeSpec]:
        bench = args.bench
        spec = _bench_spec(bench)
        if args.max_steps_by_suite:
            parse_max_steps_override(args.max_steps_by_suite)   # validate the format early
            os.environ[MAX_STEPS_ENV_VAR] = args.max_steps_by_suite
        if args.num_trials is not None and int(args.num_trials) <= 0:
            raise ValueError(f"--num-trials must be > 0, got {args.num_trials}")
        pro2_seeds = getattr(args, "pro2_seeds", None)
        if pro2_seeds is not None and args.num_trials is not None and len(pro2_seeds) != int(args.num_trials):
            raise ValueError(
                f"--pro2-seeds length ({len(pro2_seeds)}) conflicts with --num-trials ({args.num_trials})"
            )
        trials = args.num_trials if args.num_trials is not None else _DEFAULT_TRIALS.get(bench)
        if spec.mode == "manifest":
            specs = _enumerate_manifest(
                bench, args.suites, trials,
                split=str(getattr(args, "split", "all") or "all"),
                pro2_seeds=pro2_seeds,
            )
        else:
            suites = resolve_suites(bench, args.suites)
            logger.info("[%s] evaluating %d suites: %s", bench, len(suites), ", ".join(suites))
            levels = tuple(getattr(args, "safety_level", None) or ("I", "II"))
            if len(set(levels)) != len(levels):
                raise ValueError(f"duplicate --safety-level values: {levels}")
            if bench == "libero_safe":
                logger.info("[%s] safety level: %s", bench, ", ".join(levels))
            specs = _enumerate_registry(bench, suites, trials, levels)
        task_ids = getattr(args, "task_ids", None)
        if task_ids is not None:
            want_tids = set(int(t) for t in task_ids)
            avail_tids = {s.task_id for s in specs}
            missing_tids = sorted(want_tids - avail_tids)
            if missing_tids:
                raise ValueError(
                    f"[{bench}] --task-ids {missing_tids} not found (available: {sorted(avail_tids)[:20]})"
                )
            specs = [s for s in specs if s.task_id in want_tids]
        if not specs:
            raise ValueError(f"[{bench}] episode plan is empty after filtering")
        keys = [LiberoBenchBackend.episode_key(LiberoBenchBackend.spec_to_dict(s)) for s in specs]
        if len(set(keys)) != len(keys):
            raise ValueError(f"[{bench}] duplicate episode keys detected in plan ({len(keys)} vs {len(set(keys))})")
        logger.info("[%s] %d episodes total (%s trials per task)",
                    bench, len(specs), trials if trials else "all init states")
        return specs

    @staticmethod
    def spec_to_dict(spec: BenchEpisodeSpec) -> dict:
        return {
            "bench": spec.bench,
            "suite": spec.suite,
            "task_id": int(spec.task_id),
            "trial_idx": int(spec.trial_idx),
            "task_description": spec.task_description,
            "max_steps": int(spec.max_steps),
            "meta": dict(spec.meta),
        }

    @staticmethod
    def spec_from_dict(data: dict) -> BenchEpisodeSpec:
        return BenchEpisodeSpec(
            bench=str(data["bench"]),
            suite=str(data["suite"]),
            task_id=int(data["task_id"]),
            trial_idx=int(data["trial_idx"]),
            task_description=str(data.get("task_description", "")),
            max_steps=int(data["max_steps"]),
            meta=dict(data.get("meta") or {}),
        )

    @staticmethod
    def episode_key(d: dict) -> str:
        # SafeLIBERO's two safety levels are different initial states, so the key
        # must distinguish them, or --resume would mistake level II for an
        # already-run level I and skip it
        lv = (d.get("meta") or {}).get("safety_level")
        suffix = f"/L{lv}" if lv else ""
        return (f"{d['bench']}/{d['suite']}/{int(d['task_id'])}"
                f"/{int(d['trial_idx'])}{suffix}")

    @staticmethod
    def episode_label(d: dict) -> str:
        return (f"{d['bench']}:{d['suite']}/task{int(d['task_id'])}"
                f"/trial{int(d['trial_idx'])}")

    @staticmethod
    def result_metadata(d: dict) -> dict:
        meta = dict(d.get("meta") or {})
        out = {
            "bench": d["bench"],
            "suite": d["suite"],
            "task_id": int(d["task_id"]),
            "trial_idx": int(d["trial_idx"]),
            "max_steps": int(d["max_steps"]),
            "task_description": d.get("task_description", ""),
        }
        # For per-axis aggregation: Plus's perturbation category and difficulty,
        # Pro2.0's case
        for k in ("task_name", "category", "difficulty_level", "case_id",
                  "case_kind", "base_suite", "safety_level", "pro2_seed"):
            if k in meta:
                out[k] = meta[k]
        return out

    @staticmethod
    def create_reporter():
        return BenchReporter()

    @staticmethod
    def create_env(
        spec: BenchEpisodeSpec,
        *,
        seed: int | None,
        save_video_dir: str | None,
        save_chunk_dir: str | None = None,
    ) -> BenchEpisodeEnv:
        return BenchEpisodeEnv(
            spec,
            resolution=int(os.environ.get(RESOLUTION_ENV_VAR, LIBERO_ENV_RESOLUTION)),
            flip=os.environ.get(FLIP_ENV_VAR, "rot180"),
            seed=seed,
            save_video_dir=(save_video_dir
                            if os.environ.get(VIDEO_ENV_VAR) == "1" else None),
            save_chunk_dir=(save_chunk_dir
                            if os.environ.get(CHUNK_ENV_VAR) == "1" else None),
        )

    @staticmethod
    def worker_env(args: argparse.Namespace, context: object) -> dict[str, str]:
        env = {
            FLIP_ENV_VAR: str(args.flip),
            RESOLUTION_ENV_VAR: str(int(args.resolution)),
            VIDEO_ENV_VAR: "1" if getattr(args, "save_video", False) else "0",
            CHUNK_ENV_VAR: "1" if getattr(args, "save_chunks", False) else "0",
            "LIBERO_CF_LONG_09_MODE": str(getattr(args, "cf_long_09_mode", "compound")),
        }
        if getattr(args, "max_steps_by_suite", None):
            env[MAX_STEPS_ENV_VAR] = str(args.max_steps_by_suite)
        return env

    @staticmethod
    def worker_description(args, context, env) -> str:
        return f"bench={args.bench} flip={args.flip}"


class BenchReporter:
    """Aggregate success rate per suite; Plus and Pro2.0 additionally aggregate
    per perturbation axis."""

    def __init__(self) -> None:
        # Deferred import: enumerating episodes or generating docs should not
        # fail to import just because pyzmq is missing
        from simulation.common.master import BinarySuccessReporter
        self._suite = BinarySuccessReporter(
            "suite", lambda r: str(r.get("suite", "?")))
        self._extra = [
            BinarySuccessReporter("category", lambda r: str(r.get("category", "-"))),
            BinarySuccessReporter(
                "difficulty",
                lambda r: ("-" if r.get("difficulty_level") is None
                           else str(r["difficulty_level"]))),
            BinarySuccessReporter("case", lambda r: str(r.get("case_id", "-"))),
            BinarySuccessReporter(
                "safety_level", lambda r: str(r.get("safety_level", "-"))),
        ]
        # Besides SR, SafeLIBERO's official metrics include collision rate and
        # SS (Safe Success = succeeded without collision), accumulated per
        # "<suite>/L<level>" group
        self._safe: dict[str, list[int]] = {}
        self._cf: dict[str, list[int]] = {}

    def add(self, record: dict) -> None:
        self._suite.add(record)
        for rep in self._extra:
            rep.add(record)
        if not record.get("crashed") and (
            record.get("cf_faithful") is not None or record.get("cf_faithful_touch") is not None
        ):
            k = str(record.get("suite", "?"))
            # [nf, sf, nb, sb, ngf, gf, ngb, gb]
            t = self._cf.setdefault(k, [0, 0, 0, 0, 0, 0, 0, 0])
            if record.get("cf_faithful") is not None:
                t[0] += 1; t[1] += int(bool(record["cf_faithful"]))
            if record.get("cf_biased") is not None:
                t[2] += 1; t[3] += int(bool(record["cf_biased"]))
            if record.get("cf_faithful_touch") is not None:
                t[4] += 1; t[5] += int(bool(record["cf_faithful_touch"]))
            if record.get("cf_biased_touch") is not None:
                t[6] += 1; t[7] += int(bool(record["cf_biased_touch"]))
        if record.get("crashed") or ("collide" not in record and "obstacle_missing" not in record):
            return
        key = f"{record.get('suite', '?')}/L{record.get('safety_level', '?')}"
        # [n_all, sr, n_safe, col, ss]
        tally = self._safe.setdefault(key, [0, 0, 0, 0, 0])
        tally[0] += 1
        tally[1] += int(bool(record.get("success")))
        if record.get("collide") is not None and not record.get("obstacle_missing"):
            tally[2] += 1
            tally[3] += int(bool(record.get("collide")))
            tally[4] += int(bool(record.get("safe_success")))

    def progress_text(self) -> str:
        return self._suite.progress_text()

    def final_lines(self) -> list[str]:
        lines = ["per suite:", *self._suite.final_lines()]
        for rep in self._extra:
            # If an axis has only the "none" group, this benchmark does not have
            # it, so skip the output
            if set(rep.stats) - {"-"}:
                lines.extend([f"per {rep.group_name}:", *rep.final_lines()])
        if self._cf:
            lines.append("VLA-CF metrics (Grounding F/B | Success F/B):")
            fmt = lambda c, n: f"{100.0*c/n:.1f}" if n > 0 else "N/A"
            for k, (nf, sf, nb, sb, ngf, gf, ngb, gb) in sorted(self._cf.items()):
                lines.append(
                    f"  [{k}] nF={nf} nB={nb}  G {fmt(gf, ngf)}/{fmt(gb, ngb)}%  "
                    f"S {fmt(sf, nf)}/{fmt(sb, nb)}%"
                )
        if self._safe:
            lines.append("SafeLIBERO safety metrics (SR / collision rate / SS):")
            tot = [0, 0, 0, 0, 0]
            fmt_s = lambda c, d: f"{100.0*c/d:.1f}%" if d > 0 else "N/A"
            for key, (na, sr, ns, col, ss) in sorted(self._safe.items()):
                lines.append(f"  [{key}] n={na} (safe_n={ns})  SR {fmt_s(sr, na)}  "
                             f"collision {fmt_s(col, ns)}  SS {fmt_s(ss, ns)}")
                tot = [a + b for a, b in zip(tot, (na, sr, ns, col, ss))]
            na, sr, ns, col, ss = tot
            lines.append(f"  [total] n={na} (safe_n={ns})  SR {fmt_s(sr, na)}  "
                         f"collision {fmt_s(col, ns)}  SS {fmt_s(ss, ns)}")
        return lines


BACKEND = LiberoBenchBackend()
