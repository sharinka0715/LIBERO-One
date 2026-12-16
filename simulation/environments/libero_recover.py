"""Simulation environment plugin for LIBERO-RECOVER (failure-recovery scenes).

Unlike the other variants, what it evaluates is not a suite from a benchmark
registry but failure-scene snapshots from `ataier/LIBERO_Recovery_FailureScenes`
on ModelScope::

    index/scenes_index.jsonl   one scene per line (scene_id / task / bddl_file / step ...)

Each episode is: load the bddl from that moment, call `set_init_state(npy)`, and
let the policy carry on from the exact point where a policy failed, to see
whether it can recover. The standard episode interface is therefore sufficient;
only enumeration differs.

Conventions (see docs/conventions.md):
  * Images: ``--flip rot180`` (default) or ``vflip``
  * Instruction: annotation ``task`` field (100% matches vanilla LIBERO
    filename-derived training instructions across all 4,803 scenes)
  * max_steps: 520 across all suites (``MAX_STEPS = 520`` in upstream
    ``eval_libero_custom_scene.py:40``)
  * Settling: 0 no-op steps + re-anchor OSC goal + 20-step physical gripper
    drive (5 closed + 5 open rollouts per scene)
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import io
import json
import logging
import os
import pathlib
import sys
import zlib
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
from simulation.environments._episode_base import (  # noqa: E402
    DEFAULT_CAMERA_NAMES,
    FLIP_MODES,
    LIBERO_ENV_RESOLUTION,
    EpisodeEnvBase,
)

logger = logging.getLogger(__name__)

BENCH = "libero_rec"
# Default location of the downloaded failure scenes. Override with
# LIBERO_RECOVER_SCENES. Keeping this data off the volume that holds your Python
# environment matters: heavy small-file I/O on a shared network volume can stretch
# a model-side cold start from 8 minutes to over 30. It also keeps untrusted
# downloaded data separate from code.
DEFAULT_SCENES_ROOT = (
    os.environ.get("LIBERO_RECOVER_SCENES")
    or os.environ.get("LIBERO_REC_SCENES_ROOT")
    or str(pathlib.Path(__file__).resolve().parents[2] / "hf_downloads" / "recover_scenes")
)

FLIP_ENV_VAR = "SIM_LIBERO_REC_FLIP"
RESOLUTION_ENV_VAR = "SIM_LIBERO_REC_RESOLUTION"
ROOT_ENV_VAR = "SIM_LIBERO_REC_ROOT"
CHUNK_ENV_VAR = "SIM_LIBERO_REC_SAVE_CHUNKS"


def _stable_scene_hash(scene_id: str) -> int:
    """Deterministic cross-process scene hash (immune to PYTHONHASHSEED)."""
    return int(zlib.crc32(str(scene_id).encode("utf-8")) % 100003)


def _scene_rng(seed: int, scene_id: str, trial_idx: int) -> np.random.Generator:
    """Collision-free deterministic RNG derived from full (seed, scene_id, trial_idx)."""
    digest = hashlib.sha256(f"{int(seed)}:{scene_id}:{int(trial_idx)}".encode("utf-8")).digest()
    entropy = [int.from_bytes(digest[i:i + 4], "little") for i in range(0, 32, 4)]
    return np.random.default_rng(np.random.SeedSequence(entropy))
# Defaults from the official eval_libero_custom_scene.sh (the flags table in
# README section 3.5)
OBJ_NOISE_XY = 0.02        # --obj_noise_xy, max per-rollout object xy perturbation (metres)
NUM_CLOSE_TRIALS = 5       # --num_close_trials, rollouts starting with the gripper closed
NUM_OPEN_TRIALS = 5        # --num_open_trials, for 10 rollouts per scene in total
# --gripper_settle_steps: how many actuator steps drive the gripper to its
# target opening. 20 is the launcher default; upstream notes ~15-20 are needed
# for the coupled Panda fingers to physically reach the target.
GRIPPER_SETTLE_STEPS = 20
VIDEO_ENV_VAR = "SIM_LIBERO_REC_SAVE_VIDEO"
# Paper protocol: 10 rollouts per recovery scene
DEFAULT_TRIALS = 10


@dataclass(frozen=True)
class RecoverEpisodeSpec:
    scene_id: str
    suite: str            # the scene's source base suite, used to apply the max_steps table
    task_name: str        # the directory the bddl lives in (the original task)
    episode: str          # episode_NNN
    step: int             # which step of the original rollout this snapshot came from
    bddl_rel: str         # bddl path relative to scenes_root
    state_rel: str        # likewise, the sim_state npy
    trial_idx: int
    task_description: str
    max_steps: int
    meta: dict

    @property
    def file_tag(self) -> str:
        sid_h = hashlib.sha1(str(self.scene_id).encode("utf-8")).hexdigest()[:8]
        return f"{self.episode}_step{int(self.step):04d}_{sid_h}_trial{int(self.trial_idx):03d}"

    @property
    def group(self) -> str:
        return f"{BENCH}__{self.suite}"

    def __str__(self) -> str:
        return f"{BENCH}:{self.scene_id}/trial{self.trial_idx}"


def scenes_root(args=None) -> Path:
    if args is not None and getattr(args, "scenes_root", None):
        return Path(args.scenes_root)
    return Path(os.environ.get(ROOT_ENV_VAR, DEFAULT_SCENES_ROOT))


@lru_cache(maxsize=4)
def _load_index(root: str) -> list[dict]:
    """Read ``annotations/scenes/<suite>/<scene_id>.json``, one scene per file.

    ``annotations/scenes/`` holds all 4,803 scenes (4,338 natural + 465
    injected ``l4_injected__*``) with per-scene ``level`` (L1–L4),
    ``level_confidence``, and ``level_reason`` tags. (By contrast,
    ``index/scenes_index.jsonl`` contains 26,710 unfiltered records and
    ``selection.jsonl`` omits L1–L4 labels on the 4,338 natural scenes.)
    """
    base = Path(root) / "annotations" / "scenes"
    if not base.is_dir():
        raise FileNotFoundError(
            f"scene annotation directory {base} not found. Download the data first:\n"
            f"  modelscope download --dataset ataier/LIBERO_Recovery_FailureScenes "
            f"--local_dir {root}")
    out, corrupt = [], []
    for suite_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        for fp in sorted(suite_dir.glob("*.json")):
            try:
                with open(fp, encoding="utf-8") as f:
                    out.append(json.load(f))
            except (json.JSONDecodeError, OSError) as exc:
                corrupt.append(f"{fp.name}: {exc}")
    if corrupt:
        raise RuntimeError(
            f"corrupt scene annotation files under {base} ({len(corrupt)}): {corrupt[:3]}"
        )
    if not out:
        raise FileNotFoundError(f"no readable scene annotations under {base}")
    return out


def _scene_paths(rec: dict) -> tuple[str, str, str, str]:
    """Derive the release-package relative path from an annotation record.

    The annotation's ``bddl_file`` uses the authors' ``benchmark_failure/scenes/...``
    layout, whereas the release package has ``scenes/...`` directly at its root,
    so the ``benchmark_failure/`` prefix is stripped. Injected scenes carry an
    ``l4i_`` filename prefix (e.g. ``l4i_step_0140.bddl``) and sit in the same
    directory as natural scenes' ``step_0140.bddl``. That difference is already
    reflected in ``bddl_file``, so use it directly rather than assembling a
    filename from the step number.
    """
    def _strip(p: str) -> str:
        p = str(p or "").strip("/")
        marker = "benchmark_failure/"
        return p[len(marker):] if p.startswith(marker) else p

    bddl_rel = _strip(rec.get("bddl_file"))
    state_rel = _strip(rec.get("sim_state_file"))
    if not state_rel and bddl_rel.endswith(".bddl"):
        state_rel = bddl_rel[: -len(".bddl")] + "_sim_state.npy"
    parts = _strip(rec.get("scene_dir")).split("/")
    task_name = parts[-2] if len(parts) >= 2 else ""
    episode = parts[-1] if parts else ""
    return task_name, episode, bddl_rel, state_rel


def list_scenes(root: Path, suites=None, max_scenes=None,
                *, allow_partial: bool = False) -> list[dict]:
    """Enumerate scenes from annotations and verify completeness against index/selection.jsonl."""
    if max_scenes is not None and int(max_scenes) <= 0:
        raise ValueError(f"[{BENCH}] --max-scenes must be > 0, got {max_scenes}")
    recs = _load_index(str(root))
    avail_suites = sorted({str(r.get("source", "")) for r in recs if r.get("source")})
    want = None
    if suites and list(suites) != ["all"]:
        req = list(suites)
        if len(set(req)) != len(req):
            raise ValueError(f"[{BENCH}] duplicate suites in --suites: {req}")
        unknown = [s for s in req if s not in avail_suites]
        if unknown:
            raise ValueError(f"[{BENCH}] unknown suites {unknown} (available: {avail_suites})")
        want = set(req)
    out, missing, matched = [], 0, 0
    seen_ids: set[str] = set()
    for rec in recs:
        suite = str(rec.get("source", ""))
        if want is not None and suite not in want:
            continue
        sid = str(rec.get("scene_id") or "")
        if not sid:
            raise RuntimeError(f"[{BENCH}] annotation entry missing scene_id under {root}")
        if sid in seen_ids:
            raise ValueError(f"[{BENCH}] duplicate scene_id in annotations: {sid}")
        seen_ids.add(sid)
        matched += 1
        task_name, episode, bddl_rel, state_rel = _scene_paths(rec)
        if (not bddl_rel or not state_rel
                or not (root / bddl_rel).is_file() or not (root / state_rel).is_file()):
            missing += 1
            continue
        out.append({**rec, "task_name": task_name, "episode": episode,
                    "bddl_rel": bddl_rel, "state_rel": state_rel, "suite": suite,
                    "level": str(rec.get("level") or "")})
        if max_scenes and len(out) >= int(max_scenes):
            break
    if not allow_partial and not max_scenes:
        if missing > 0:
            raise RuntimeError(
                f"[{BENCH}] incomplete scene dataset under {root}: {missing}/{matched} annotated "
                f"scenes are missing .bddl or _sim_state.npy on disk. Pass --allow-partial for subsets."
            )
        sel_file = root / "index" / "selection.jsonl"
        if want is None and sel_file.is_file():
            sel_ids = {
                str(json.loads(ln)["scene_id"])
                for ln in sel_file.read_text(encoding="utf-8").splitlines() if ln.strip()
            }
            if seen_ids != sel_ids:
                raise RuntimeError(
                    f"[{BENCH}] annotations ({len(seen_ids)}) do not match selection.jsonl ({len(sel_ids)}); "
                    f"missing={len(sel_ids - seen_ids)}, extra={len(seen_ids - sel_ids)}. "
                    f"Pass --allow-partial for diagnostic subsets."
                )
    import collections as _c
    logger.info("%d matched annotations, %d present (%d missing); difficulty distribution %s",
                matched, len(out), missing,
                dict(sorted(_c.Counter(r["level"] for r in out).items())))
    return out


class RecoverEpisodeEnv(EpisodeEnvBase):
    """A recovery episode starting from one failure snapshot."""

    # No extra no-op settling: the 20-step gripper drive in _do_reset is this
    # benchmark's settling, per its own launcher (NUM_STEPS_WAIT=0).
    default_settle_steps = 0

    def __init__(self, spec: RecoverEpisodeSpec, *, root: Path,
                 resolution: int = LIBERO_ENV_RESOLUTION,
                 camera_names=DEFAULT_CAMERA_NAMES, flip: str = "rot180",
                 seed: Optional[int] = None,
                 save_video_dir: Optional[str] = None,
                 save_chunk_dir: Optional[str] = None) -> None:
        _L, _bm, ew = LF._mods(BENCH)
        # In 1250 of the 4803 released scenes, the `:objects` block splits
        # same-category objects one per line, while LIBERO's parser builds a
        # dict keyed by category so a later line overwrites an earlier one --
        # dropping objects and making env construction raise KeyError (e.g.
        # `'plate_1'`). scripts/fix_recover_bddl.py merges same-category entries
        # back onto one line (matching the upstream original) into
        # scenes_fixed/, which is preferred here when present.
        fixed = root / "scenes_fixed" / Path(spec.bddl_rel).relative_to("scenes") \
            if str(spec.bddl_rel).startswith("scenes/") else None
        self._used_fixed_bddl = bool(fixed and fixed.exists())
        bddl = str(fixed) if self._used_fixed_bddl else str(root / spec.bddl_rel)
        self._applied_obj_noise: dict[str, list[float]] = {}
        state_path = root / spec.state_rel
        if not os.path.exists(bddl):
            raise FileNotFoundError(f"recovery scene bddl does not exist: {bddl}")
        if not state_path.exists():
            raise FileNotFoundError(f"recovery scene sim_state does not exist: {state_path}")

        # As in libero_bench: robosuite samples object placement at construction
        # time, so pin the seed beforehand
        self._seed = int(seed or 0)
        if seed is not None:
            np.random.seed((self._seed + 1_000_003 * _stable_scene_hash(spec.scene_id)
                            + 7919 * int(spec.trial_idx)) % (2 ** 31))
        # Placement sampling fails occasionally ("Cannot place all objects");
        # retrying with a new random state is enough, since the initial state is
        # overwritten by set_init_state afterwards and all that matters here is
        # that construction succeeds. Same logic as
        # libero_bench._make_env_with_retry, which rec originally lacked.
        # 10 retries rather than 5: locally, a scene that had errored built
        # 20/20 times with new seeds, showing the failure is sampling
        # randomness rather than a scene that genuinely cannot be laid out.
        # We stopped short of 20 because a failed construction leaves MuJoCo/EGL
        # context behind (locally you can see EGLError raised in __del__), and
        # more retries mean more residue, while rec's pod memory already runs at
        # the limit (133/164 GiB peak on the first round; the resume run was
        # OOM-killed). An explicit gc after each failure sweeps up what it can.
        last = None
        env = None
        for i in range(10):
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    env = ew.OffScreenRenderEnv(
                        bddl_file_name=bddl,
                        camera_heights=int(resolution),
                        camera_widths=int(resolution),
                        camera_names=list(camera_names),
                    )
                break
            except Exception as exc:  # noqa: BLE001 - only to retry with a new seed
                last = exc
                if "place all objects" not in str(exc):
                    raise
                gc.collect()
                np.random.seed((int(seed or 0) + 31 * (i + 1) * 104729) % (2 ** 31))
                logger.warning("%s placement failed on env construction attempt %d; retrying with a new random state", spec, i + 1)
        if env is None:
            raise RuntimeError(f"{spec} placement failed on 10 consecutive env constructions: {last}")
        if seed is not None:
            env.seed(int(seed))
        self._init_state = np.load(str(state_path), allow_pickle=False)
        # Official protocol: perturb objects afresh each rollout; the first 5 of
        # the 10 rollouts start with the gripper closed
        self._obj_noise_xy = float(spec.meta.get("obj_noise_xy", OBJ_NOISE_XY))
        self._gripper_closed = int(spec.trial_idx) < NUM_CLOSE_TRIALS

        super().__init__(spec, env=env, max_steps=spec.max_steps,
                         task_description=spec.task_description, group=spec.group,
                         camera_names=camera_names, flip=flip,
                         save_video_dir=save_video_dir, save_chunk_dir=save_chunk_dir)
        logger.info("created LIBERO-RECOVER environment: %s (max_steps=%d, step=%d)",
                    spec, spec.max_steps, spec.step)

    def _do_reset(self) -> dict:
        """Reproduce the official per-scene protocol (README §3.6, and
        `eval_libero_custom_scene.py:356-364`), in its order:

        1. **Perturb** -- `--obj_noise_xy 0.02` gives every free-joint object a
           fresh +/-2 cm xy offset each rollout ("Fresh +/-2 cm object
           perturbation on every rollout"). Only the first two of a free joint's
           7 qpos (xyz + wxyz) move, so orientation is left alone; robot joints
           and articulated objects (drawers, stoves, ...) are untouched.
        2. **Restore** -- set that state, then re-anchor the OSC controller's
           goal to the current end-effector pose, or the arm drifts on the first
           step (`reset_controller_goal_to_current`).
        3. **Settle** -- drive the gripper to this rollout's target opening with
           `--gripper_settle_steps 20` zero-arm-delta steps. Half the rollouts
           start **closed** (`--num_close_trials 5` / `--num_open_trials 5`);
           closed starts are out of distribution for LIBERO-trained policies,
           which is the point, and success is reported per split.

        There is **no additional no-op settling**: the launcher sets
        `--num_steps_wait 0`, because the gripper drive above has already let
        the scene settle for 20 steps. `default_num_steps_wait` is 0 to match.
        """
        last = None
        for attempt in range(12):
            try:
                self._env.reset()
                last = None
                break
            except Exception as exc:  # noqa: BLE001 - retry placement randomness
                last = exc
                if "place all objects" not in str(exc):
                    raise
                np.random.seed(
                    (self._seed + 1_000_003 * _stable_scene_hash(self.spec.scene_id)
                     + 7919 * int(self.spec.trial_idx) + 104729 * (attempt + 1)) % (2 ** 31)
                )
        if last is not None:
            raise RuntimeError(f"{self.spec} reset placement failed 12 times: {last}")
        state = np.array(self._init_state, dtype=np.float64, copy=True)
        if self._obj_noise_xy > 0:
            state = self._perturb_free_objects(state)
        obs = self._env.set_init_state(state)
        self._reset_controller_goal()
        return self._settle_gripper_to(obs, close=self._gripper_closed)

    def _perturb_free_objects(self, state: np.ndarray) -> np.ndarray:
        """Add U(-noise, +noise) to each free-joint object's xy, reproducibly
        across processes with zero scene-ID hash collisions."""
        sim = self._env.sim
        expected_len = 1 + int(sim.model.nq) + int(sim.model.nv)
        if state.ndim != 1 or state.shape[0] < expected_len:
            raise RuntimeError(
                f"{self.spec}: sim_state length {state.shape} < expected {expected_len} "
                f"(nq={sim.model.nq}, nv={sim.model.nv})"
            )
        if not np.all(np.isfinite(state)):
            raise RuntimeError(f"{self.spec}: sim_state contains NaN/Inf")
        rng = _scene_rng(self._seed, self.spec.scene_id, self.spec.trial_idx)
        self._applied_obj_noise = {}
        n_jnt = int(sim.model.njnt)
        for j in range(n_jnt):
            if int(sim.model.jnt_type[j]) != 0:      # 0 = mjJNT_FREE
                continue
            adr = int(sim.model.jnt_qposadr[j])
            base = adr + 1                           # state[0] is sim time
            if base + 1 >= state.shape[0]:
                raise RuntimeError(f"{self.spec}: free joint {j} qposadr {adr} out of bounds for state len {state.shape[0]}")
            dx = float(rng.uniform(-self._obj_noise_xy, self._obj_noise_xy))
            dy = float(rng.uniform(-self._obj_noise_xy, self._obj_noise_xy))
            state[base] += dx
            state[base + 1] += dy
            try:
                jname = str(sim.model.joint_id2name(j))
            except Exception:
                jname = f"joint_{j}"
            self._applied_obj_noise[jname] = [round(dx, 6), round(dy, 6)]
        return state

    def _reset_controller_goal(self) -> None:
        """Point the OSC controller's goal at the current end-effector pose."""
        robots = getattr(getattr(self._env, "env", None), "robots", None)
        if not robots:
            raise RuntimeError(f"{self.spec}: cannot re-anchor controller goal (no robots found)")
        for robot in robots:
            robot.controller.update()
            robot.controller.update_initial_joints(robot.controller.joint_pos)
            robot.controller.reset_goal()

    def get_episode_result(self) -> dict:
        res = super().get_episode_result()
        res.update({
            "used_fixed_bddl": bool(self._used_fixed_bddl),
            "applied_obj_noise_count": len(self._applied_obj_noise),
            "applied_obj_noise": dict(self._applied_obj_noise),
        })
        return res

    def _settle_gripper_to(self, obs: dict, *, close: bool) -> dict:
        """Drive the gripper to fully closed or fully open, physically.

        Writing the finger qpos directly does **not** work: the two Panda
        fingers are coupled by an equality constraint that restores the captured
        state on `forward()`. Upstream therefore drives the gripper through its
        actuator for 20 steps with a zero arm delta, which holds the arm in
        place because OSC_POSE with a zero delta keeps the EEF goal fixed
        (`settle_gripper_to`, `eval_libero_custom_scene.py:126-139`).
        """
        act = [0.0] * 6 + [1.0 if close else -1.0]   # LIBERO: +1 close / -1 open
        for _ in range(GRIPPER_SETTLE_STEPS):
            obs, _r, _d, _i = self._env.step(act)
        return obs


class LiberoRecoverBackend:
    name = "LIBERO-RECOVER"
    # 0, per the official launcher (`NUM_STEPS_WAIT=0` in
    # eval_libero_custom_scene.sh): the 20-step gripper drive inside _do_reset
    # has already settled the scene, so no extra no-op steps are sent.
    default_num_steps_wait = 0

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--scenes-root", default=DEFAULT_SCENES_ROOT,
                            help="root of the failure-scene data (containing index/ and scenes/)")
        parser.add_argument("--suites", nargs="+", default=["all"],
                            help="evaluate only these source suites (libero_10 / libero_goal / ...)")
        parser.add_argument("--num-trials", type=int, default=DEFAULT_TRIALS,
                            help=f"rollouts per recovery scene; the paper protocol is {DEFAULT_TRIALS}")
        parser.add_argument("--max-scenes", type=int, default=None,
                            help="take only the first N scenes (for debugging)")
        parser.add_argument("--allow-partial", action="store_true",
                            help="allow evaluating an incomplete scenes directory (diagnostic only)")
        parser.add_argument("--flip", choices=FLIP_MODES, default="rot180")
        parser.add_argument("--resolution", type=int, default=LIBERO_ENV_RESOLUTION)
        parser.add_argument("--save-video", action="store_true")
        parser.add_argument("--save-chunks", action="store_true")

    @staticmethod
    def list_episodes(args: argparse.Namespace) -> list[RecoverEpisodeSpec]:
        if args.num_trials is not None and int(args.num_trials) <= 0:
            raise ValueError(f"--num-trials must be > 0, got {args.num_trials}")
        root = scenes_root(args)
        scenes = list_scenes(
            root, args.suites, args.max_scenes,
            allow_partial=bool(getattr(args, "allow_partial", False)),
        )
        n = int(args.num_trials if args.num_trials is not None else DEFAULT_TRIALS)
        if not scenes:
            raise ValueError(f"[{BENCH}] 0 scenes matched under {root}")
        specs = []
        for s in scenes:
            ms = LF.max_steps_for(BENCH, s["suite"])
            for k in range(n):
                specs.append(RecoverEpisodeSpec(
                    scene_id=str(s["scene_id"]), suite=s["suite"],
                    task_name=s["task_name"], episode=s["episode"],
                    step=int(s.get("step", 0)), bddl_rel=s["bddl_rel"],
                    state_rel=s["state_rel"], trial_idx=k,
                    task_description=str(s.get("task", "")), max_steps=ms,
                    meta={"episode_length": s.get("episode_length"),
                          "first_contact_step": s.get("first_contact_step"),
                          "source_model": s.get("model"),
                          # recovery difficulty L1-L4, which the paper tiers by
                          "level": s.get("level") or None,
                          "level_confidence": s.get("level_confidence"),
                          # the first NUM_CLOSE_TRIALS start with the gripper closed
                          "gripper": "closed" if k < NUM_CLOSE_TRIALS else "open",
                          "injected": str(s["scene_id"]).startswith("l4_injected__")}))
        logger.info("[%s] %d episodes total (%d scenes x %d trials)",
                    BENCH, len(specs), len(scenes), n)
        return specs

    @staticmethod
    def spec_to_dict(s: RecoverEpisodeSpec) -> dict:
        return {"scene_id": s.scene_id, "suite": s.suite, "task_name": s.task_name,
                "episode": s.episode, "step": int(s.step), "bddl_rel": s.bddl_rel,
                "state_rel": s.state_rel, "trial_idx": int(s.trial_idx),
                "task_description": s.task_description,
                "max_steps": int(s.max_steps), "meta": dict(s.meta)}

    @staticmethod
    def spec_from_dict(d: dict) -> RecoverEpisodeSpec:
        return RecoverEpisodeSpec(
            scene_id=str(d["scene_id"]), suite=str(d["suite"]),
            task_name=str(d["task_name"]), episode=str(d["episode"]),
            step=int(d["step"]), bddl_rel=str(d["bddl_rel"]),
            state_rel=str(d["state_rel"]), trial_idx=int(d["trial_idx"]),
            task_description=str(d.get("task_description", "")),
            max_steps=int(d["max_steps"]), meta=dict(d.get("meta") or {}))

    @staticmethod
    def episode_key(d: dict) -> str:
        return f"{d['scene_id']}/{int(d['trial_idx'])}"

    @staticmethod
    def episode_label(d: dict) -> str:
        return f"{BENCH}:{d['scene_id']}/trial{int(d['trial_idx'])}"

    @staticmethod
    def result_metadata(d: dict) -> dict:
        meta = dict(d.get("meta") or {})
        out = {"bench": BENCH, "suite": d["suite"], "scene_id": d["scene_id"],
               "task_name": d["task_name"], "episode": d["episode"],
               "step": int(d["step"]), "trial_idx": int(d["trial_idx"]),
               "max_steps": int(d["max_steps"]),
               "task_description": d.get("task_description", "")}
        # Recovery difficulty, gripper initial state, and whether the scene was
        # injected are all axes to report tiers over
        for k in ("level", "gripper", "injected"):
            if meta.get(k) is not None:
                out[k] = meta[k]
        return out

    @staticmethod
    def create_reporter():
        from simulation.common.master import BinarySuccessReporter

        class _R:
            def __init__(self):
                self._s = BinarySuccessReporter("suite", lambda r: str(r.get("suite", "?")))
                self._l = BinarySuccessReporter("level", lambda r: str(r.get("level") or "-"))
                self._g = BinarySuccessReporter("gripper", lambda r: str(r.get("gripper") or "-"))

            def add(self, rec):
                self._s.add(rec)
                self._l.add(rec)
                self._g.add(rec)

            def progress_text(self):
                return self._s.progress_text()

            def final_lines(self):
                return ["per suite:", *self._s.final_lines(),
                        "per recovery level:", *self._l.final_lines(),
                        "per gripper:", *self._g.final_lines()]

        return _R()

    @staticmethod
    def create_env(spec: RecoverEpisodeSpec, *, seed: int | None,
                   save_video_dir: str | None, save_chunk_dir: str | None = None):
        return RecoverEpisodeEnv(
            spec,
            root=Path(os.environ.get(ROOT_ENV_VAR, DEFAULT_SCENES_ROOT)),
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
        return {
            ROOT_ENV_VAR: str(scenes_root(args)),
            FLIP_ENV_VAR: str(args.flip),
            RESOLUTION_ENV_VAR: str(int(args.resolution)),
            VIDEO_ENV_VAR: "1" if getattr(args, "save_video", False) else "0",
            CHUNK_ENV_VAR: "1" if getattr(args, "save_chunks", False) else "0",
        }

    @staticmethod
    def worker_description(args, context, env) -> str:
        return f"bench={BENCH} flip={args.flip}"


BACKEND = LiberoRecoverBackend()
