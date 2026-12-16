"""Simulation environment plugin for LIBERO-Dynamic.

Follows the official formal physics profile
(``apply_reviewed_old_physics_profile`` in ``eval_dynamic_libero_style.py``):
  * ``preview_compatible_eval=True``, ``preview_compatible_scope="all"``
  * ``keep_static_support_contact=True``, ``static_support_clearance_m=0.001``
  * 80 preview settle + 40 platform settle + 10 warmup (``[0]*7``) + 40
    pre-policy dynamic steps so targets are already in motion at hand-off
  * Items with ``carrier="none"`` (30/600, e.g. rotating fixtures) route
    through the ``env_wrapper`` path via ``should_use_preview_compatible_eval``
  * Optional ``--speeds 0.03 0.06 0.09`` patches ``alpha_mps`` per episode to
    cover the full 3-speed 1,800-episode official matrix.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import io
import logging
import math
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
from simulation.environments._episode_base import (  # noqa: E402
    DEFAULT_CAMERA_NAMES,
    FLIP_MODES,
    LIBERO_ENV_RESOLUTION,
    EpisodeEnvBase,
)

logger = logging.getLogger(__name__)

BENCH = "libero_dyn"
_DYN_REPO = _REPO_ROOT / "repos" / "LIBERO-Dynamic"
DEFAULT_SCRIPTS_DIR = str(_DYN_REPO / "scripts")
DEFAULT_CONFIG_DIR = str(_DYN_REPO / "libero_dyn" / "libero" / "dynamic_configs")
DEFAULT_LEVELS = ("l1", "l2", "l3")
DEFAULT_TRAJ_INDICES = (0, 1, 2, 3, 4)

FLIP_ENV_VAR = "SIM_LIBERO_DYN_FLIP"
RESOLUTION_ENV_VAR = "SIM_LIBERO_DYN_RESOLUTION"
SCRIPTS_ENV_VAR = "SIM_LIBERO_DYN_SCRIPTS"
CONFIG_ENV_VAR = "SIM_LIBERO_DYN_CONFIG"
VIDEO_ENV_VAR = "SIM_LIBERO_DYN_SAVE_VIDEO"
# Official formal physics profile (`apply_reviewed_old_physics_profile` in
# `scripts/eval_dynamic_libero_style.py:348-358`):
SETTLE_STEPS = 80                 # --preview-compatible-settle-steps
PLATFORM_SETTLE_STEPS = 40        # --platform-settle-steps
WARMUP_STEPS = 10                 # --num-steps-wait (with np.zeros(7))
PRE_POLICY_DYNAMIC_STEPS = 40     # --pre-policy-dynamic-steps (2.0 s motion)
STATIC_SUPPORT_CLEARANCE_M = 0.001
CONTROL_FREQ = 20                 # --control-freq
PREVIEW_DT = 1.0 / CONTROL_FREQ
CHUNK_ENV_VAR = "SIM_LIBERO_DYN_SAVE_CHUNKS"
EXEC_MODE_ENV_VAR = "SIM_LIBERO_DYN_EXEC_MODE"
LATENCY_MS_ENV_VAR = "SIM_LIBERO_DYN_LATENCY_MS"
ASYNC_THRESH_ENV_VAR = "SIM_LIBERO_DYN_ASYNC_THRESHOLD"
ASYNC_EMPTY_ENV_VAR = "SIM_LIBERO_DYN_ASYNC_EMPTY"
FREEZE_UNDERFLOW_ENV_VAR = "SIM_LIBERO_DYN_FREEZE_UNDERFLOW"
EXEC_MODES = ("sync", "async")
EMPTY_ACTION_MODES = ("zero", "hold")


def _scripts_dir() -> str:
    return os.environ.get(SCRIPTS_ENV_VAR, DEFAULT_SCRIPTS_DIR)


def _config_dir() -> str:
    return os.environ.get(CONFIG_ENV_VAR, DEFAULT_CONFIG_DIR)


@lru_cache(maxsize=1)
def _upstream():
    """Import helpers under upstream scripts/ (already using renamed libero_dyn)."""
    d = _scripts_dir()
    if d not in sys.path:
        sys.path.insert(0, d)
    import eval_dynamic_dummy_policy as DP
    import eval_dynamic_libero_style as ED
    from realtime_eval import runtime as RT
    if not ED.preview_compatible_eval_available():
        raise RuntimeError(
            "the render_dynamic_config_previews helpers are unavailable; "
            f"check that all three scripts under {d} are present")
    return DP, ED, RT


def _fake_args(seed: int):
    """`setup_preview_compatible_dynamic` reads only a few fields off args, so
    we build them from the upstream defaults.

    The policy-related fields (policy / openpi_* / replan_steps) are never used
    on the preview-compatible path, so placeholders suffice -- our actions come
    from the distributed model side and never take its policy branch.
    """
    import argparse as _ap
    return _ap.Namespace(
        preview_compatible_eval=True,
        preview_compatible_scope="all",
        keep_static_support_contact=True,
        static_support_clearance_m=STATIC_SUPPORT_CLEARANCE_M,
        platform_settle_steps=PLATFORM_SETTLE_STEPS,
        preview_compatible_settle_steps=SETTLE_STEPS,
        realign_after_platform_settle=True,
        num_steps_wait=WARMUP_STEPS,
        pre_policy_dynamic_steps=PRE_POLICY_DYNAMIC_STEPS,
        seed=int(seed),
        random_scale=0.0,
        policy="zero",
        replan_steps=5,
        openpi_host="127.0.0.1",
        openpi_port=8000,
        openpi_resize_size=224,
    )


def _speed_tag(speed: Optional[float]) -> str:
    if speed is None:
        return ""
    s = f"{float(speed):.6f}".rstrip("0").rstrip(".")
    return f"s{s.replace('.', 'p')}"


@dataclass(frozen=True)
class DynEpisodeSpec:
    item_id: str
    suite: str
    task_id: int
    level: str
    traj_index: int
    trial_idx: int
    task_description: str
    max_steps: int
    meta: dict

    @property
    def file_tag(self) -> str:
        sp = (self.meta or {}).get("speed")
        sp_part = f"_{_speed_tag(sp)}" if sp is not None else ""
        return (f"task{int(self.task_id):02d}_{self.level}"
                f"_traj{int(self.traj_index):02d}_trial{int(self.trial_idx):03d}{sp_part}")

    @property
    def group(self) -> str:
        return f"{BENCH}__{self.suite}__{self.level}"

    def __str__(self) -> str:
        sp = (self.meta or {}).get("speed")
        sp_part = f"@{float(sp):g}mps" if sp is not None else ""
        return f"{BENCH}:{self.item_id}/trial{self.trial_idx}{sp_part}"


@lru_cache(maxsize=8)
def _items_for_dir(config_dir: str, levels: tuple, trajs: tuple) -> list:
    DP, _ED, _RT = _upstream()
    items = DP.build_items(Path(config_dir), list(levels), list(trajs))
    logger.info("LIBERO-Dynamic enumerated %d items (levels=%s trajs=%s)",
                len(items), list(levels), list(trajs))
    return items


def _items(levels: tuple, trajs: tuple) -> list:
    return _items_for_dir(_config_dir(), levels, trajs)


def _item_by_id(item_id: str, levels: tuple, trajs: tuple) -> dict:
    for it in _items(levels, trajs):
        if str(it["item_id"]) == item_id:
            return it
    raise KeyError(f"item {item_id} not found")


def _patch_alpha_mps(obj, speed: float) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "alpha_mps":
                obj[k] = float(speed)
            else:
                _patch_alpha_mps(v, speed)
    elif isinstance(obj, list):
        for v in obj:
            _patch_alpha_mps(v, speed)


def _disable_logging_recursive(obj) -> None:
    if isinstance(obj, dict):
        if isinstance(obj.get("logging"), dict):
            obj["logging"]["enabled"] = False
        for v in obj.values():
            _disable_logging_recursive(v)
    elif isinstance(obj, list):
        for v in obj:
            _disable_logging_recursive(v)


def _prepare_speed_item(item: dict, speed: Optional[float], *, need_yaml: bool) -> tuple[dict, Optional[Path]]:
    """Return ``(item_deepcopy, temp_yaml_path)`` with ``alpha_mps`` updated in
    in-memory ``task_cfg`` (preview path) and, when ``need_yaml`` (wrapper path),
    a temp YAML with ``alpha_mps`` patched and colliding native logging disabled."""
    patched = copy.deepcopy(item)
    if speed is not None and "task_cfg" in patched and patched["task_cfg"] is not None:
        _patch_alpha_mps(patched["task_cfg"], float(speed))
    if not need_yaml:
        return patched, None
    import tempfile
    import yaml
    src = Path(item["config_path"])
    data = yaml.safe_load(src.read_text(encoding="utf-8"))
    if speed is not None:
        _patch_alpha_mps(data, float(speed))
    if isinstance(data, dict):
        data.setdefault("logging", {})
        _disable_logging_recursive(data)
    tag = _speed_tag(speed) or "default"
    fd, tmp_name = tempfile.mkstemp(prefix=f"libero_dyn_{tag}_", suffix=".yaml")
    os.close(fd)
    tmp_path = Path(tmp_name)
    tmp_path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    patched["config_path"] = str(tmp_path)
    return patched, tmp_path


def _extract_motion_speeds(
    states: list, task_cfg: Optional[dict] = None,
) -> tuple[list[float], list[float], list[str]]:
    """Return ``(linear_speeds_mps, angular_speeds_rad_s, motion_types)``.

    Yaw-rotation fixture scenes (``body_yaw_*``) are driven by
    ``alpha_yaw_rad_per_s`` / ``alpha_qpos_per_s`` (default 0.20 rad/s per
    upstream ``env_wrapper.py:722``) and ignore linear ``alpha_mps``; keep
    linear and angular speeds strictly separate.
    """
    motions: list[dict] = []
    for st in states or []:
        if isinstance(st, dict) and isinstance(st.get("motion"), dict):
            motions.append(st["motion"])
    if not motions and isinstance(task_cfg, dict):
        for k in ("motion", "dynamic_motion"):
            if isinstance(task_cfg.get(k), dict):
                motions.append(task_cfg[k])
    lin: list[float] = []
    ang: list[float] = []
    mtypes: list[str] = []
    for mot in motions:
        mtype = str(mot.get("type") or mot.get("trajectory") or "").lower()
        if mtype and mtype not in mtypes:
            mtypes.append(mtype)
        if mtype.startswith("body_yaw_") or ("yaw" in mtype and "alpha_yaw_rad_per_s" in mot):
            raw_ang = mot.get("alpha_yaw_rad_per_s", mot.get("alpha_qpos_per_s", 0.20))
            if raw_ang is not None:
                ang.append(round(float(raw_ang), 6))
        elif mot.get("alpha_mps") is not None:
            lin.append(round(float(mot["alpha_mps"]), 6))
    return lin, ang, mtypes


class DynEpisodeEnv(EpisodeEnvBase):
    """A dynamic-scene episode following the formal LIBERO-Dynamic profile.

    Supports all three official execution modes:
      * ``exec_mode="sync", latency_ms=0``   — Sync zero latency
      * ``exec_mode="sync", latency_ms>0``   — Sync calibrated fixed latency
      * ``exec_mode="async", latency_ms>=0`` — Async LeRobot action-queue with
        calibrated latency and 0.3*old + 0.7*new overlap merging
    """

    default_settle_steps = 0
    supports_async = False  # async latency queue is handled natively inside step_chunk

    def __init__(self, spec: DynEpisodeSpec, *, levels: tuple, trajs: tuple,
                 resolution: int = LIBERO_ENV_RESOLUTION,
                 camera_names=DEFAULT_CAMERA_NAMES, flip: str = "rot180",
                 seed: Optional[int] = None,
                 exec_mode: str = "sync",
                 latency_ms: float = 0.0,
                 async_chunk_threshold: float = 0.5,
                 async_empty_action: str = "zero",
                 freeze_on_underflow: bool = True,
                 save_video_dir: Optional[str] = None,
                 save_chunk_dir: Optional[str] = None) -> None:
        if exec_mode not in EXEC_MODES:
            raise ValueError(f"invalid exec_mode: {exec_mode!r}")
        if async_empty_action not in EMPTY_ACTION_MODES:
            raise ValueError(f"invalid async_empty_action: {async_empty_action!r}")
        if not math.isfinite(float(latency_ms)) or float(latency_ms) < 0.0:
            raise ValueError(f"latency_ms must be finite and >= 0, got {latency_ms}")
        if not math.isfinite(float(async_chunk_threshold)) or not (0.0 <= float(async_chunk_threshold) <= 1.0):
            raise ValueError(f"async_chunk_threshold must be in [0, 1], got {async_chunk_threshold}")
        self._exec_mode = str(exec_mode)
        self._latency_ms = float(latency_ms)
        self._latency_s = self._latency_ms / 1000.0
        self._async_chunk_threshold = float(async_chunk_threshold)
        self._async_empty_action = str(async_empty_action)
        self._freeze_on_underflow = bool(freeze_on_underflow)
        DP, ED, RT = _upstream()
        self._DP, self._ED, self._RT = DP, ED, RT
        base_item = _item_by_id(spec.item_id, levels, trajs)
        speed = (spec.meta or {}).get("speed")
        self._requested_speed = None if speed is None else float(speed)
        self._args = _fake_args(seed or 0)
        self._carrier_type = ED.item_preview_carrier_type(base_item)
        self._use_preview = bool(ED.should_use_preview_compatible_eval(base_item, self._args))
        self._item, self._tmp_cfg = _prepare_speed_item(
            base_item, speed, need_yaml=(not self._use_preview)
        )
        if self._use_preview:
            os.environ["LIBERO_DYNAMIC_CONFIG"] = "/nonexistent/_preview_compatible_eval_wrapper_disabled.yaml"
        else:
            os.environ["LIBERO_DYNAMIC_CONFIG"] = str(self._item["config_path"])
        os.environ["LIBERO_DYNAMIC_TRAJ_INDEX"] = str(self._item["traj_index"])
        os.environ["LIBERO_DYNAMIC_VARIANT_ID"] = str(self._item.get("variant_id", ""))
        os.environ.setdefault("LIBERO_DYNAMIC_AUTO_FINALIZE", "false")

        _L, bm, ew = LF._mods(BENCH)
        with contextlib.redirect_stdout(io.StringIO()):
            suite = bm.get_benchmark_dict()[spec.suite]()
        task = suite.get_task(spec.task_id)
        bddl = str(suite.get_task_bddl_file_path(spec.task_id))
        init_states = suite.get_task_init_states(spec.task_id)
        if not len(init_states):
            raise RuntimeError(f"{spec} has no initial state")
        self._init_state = init_states[int(spec.trial_idx) % len(init_states)]

        # As in the other plugins: robosuite samples object placement at
        # construction time, so pin the seed beforehand
        if seed is not None:
            np.random.seed((int(seed) + 1_000_003 * int(spec.task_id)
                            + 7919 * int(spec.trial_idx)
                            + 104729 * int(spec.traj_index)) % (2 ** 31))
        with contextlib.redirect_stdout(io.StringIO()):
            env = ew.OffScreenRenderEnv(
                bddl_file_name=bddl,
                camera_heights=int(resolution),
                camera_widths=int(resolution),
                camera_names=list(camera_names),
                control_freq=CONTROL_FREQ,
            )
        if seed is not None:
            env.seed(int(seed))

        self._states: list = []
        self._elapsed = 0.0
        self._policy_requests = 0
        self._requested_latency_s = 0.0
        self._simulated_latency_s = 0.0
        self._pending_wrapper_latency = False
        self._latency_hold_steps = 0
        self._async_queue: collections.deque[np.ndarray] = collections.deque()
        self._async_last_action = np.zeros(7, dtype=np.float32)
        self._async_executed_queue_actions = 0
        self._async_submit_executed_actions = 0
        self._async_underflow_steps = 0
        self._async_merge_count = 0
        self._async_dropped_prefix = 0
        self._last_chunk_size: Optional[int] = None
        super().__init__(spec, env=env, max_steps=spec.max_steps,
                         task_description=spec.task_description, group=spec.group,
                         camera_names=camera_names, flip=flip,
                         save_video_dir=save_video_dir, save_chunk_dir=save_chunk_dir)
        logger.info("created LIBERO-Dynamic environment: %s (mode=%s, latency=%.1fms, max_steps=%d, task=%s)",
                    spec, self._exec_mode, self._latency_ms, spec.max_steps, task.language)

    def _step_dynamic_raw(self, action: np.ndarray):
        if self._use_preview:
            raw_obs, reward, done, info = self._ED.preview_step_with_physical_dynamic(
                self._env, action, self._states, self._elapsed, PREVIEW_DT)
            self._elapsed += PREVIEW_DT
            self._ED.update_preview_state_offsets(self._states, self._elapsed)
            self._env.dynamic_multi_target_states = self._states
            return raw_obs, reward, done, info
        try:
            before_sim = float(self._env.sim.data.time)
        except Exception:
            before_sim = None
        raw_obs, reward, done, info = self._env.step(action.tolist())
        try:
            after_sim = float(self._env.sim.data.time)
        except Exception:
            after_sim = None
        step_dt = (after_sim - before_sim) if (before_sim is not None and after_sim is not None and after_sim > before_sim) else PREVIEW_DT
        self._elapsed += step_dt
        if self._pending_wrapper_latency:
            self._simulated_latency_s += max(0.0, step_dt - PREVIEW_DT)
            self._pending_wrapper_latency = False
        return raw_obs, reward, done, info

    def _do_reset(self) -> dict:
        """Formal LIBERO-Dynamic reset + settle + warmup + pre-policy motion."""
        if self._use_preview:
            self._env.dynamic_physical_platforms = {}
            self._env.dynamic_multi_target_states = []
        raw_obs = self._env.reset()
        self._states = []
        self._elapsed = 0.0
        self._policy_requests = 0
        self._requested_latency_s = 0.0
        self._simulated_latency_s = 0.0
        self._pending_wrapper_latency = False
        self._latency_hold_steps = 0
        self._async_queue.clear()
        self._async_last_action = np.zeros(7, dtype=np.float32)
        self._async_executed_queue_actions = 0
        self._async_submit_executed_actions = 0
        self._async_underflow_steps = 0
        self._async_merge_count = 0
        self._async_dropped_prefix = 0
        warm = np.asarray(self.settle_action(), dtype=np.float32)
        if self._use_preview:
            raw_obs, states, _consumed = self._ED.setup_preview_compatible_dynamic(
                self._env, self._item, self._args, self._init_state)
            self._states = list(states or [])
            for _ in range(WARMUP_STEPS):
                raw_obs, _r, _d, _i = self._ED.preview_step_with_platform_hold(
                    self._env, warm, self._states)
            for _ in range(PRE_POLICY_DYNAMIC_STEPS):
                raw_obs, _r, _d, _i = self._step_dynamic_raw(warm)
        else:
            raw_obs = self._env.set_init_state(self._init_state)
            if getattr(self._env, "dynamic_multi_target_states", None):
                park_fn = getattr(self._ED, "park_physical_platforms_below_scene", None)
                if callable(park_fn):
                    park_fn(self._env)
            for _ in range(WARMUP_STEPS):
                raw_obs, _r, _d, _i = self._env.step(warm.tolist())
            if hasattr(self._env, "append_fixture_supported_passenger_targets_from_contacts"):
                self._env.append_fixture_supported_passenger_targets_from_contacts()
            if getattr(self._env, "dynamic_multi_target_states", None):
                if hasattr(self._env, "_reset_dynamic_physical_platform_poses"):
                    self._env._reset_dynamic_physical_platform_poses()
            # All wrapper scenes (including fixture-motion scenes with empty
            # dynamic_multi_target_states) execute PRE_POLICY_DYNAMIC_STEPS
            # matching upstream realtime_eval/runtime.py:596-600.
            for _ in range(PRE_POLICY_DYNAMIC_STEPS):
                raw_obs, _r, _d, _i = self._env.step(warm.tolist())
                self._elapsed += PREVIEW_DT
            if hasattr(self._env, "env") and hasattr(self._env.env, "_get_observations"):
                raw_obs = self._env.env._get_observations()
        return raw_obs

    def settle_action(self) -> list[float]:
        """All-zero 7-vector, as upstream uses.

        `eval_dynamic_libero_style.py:691` builds the warmup action as
        `np.zeros(action_dim(env))`, so the **gripper command is 0, not -1**.
        With robosuite's incremental Panda gripper (`panda_gripper.py:55` acts
        on `sign(action)`), 0 holds the fingers where the initial state put them
        while -1 drives them open.
        """
        return [0.0] * 7

    def step(self, action) -> tuple[dict, float, bool, dict]:
        self._ensure_open()
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        raw_obs, reward, done, info = self._step_dynamic_raw(a)
        self._last_obs = self._standardize_obs(raw_obs)
        self._step_count += 1
        self._record_frame(self._last_obs)
        done = bool(done)
        if self.save_video_dir is not None and not self._video_saved:
            if done or self._step_count >= self.max_steps:
                self._save_video(success=bool(done or self.check_success()))
        return self._last_obs, float(reward), done, info

    def _advance_sync_latency(self) -> bool:
        """Advance dynamic physics by calibrated continuous latency (upstream runtime.py:486-533)."""
        if self._latency_s <= 0.0:
            return False
        if self._use_preview:
            adv_fn = getattr(self._ED, "preview_advance_physical_dynamic_time", None)
            if not callable(adv_fn):
                raise RuntimeError("preview_advance_physical_dynamic_time is unavailable")
            hold_state = self._RT._capture_robot_hold_state(self._env)
            sim = self._env.sim
            original_step = sim.step

            def _held_sim_step(*args, **kwargs):
                self._RT._restore_robot_hold_state(self._env, hold_state, zero_velocity=True)
                res = original_step(*args, **kwargs)
                self._RT._restore_robot_hold_state(self._env, hold_state, zero_velocity=True)
                return res

            sim.step = _held_sim_step
            try:
                self._RT._restore_robot_hold_state(self._env, hold_state, zero_velocity=True)
                advanced = float(adv_fn(self._env, self._states, self._elapsed, self._latency_s))
                self._RT._restore_robot_hold_state(self._env, hold_state, zero_velocity=True)
            finally:
                sim.step = original_step
            self._elapsed += advanced
            self._ED.update_preview_state_offsets(self._states, self._elapsed)
            self._env.dynamic_multi_target_states = self._states
            self._requested_latency_s += self._latency_s
            self._simulated_latency_s += advanced
            self._latency_hold_steps += 1
            self._last_obs = self._standardize_obs(self._RT._safe_obs(self._env, None))
            return False
        notify = getattr(self._env, "notify_inference_latency", None)
        if not callable(notify):
            raise RuntimeError("env-wrapper route cannot apply continuous inference latency")
        notify(self._latency_s)
        self._requested_latency_s += self._latency_s
        self._pending_wrapper_latency = True
        self._latency_hold_steps += 1
        return False

    def _merge_async_chunk(self, chunk: list[np.ndarray]) -> None:
        executed_since = int(self._async_executed_queue_actions) - int(self._async_submit_executed_actions)
        dropped = min(max(0, executed_since), len(chunk))
        usable = chunk[dropped:]
        overlap = min(len(self._async_queue), len(usable))
        merged: collections.deque[np.ndarray] = collections.deque()
        for i in range(overlap):
            merged.append(np.asarray(0.3 * self._async_queue[i] + 0.7 * usable[i], dtype=np.float32))
        for act in usable[overlap:]:
            merged.append(np.asarray(act, dtype=np.float32))
        self._async_queue = merged
        self._async_merge_count += 1
        self._async_dropped_prefix += int(dropped)

    def _next_async_action(self) -> tuple[np.ndarray, bool]:
        if self._async_queue:
            self._async_executed_queue_actions += 1
            return self._async_queue.popleft(), False
        self._async_underflow_steps += 1
        if self._async_empty_action == "hold":
            return self._async_last_action.copy(), True
        return np.zeros(7, dtype=np.float32), True

    def _step_async_one(self, action: np.ndarray, *, underflow: bool) -> bool:
        if not (underflow and self._freeze_on_underflow):
            _, _, done, _ = self.step(action)
            return bool(done)
        self._ensure_open()
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        hold_state = self._RT._capture_robot_hold_state(self._env)
        raw_obs, _reward, done, _info = self._RT._step_with_robot_hold(
            lambda _env, act: self._step_dynamic_raw(act),
            self._env, a, hold_state,
        )
        self._last_obs = self._standardize_obs(raw_obs)
        self._step_count += 1
        self._record_frame(self._last_obs)
        done = bool(done)
        if self.save_video_dir is not None and not self._video_saved:
            if done or self._step_count >= self.max_steps:
                self._save_video(success=bool(done or self.check_success()))
        return done

    def step_chunk(self, actions, *, record_chunk: bool = True) -> tuple[dict, bool, dict]:
        self._ensure_open()
        arr = np.asarray(actions, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        self._policy_requests += 1
        self._last_chunk_size = int(len(arr))
        if self._exec_mode == "sync":
            self._advance_sync_latency()
            return super().step_chunk(arr, record_chunk=record_chunk)

        # Official LeRobot/LIBERO-Dynamic async queue execution (control.py:520-524, runtime.py:866-889)
        chunk_list = [np.asarray(a, dtype=np.float32).reshape(-1) for a in arr]
        k_size = max(1, len(chunk_list))
        configured_threshold = int(math.ceil(k_size * self._async_chunk_threshold))
        delay_steps = int(math.ceil(max(0.0, self._latency_s) * CONTROL_FREQ))
        num_executed = 0
        done = False
        for _ in range(delay_steps):
            if self._step_count >= self.max_steps or done:
                break
            act, underflow = self._next_async_action()
            done = self._step_async_one(act, underflow=underflow)
            if not underflow:
                self._async_last_action = act.copy()
            num_executed += 1
            self._simulated_latency_s += PREVIEW_DT
        if not done and self._step_count < self.max_steps:
            self._merge_async_chunk(chunk_list)
            while not done and self._step_count < self.max_steps:
                if len(self._async_queue) <= configured_threshold and num_executed > 0:
                    break
                act, underflow = self._next_async_action()
                done = self._step_async_one(act, underflow=underflow)
                if not underflow:
                    self._async_last_action = act.copy()
                num_executed += 1
            self._async_submit_executed_actions = int(self._async_executed_queue_actions)
        if record_chunk:
            self.record_action_chunk(num_executed, raw_action_length=len(chunk_list))
        return self._last_obs, bool(done), {
            "num_executed": num_executed,
            "reached_max_steps": self._step_count >= self.max_steps,
        }

    def get_episode_result(self) -> dict:
        res = super().get_episode_result()
        states = self._states if self._use_preview else (
            getattr(self._env, "dynamic_multi_target_states", None) or [])
        cfg_lin, cfg_ang, motion_types = _extract_motion_speeds(states, self._item.get("task_cfg"))
        sim_time = None
        try:
            sim_time = round(float(self._env.sim.data.time), 6)
        except Exception:
            pass
        res.update({
            "exec_mode": self._exec_mode,
            "latency_ms": self._latency_ms,
            "requested_speed": self._requested_speed,
            "configured_speeds_mps": cfg_lin,
            "configured_angular_speeds_rad_s": cfg_ang,
            "motion_types": motion_types,
            "use_preview": bool(self._use_preview),
            "carrier_type": self._carrier_type,
            "policy_requests": int(self._policy_requests),
            "chunk_size_k": self._last_chunk_size,
            "async_chunk_threshold": self._async_chunk_threshold,
            "async_empty_action": self._async_empty_action,
            "freeze_on_underflow": bool(self._freeze_on_underflow),
            "requested_latency_s": round(float(self._requested_latency_s), 6),
            "simulated_latency_s": round(float(self._simulated_latency_s), 6),
            "latency_hold_steps": int(self._latency_hold_steps),
            "underflow_steps": int(self._async_underflow_steps),
            "async_merges": int(self._async_merge_count),
            "async_dropped_prefix": int(self._async_dropped_prefix),
            "elapsed_s": round(float(self._elapsed), 6),
            "sim_time_s": sim_time,
        })
        return res

    def close(self) -> None:
        try:
            super().close()
        finally:
            if getattr(self, "_tmp_cfg", None) is not None:
                try:
                    self._tmp_cfg.unlink(missing_ok=True)
                except OSError:
                    pass
                self._tmp_cfg = None


class LiberoDynamicBackend:
    name = "LIBERO-Dynamic"
    # 0 = skip the base class's settling loop. dyn settles inside
    # setup_preview_compatible_dynamic, and the subsequent WARMUP_STEPS warmup is
    # done in _do_reset itself (it must go through platform hold, which the base
    # class's loop bypasses by calling env.step directly).
    default_num_steps_wait = 0

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--levels", nargs="+", default=list(DEFAULT_LEVELS))
        parser.add_argument("--traj-indices", type=int, nargs="+",
                            default=list(DEFAULT_TRAJ_INDICES))
        parser.add_argument("--speeds", type=float, nargs="+", default=None,
                            help="optional alpha_mps speed overrides (e.g. 0.03 0.06 0.09 "
                                 "for the 1800-episode official three-speed grid)")
        parser.add_argument("--exec-mode", choices=EXEC_MODES, default="sync",
                            help="execution protocol: sync (with 0 or fixed latency) or async queue")
        parser.add_argument("--latency-ms", type=float, default=0.0,
                            help="calibrated fixed inference latency in milliseconds (0 = zero latency)")
        parser.add_argument("--async-chunk-threshold", type=float, default=0.5,
                            help="async queue refill threshold len(queue) <= ceil(K*threshold) (default: 0.5)")
        parser.add_argument("--async-empty-action", choices=EMPTY_ACTION_MODES, default="zero",
                            help="fallback action on async underflow: zero (generic runner) or hold (pi0.5 sweep)")
        parser.add_argument("--no-freeze-on-underflow", action="store_true",
                            help="disable upstream freeze_robot_on_underflow joint freeze during async underflow")
        parser.add_argument("--num-trials", type=int, default=1,
                            help="rollouts per item; default 1")
        parser.add_argument("--suites", nargs="+", default=["all"],
                            help="evaluate only these suites")
        parser.add_argument("--config-dir", default=DEFAULT_CONFIG_DIR)
        parser.add_argument("--scripts-dir", default=DEFAULT_SCRIPTS_DIR)
        parser.add_argument("--flip", choices=FLIP_MODES, default="rot180")
        parser.add_argument("--resolution", type=int, default=LIBERO_ENV_RESOLUTION)
        parser.add_argument("--save-video", action="store_true")
        parser.add_argument("--save-chunks", action="store_true")

    @staticmethod
    def list_episodes(args: argparse.Namespace) -> list[DynEpisodeSpec]:
        if int(args.num_trials) <= 0:
            raise ValueError(f"--num-trials must be > 0, got {args.num_trials}")
        lat_ms = float(getattr(args, "latency_ms", 0.0))
        if not math.isfinite(lat_ms) or lat_ms < 0.0:
            raise ValueError(f"--latency-ms must be finite and >= 0, got {args.latency_ms}")
        thresh = float(getattr(args, "async_chunk_threshold", 0.5))
        if not math.isfinite(thresh) or not (0.0 <= thresh <= 1.0):
            raise ValueError(f"--async-chunk-threshold must be in [0, 1], got {thresh}")
        os.environ[CONFIG_ENV_VAR] = str(args.config_dir)
        os.environ[SCRIPTS_ENV_VAR] = str(args.scripts_dir)
        levels, trajs = tuple(args.levels), tuple(args.traj_indices)
        if len(set(levels)) != len(levels):
            raise ValueError(f"duplicate --levels: {levels}")
        if len(set(trajs)) != len(trajs):
            raise ValueError(f"duplicate --traj-indices: {trajs}")
        items = _items(levels, trajs)
        found_levels = {str(it["level"]) for it in items}
        found_trajs = {int(it["traj_index"]) for it in items}
        if set(levels) - found_levels:
            raise ValueError(f"unknown --levels {sorted(set(levels) - found_levels)}")
        if set(trajs) - found_trajs:
            raise ValueError(f"unknown --traj-indices {sorted(set(trajs) - found_trajs)}")
        avail_suites = {str(it["suite"]) for it in items}
        want = None if (not args.suites or list(args.suites) == ["all"]) else set(args.suites)
        if want is not None:
            unknown = sorted(want - avail_suites)
            if unknown:
                raise ValueError(f"unknown suites for {BENCH}: {unknown} (available: {sorted(avail_suites)})")
        raw_speeds = getattr(args, "speeds", None)
        if raw_speeds:
            if any(not math.isfinite(float(s)) or float(s) <= 0.0 for s in raw_speeds):
                raise ValueError(f"--speeds values must be finite and > 0, got {raw_speeds}")
            speed_tags = [_speed_tag(s) for s in raw_speeds]
            if len(set(speed_tags)) != len(speed_tags):
                raise ValueError(f"duplicate speeds in --speeds: {raw_speeds}")
        _L, bm, _ew = LF._mods(BENCH)
        bd = bm.get_benchmark_dict()
        lang_cache: dict = {}
        exec_mode = str(getattr(args, "exec_mode", "sync"))
        async_empty = str(getattr(args, "async_empty_action", "zero"))
        freeze_underflow = not bool(getattr(args, "no_freeze_on_underflow", False))
        specs = []
        for it in items:
            suite = str(it["suite"])
            if want is not None and suite not in want:
                continue
            tid = int(it["task_id"])
            if (suite, tid) not in lang_cache:
                with contextlib.redirect_stdout(io.StringIO()):
                    ts = bd[suite]()
                lang_cache[(suite, tid)] = LF.get_language(BENCH, ts.get_task(tid),
                                                           suite=suite)
            speeds = list(getattr(args, "speeds", None) or [None])
            for sp in speeds:
                for k in range(int(args.num_trials or 1)):
                    meta = {"variant_name": str(it.get("variant_name", "")),
                            "level": str(it["level"]),
                            "exec_mode": exec_mode,
                            "latency_ms": float(lat_ms),
                            "async_chunk_threshold": float(thresh),
                            "async_empty_action": async_empty,
                            "freeze_on_underflow": freeze_underflow}
                    if sp is not None:
                        meta["speed"] = float(sp)
                    specs.append(DynEpisodeSpec(
                        item_id=str(it["item_id"]), suite=suite, task_id=tid,
                        level=str(it["level"]), traj_index=int(it["traj_index"]),
                        trial_idx=k, task_description=lang_cache[(suite, tid)],
                        max_steps=LF.max_steps_for(BENCH, suite),
                        meta=meta))
        if not specs:
            raise ValueError(f"[{BENCH}] no episodes matched the requested filters")
        logger.info("[%s] %d episodes total", BENCH, len(specs))
        return specs

    @staticmethod
    def spec_to_dict(s: DynEpisodeSpec) -> dict:
        return {"item_id": s.item_id, "suite": s.suite, "task_id": int(s.task_id),
                "level": s.level, "traj_index": int(s.traj_index),
                "trial_idx": int(s.trial_idx), "task_description": s.task_description,
                "max_steps": int(s.max_steps), "meta": dict(s.meta)}

    @staticmethod
    def spec_from_dict(d: dict) -> DynEpisodeSpec:
        return DynEpisodeSpec(
            item_id=str(d["item_id"]), suite=str(d["suite"]),
            task_id=int(d["task_id"]), level=str(d["level"]),
            traj_index=int(d["traj_index"]), trial_idx=int(d["trial_idx"]),
            task_description=str(d.get("task_description", "")),
            max_steps=int(d["max_steps"]), meta=dict(d.get("meta") or {}))

    @staticmethod
    def episode_key(d: dict) -> str:
        sp = (d.get("meta") or {}).get("speed")
        suffix = f"/{_speed_tag(sp)}" if sp is not None else ""
        return f"{d['item_id']}/{int(d['trial_idx'])}{suffix}"

    @staticmethod
    def episode_label(d: dict) -> str:
        sp = (d.get("meta") or {}).get("speed")
        suffix = f"@{float(sp):g}mps" if sp is not None else ""
        return f"{BENCH}:{d['item_id']}/trial{int(d['trial_idx'])}{suffix}"

    @staticmethod
    def result_metadata(d: dict) -> dict:
        meta = dict(d.get("meta") or {})
        out = {"bench": BENCH, "suite": d["suite"], "item_id": d["item_id"],
               "task_id": int(d["task_id"]), "level": d["level"],
               "traj_index": int(d["traj_index"]), "trial_idx": int(d["trial_idx"]),
               "max_steps": int(d["max_steps"]),
               "task_description": d.get("task_description", "")}
        if meta.get("speed") is not None:
            out["speed"] = float(meta["speed"])
        for k in ("exec_mode", "latency_ms", "async_chunk_threshold",
                  "async_empty_action", "freeze_on_underflow"):
            if meta.get(k) is not None:
                out[k] = meta[k]
        return out

    @staticmethod
    def create_reporter():
        from simulation.common.master import BinarySuccessReporter

        class _R:
            def __init__(self):
                self._s = BinarySuccessReporter("suite", lambda r: str(r.get("suite", "?")))
                self._l = BinarySuccessReporter("level", lambda r: str(r.get("level", "?")))
                self._sp = BinarySuccessReporter(
                    "speed", lambda r: f"{float(r['speed']):g}" if r.get("speed") is not None else "default")

            def add(self, rec):
                self._s.add(rec)
                self._l.add(rec)
                self._sp.add(rec)

            def progress_text(self):
                return self._s.progress_text()

            def final_lines(self):
                return ["per suite:", *self._s.final_lines(),
                        "per level:", *self._l.final_lines(),
                        "per speed:", *self._sp.final_lines()]

        return _R()

    @staticmethod
    def create_env(spec: DynEpisodeSpec, *, seed: int | None,
                   save_video_dir: str | None, save_chunk_dir: str | None = None):
        levels = tuple((os.environ.get("SIM_LIBERO_DYN_LEVELS")
                        or ",".join(DEFAULT_LEVELS)).split(","))
        trajs = tuple(int(x) for x in (os.environ.get("SIM_LIBERO_DYN_TRAJS")
                      or ",".join(str(i) for i in DEFAULT_TRAJ_INDICES)).split(","))
        return DynEpisodeEnv(
            spec, levels=levels, trajs=trajs,
            resolution=int(os.environ.get(RESOLUTION_ENV_VAR, LIBERO_ENV_RESOLUTION)),
            flip=os.environ.get(FLIP_ENV_VAR, "rot180"),
            seed=seed,
            exec_mode=os.environ.get(EXEC_MODE_ENV_VAR, "sync"),
            latency_ms=float(os.environ.get(LATENCY_MS_ENV_VAR, "0.0")),
            async_chunk_threshold=float(os.environ.get(ASYNC_THRESH_ENV_VAR, "0.5")),
            async_empty_action=os.environ.get(ASYNC_EMPTY_ENV_VAR, "zero"),
            freeze_on_underflow=(os.environ.get(FREEZE_UNDERFLOW_ENV_VAR, "1") != "0"),
            save_video_dir=(save_video_dir
                            if os.environ.get(VIDEO_ENV_VAR) == "1" else None),
            save_chunk_dir=(save_chunk_dir
                            if os.environ.get(CHUNK_ENV_VAR) == "1" else None),
        )

    @staticmethod
    def worker_env(args: argparse.Namespace, context: object) -> dict[str, str]:
        return {
            CONFIG_ENV_VAR: str(args.config_dir),
            SCRIPTS_ENV_VAR: str(args.scripts_dir),
            FLIP_ENV_VAR: str(args.flip),
            RESOLUTION_ENV_VAR: str(int(args.resolution)),
            VIDEO_ENV_VAR: "1" if getattr(args, "save_video", False) else "0",
            CHUNK_ENV_VAR: "1" if getattr(args, "save_chunks", False) else "0",
            EXEC_MODE_ENV_VAR: str(getattr(args, "exec_mode", "sync")),
            LATENCY_MS_ENV_VAR: str(float(getattr(args, "latency_ms", 0.0))),
            ASYNC_THRESH_ENV_VAR: str(float(getattr(args, "async_chunk_threshold", 0.5))),
            ASYNC_EMPTY_ENV_VAR: str(getattr(args, "async_empty_action", "zero")),
            FREEZE_UNDERFLOW_ENV_VAR: "0" if getattr(args, "no_freeze_on_underflow", False) else "1",
            "SIM_LIBERO_DYN_LEVELS": ",".join(str(x) for x in args.levels),
            "SIM_LIBERO_DYN_TRAJS": ",".join(str(x) for x in args.traj_indices),
        }

    @staticmethod
    def worker_description(args, context, env) -> str:
        return (f"bench={BENCH} levels={','.join(args.levels)} flip={args.flip} "
                f"exec_mode={getattr(args, 'exec_mode', 'sync')} "
                f"latency_ms={float(getattr(args, 'latency_ms', 0.0)):g}")


BACKEND = LiberoDynamicBackend()
