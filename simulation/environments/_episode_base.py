"""Benchmark-agnostic single-episode rollout state machine, plus video and
action-chunk recording.

Subclasses only need to:
  * construct the robosuite env in ``__init__`` and call ``super().__init__(...)``
  * implement ``_do_reset()``: reset to this episode's initial state and return
    the raw obs

Division of responsibility: anything that is part of the evaluation protocol
and identical for every model (episode enumeration, initial state, step
budget, image orientation, the settling no-op) lives on the environment side;
anything that depends on a specific checkpoint (crop/resize, normalisation,
proprio concatenation, gripper encoding, action ensembling) lives on the model
side.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# The resolution the training data was rendered at
LIBERO_ENV_RESOLUTION = 256

# LIBERO's two default cameras
DEFAULT_CAMERA_NAMES = ("agentview", "robot0_eye_in_hand")

# Keep video filenames within Linux NAME_MAX (255)
_VIDEO_FILENAME_MAX_BYTES = 240

# LIBERO's native no-op, used while objects settle after reset: the last
# dimension -1 means "gripper open". This is an environment initialisation
# action, not a degraded model fallback.
DUMMY_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]

# Image orientation (raw MuJoCo render buffer has bottom-left origin):
#   * rot180 (default): img[::-1, ::-1] -- matches mainstream LIBERO training
#     data (lerobot/libero) and OpenVLA / openpi / FastWAM evaluation scripts.
#   * vflip: img[::-1, :] -- geometrically upright, unmirrored camera view.
# Language, state and action are never flipped.
FLIP_MODES = ("rot180", "vflip")


def apply_flip(img: np.ndarray, mode: str) -> np.ndarray:
    if mode == "rot180":
        return np.ascontiguousarray(img[::-1, ::-1])
    if mode == "vflip":
        return np.ascontiguousarray(img[::-1, :])
    raise ValueError(f"unknown image flip mode: {mode!r} (choose from {FLIP_MODES})")


class EpisodeEnvBase:
    """Atomic wrapper for evaluating a single episode.

    Typical use::

        env = SomeBenchEpisodeEnv(spec)
        obs = env.reset(num_steps_wait=10)
        for _ in range(env.max_steps):
            obs, reward, done, info = env.step(policy(obs))
            if done:
                break
        success = env.check_success()
        env.close()
    """

    def __init__(
        self,
        spec,
        *,
        env,
        max_steps: int,
        task_description: str,
        group: str,
        camera_names=DEFAULT_CAMERA_NAMES,
        flip: str = "rot180",
        save_video_dir: Optional[str] = None,
        save_chunk_dir: Optional[str] = None,
    ) -> None:
        if flip not in FLIP_MODES:
            raise ValueError(f"unknown image flip mode: {flip!r} (choose from {FLIP_MODES})")
        self.spec = spec
        self._env = env
        self._max_steps = int(max_steps)
        self.task_description = str(task_description)
        self.group = str(group)            # video subdirectory / success-rate grouping key
        self.camera_names = tuple(camera_names)
        self.flip = flip
        self.save_video_dir = pathlib.Path(save_video_dir) if save_video_dir else None
        self.save_chunk_dir = pathlib.Path(save_chunk_dir) if save_chunk_dir else None

        self._last_obs: Optional[dict] = None
        self._closed = False
        self._frame_buffer: list[np.ndarray] = []
        self._video_saved = False
        self._action_chunk_lengths: list[int] = []
        self._action_chunk_delays: list[int] = []
        self._raw_action_lengths: list[int] = []
        self._chunks_saved = False
        self._step_count = 0

    # ---------------- must be implemented by subclasses ----------------
    def _do_reset(self) -> dict:
        """Reset to this episode's initial state and return robosuite's raw obs."""
        raise NotImplementedError

    # ---------------- properties ----------------
    @property
    def max_steps(self) -> int:
        return self._max_steps

    @property
    def num_cameras(self) -> int:
        return len(self.camera_names)

    @staticmethod
    def dummy_action() -> list[float]:
        return list(DUMMY_ACTION)

    def settle_action(self) -> list[float]:
        """Action sent while objects settle after reset.

        Defaults to LIBERO's no-op (arm still, gripper opening). Benchmarks
        whose own evaluation script settles with a different action override
        this -- LIBERO-Dynamic, for instance, uses an all-zero 7-vector, which
        leaves the gripper where it is instead of driving it open.
        """
        return self.dummy_action()

    @property
    def settle_steps(self) -> int:
        """This episode's own settling length, used when the caller asks for
        the default by passing a negative ``num_steps_wait``.

        **Not unified across the family**: each benchmark follows the value its
        own evaluation script uses, which is the only way its published numbers
        can be reproduced. See docs/conventions.md.
        """
        return int(getattr(type(self), "default_settle_steps", 10))

    def _before_settle(self) -> None:
        """Hook called after the initial state is set, before settling begins."""

    def _after_settle(self, raw_obs: dict) -> dict:
        """Hook called once settling is done; returns the obs to carry forward.

        LIBERO-Pro2.0 uses this to start its perturbation clock, which must not
        tick during settling.
        """
        return raw_obs

    # ---------------- obs standardisation ----------------
    def _on_raw_obs(self, raw_obs: dict, *, is_initial: bool = False) -> None:
        """Hook called with the **raw** obs each step; a no-op by default.

        ``_standardize_obs`` keeps only ``robot0_*``, so object positions are
        dropped. Subclasses that need to track objects (e.g. SafeLIBERO
        deciding whether an obstacle was hit) override this.
        ``is_initial=True`` marks the first frame after reset and settling.
        """

    def _standardize_obs(self, raw_obs: dict) -> dict:
        """Convert the raw obs into a model-agnostic standard structure.

        - ``images``: per-camera frames, oriented per ``self.flip``, uint8 HWC.
        - ``state``: every raw ``robot0_*`` proprio field (eef pose, gripper
          qpos/qvel, joint pos/cos/sin/vel, …), with no quat2axisangle and no
          concatenation -- that is the model side's job. Object state does not
          start with ``robot0_`` and is excluded naturally.
        - state and action are never flipped; only images are.
        """
        images: dict[str, np.ndarray] = {}
        for cam in self.camera_names:
            key = f"{cam}_image"
            if key not in raw_obs:
                raise KeyError(f"camera image field missing from obs: {key}")
            images[cam] = apply_flip(np.asarray(raw_obs[key]), self.flip)

        image_keys = {f"{cam}_image" for cam in self.camera_names}
        state: dict[str, np.ndarray] = {}
        for key, value in raw_obs.items():
            if key in image_keys:
                continue
            if key.startswith("robot0_"):
                state[key] = np.asarray(value, dtype=np.float32)
        return {"images": images, "state": state}

    # ---------------- video recording ----------------
    def _obs_to_frame(self, obs: dict) -> np.ndarray:
        images = list(obs["images"].values())
        if len(images) == 1:
            return np.ascontiguousarray(images[0])
        return np.ascontiguousarray(np.concatenate(images, axis=1))

    def _record_frame(self, obs: dict) -> None:
        if self.save_video_dir is None:
            return
        self._frame_buffer.append(self._obs_to_frame(obs))

    def _spec_hash8(self) -> str:
        import hashlib
        return hashlib.sha1(str(self.spec).encode("utf-8")).hexdigest()[:8]

    def _episode_filename_stem(self, success: bool) -> str:
        """Unique filename stem shared by this episode's video and action-chunk files."""
        description = self.task_description.replace(" ", "_").replace("/", "_")
        prefix = f"{self.spec.file_tag}_{self._spec_hash8()}_{success}_"
        suffix = ".mp4"
        budget = (_VIDEO_FILENAME_MAX_BYTES
                  - len(prefix.encode("utf-8")) - len(suffix.encode("utf-8")))
        raw = description.encode("utf-8")
        if len(raw) > budget:
            description = raw[:budget].decode("utf-8", errors="ignore")
            logger.warning("video filename too long; truncated the instruction: %s", self.spec)
        return f"{prefix}{description}"

    def _save_video(self, success: bool) -> None:
        if self.save_video_dir is None or self._video_saved:
            return
        if not self._frame_buffer:
            logger.warning("video buffer empty, skipping write: %s", self.spec)
            self._video_saved = True
            return
        import imageio
        out_dir = self.save_video_dir / self.group
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{self._episode_filename_stem(success)}.mp4"
        writer = imageio.get_writer(str(out_path), fps=24)
        try:
            for frame in self._frame_buffer:
                writer.append_data(frame)
        finally:
            writer.close()
        n_frames = len(self._frame_buffer)
        self._frame_buffer.clear()
        self._video_saved = True
        logger.info("saved episode video (%d frames): %s", n_frames, out_path)

    def record_action_chunk(self, num_steps: int, *, delay: int = 0,
                            raw_action_length: int | None = None) -> None:
        """Record one action chunk and its delay.

        The ``action_chunks`` column is "steps actually executed + delay";
        subtracting the ``delays`` column gives the frames added to the video.
        """
        num_steps, delay = int(num_steps), int(delay)
        if num_steps < 0 or delay < 0:
            raise ValueError(f"steps and delay must be non-negative: steps={num_steps}, delay={delay}")
        if raw_action_length is None:
            raw_action_length = num_steps
        raw_action_length = int(raw_action_length)
        if raw_action_length < 0:
            raise ValueError(f"raw action length must be non-negative: {raw_action_length}")
        self._action_chunk_lengths.append(num_steps + delay)
        self._action_chunk_delays.append(delay)
        self._raw_action_lengths.append(raw_action_length)

    def _save_chunks(self, success: bool) -> None:
        """Write the chunk-length array as JSON sharing the video's stem."""
        if self.save_chunk_dir is None or self._chunks_saved:
            return
        out_dir = self.save_chunk_dir / self.group
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{self._episode_filename_stem(success)}.json"
        h8 = self._spec_hash8()
        for old in out_dir.glob(f"{self.spec.file_tag}_{h8}_*.json"):
            if old == out_path:
                continue
            try:
                old.unlink()
            except OSError:
                logger.warning("could not delete stale chunks %s; dedupe by trial when analysing", old.name)
        actual = sum(self._action_chunk_lengths) - sum(self._action_chunk_delays)
        if actual != int(self._step_count):
            logger.warning("chunks-delay disagrees with the executed step count: %s %d vs %d",
                           self.spec, actual, self._step_count)
        tmp = out_path.with_suffix(f"{out_path.suffix}.tmp.{os.getpid()}")
        try:
            tmp.write_text(json.dumps({
                "action_chunks": self._action_chunk_lengths,
                "delays": self._action_chunk_delays,
                "raw_action_lengths": self._raw_action_lengths,
            }, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, out_path)
        finally:
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass
        self._chunks_saved = True

    # ---------------- interaction API ----------------
    def reset(self, num_steps_wait: int = -1) -> dict:
        """Reset, set the initial state, then send ``num_steps_wait`` no-ops to
        let objects settle.

        A **negative** ``num_steps_wait`` (the default) means "use this
        benchmark's own value", i.e. ``self.settle_steps``. Settling is
        deliberately **not** unified across the family: each benchmark follows
        its own evaluation script, since that is what its published numbers were
        produced with.

        Those dummy steps do not count against max_steps. Intermediate frames
        are not recorded (the robot does not move, so they carry nothing); only
        the final settled frame becomes the video's first frame.
        """
        self._ensure_open()
        self._frame_buffer = []
        self._video_saved = False
        self._action_chunk_lengths = []
        self._action_chunk_delays = []
        self._raw_action_lengths = []
        self._chunks_saved = False
        self._step_count = 0
        self._language_history: list[tuple[int, str]] = []
        steps = int(num_steps_wait)
        if steps < 0:
            steps = int(self.settle_steps)
        raw_obs = self._do_reset()
        self._last_obs = self._standardize_obs(raw_obs)
        self._before_settle()
        action = self.settle_action()
        for _ in range(steps):
            raw_obs, _, _, _ = self._env.step(action)
            self._last_obs = self._standardize_obs(raw_obs)
        raw_obs = self._after_settle(raw_obs)
        self._last_obs = self._standardize_obs(raw_obs)
        # Official SafeLIBERO also records the obstacle's initial position only
        # after settling; we match that
        self._on_raw_obs(raw_obs, is_initial=True)
        self._record_language_snapshot(0)
        self._record_frame(self._last_obs)
        return self._last_obs

    def _record_language_snapshot(self, step_idx: int) -> str:
        cur = str(self.current_task_description())
        if not self._language_history or self._language_history[-1][1] != cur:
            self._language_history.append((int(step_idx), cur))
        return cur

    def get_obs(self) -> dict:
        if self._last_obs is None:
            raise RuntimeError("not reset yet, no obs available.")
        return self._last_obs

    def current_task_description(self) -> str:
        """Instruction to pass to the policy on the next inference call.

        Subclasses with runtime instruction changes (e.g. LIBERO-Pro2.0 D20)
        override this so updated prompts propagate to the model side.
        """
        return self.task_description

    def _is_step_done(self, raw_done: bool) -> bool:
        """Hook allowing subclasses (e.g. compound CF goals) to override termination
        consistently across step(), video recording, and chunk recording."""
        return bool(raw_done)

    def step(self, action) -> tuple[dict, float, bool, dict]:
        """Execute one 7-D action ``[dx,dy,dz,rx,ry,rz,gripper]``.

        The rotation delta ``[rx,ry,rz]`` is robosuite OSC's normalized
        axis-angle rotation vector; gripper is -1 = open / +1 = close.
        """
        self._ensure_open()
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        raw_obs, reward, done, info = self._env.step(action.tolist())
        self._last_obs = self._standardize_obs(raw_obs)
        self._on_raw_obs(raw_obs)
        self._step_count += 1
        self._record_language_snapshot(self._step_count)
        self._record_frame(self._last_obs)
        done = self._is_step_done(bool(done))
        if self.save_video_dir is not None and not self._video_saved:
            if done or self._step_count >= self.max_steps:
                self._save_video(success=bool(done or self.check_success()))
        return self._last_obs, float(reward), done, info

    def step_chunk(self, actions, *, record_chunk: bool = True) -> tuple[dict, bool, dict]:
        """Execute an action chunk end to end, returning only the final result.

        Per-frame observations are consumed internally (including video
        recording) rather than returned one by one, to keep communication cost
        down. Remaining actions are abandoned on ``done`` or at max_steps.
        """
        self._ensure_open()
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None, :]
        if actions.ndim != 2:
            raise ValueError(f"actions must be [T, dim] or [dim], got {actions.shape}")
        done = False
        last_reward = 0.0
        raw_info: dict = {}
        num_executed = 0
        for action in actions:
            _obs, reward, done, raw_info = self.step(action)
            last_reward = reward
            num_executed += 1
            if done or self._step_count >= self.max_steps:
                break
        info = {
            "num_executed": num_executed,
            "last_reward": last_reward,
            "reached_max_steps": self._step_count >= self.max_steps,
            "raw_info": raw_info,
        }
        if record_chunk:
            self.record_action_chunk(num_executed)
        return self._last_obs, bool(done), info

    def check_success(self) -> bool:
        self._ensure_open()
        return bool(self._env.check_success())

    def get_episode_result(self) -> dict:
        """Default terminal result dictionary for EpisodeEnvBase subclasses."""
        return {
            "success": bool(self.check_success()),
            "num_steps": int(self._step_count),
        }

    def close(self) -> None:
        """Release simulator resources; idempotent.

        If recording was enabled but nothing has been written yet (the caller
        stopped before done / max_steps), write once using the current success
        state so the recording is not lost.
        """
        if self._closed:
            return
        if self.save_video_dir is not None and not self._video_saved:
            try:
                self._save_video(success=self.check_success())
            except Exception:  # noqa: BLE001 - a failed last-resort write must not block cleanup
                logger.exception("last-resort video write failed before close: %s", self.spec)
        if self.save_chunk_dir is not None and not self._chunks_saved:
            try:
                self._save_chunks(success=self.check_success())
            except Exception:  # noqa: BLE001
                logger.exception("last-resort chunks write failed before close: %s", self.spec)
        try:
            self._env.close()
        except Exception:  # noqa: BLE001 - avoid raising during cleanup
            logger.exception("error while closing the environment: %s", self.spec)
        finally:
            self._closed = True
            self._last_obs = None
            self._frame_buffer.clear()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("the environment is closed; no further operations.")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


__all__ = [
    "DEFAULT_CAMERA_NAMES",
    "DUMMY_ACTION",
    "EpisodeEnvBase",
    "FLIP_MODES",
    "LIBERO_ENV_RESOLUTION",
    "apply_flip",
]
