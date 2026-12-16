"""LIBERO-MAX plugin: paired Base/Dynamic evaluation.

Unlike the other benchmarks, MAX does not produce a success rate but a
**paired difference**: each case runs two arms -- control (Base, no event) and
intervention (Dynamic, where exactly one event is injected once execution
reaches pre-grasp proximity). The arms share the task, initial state,
instruction, policy seed, and **the action prefix already executed before the
event** (`docs/BENCHMARK_SPEC.md` requires exact pre-event replay).

So one case is one episode unit that spans two arms internally:
  run control -> close the env -> build the intervention env -> replay the
  prefix until the event fires -> hand control back to the model -> run to
  completion -> report both together.

That way `simulation/common/` needs no changes at all: to the worker this is
still a single episode, with only the `done` returned by `step_chunk`
swallowed at the end of the control arm.

The two source groups (5600 Plus-derived, 2400 PRO-derived) have different
registries and data roots and must run in separate processes;
`tools/run_max_group.sh` sets the overlay environment variables.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from ._episode_base import DEFAULT_CAMERA_NAMES, FLIP_MODES, EpisodeEnvBase

# Matches the official MAX runner (run_openpi_libero_max.py:28), which is also
# our reference table
MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}
# CosmosInterventionEnv also defaults to 10, matching the family's num_steps_wait
WARMUP_STEPS = 10
ARMS = ("control", "intervention")

_SUITE_CACHE: dict = {}

FLIP_ENV_VAR = "LIBERO_MAX_FLIP"
RESOLUTION_ENV_VAR = "LIBERO_MAX_RESOLUTION"
VIDEO_ENV_VAR = "LIBERO_MAX_SAVE_VIDEO"
CHUNK_ENV_VAR = "LIBERO_MAX_SAVE_CHUNKS"
INSTR_ENV_VAR = "LIBERO_MAX_INSTRUCTION"


@dataclass(frozen=True)
class MaxEpisodeSpec:
    """One case = one Base/Dynamic pair. The case travels verbatim, so the
    worker never reads the manifest."""

    case_id: str
    group: str            # plus | pro
    suite: str            # base suite name, which decides max_steps
    change_type: str
    substrate_category: str
    case: dict

    @property
    def max_steps(self) -> int:
        return MAX_STEPS[self.suite]

    @property
    def file_tag(self) -> str:
        return self.case_id.replace("/", "_")

    def __str__(self) -> str:
        return f"{self.case_id}[{self.group}]"


def _language(spec: "MaxEpisodeSpec", task: Any) -> str:
    """The instruction handed to the policy.

    Among the 5,600 Plus-derived cases (7 categories x 800), the 4,800
    non-language cases carry Plus perturbation suffixes (issue #65) which are
    stripped under ``--instruction strip`` (default), while the 800 Language
    Instructions cases stay verbatim; ``--instruction raw`` passes ``task.language``
    unmodified for direct upstream comparison. PRO-derived cases (2,400) already
    carry the manifest's perturbed language directly via ``substrate_variant``.
    """
    raw = str(task.language).strip()
    if spec.group == "pro":
        return raw
    if os.environ.get(INSTR_ENV_VAR, "strip") == "raw":
        return raw          # reproduce official MAX behaviour, to quantify the
                            # offset the contamination causes
    from integration.libero_one import get_language

    return get_language("libero_plus", task)


def _load_task(case: dict):
    from libero.libero import benchmark
    from libero_max.substrate import load_case_task

    return load_case_task(case, benchmark, _SUITE_CACHE)


def _build_inner_env(spec: MaxEpisodeSpec, task, arm: str, resolution: int,
                     warmup_steps: int = WARMUP_STEPS):
    """Build one arm's underlying env: LIBERO env -> (PRO only) ProSubstrateEnv
    -> the Cosmos wrapper.

    Object placement is sampled during env construction, so a failure requires
    rebuilding with a new seed (not re-resetting). We therefore use MAX's own
    `create_libero_env_with_retry` (attempts=10, matching our other
    benchmarks).
    """
    import random

    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from libero_max.cosmos_integration import CosmosInterventionEnv
    from libero_max.env_factory import create_libero_env_with_retry
    from libero_max.pro_runtime import wrap_case_env

    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    seed = int(spec.case["policy_seed"])

    def factory():
        env = OffScreenRenderEnv(bddl_file_name=str(bddl),
                                 camera_heights=resolution, camera_widths=resolution)
        env.seed(seed)
        return env, str(task.language)

    def reseed(value: int) -> None:
        random.seed(value)
        np.random.seed(value)

    env, _desc = create_libero_env_with_retry(factory, policy_seed=seed, reseed=reseed)
    env = wrap_case_env(env, spec.case)
    env.seed(seed)
    return CosmosInterventionEnv(
        env=env,
        task_description=_language(spec, task),
        scenario=spec.case["scenario"],
        arm=arm,
        trace_path=os.devnull,   # we record results ourselves and do not write
                                 # MAX's trace file
        original_task_index=int(spec.case["task_index"]),
        init_state_index=int(spec.case["init_state_index"]),
        warmup_steps=int(warmup_steps),
    )


def _sim_state_sha256(arm: "MaxArmEpisode") -> str:
    st = arm._env.sim.get_state()
    h = hashlib.sha256()
    h.update(np.asarray(st.qpos, dtype=np.float64).tobytes())
    h.update(np.asarray(st.qvel, dtype=np.float64).tobytes())
    return h.hexdigest()


class MaxArmEpisode(EpisodeEnvBase):
    """A single arm, reusing the base class's image flipping, obs
    standardisation, recording and step accounting."""

    default_settle_steps = WARMUP_STEPS       # 10, per CosmosInterventionEnv

    def __init__(self, spec: MaxEpisodeSpec, *, arm: str, env, task,
                 init_states, task_description: str, flip: str,
                 save_video_dir=None, save_chunk_dir=None):
        super().__init__(
            spec, env=env, max_steps=spec.max_steps,
            task_description=task_description,
            group=f"{spec.group}/{spec.change_type}/{arm}",
            camera_names=DEFAULT_CAMERA_NAMES, flip=flip,
            save_video_dir=save_video_dir, save_chunk_dir=save_chunk_dir)
        self.arm = arm
        self._init_states = init_states
        self._idx = int(spec.case["init_state_index"])
        # CosmosInterventionEnv must be configured before it can judge
        # triggering: query_interval is used only by non-on_proximity trigger
        # types (all of MAX-8000 is on_proximity), while max_policy_steps feeds
        # into the policy_step boundary check.
        env.configure_episode(
            task_suite_name=spec.suite,
            policy_seed=int(spec.case["policy_seed"]),
            query_interval=5,
            max_policy_steps=spec.max_steps,
        )

    def _do_reset(self) -> dict:
        self._env.reset()
        return self._env.set_init_state(self._init_states[self._idx])

    @property
    def event_applied(self) -> bool:
        return bool(self._env.runtime.applied)

    @property
    def instruction(self) -> str:
        return str(self._env.runtime.current_instruction)

    @property
    def trigger_observation(self):
        return self._env.trigger_observation


class MaxPairedEpisode:
    """A case's two arms, presented to the worker as one episode."""

    def __init__(self, spec: MaxEpisodeSpec, *, resolution: int, flip: str,
                 save_video_dir=None, save_chunk_dir=None):
        self.spec = spec
        self._resolution = int(resolution)
        self._flip = flip
        self._video_dir = save_video_dir
        self._chunk_dir = save_chunk_dir
        self._task, self._init_states = _load_task(spec.case)
        self.task_description = _language(spec, self._task)
        self._arm_name = "control"
        self._arm: Optional[MaxArmEpisode] = None
        self._last_active: Optional[MaxArmEpisode] = None
        self._control_chunks: list[np.ndarray] = []
        self._num_steps_wait = WARMUP_STEPS
        self._outcome: dict[str, Any] = {
            "control_success": None, "intervention_success": None,
            "trigger_unreached": None, "control_steps": 0,
            "intervention_steps": 0, "replay_chunks": 0,
        }
        self._finished = False

    # ---------------- interface the worker needs ----------------
    @property
    def max_steps(self) -> int:
        # Each arm is budgeted by spec.max_steps separately; the sum is reported
        # here so outer accounting is not tripped up
        return 2 * self.spec.max_steps

    # Paired replay runs synchronously without early-stopping so worker.py never
    # leaks control-arm post-delay actions into the intervention arm or skips
    # the intervention arm altogether.
    supports_async = False
    supports_early_stopping = False

    def current_task_description(self) -> str:
        return self.task_description

    def _make_arm(self, arm: str) -> MaxArmEpisode:
        env = _build_inner_env(
            self.spec, self._task, arm, self._resolution,
            warmup_steps=self._num_steps_wait,
        )
        return MaxArmEpisode(
            self.spec, arm=arm, env=env, task=self._task,
            init_states=self._init_states,
            task_description=self.task_description, flip=self._flip,
            save_video_dir=self._video_dir, save_chunk_dir=self._chunk_dir)

    def reset(self, num_steps_wait: int = -1) -> dict:
        n = int(num_steps_wait)
        self._num_steps_wait = n if n >= 0 else WARMUP_STEPS
        self._arm = self._make_arm("control")
        self._last_active = self._arm
        self._control_chunks = []
        self._control_exec_actions = []
        self._post_event_queries = 0
        self._first_post_event_step = None
        self._skip_next_chunk_record = False
        obs = self._arm.reset(num_steps_wait=self._num_steps_wait)
        self._outcome["control_init_sha256"] = _sim_state_sha256(self._arm)
        return obs

    def get_obs(self) -> dict:
        return self._arm.get_obs()

    def current_arm(self) -> str:
        return str(self._arm_name)

    def current_arm_state(self) -> dict:
        is_int = (self._arm_name == "intervention")
        return {
            "arm": str(self._arm_name),
            "replay_chunks": int(self._outcome.get("replay_chunks", 0)) if is_int else 0,
            "replayed_steps": int(self._outcome.get("replayed_steps", 0)) if is_int else 0,
        }

    def step_chunk(self, actions, *, record_chunk: bool = True):
        if self._finished:
            raise RuntimeError("the episode has already finished")
        arm = self._arm
        self._last_active = arm
        if self._arm_name == "intervention":
            query_boundary_step = int(arm._step_count)
            was_applied_before = bool(arm.event_applied)
            obs, done, info = arm.step_chunk(actions, record_chunk=record_chunk)
            if was_applied_before or arm.event_applied:
                self._post_event_queries += 1
                if self._first_post_event_step is None:
                    self._first_post_event_step = query_boundary_step
            if done or info["reached_max_steps"]:
                self._finish_intervention(done)
            return obs, bool(done), info

        # control arm: preserve the FULL committed chunk for faithful intervention
        # replay (matching upstream run_openpi_libero_max.py:163-204).
        full_chunk = np.asarray(actions, dtype=np.float32)
        if full_chunk.ndim == 1:
            full_chunk = full_chunk.reshape(1, -1)
        obs, done, info = arm.step_chunk(full_chunk, record_chunk=record_chunk)
        exec_n = int(info["num_executed"])
        self._control_chunks.append(full_chunk.copy())
        if not (done or info["reached_max_steps"]):
            self._skip_next_chunk_record = False
            return obs, False, info

        # control is done -- capture independent executed action trace BEFORE closing
        self._control_exec_actions = [
            np.asarray(e["action"], dtype=np.float32).reshape(-1)
            for e in getattr(arm._env, "executed_actions", [])
        ]
        self._outcome["control_success"] = bool(arm.check_success())
        self._outcome["control_steps"] = int(arm._step_count)
        if not record_chunk:
            arm.record_action_chunk(exec_n)
            self._skip_next_chunk_record = True
        arm.close()
        obs, done2, info2 = self._start_intervention()
        combined_info = dict(info2)
        combined_info["num_executed"] = exec_n + int(self._outcome.get("replayed_steps", 0))
        if done2 or info2["reached_max_steps"]:
            self._finish_intervention(done2)
            return obs, True, combined_info
        return obs, False, combined_info

    def _start_intervention(self):
        import hashlib
        self._arm_name = "intervention"
        self._arm = self._make_arm("intervention")
        self._last_active = self._arm
        obs = self._arm.reset(num_steps_wait=self._num_steps_wait)
        int_sha = _sim_state_sha256(self._arm)
        self._outcome["intervention_init_sha256"] = int_sha
        matched = (int_sha == self._outcome.get("control_init_sha256"))
        self._outcome["init_state_match"] = bool(matched)
        if not matched:
            raise RuntimeError(
                f"{self.spec}: control vs intervention init state SHA-256 mismatch "
                f"({self._outcome.get('control_init_sha256')} != {int_sha})"
            )
        info = {"num_executed": 0, "last_reward": 0.0,
                "reached_max_steps": False, "raw_info": {}}
        done = False
        replayed_steps = 0
        for chunk in self._control_chunks:
            obs, done, info = self._arm.step_chunk(chunk, record_chunk=True)
            n_rep = int(info["num_executed"])
            self._outcome["replay_chunks"] += 1
            replayed_steps += n_rep
            if self._arm.event_applied or done or info["reached_max_steps"]:
                break
        int_exec_actions = [
            np.asarray(e["action"], dtype=np.float32).reshape(-1)
            for e in getattr(self._arm._env, "executed_actions", [])
        ]
        # Independent per-arm SHA-256 over the actual pre-event common executed prefix
        prefix_n = min(len(self._control_exec_actions), len(int_exec_actions))
        ctrl_hash = hashlib.sha256()
        int_hash = hashlib.sha256()
        for idx in range(prefix_n):
            ctrl_hash.update(np.ascontiguousarray(self._control_exec_actions[idx], dtype=np.float32).tobytes())
            int_hash.update(np.ascontiguousarray(int_exec_actions[idx], dtype=np.float32).tobytes())
        ctrl_sha = ctrl_hash.hexdigest()
        int_sha = int_hash.hexdigest()
        prefix_ok = (ctrl_sha == int_sha) and (
            prefix_n > 0 or (len(self._control_exec_actions) == 0 and len(int_exec_actions) == 0)
        )
        self._outcome["replayed_steps"] = int(replayed_steps)
        self._outcome["common_prefix_steps"] = int(prefix_n)
        self._outcome["control_prefix_sha256"] = ctrl_sha
        self._outcome["intervention_prefix_sha256"] = int_sha
        self._outcome["action_prefix_match"] = bool(prefix_ok)
        self._outcome["trigger_unreached"] = not self._arm.event_applied
        if not prefix_ok:
            raise RuntimeError(
                f"{self.spec}: control vs intervention executed action prefix mismatch "
                f"(steps={prefix_n}, {ctrl_sha[:16]} != {int_sha[:16]})"
            )
        return obs, bool(done), info

    def _finish_intervention(self, done: bool) -> None:
        arm = self._arm
        self._outcome["intervention_success"] = bool(arm.check_success())
        self._outcome["intervention_steps"] = int(arm._step_count)
        self._outcome["total_physical_steps"] = (
            int(self._outcome.get("control_steps", 0)) + int(arm._step_count)
        )
        self._outcome["post_event_queries"] = int(getattr(self, "_post_event_queries", 0))
        self._outcome["first_post_event_step"] = getattr(self, "_first_post_event_step", None)
        trig = arm.trigger_observation
        if trig:
            self._outcome["trigger_step"] = int(trig.get("policy_step", -1))
            self._outcome["trigger_distance_m"] = float(trig.get("distance_m", -1))
        self._finished = True

    def record_action_chunk(self, num_steps: int, **kw) -> None:
        if getattr(self, "_skip_next_chunk_record", False):
            self._skip_next_chunk_record = False
            return
        if self._last_active is not None:
            self._last_active.record_action_chunk(num_steps, **kw)

    def check_success(self) -> bool:
        # A single success rate is meaningless under the paired protocol; we
        # return the Dynamic arm result for base-class compatibility
        v = self._outcome.get("intervention_success")
        return bool(v) if v is not None else bool(self._arm.check_success())

    def get_episode_result(self) -> dict:
        o = dict(self._outcome)
        if o.get("control_success") is None and self._arm is not None:
            o["control_success"] = bool(self._arm.check_success())
        if o.get("intervention_success") is None:
            o["intervention_success"] = False
        b, d = bool(o["control_success"]), bool(o["intervention_success"])
        o.update({
            # the success column feeds the generic reporter; use the Dynamic arm
            "success": d,
            "base_success": b,
            "dynamic_success": d,
            # The 2x2 paired cells: item 3 of the spec's Reporting section
            "paired_outcome": f"({int(b)},{int(d)})",
            "case_id": self.spec.case_id,
            "source_group": self.spec.group,
            "change_type": self.spec.change_type,
            "substrate_category": self.spec.substrate_category,
            "suite": self.spec.suite,
        })
        return o

    def close(self) -> None:
        for a in (self._arm,):
            if a is not None:
                try:
                    a.close()
                except Exception:  # noqa: BLE001
                    pass
        self._arm = None


class LiberoMaxBackend:
    name = "LIBERO-MAX"
    default_num_steps_wait = WARMUP_STEPS

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--manifest", required=True,
                            help="benchmark/lite/libero_max_lite.json or max8000/...")
        parser.add_argument("--source-group", required=True, choices=("plus", "pro"),
                            help="the two groups have different registries and data roots, so they must run in separate processes")
        parser.add_argument("--resolution", type=int, default=256)
        parser.add_argument("--flip", choices=FLIP_MODES, default="rot180")
        parser.add_argument("--save-video", action="store_true")
        parser.add_argument("--save-chunks", action="store_true")
        parser.add_argument("--max-cases", type=int, default=0,
                            help="run only the first N cases (for smoke tests)")
        parser.add_argument("--instruction", choices=("strip", "raw"),
                            default="strip",
                            help="strip = remove Plus's perturbation suffix (default); "
                                 "raw = pass it through as official MAX does, to "
                                 "calibrate the offset")

    @staticmethod
    def list_episodes(args: argparse.Namespace) -> list[MaxEpisodeSpec]:
        cases = json.load(open(args.manifest))["cases"]
        want_pro = args.source_group == "pro"
        out: list[MaxEpisodeSpec] = []
        for c in cases:
            if bool(c.get("substrate_variant")) != want_pro:
                continue
            out.append(MaxEpisodeSpec(
                case_id=c["case_id"],
                group=args.source_group,
                suite=c["task_suite_name"],
                change_type=c["scenario"]["change_type"],
                substrate_category=str(c["substrate_category"]),
                case=c,
            ))
        if args.max_cases < 0:
            raise ValueError(f"--max-cases must be >= 0, got {args.max_cases}")
        seen_ids: set[str] = set()
        for s in out:
            if s.case_id in seen_ids:
                raise ValueError(f"libero_max: duplicate case_id in manifest: {s.case_id}")
            seen_ids.add(s.case_id)
        if args.max_cases:
            out = out[: args.max_cases]
        if not out:
            raise ValueError(f"libero_max: 0 cases matched source_group={args.source_group!r}")
        return out

    @staticmethod
    def spec_to_dict(s: MaxEpisodeSpec) -> dict:
        return {"case_id": s.case_id, "group": s.group, "suite": s.suite,
                "change_type": s.change_type,
                "substrate_category": s.substrate_category, "case": s.case}

    @staticmethod
    def spec_from_dict(d: dict) -> MaxEpisodeSpec:
        return MaxEpisodeSpec(**d)

    @staticmethod
    def episode_key(d: dict) -> str:
        return f"libero_max/{d['group']}/{d['case_id']}"

    @staticmethod
    def episode_label(d: dict) -> str:
        return f"{d['case_id']}({d['change_type']})"

    @staticmethod
    def result_metadata(d: dict) -> dict:
        return {"bench": "libero_max", "case_id": d["case_id"],
                "source_group": d["group"],
                "suite": d["suite"], "change_type": d["change_type"],
                "substrate_category": d["substrate_category"],
                "max_steps": MAX_STEPS[d["suite"]]}

    @staticmethod
    def create_env(spec: MaxEpisodeSpec, *, seed=None, save_video_dir=None,
                   save_chunk_dir=None):
        # As in libero_bench: per-run parameters reach worker processes through
        # environment variables
        return MaxPairedEpisode(
            spec,
            resolution=int(os.environ.get(RESOLUTION_ENV_VAR, 256)),
            flip=os.environ.get(FLIP_ENV_VAR, "rot180"),
            save_video_dir=(save_video_dir
                            if os.environ.get(VIDEO_ENV_VAR) == "1" else None),
            save_chunk_dir=(save_chunk_dir
                            if os.environ.get(CHUNK_ENV_VAR) == "1" else None))

    @staticmethod
    def worker_env(args: argparse.Namespace, context: object) -> dict[str, str]:
        return {
            FLIP_ENV_VAR: str(args.flip),
            RESOLUTION_ENV_VAR: str(int(args.resolution)),
            VIDEO_ENV_VAR: "1" if getattr(args, "save_video", False) else "0",
            CHUNK_ENV_VAR: "1" if getattr(args, "save_chunks", False) else "0",
            INSTR_ENV_VAR: str(getattr(args, "instruction", "strip")),
        }

    @staticmethod
    def worker_description(args, context, env) -> str:
        return f"libero_max group={args.source_group}"

    @staticmethod
    def create_reporter():
        class PairedReporter:
            """Report Base / Dynamic / paired difference in the progress line; a
            single success rate carries no meaning."""

            def __init__(self) -> None:
                self.n = 0
                self.base = 0
                self.dyn = 0
                self.cells = {"(1,1)": 0, "(1,0)": 0, "(0,1)": 0, "(0,0)": 0}
                self.unreached = 0

            def add(self, rec: dict) -> None:
                if rec.get("crashed"):
                    return
                self.n += 1
                self.base += int(bool(rec.get("base_success")))
                self.dyn += int(bool(rec.get("dynamic_success")))
                cell = rec.get("paired_outcome")
                if cell in self.cells:
                    self.cells[cell] += 1
                self.unreached += int(bool(rec.get("trigger_unreached")))

            def progress_text(self) -> str:
                if not self.n:
                    return "no valid results yet"
                b = 100.0 * self.base / self.n
                d = 100.0 * self.dyn / self.n
                return (f"n={self.n} Base {b:.1f}% Dynamic {d:.1f}% "
                        f"paired delta {d - b:+.1f}pp  trigger_unreached {self.unreached}")

            def final_lines(self) -> list[str]:
                if not self.n:
                    return ["no valid results"]
                b = 100.0 * self.base / self.n
                d = 100.0 * self.dyn / self.n
                keep, reg = self.cells["(1,1)"], self.cells["(1,0)"]
                cond = 100.0 * reg / (keep + reg) if (keep + reg) else float("nan")
                return [
                    f"paired cases {self.n}",
                    f"Base {b:.2f}%  Dynamic {d:.2f}%  paired delta {d - b:+.2f} pp",
                    "paired cells " + "  ".join(f"{k}={v}" for k, v in self.cells.items()),
                    f"regression rate count(1,0)/[(1,1)+(1,0)] = {cond:.2f}%",
                    f"trigger_unreached {self.unreached} (kept in the denominator, per spec)",
                ]

        return PairedReporter()


BACKEND = LiberoMaxBackend()
