"""Environment-independent worker state machine and asynchronous action timeline."""

from __future__ import annotations

import argparse
import logging
import os
import socket as pysocket
import traceback
import uuid

import numpy as np
import zmq

logger = logging.getLogger("env_worker")


class DistributedEnvWorker:
    """Common worker for environments implementing reset/get_obs/step_chunk/check_success."""

    def __init__(
        self,
        master_addr: str,
        master_env_port: int,
        *,
        backend,
        protocol,
        identity: str | None = None,
        save_video_dir: str | None = None,
        save_chunk_dir: str | None = None,
        seed: int | None = None,
    ) -> None:
        self.backend = backend
        self.protocol = protocol
        self.identity = identity or (
            f"{pysocket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}")
        self.save_video_dir = save_video_dir
        self.save_chunk_dir = save_chunk_dir
        self.seed = seed

        self.ctx = zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.DEALER)
        self.sock.setsockopt(zmq.IDENTITY, self.identity.encode())
        self.sock.connect(f"tcp://{master_addr}:{master_env_port}")
        logger.info(
            "[%s] connected to master env-ROUTER tcp://%s:%d",
            self.identity,
            master_addr,
            master_env_port,
        )

        self._env = None
        self._cur_uid: str | None = None
        self._total_steps = 0
        self._delay_prev = 0

    def collect_episode_result(self) -> dict:
        """Return environment-specific terminal metrics.

        Environments may implement ``get_episode_result()`` to return scores or subtask fields.
        Boolean environments fall back to ``check_success()``.
        """
        result_fn = getattr(self._env, "get_episode_result", None)
        if callable(result_fn):
            result = result_fn()
            if not isinstance(result, dict):
                raise TypeError("get_episode_result() must return a dict")
            return result
        return {"success": bool(self._env.check_success())}

    def _episode_result_and_success(self) -> tuple[dict, bool]:
        """Fetch terminal metrics and success in one call, using the same
        convention as ``collect_episode_result``.

        Early stopping must judge success before deciding to terminate, and must
        report the same metrics when it does. An environment with a custom
        ``get_episode_result()`` may be expensive or have side effects, so we
        query once and reuse. A missing boolean ``success`` key (e.g. an
        environment that only reports a score) is treated as "not successful",
        so early stopping still applies rather than silently disabling itself.
        """
        result = self.collect_episode_result()
        return result, bool(result.get("success", False))

    def _send(self, msg: dict) -> None:
        msg.setdefault("worker", self.identity)
        self.sock.send(self.protocol.pack(msg))

    def _close_env(self) -> None:
        if self._env is not None:
            try:
                self._env.close()
            except Exception:  # noqa: BLE001
                logger.exception("[%s] error while closing the env", self.identity)
            self._env = None
        self._cur_uid = None
        self._total_steps = 0
        self._delay_prev = 0

    def _handle_assign(self, msg: dict) -> None:
        self._close_env()
        uid = msg["uid"]
        spec = self.backend.spec_from_dict(msg["spec"])
        self._cur_uid = uid
        self._total_steps = 0
        self._delay_prev = 0
        try:
            self._env = self.backend.create_env(
                spec,
                seed=self.seed,
                save_video_dir=self.save_video_dir,
                save_chunk_dir=self.save_chunk_dir,
            )
            obs = self._env.reset(num_steps_wait=int(msg.get("num_steps_wait", 0)))
            ready = {
                "type": self.protocol.W2M_EPISODE_READY,
                "uid": uid,
                "obs": obs,
            }
            td_fn = getattr(self._env, "current_task_description", None)
            task_description = td_fn() if callable(td_fn) else getattr(self._env, "task_description", None)
            if task_description:
                ready["task_description"] = str(task_description)
            arm_fn = getattr(self._env, "current_arm", None)
            if callable(arm_fn):
                ready["arm"] = str(arm_fn())
            self._send(ready)
        except Exception as exc:  # noqa: BLE001
            logger.exception("[%s] assign %s failed", self.identity, uid)
            self._close_env()
            self._send({
                "type": self.protocol.W2M_ERROR,
                "uid": uid,
                "msg": f"{exc}\n{traceback.format_exc()}",
            })
            self._send({"type": self.protocol.W2M_READY})

    @staticmethod
    def _available(seq: np.ndarray, start: int, n: int) -> np.ndarray:
        """Return only actions that exist in ``seq``; never repeat an action."""
        if n <= 0:
            return seq[:0]
        if start < 0:
            start = 0
        if start >= len(seq):
            return seq[:0]
        return np.asarray(seq[start:start + n], dtype=np.float32)

    def _step_chunk_without_recording(self, actions):
        """Execute a run of actions without recording the two halves of an
        asynchronous split as two separate chunks.

        Newer environments expose a ``record_chunk`` switch; the keyword-free
        call is kept for custom environments still on the old interface, so the
        worker's execution protocol stays backward compatible.
        """
        if callable(getattr(self._env, "record_action_chunk", None)):
            return self._env.step_chunk(actions, record_chunk=False)
        return self._env.step_chunk(actions)

    def _handle_step(self, msg: dict) -> None:
        uid = msg["uid"]
        if self._env is None or uid != self._cur_uid:
            logger.warning(
                "[%s] stale or mismatched step uid=%s (current %s), ignoring",
                self.identity,
                uid,
                self._cur_uid,
            )
            return
        try:
            chunk = np.asarray(msg["action"], dtype=np.float32)
            if chunk.ndim == 1:
                chunk = chunk[None, :]
            if chunk.ndim != 2 or len(chunk) == 0:
                raise ValueError(f"the action chunk must be non-empty 2-D, got {chunk.shape}")
            expected_dim = int(getattr(self._env, "action_dim", 7))
            if int(chunk.shape[1]) != expected_dim:
                raise ValueError(
                    f"invalid action chunk width {chunk.shape[1]}; expected {expected_dim}"
                )
            if not np.isfinite(chunk).all():
                raise ValueError("the action chunk contains NaN or Inf")
            delay = max(int(msg.get("delay", 0)), 0)
            max_delay = max(int(msg.get("max_delay", delay)), delay)
            action_dim = int(chunk.shape[1])
            skip = int(self._delay_prev)
            exec_steps = int(msg.get("exec_steps", 0)) or max(len(chunk) - delay, 1)
            exec_steps = max(exec_steps, 1)
            async_mode = bool(msg.get("async_mode", False) or delay > 0 or skip > 0)
            if async_mode and not getattr(self._env, "supports_async", True):
                raise RuntimeError(f"{type(self._env).__name__} does not support asynchronous delay mode")

            rtc_prefix_valid = True
            short_async_chunk = False
            if async_mode:
                # The first `skip` steps of this chunk already ran during the
                # previous inference. Only when the remaining length strictly
                # exceeds max_delay can a full RTC prefix be preserved past the
                # observation boundary.
                if len(chunk) > skip + max_delay:
                    boundary = max(skip, min(exec_steps, len(chunk) - max_delay))
                    pre = self._available(chunk, skip, boundary - skip)
                else:
                    # When actions run short, consume every remaining real
                    # action and capture the observation where they end. Only
                    # zero actions run during this inference, so the next chunk
                    # needs no skip.
                    short_async_chunk = True
                    rtc_prefix_valid = False
                    boundary = max(skip, len(chunk))
                    pre = self._available(chunk, skip, max(len(chunk) - skip, 0))
                    logger.warning(
                        "[%s] %s: chunk=%d <= previous_delay=%d + max_delay=%d; "
                        "RTC disabled this round; after the remaining actions, waiting %d all-zero steps",
                        self.identity, uid, len(chunk), skip, max_delay, delay)
            else:
                # Synchronous execution must never request more steps than the
                # model actually returned, even for old clients without the new
                # capped exec_steps field.
                boundary = min(exec_steps, len(chunk))
                pre = self._available(chunk, 0, boundary)

            if len(pre) == 0:
                logger.warning(
                    "[%s] %s: no executable action before the observation boundary "
                    "(chunk=%d, skip=%d, boundary=%d)",
                    self.identity,
                    uid,
                    len(chunk),
                    skip,
                    boundary,
                )
            _, done, info = self._step_chunk_without_recording(pre)
            executed_to_obs = int(info["num_executed"])
            reached_max = bool(info["reached_max_steps"])
            obs = self._env.get_obs()
            td_fn = getattr(self._env, "current_task_description", None)
            obs_task_desc = str(td_fn()) if callable(td_fn) else ""
            executed = executed_to_obs

            if not done and not reached_max and delay > 0:
                if short_async_chunk:
                    post = np.zeros((delay, action_dim), dtype=np.float32)
                else:
                    post = self._available(chunk, boundary, delay)
                    if len(post) != delay:
                        raise RuntimeError(
                            "the async RTC branch did not preserve enough actions: "
                            f"chunk={len(chunk)}, boundary={boundary}, "
                            f"delay={delay}, max_delay={max_delay}")
                _, done, info = self._step_chunk_without_recording(post)
                executed += int(info["num_executed"])
                reached_max = bool(info["reached_max_steps"])

            # Early stopping (--early-stopping): the master has counted two
            # consecutive rounds decoding shorter than the threshold. If the
            # environment still does not report success after this round's
            # actions, the episode is marked failed. The check must come after
            # the actions run -- those two rounds may be exactly what finishes
            # the task.
            early_stopped = False
            early_result: dict | None = None
            if (not bool(done) and not reached_max
                    and bool(msg.get("early_stop_ready", False))
                    and getattr(self._env, "supports_early_stopping", True)):
                early_result, succeeded = self._episode_result_and_success()
                if succeeded:
                    # Those two short rounds happened to finish the task (the
                    # environment's done signal can lag by a frame): finish
                    # normally as a success rather than an early-stop failure.
                    done = True
                else:
                    early_stopped = True
                    logger.info(
                        "[%s] %s: two consecutive short decodes and still no success; "
                        "early-stopping as a failure (after %d steps)",
                        self.identity, uid, self._total_steps + executed)

            record_chunk = getattr(self._env, "record_action_chunk", None)
            if callable(record_chunk):
                # Persist the delay together with the complete logical chunk.  The
                # environment stores ``executed + delay`` as the chunk column so
                # subtracting the delay column reconstructs physical steps.
                record_chunk(
                    executed,
                    delay=delay,
                    raw_action_length=max(int(msg.get("raw_action_length", len(chunk))), 0),
                )
            self._total_steps += executed
            self._delay_prev = delay if rtc_prefix_valid else 0
            if bool(done) or reached_max or early_stopped:
                # The early-stop branch just queried the terminal metrics;
                # reuse them rather than making the environment recompute
                result = (early_result if early_result is not None
                          else self.collect_episode_result())
                self._send({
                    "type": self.protocol.W2M_EPISODE_DONE,
                    "uid": uid,
                    "num_steps": self._total_steps,
                    "result": result,
                    # Let the record distinguish "failed after exhausting
                    # max_steps" from "cut short by early stopping"
                    "early_stopped": bool(early_stopped),
                })
                self._close_env()
                self._send({"type": self.protocol.W2M_READY})
            else:
                step_res = {
                    "type": self.protocol.W2M_STEP_RESULT,
                    "uid": uid,
                    "obs": obs,
                    "done": False,
                    "executed_steps": int(skip + executed_to_obs),
                    "delay": delay,
                    "rtc_prefix_valid": rtc_prefix_valid,
                }
                if obs_task_desc:
                    step_res["task_description"] = obs_task_desc
                arm_state_fn = getattr(self._env, "current_arm_state", None)
                if callable(arm_state_fn):
                    st = arm_state_fn() or {}
                    if st.get("arm"):
                        step_res["arm"] = str(st["arm"])
                    if "replay_chunks" in st:
                        step_res["replay_chunks"] = int(st["replay_chunks"])
                    if "replayed_steps" in st:
                        step_res["replayed_steps"] = int(st["replayed_steps"])
                else:
                    arm_fn = getattr(self._env, "current_arm", None)
                    if callable(arm_fn):
                        step_res["arm"] = str(arm_fn())
                self._send(step_res)
        except Exception as exc:  # noqa: BLE001
            logger.exception("[%s] step %s failed", self.identity, uid)
            self._close_env()
            self._send({
                "type": self.protocol.W2M_ERROR,
                "uid": uid,
                "msg": f"{exc}\n{traceback.format_exc()}",
            })
            self._send({"type": self.protocol.W2M_READY})

    def run(self) -> None:
        self._send({"type": self.protocol.W2M_READY})
        while True:
            msg = self.protocol.unpack(self.sock.recv())
            mtype = msg.get("type")
            if mtype == self.protocol.M2W_ASSIGN:
                self._handle_assign(msg)
            elif mtype == self.protocol.M2W_STEP:
                self._handle_step(msg)
            elif mtype == getattr(self.protocol, "M2W_ABORT", "abort"):
                if msg.get("uid") is None or msg.get("uid") == self._cur_uid:
                    logger.warning("[%s] aborting episode %s", self.identity, self._cur_uid)
                    self._close_env()
                    self._send({"type": self.protocol.W2M_READY})
            elif mtype == self.protocol.M2W_SHUTDOWN:
                logger.info("[%s] shutdown received, exiting.", self.identity)
                self._close_env()
                break
            else:
                logger.warning("[%s] unknown message type: %s", self.identity, mtype)
        self.sock.close(linger=0)


def add_common_worker_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--master-addr", default=os.environ.get("MASTER_ADDR", "127.0.0.1"))
    parser.add_argument(
        "--master-env-port",
        type=int,
        default=int(os.environ.get("MASTER_ENV_PORT", "5557")),
    )
    parser.add_argument("--identity", default=None)
    parser.add_argument("--save-video-dir", default=None)
    parser.add_argument("--save-chunk-dir", default=None)
    parser.add_argument("--seed", type=int, default=None)


def run_worker_cli(args: argparse.Namespace, *, backend, protocol) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    DistributedEnvWorker(
        master_addr=args.master_addr,
        master_env_port=args.master_env_port,
        backend=backend,
        protocol=protocol,
        identity=args.identity,
        save_video_dir=args.save_video_dir,
        save_chunk_dir=args.save_chunk_dir,
        seed=args.seed,
    ).run()


__all__ = ["DistributedEnvWorker", "add_common_worker_args", "run_worker_cli"]
