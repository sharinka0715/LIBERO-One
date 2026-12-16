"""Model-side network loop that connects to the LIBERO-One simulator
(simulation/run.py).

Synchronous mode: infer once per observation, send the action chunk back and
tell the simulator to execute the first ``exec_steps`` of it (the replan_steps
of each model's official evaluation code). No simulated inference latency, no
RTC -- LIBERO's official protocol is synchronous.

Inference itself is done by the policy object you pass in, which only needs::

    predict(obs, task_description) -> np.ndarray[T, 7]

``obs`` is the simulator's standard structure::

    obs["images"]["agentview"]            HWC uint8, already oriented per --flip
    obs["images"]["robot0_eye_in_hand"]   same
    obs["state"]["robot0_eef_pos"] etc.   raw robot proprio fields, **not flipped**

Returned actions follow LIBERO's native convention
``[dx,dy,dz,rx,ry,rz,gripper]`` (OSC delta axis-angle rotation vector), with
gripper -1 = open / +1 = close.
"""

from __future__ import annotations

import inspect
import logging
import pathlib
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import zmq

logger = logging.getLogger("libero_one.sim_client")

_REPO_ROOT = str(pathlib.Path(__file__).resolve().parents[1])


def load_protocol():
    """Import the simulator's wire protocol (needs only msgpack/numpy; pulls in
    no simulation or model code)."""
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    from simulation.common import protocol
    return protocol


class SimModelClient:
    """A ZMQ DEALER against the simulator master's model-ROUTER, looping
    get_obs -> infer -> put_action."""

    def __init__(
        self,
        policy,
        *,
        exec_steps: int,
        master_addr: str = "127.0.0.1",
        addr_file: Optional[str] = None,
        model_port: int = 5558,
        recv_timeout_s: float = 30.0,
        max_silence_s: float = 1800.0,
        poll_interval: float = 0.05,
        keep_alive: bool = False,
        idle_exit_s: float = 0.0,
        model_id: Optional[str] = None,
        stateful: Optional[bool] = None,
        multi_episode_state: Optional[bool] = None,
        allow_short_chunks: bool = False,
    ):
        self.policy = policy
        self._predict_ctx_mode = self._detect_context_mode(policy.predict)
        self._predict_accepts_context = self._predict_ctx_mode is not None
        self._reset_fn = getattr(policy, "reset", None)
        if not callable(self._reset_fn):
            self._reset_fn = None
        self._reset_ctx_mode = self._detect_context_mode(self._reset_fn) if self._reset_fn else None
        self._reset_accepts_context = self._reset_ctx_mode is not None
        snap_fn = getattr(policy, "snapshot_state", None)
        rest_fn = getattr(policy, "restore_state", None)
        self._snapshot_fn = snap_fn if (callable(snap_fn) and callable(rest_fn)) else None
        self._restore_fn = rest_fn if (callable(snap_fn) and callable(rest_fn)) else None
        explicit_id = model_id or getattr(policy, "model_id", None)
        if not explicit_id:
            explicit_id = f"{type(policy).__module__}.{type(policy).__qualname__}"
            logger.warning(
                "no explicit --model-id set; defaulting to class name %r "
                "(pass --model-id <checkpoint_name> for formal evaluations)",
                explicit_id,
            )
        self.model_id = str(explicit_id)
        self.allow_short_chunks = bool(allow_short_chunks)
        if stateful is not None:
            self.stateful = bool(stateful)
        elif getattr(policy, "stateful", None) is not None:
            self.stateful = bool(getattr(policy, "stateful"))
        else:
            self.stateful = self._reset_fn is not None
        self.multi_episode_state = (
            bool(multi_episode_state) if multi_episode_state is not None
            else bool(getattr(policy, "multi_episode_state", False))
        )
        self._last_episode_tag = None
        self._seen_episode_tags: dict[tuple, int] = {}
        self._control_snapshots: dict[tuple, dict[int, object]] = {}
        self._cold_reset_warned = False
        # keep_alive: do not exit on ALL_DONE; reconnect and wait for the next
        # benchmark's simulator. Use it when the GPU side is resident and the
        # CPU side rotates per benchmark, to avoid reloading the model each round.
        self.keep_alive = bool(keep_alive)
        self.idle_exit_s = float(idle_exit_s)
        self.idle_poll_s = 15.0
        self.exec_steps = int(exec_steps)
        if self.exec_steps < 1:
            raise ValueError(f"exec_steps must be >= 1, got {exec_steps}")
        self.protocol = load_protocol()
        self.poll_interval = float(poll_interval)
        self.ctx = zmq.Context.instance()
        self.model_port = int(model_port)
        self.addr_file = addr_file
        self.master_addr = str(master_addr)
        self.recv_timeout_ms = int(recv_timeout_s * 1000)
        self.max_silence_s = float(max_silence_s)
        self.sock = None
        self._cur_endpoint = None
        self._connect(self._resolve_addr())

    @staticmethod
    def _detect_context_mode(fn) -> Optional[tuple[str, str]]:
        """Return ``("kw"|"pos", param_name)`` only when ``fn`` explicitly
        declares a ``context`` or ``ctx`` parameter. Never match unrelated
        optional args (e.g. ``deterministic=False``) or catch-all ``**kwargs``."""
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return None
        for name in ("context", "ctx"):
            p = sig.parameters.get(name)
            if p is not None and p.kind not in (
                inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD
            ):
                mode = "pos" if p.kind == inspect.Parameter.POSITIONAL_ONLY else "kw"
                return (mode, name)
        return None

    def _resolve_addr(self) -> str:
        """Re-read the address file on every timeout, so a simulator restart on a
        new IP is picked up automatically."""
        if self.addr_file is not None:
            try:
                txt = Path(self.addr_file).read_text(encoding="utf-8").strip()
                if txt:
                    return txt.split(":")[0].strip()
            except FileNotFoundError:
                pass
            except OSError as exc:  # noqa: BLE001
                logger.warning("failed to read master address file (%s); keeping %s", exc, self.master_addr)
        return self.master_addr

    def _connect(self, addr: str) -> None:
        # Rebuild the socket on reconnect, so in-flight stale requests/replies
        # cannot desynchronise the request stream
        endpoint = f"tcp://{addr}:{self.model_port}"
        if self.sock is not None:
            try:
                self.sock.close(linger=0)
            except Exception:  # noqa: BLE001
                pass
        self.sock = self.ctx.socket(zmq.DEALER)
        self.sock.setsockopt(zmq.RCVTIMEO, self.recv_timeout_ms)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.connect(endpoint)
        self._cur_endpoint = endpoint
        logger.info("connected to master model-ROUTER %s", endpoint)

    def run(self, log_every: int = 20) -> None:
        P = self.protocol
        num_obs = 0
        episodes = set()
        t0 = time.time()
        window_time = 0.0
        last_ok = time.time()
        idle_since = None
        n_no_obs = 0
        client_info = {
            "model_id": self.model_id,
            "exec_steps": int(self.exec_steps),
            "stateful": bool(self.stateful),
            "multi_episode_state": bool(self.multi_episode_state),
        }
        while True:
            try:
                self.sock.send(P.pack({"type": P.P2M_GET_OBS, "client_info": client_info}))
                msg = P.unpack(self.sock.recv())
            except zmq.Again:
                silence = time.time() - last_ok
                # In resident mode the simulator disappears between rounds, so
                # silence is normal and must not trigger the max_silence exit
                # (a 30-minute gap would otherwise kill a resident GPU server).
                # Only idle_exit applies there.
                if (not self.keep_alive) and self.max_silence_s > 0 \
                        and silence > self.max_silence_s:
                    logger.error("silent for %.0fs (> %.0fs), exiting with error.", silence, self.max_silence_s)
                    if self.sock is not None:
                        self.sock.close(linger=0)
                    raise TimeoutError(
                        f"simulator silent for {silence:.0f}s (> {self.max_silence_s:.0f}s)"
                    )
                if self.keep_alive and self.idle_exit_s > 0 and idle_since is not None \
                        and time.time() - idle_since > self.idle_exit_s:
                    logger.info("resident and idle for over %.0fs, exiting.", self.idle_exit_s)
                    break
                new_addr = self._resolve_addr()
                if f"tcp://{new_addr}:{self.model_port}" != self._cur_endpoint:
                    logger.warning("peer address changed, reconnecting to %s", new_addr)
                    last_ok = time.time()
                elif idle_since is None:
                    logger.warning("no reply for %.0fs, rebuilding the connection and waiting...", silence)
                self._connect(new_addr)
                continue
            last_ok = time.time()
            mtype = msg.get("type")
            if mtype == P.M2P_ALL_DONE:
                logger.info("ALL_DONE received. this round obs=%d, episodes=%d, elapsed %.1fs",
                            num_obs, len(episodes), time.time() - t0)
                self._last_episode_tag = None
                self._seen_episode_tags.clear()
                self._control_snapshots.clear()
                if not self.keep_alive:
                    break
                # Resident mode: wait for the next benchmark's simulator. It
                # publishes its address to the same file, so polling for an
                # address change (or the old master vanishing) is enough.
                if idle_since is None:
                    idle_since = time.time()
                    logger.info("entering resident wait, polling %s for the next round", self.addr_file)
                if self.idle_exit_s > 0 and time.time() - idle_since > self.idle_exit_s:
                    logger.info("idle for over %.0fs, exiting.", self.idle_exit_s)
                    break
                time.sleep(self.idle_poll_s)
                self._connect(self._resolve_addr())
                continue
            if mtype == P.M2P_NO_OBS:
                n_no_obs += 1
                if n_no_obs % 200 == 0:
                    logger.info("waited for obs %d times in a row (%.0fs): the simulator has nothing to infer on yet",
                                n_no_obs, n_no_obs * self.poll_interval)
                time.sleep(self.poll_interval)
                continue
            if mtype != P.M2P_OBS:
                logger.warning("unknown reply: %s", mtype)
                continue

            if idle_since is not None:
                # A new round (the next benchmark) is starting; reset per-round stats
                logger.info("new round starting (idle %.0fs)", time.time() - idle_since)
                idle_since = None
                num_obs, episodes, t0, window_time = 0, set(), time.time(), 0.0
            num_obs += 1
            n_no_obs = 0
            uid, step_id = msg["uid"], int(msg["step_id"])
            run_id = msg.get("run_id")
            dispatch_id = msg.get("dispatch_id")
            episodes.add(uid)
            if num_obs <= 3:
                im = msg["obs"]["images"]
                st = msg["obs"]["state"]
                logger.info("obs %d received: uid=%s step=%d images=%s state keys=%d, inferring",
                            num_obs, uid, step_id,
                            {k: (v.shape, str(v.dtype)) for k, v in im.items()}, len(st))
            infer_t0 = time.time()
            infer_err = None
            chunk = None
            try:
                ctx = msg.get("context") or {
                    "run_id": run_id,
                    "uid": uid,
                    "step_id": step_id,
                    "query_index": step_id,
                    "is_new_episode": (step_id == 0),
                }
                ep_tag = (run_id, uid, ctx.get("arm"))
                is_new = bool(ctx.get("is_new_episode"))
                q_idx = int(ctx.get("query_index", step_id))
                if (
                    self.stateful
                    and not self.multi_episode_state
                    and not is_new
                    and self._last_episode_tag is not None
                    and ep_tag != self._last_episode_tag
                ):
                    raise RuntimeError(
                        f"interleaved episode on single-slot stateful policy: "
                        f"prev={self._last_episode_tag}, got={ep_tag} (query_index={q_idx})"
                    )
                should_reset = is_new or (ep_tag not in self._seen_episode_tags and q_idx == 0)
                pairing_mode = None
                snap_key = (run_id, uid)
                if ctx.get("arm") == "intervention" and bool(ctx.get("arm_switched")):
                    replay_chunks = int(ctx.get("replay_chunks", 0))
                    target_q = replay_chunks - 1
                    snaps = self._control_snapshots.pop(snap_key, None) or {}
                    if replay_chunks == 0 and self.stateful:
                        pairing_mode = "stateful_restored"
                        should_reset = True
                    elif self._restore_fn is not None and target_q in snaps:
                        self._restore_fn(snaps[target_q])
                        pairing_mode = "stateful_restored"
                        should_reset = False
                    elif self.stateful:
                        pairing_mode = "stateful_cold_reset"
                        if not self._cold_reset_warned:
                            logger.warning(
                                "stateful policy lacks snapshot_state()/restore_state(); "
                                "LIBERO-MAX intervention arm will cold-reset at arm switch"
                            )
                            self._cold_reset_warned = True
                    else:
                        pairing_mode = "context_aware" if self._predict_accepts_context else "stateless_no_context"
                if self._reset_fn is not None and should_reset:
                    if self._reset_ctx_mode is not None:
                        r_mode, r_name = self._reset_ctx_mode
                        if r_mode == "kw":
                            self._reset_fn(**{r_name: ctx})
                        else:
                            self._reset_fn(ctx)
                    else:
                        self._reset_fn()
                self._last_episode_tag = ep_tag
                self._seen_episode_tags[ep_tag] = q_idx
                if len(self._seen_episode_tags) > 4096:
                    self._seen_episode_tags.pop(next(iter(self._seen_episode_tags)))
                if self._predict_ctx_mode is not None:
                    p_mode, p_name = self._predict_ctx_mode
                    if p_mode == "kw":
                        chunk = self.policy.predict(msg["obs"], msg["spec"]["task_description"], **{p_name: ctx})
                    else:
                        chunk = self.policy.predict(msg["obs"], msg["spec"]["task_description"], ctx)
                else:
                    chunk = self.policy.predict(msg["obs"], msg["spec"]["task_description"])
                if ctx.get("arm") == "control" and self._snapshot_fn is not None:
                    self._control_snapshots.setdefault(snap_key, {})[q_idx] = self._snapshot_fn()
                    if len(self._control_snapshots) > 64:
                        self._control_snapshots.pop(next(iter(self._control_snapshots)))
                chunk = np.asarray(chunk, dtype=np.float32)
                if chunk.ndim == 1:
                    chunk = chunk[None, :]
                if chunk.ndim != 2 or len(chunk) == 0 or chunk.shape[1] != 7:
                    raise ValueError(f"invalid action chunk shape {chunk.shape}; expected [T>=1, 7]")
                if not self.allow_short_chunks and len(chunk) < self.exec_steps:
                    raise ValueError(
                        f"policy returned chunk length {len(chunk)} < configured exec_steps "
                        f"{self.exec_steps} (pass --allow-short-chunks only if intentional)"
                    )
                if not np.isfinite(chunk).all():
                    raise ValueError("action chunk contains NaN or Inf")
            except Exception as exc:  # noqa: BLE001 - report infra/model failure explicitly
                logger.exception("inference failed uid=%s step=%s; reporting episode crash", uid, step_id)
                infer_err = f"{type(exc).__name__}: {exc}"
            window_time += time.time() - infer_t0
            if infer_err is not None:
                err_msg = {
                    "type": P.P2M_INFER_ERROR,
                    "uid": uid,
                    "step_id": step_id,
                    "error": infer_err,
                }
                if run_id is not None:
                    err_msg["run_id"] = run_id
                if dispatch_id is not None:
                    err_msg["dispatch_id"] = dispatch_id
                self.sock.send(P.pack(err_msg))
                try:
                    P.unpack(self.sock.recv())
                except zmq.Again:
                    self._connect(self._resolve_addr())
                continue
            exec_steps = min(self.exec_steps, len(chunk))
            if num_obs <= 3:
                logger.info("inference %d done in %.2fs, chunk=%s, dispatching %d steps",
                            num_obs, time.time() - infer_t0, chunk.shape, exec_steps)
            if num_obs % log_every == 0:
                logger.info(
                    "%d inferences | last %d averaged %.3fs | chunk %d exec %d | episodes %d | total %.0fs",
                    num_obs, log_every, window_time / log_every, len(chunk),
                    exec_steps, len(episodes), time.time() - t0)
                window_time = 0.0
            put_msg = {
                "type": P.P2M_PUT_ACTION,
                "uid": uid,
                "step_id": step_id,
                "action": chunk,
                # Synchronous: no simulated latency, no RTC. The worker executes
                # the first exec_steps actions and then re-captures the observation.
                "delay": 0,
                "max_delay": 0,
                "exec_steps": int(exec_steps),
                "configured_exec_steps": int(self.exec_steps),
                "allow_short_chunks": bool(self.allow_short_chunks),
                "raw_action_length": int(len(chunk)),
                "async_mode": False,
                "short_round": False,
                "early_stopping": False,
                "model_call": True,
                "raw_output": None,
                "client_model_id": self.model_id,
            }
            if pairing_mode is not None:
                put_msg["policy_pairing_mode"] = pairing_mode
            if run_id is not None:
                put_msg["run_id"] = run_id
            if dispatch_id is not None:
                put_msg["dispatch_id"] = dispatch_id
            self.sock.send(P.pack(put_msg))
            try:
                ack = P.unpack(self.sock.recv())
            except zmq.Again:
                logger.warning("no ACK for put_action; rebuilding the connection.")
                self._connect(self._resolve_addr())
                continue
            last_ok = time.time()
            if ack.get("type") != P.M2P_ACK:
                logger.warning("put_action got a non-ACK reply (%s); rebuilding the connection.", ack.get("type"))
                self._connect(self._resolve_addr())
        if self.sock is not None:
            self.sock.close(linger=0)


def add_client_args(parser, *, default_exec_steps: int):
    """Networking and execution flags shared by all model clients."""
    parser.add_argument("--master-addr", default="127.0.0.1",
                        help="IP of the simulator's rank 0; alternative to --master-addr-file")
    parser.add_argument("--master-addr-file", default=None,
                        help="master_addr.txt under the simulator's output dir; survives a simulator restart on a new IP")
    parser.add_argument("--model-port", type=int, default=5558,
                        help="port on which the master listens for model clients; must match the simulator")
    parser.add_argument("--exec-steps", type=int, default=default_exec_steps,
                        help=f"steps actually executed per inference (replan_steps), default {default_exec_steps}")
    parser.add_argument("--recv-timeout", type=float, default=30.0)
    parser.add_argument("--max-silence", type=float, default=1800.0)
    parser.add_argument("--keep-alive", action="store_true",
                        help="do not exit on ALL_DONE; keep waiting for the next "
                             "benchmark's simulator (for a resident GPU side)")
    parser.add_argument("--idle-exit", type=float, default=0.0,
                        help="seconds of idleness before exiting in resident mode; 0 = never")
    parser.add_argument("--model-id", default=None,
                        help="explicit model/checkpoint identifier recorded in run_manifest.json")
    g_state = parser.add_mutually_exclusive_group()
    g_state.add_argument("--stateful", dest="stateful", action="store_true", default=None,
                         help="enable single-episode affinity for stateful/history policies")
    g_state.add_argument("--stateless", dest="stateful", action="store_false",
                         help="declare policy stateless for multi-episode interleaved scheduling")
    parser.add_argument("--allow-short-chunks", action="store_true",
                        help="allow policy chunks shorter than --exec-steps (disabled by default)")
    return parser


__all__ = ["SimModelClient", "add_client_args", "load_protocol"]
