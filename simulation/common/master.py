"""Environment-independent distributed Master and result reporting interfaces."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import os
import sys
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Protocol, runtime_checkable

import zmq

logger = logging.getLogger("master")
RESULTS_FILENAME = "results.jsonl"
MANIFEST_FILENAME = "run_manifest.json"


def load_finished_keys(results_path: Path | str) -> dict[str, dict]:
    """Read a JSONL checkpoint in binary mode, skipping corrupt UTF-8/JSON or
    incomplete stub records."""
    results_path = Path(results_path)
    finished: dict[str, dict] = {}
    if not results_path.exists():
        return finished
    bad = 0
    with open(results_path, "rb") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw.decode("utf-8"))
                crashed = rec.get("crashed") if isinstance(rec, dict) else None
                succ = rec.get("success") if isinstance(rec, dict) else None
                valid_crashed = crashed is True
                valid_normal = (crashed is False or crashed is None) and isinstance(succ, bool)
                if (
                    not isinstance(rec, dict)
                    or not isinstance(rec.get("key"), str)
                    or not rec["key"]
                    or not (valid_crashed or valid_normal)
                ):
                    bad += 1
                    continue
                key = rec["key"]
            except Exception:  # noqa: BLE001
                bad += 1
                continue
            finished[key] = rec
    if bad:
        logger.warning(
            "checkpoint file %s has %d unparseable lines, skipped; those episodes will re-run.",
            results_path,
            bad,
        )
    return finished


def append_result(results_path: Path, record: dict) -> None:
    """Append and fsync one result record under an exclusive file lock.

    Repairs any missing trailing newline from a prior crashed write so a new
    JSON record is never concatenated onto a truncated tail fragment.
    """
    results_path = Path(results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    with open(results_path, "a+b") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.seek(0, os.SEEK_END)
            if f.tell() > 0:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    f.write(b"\n")
                f.seek(0, os.SEEK_END)
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def setup_logging(log_file: Optional[str] = None, *, append: bool = False) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(
            log_file, mode="a" if append else "w", encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=handlers,
        force=True,
    )


@runtime_checkable
class ResultReporter(Protocol):
    """Environment-owned metric aggregation.

    A future environment may implement arbitrary task hierarchies and official metrics without
    changing the scheduler. Records include standard execution fields plus backend metadata.
    """

    def add(self, record: dict) -> None: ...

    def progress_text(self) -> str: ...

    def final_lines(self) -> list[str]: ...


class BinarySuccessReporter:
    """Default grouped success reporter for environments with boolean episode success."""

    def __init__(
        self,
        group_name: str,
        group_from_record: Callable[[dict], str],
    ) -> None:
        self.group_name = group_name
        self.group_from_record = group_from_record
        self.stats: dict[str, dict[str, int]] = defaultdict(
            lambda: {"done": 0, "success": 0, "crashed": 0})

    def add(self, record: dict) -> None:
        group = str(self.group_from_record(record))
        stat = self.stats[group]
        if record.get("crashed"):
            stat["crashed"] += 1
            return
        stat["done"] += 1
        if record.get("success"):
            stat["success"] += 1

    def progress_text(self) -> str:
        if not self.stats:
            return f"per {self.group_name}: no results yet"
        parts = []
        for name, stat in sorted(self.stats.items()):
            rate = 100.0 * stat["success"] / max(stat["done"], 1)
            parts.append(
                f"{name} {stat['success']}/{stat['done']}={rate:.1f}%")
        return f"per-{self.group_name} success: " + " | ".join(parts)

    def final_lines(self) -> list[str]:
        lines = []
        for name, stat in sorted(self.stats.items()):
            rate = 100.0 * stat["success"] / max(stat["done"], 1)
            lines.append(
                f"  [{name}] success {stat['success']}/{stat['done']} = {rate:.1f}%"
                f", crashed {stat['crashed']}")
        return lines


@runtime_checkable
class MasterBackend(Protocol):
    """Environment-specific episode identity, metadata and metrics."""

    def spec_to_dict(self, spec: object) -> dict: ...

    def spec_from_dict(self, data: dict): ...

    def episode_key(self, spec_dict: dict) -> str: ...

    def episode_label(self, spec_dict: dict) -> str: ...

    def result_metadata(self, spec_dict: dict) -> dict: ...

    def create_reporter(self) -> ResultReporter: ...


def add_common_master_args(
    parser: argparse.ArgumentParser,
    *,
    default_num_steps_wait: int,
) -> None:
    parser.add_argument("--spec-file", required=True)
    parser.add_argument("--env-port", type=int, default=5557)
    parser.add_argument("--model-port", type=int, default=5558)
    parser.add_argument("--expected-workers", type=int, default=0)
    parser.add_argument("--num-steps-wait", type=int, default=default_num_steps_wait)
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--results-file", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-retry-crashed", action="store_true")
    parser.add_argument("--run-config-json", default=None)


def run_master_cli(
    args: argparse.Namespace,
    *,
    backend: MasterBackend,
    protocol,
) -> None:
    """Load launcher-generated episode specs and run the shared Master."""
    setup_logging(args.log_file, append=args.resume)
    spec_data = json.loads(Path(args.spec_file).read_text(encoding="utf-8"))
    if not isinstance(spec_data, list):
        raise TypeError("--spec-file must contain a JSON list of episode specs")
    specs = [backend.spec_from_dict(item) for item in spec_data]

    if args.results_file is not None:
        results_path = Path(args.results_file)
    elif args.log_file is not None:
        results_path = Path(args.log_file).resolve().parent.parent / RESULTS_FILENAME
    else:
        results_path = Path(RESULTS_FILENAME)
    logger.info(
        "checkpoint file: %s%s",
        results_path,
        " (existing)" if results_path.exists() else " (new)",
    )

    run_cfg = json.loads(args.run_config_json) if getattr(args, "run_config_json", None) else None
    rc = DistributedMaster(
        specs,
        backend=backend,
        protocol=protocol,
        env_port=args.env_port,
        model_port=args.model_port,
        expected_workers=args.expected_workers,
        num_steps_wait=args.num_steps_wait,
        results_path=results_path,
        resume=args.resume,
        retry_crashed=not args.no_retry_crashed,
        run_config=run_cfg,
    ).run()
    if rc and os.environ.get("SIM_ALLOW_CRASHES") != "1":
        raise SystemExit(rc)


@dataclass
class EpisodeState:
    uid: str
    spec_dict: dict
    status: str = "pending"
    worker: Optional[str] = None
    step_id: int = 0
    success: Optional[bool] = None
    num_steps: int = 0
    error: Optional[str] = None
    raw_output: object = None
    executed_steps: int = 0
    total_delay: int = 0
    num_infer: int = 0
    # Rounds that actually called the model (a client may mark a round
    # model_call=False in put_action to mean "reused the old plan, checked only")
    num_model_calls: int = 0
    result_payload: dict | None = None
    # Early stopping (--early-stopping): how many consecutive rounds decoded
    # shorter than the threshold. The counter must live in the master, not the
    # model client -- several client processes share one obs queue, so adjacent
    # rounds of the same episode may be handled by different processes and the
    # client has no notion of consecutiveness.
    consecutive_short: int = 0
    dispatched_at: float = 0.0
    awaiting_since: float = 0.0
    worker_since: float = 0.0
    dispatch_id: int = 0
    assigned_model: Optional[bytes] = None
    pinned_model: Optional[bytes] = None
    arm: Optional[str] = None
    query_index: int = 0
    is_new_episode: bool = True
    arm_switched: bool = False
    replay_chunks: int = 0
    replayed_steps: int = 0
    client_exec_steps: Optional[int] = None
    client_model_id: Optional[str] = None
    policy_pairing_mode: Optional[str] = None
    crash_type: Optional[str] = None


def _extract_episode_seed(spec_dict: dict) -> Optional[int]:
    meta = spec_dict.get("meta") or {}
    if isinstance(meta, dict) and meta.get("pro2_seed") is not None:
        return int(meta["pro2_seed"])
    case = spec_dict.get("case") or {}
    if isinstance(case, dict) and case.get("policy_seed") is not None:
        return int(case["policy_seed"])
    return None


def _derive_noise_seed(seed: Optional[int], query_index: int) -> Optional[int]:
    """Deterministic per-query 32-bit noise seed matching upstream LIBERO-MAX
    ``run_openpi_libero_max.py:45-49`` (SHA-256 of ``"{seed}:{query_index}"``)."""
    if seed is None:
        return None
    digest = hashlib.sha256(f"{int(seed)}:{int(query_index)}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def _compute_protocol_fingerprint(
    episode_specs: list,
    backend: MasterBackend,
    *,
    num_steps_wait: int,
    run_config: Optional[dict] = None,
) -> dict:
    h = hashlib.sha256()
    for spec in episode_specs:
        d = backend.spec_to_dict(spec)
        row = {"key": backend.episode_key(d), "spec": d}
        h.update(json.dumps(row, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))
        h.update(b"\n")
    return {
        "schema": "libero_one_run_manifest_v1",
        "backend": getattr(backend, "name", type(backend).__name__),
        "num_steps_wait": int(num_steps_wait),
        "plan_size": len(episode_specs),
        "plan_sha256": h.hexdigest(),
        "run_config": dict(run_config or {}),
    }


@dataclass
class MasterStats:
    total: int = 0
    done: int = 0
    crashed: int = 0
    success: int = 0


class DistributedMaster:
    """Common ROUTER/DEALER scheduler for arbitrary episode-based environments."""

    def __init__(
        self,
        episode_specs: list,
        *,
        backend: MasterBackend,
        protocol,
        env_port: int = 5557,
        model_port: int = 5558,
        expected_workers: int = 0,
        num_steps_wait: int = 0,
        results_path: Optional[Path] = None,
        resume: bool = False,
        retry_crashed: bool = True,
        run_config: Optional[dict] = None,
    ) -> None:
        self.backend = backend
        self.protocol = protocol
        self.reporter = backend.create_reporter()
        self.run_id = uuid.uuid4().hex[:12]
        self.num_steps_wait = int(num_steps_wait)
        self.expected_workers = int(expected_workers)
        self.results_path = Path(results_path) if results_path is not None else None
        self.resume = bool(resume)
        self.retry_crashed = bool(retry_crashed)
        self.infer_timeout_s = float(os.environ.get("SIM_INFER_TIMEOUT_S", "120"))
        self.worker_timeout_s = float(os.environ.get("SIM_STEP_TIMEOUT_S", "600"))
        self.protocol_fingerprint = _compute_protocol_fingerprint(
            episode_specs, backend, num_steps_wait=self.num_steps_wait, run_config=run_config
        )
        # Validate resume compatibility BEFORE binding sockets or mutating files
        manifest_path = (self.results_path.parent / MANIFEST_FILENAME) if self.results_path else None
        self._manifest_path = manifest_path
        self._client_config: Optional[dict] = None
        if self.results_path is not None and self.resume:
            if manifest_path.exists():
                prev = json.loads(manifest_path.read_text(encoding="utf-8"))
                diffs = [
                    k for k in ("backend", "num_steps_wait", "plan_size", "plan_sha256", "run_config")
                    if prev.get(k) != self.protocol_fingerprint.get(k)
                ]
                if diffs:
                    raise RuntimeError(
                        f"cannot --resume {self.results_path}: protocol fingerprint mismatch on {diffs}. "
                        "Use a new --output-dir for a changed evaluation protocol."
                    )
                if isinstance(prev.get("client_config"), dict):
                    self._client_config = dict(prev["client_config"])
                    self.protocol_fingerprint["client_config"] = dict(self._client_config)
            elif self.results_path.exists() and os.environ.get("SIM_ALLOW_LEGACY_RESUME") != "1":
                raise RuntimeError(
                    f"cannot --resume {self.results_path}: missing {MANIFEST_FILENAME} "
                    "(legacy or unverified output dir). Set SIM_ALLOW_LEGACY_RESUME=1 only "
                    "if you have independently verified protocol equivalence."
                )

        # Bind sockets BEFORE deleting any existing results.jsonl so port-in-use
        # failures never destroy prior output.
        self.ctx = zmq.Context.instance()
        self.env_router = self.ctx.socket(zmq.ROUTER)
        self.model_router = self.ctx.socket(zmq.ROUTER)
        try:
            self.env_router.bind(f"tcp://*:{env_port}")
            self.model_router.bind(f"tcp://*:{model_port}")
        except Exception:
            self.env_router.close(linger=0)
            self.model_router.close(linger=0)
            raise
        logger.info("master[%s] bound env-ROUTER:%d model-ROUTER:%d", self.run_id, env_port, model_port)

        if self.results_path is not None:
            write_manifest = False
            if not self.resume:
                if self.results_path.exists():
                    self.results_path.unlink()
                    logger.info("non-resume run: cleared previous %s", self.results_path)
                write_manifest = True
            elif not manifest_path.exists() and not self.results_path.exists():
                write_manifest = True
            if write_manifest:
                manifest_path.parent.mkdir(parents=True, exist_ok=True)
                mtmp = manifest_path.with_suffix(".json.tmp")
                mtmp.write_text(
                    json.dumps(self.protocol_fingerprint, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                os.replace(mtmp, manifest_path)

        self.poller = zmq.Poller()
        self.poller.register(self.env_router, zmq.POLLIN)
        self.poller.register(self.model_router, zmq.POLLIN)
        self._in_flight: dict[str, float] = {}
        self._worker_active: dict[str, str] = {}

        finished = load_finished_keys(results_path) if (resume and results_path) else {}
        if self.retry_crashed:
            before = len(finished)
            finished = {k: v for k, v in finished.items() if not v.get("crashed")}
            retried = before - len(finished)
            if retried:
                logger.info("checkpoint holds %d crashed records; re-running them", retried)

        self.episodes: dict[str, EpisodeState] = {}
        self.pending: deque[str] = deque()
        self.skipped: dict[str, dict] = {}
        for i, spec in enumerate(episode_specs):
            uid = f"ep{i:06d}"
            spec_dict = backend.spec_to_dict(spec)
            key = backend.episode_key(spec_dict)
            if key in finished:
                self.skipped[uid] = finished[key]
                continue
            self.episodes[uid] = EpisodeState(uid=uid, spec_dict=spec_dict)
            self.pending.append(uid)

        self.ready_workers: deque[str] = deque()
        self.obs_queue: deque[str] = deque()
        self.obs_store: dict[str, object] = {}
        self.known_workers: set[str] = set()
        self.shutdown_sent: set[str] = set()
        self.stats = MasterStats(total=len(self.episodes))

        self.prior_done = 0
        self.prior_success = 0
        self.prior_crashed = 0
        for record in self.skipped.values():
            self.reporter.add(record)
            if record.get("crashed"):
                self.prior_crashed += 1
            else:
                self.prior_done += 1
                self.prior_success += int(bool(record.get("success")))
        if self.resume:
            logger.info(
                "resume: skipping %d, %d to run this round",
                len(self.skipped),
                self.stats.total,
            )

        self._start_time: Optional[float] = None
        self._models_seen: set[bytes] = set()
        self._models_done_sent: set[bytes] = set()
        self._model_info: dict[bytes, dict] = {}
        self._model_bound_uid: dict[bytes, str] = {}

    def _send_worker(self, worker: str, msg: dict) -> None:
        self.env_router.send_multipart([worker.encode(), self.protocol.pack(msg)])

    def _send_model(self, model: bytes, msg: dict) -> None:
        self.model_router.send_multipart([model, self.protocol.pack(msg)])

    def _dispatch(self) -> None:
        while self.ready_workers and self.pending:
            worker = self.ready_workers.popleft()
            uid = self.pending.popleft()
            ep = self.episodes[uid]
            ep.status = "assigned"
            ep.worker = worker
            ep.worker_since = time.time()
            self._worker_active[worker] = uid
            self._send_worker(worker, {
                "type": self.protocol.M2W_ASSIGN,
                "uid": uid,
                "spec": ep.spec_dict,
                "num_steps_wait": self.num_steps_wait,
            })
            logger.info(
                "dispatch %s -> worker %s (%s)",
                uid,
                worker,
                self.backend.episode_label(ep.spec_dict),
            )

    @property
    def _all_terminal(self) -> bool:
        return self.stats.done + self.stats.crashed >= self.stats.total

    @staticmethod
    def _fmt_hms(seconds: float) -> str:
        seconds = int(max(seconds, 0))
        hours, rem = divmod(seconds, 3600)
        minutes, seconds = divmod(rem, 60)
        return f"{hours:d}:{minutes:02d}:{seconds:02d}"

    def _result_record(self, ep: EpisodeState, *, crashed: bool) -> dict:
        payload = ep.result_payload or {}
        record = {
            "key": self.backend.episode_key(ep.spec_dict),
            "uid": ep.uid,
            **self.backend.result_metadata(ep.spec_dict),
            "task_description": ep.spec_dict.get("task_description", ""),
            "success": None if crashed else ep.success,
            "num_steps": int(ep.num_steps),
            "crashed": bool(crashed),
            "num_infer": int(ep.num_infer),
            "num_model_calls": int(ep.num_model_calls),
            "total_delay": int(ep.total_delay),
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        reserved = set(record)
        for key, value in payload.items():
            if key not in reserved:
                record[key] = value
        if ep.client_exec_steps is not None and "client_exec_steps" not in record:
            record["client_exec_steps"] = int(ep.client_exec_steps)
        if ep.client_model_id and "client_model_id" not in record:
            record["client_model_id"] = str(ep.client_model_id)
        if ep.policy_pairing_mode and "policy_pairing_mode" not in record:
            record["policy_pairing_mode"] = str(ep.policy_pairing_mode)
        if crashed:
            record["crash_type"] = ep.crash_type or (
                "infer_error" if payload.get("infer_error") else "env_error"
            )
        if crashed and ep.error:
            record["error"] = ep.error.splitlines()[0][:500]
        return record

    def _persist_manifest(self) -> None:
        if self._manifest_path is None:
            return
        self._manifest_path.parent.mkdir(parents=True, exist_ok=True)
        mtmp = self._manifest_path.with_suffix(".json.tmp")
        mtmp.write_text(
            json.dumps(self.protocol_fingerprint, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(mtmp, self._manifest_path)

    def _validate_client_config(self, cinfo: dict) -> None:
        norm = {
            "model_id": str(cinfo.get("model_id") or ""),
            "exec_steps": int(cinfo["exec_steps"]) if cinfo.get("exec_steps") is not None else None,
            "stateful": bool(cinfo.get("stateful", False)),
            "multi_episode_state": bool(cinfo.get("multi_episode_state", False)),
        }
        if self._client_config is None:
            self._client_config = norm
            self.protocol_fingerprint["client_config"] = dict(norm)
            self._persist_manifest()
            logger.info("locked client protocol config: %s", norm)
            return
        if os.environ.get("SIM_ALLOW_MIXED_CLIENTS") == "1":
            return
        diffs = [
            k for k in ("model_id", "exec_steps", "stateful", "multi_episode_state")
            if self._client_config.get(k) != norm.get(k)
        ]
        if diffs:
            raise RuntimeError(
                f"mixed model client protocol rejected (mismatch on {diffs}): "
                f"expected={self._client_config}, got={norm}. "
                "Use a fresh --output-dir or set SIM_ALLOW_MIXED_CLIENTS=1 explicitly."
            )

    def _commit_terminal(
        self,
        ep: EpisodeState,
        *,
        crashed: bool,
        payload: Optional[dict] = None,
        success: Optional[bool] = None,
        num_steps: Optional[int] = None,
        error: Optional[str] = None,
    ) -> None:
        """Persist a terminal record FIRST; only commit in-memory terminal state
        and stats once disk persistence succeeds."""
        prev_payload, prev_succ, prev_steps, prev_err = (
            ep.result_payload, ep.success, ep.num_steps, ep.error
        )
        if payload is not None:
            ep.result_payload = payload
        if success is not None or crashed:
            ep.success = None if crashed else success
        if num_steps is not None:
            ep.num_steps = int(num_steps)
        if error is not None:
            ep.error = error
        record = self._result_record(ep, crashed=crashed)
        if self.results_path is not None:
            last_exc = None
            for attempt in range(3):
                try:
                    append_result(self.results_path, record)
                    last_exc = None
                    break
                except OSError as exc:
                    last_exc = exc
                    logger.warning("append_result attempt %d failed for %s: %s", attempt + 1, ep.uid, exc)
                    time.sleep(0.05 * (attempt + 1))
            if last_exc is not None:
                ep.result_payload, ep.success, ep.num_steps, ep.error = (
                    prev_payload, prev_succ, prev_steps, prev_err
                )
                raise RuntimeError(
                    f"failed to persist terminal record for {ep.uid} to {self.results_path}: {last_exc}"
                ) from last_exc
        ep.status = "crashed" if crashed else "done"
        ep.assigned_model = None
        ep.pinned_model = None
        ep.raw_output = None
        for m_id, b_uid in list(self._model_bound_uid.items()):
            if b_uid == ep.uid:
                self._model_bound_uid.pop(m_id, None)
        if ep.worker and self._worker_active.get(ep.worker) == ep.uid:
            self._worker_active.pop(ep.worker, None)
        self._in_flight.pop(ep.uid, None)
        self.obs_store.pop(ep.uid, None)
        if crashed:
            self.stats.crashed += 1
        else:
            self.stats.done += 1
            self.stats.success += int(bool(ep.success))
        self.reporter.add(record)
        self._log_progress(ep, crashed=crashed)

    def _log_progress(self, ep: EpisodeState, *, crashed: bool) -> None:
        finished = self.stats.done + self.stats.crashed
        label = self.backend.episode_label(ep.spec_dict)
        if crashed:
            logger.info("crashed %s (%s)", ep.uid, label)
        else:
            early = bool((ep.result_payload or {}).get("early_stopped"))
            logger.info(
                "done %s (%s) success=%s steps=%d%s",
                ep.uid,
                label,
                ep.success,
                ep.num_steps,
                " (early stop)" if early else "",
            )

        if self._start_time is not None and finished > 0:
            elapsed = time.time() - self._start_time
            remaining = self.stats.total - finished
            eta = elapsed / finished * remaining
            eta_clock = time.strftime("%H:%M:%S", time.localtime(time.time() + eta))
            timing = (
                f"elapsed {self._fmt_hms(elapsed)} | eta {self._fmt_hms(eta)} "
                f"(around {eta_clock})"
            )
        else:
            timing = "timing not started"
        logger.info(
            "progress %d/%d | %s | %s",
            finished,
            self.stats.total,
            timing,
            self.reporter.progress_text(),
        )

    def _handle_worker_msg(self, worker: str, msg: dict) -> None:
        p = self.protocol
        mtype = msg.get("type")
        if worker not in self.known_workers:
            self.known_workers.add(worker)
            suffix = f"/{self.expected_workers}" if self.expected_workers > 0 else ""
            logger.info(
                "env worker connected: %s (%d connected%s)",
                worker,
                len(self.known_workers),
                suffix,
            )

        if mtype == p.W2M_READY:
            if worker in self._worker_active:
                logger.warning("ignoring W2M_READY from busy worker %s (active=%s)",
                               worker, self._worker_active[worker])
                return
            if worker not in self.ready_workers:
                self.ready_workers.append(worker)
            return

        if mtype == p.W2M_EPISODE_READY:
            uid = msg["uid"]
            ep = self.episodes.get(uid)
            if ep is None or ep.status != "assigned" or ep.worker != worker:
                logger.warning("ignoring stale W2M_EPISODE_READY for %s from %s (status=%s, owner=%s)",
                               uid, worker, getattr(ep, "status", None), getattr(ep, "worker", None))
                return
            ep.status = "awaiting_action"
            ep.awaiting_since = time.time()
            ep.step_id = 0
            ep.query_index = 0
            ep.is_new_episode = True
            ep.arm_switched = False
            ep.replay_chunks = 0
            ep.replayed_steps = 0
            ep.arm = str(msg["arm"]) if msg.get("arm") else None
            ep.executed_steps = 0
            ep.raw_output = None
            ep.consecutive_short = 0
            if msg.get("task_description"):
                ep.spec_dict["task_description"] = msg["task_description"]
            self.obs_store[uid] = msg["obs"]
            self.obs_queue.append(uid)
            return

        if mtype == p.W2M_STEP_RESULT:
            uid = msg["uid"]
            ep = self.episodes.get(uid)
            if ep is None or ep.status != "stepping" or ep.worker != worker:
                logger.warning("ignoring stale W2M_STEP_RESULT for %s from %s (status=%s, owner=%s)",
                               uid, worker, getattr(ep, "status", None), getattr(ep, "worker", None))
                return
            ep.status = "awaiting_action"
            ep.awaiting_since = time.time()
            ep.step_id += 1
            new_arm = str(msg["arm"]) if msg.get("arm") else ep.arm
            if new_arm != ep.arm:
                ep.arm = new_arm
                ep.replay_chunks = int(msg.get("replay_chunks", 0))
                ep.replayed_steps = int(msg.get("replayed_steps", 0))
                ep.query_index = ep.replay_chunks
                ep.is_new_episode = True
                ep.arm_switched = True
            else:
                ep.query_index += 1
                ep.is_new_episode = False
                ep.arm_switched = False
            ep.executed_steps = int(msg.get("executed_steps", 0))
            if msg.get("task_description"):
                ep.spec_dict["task_description"] = str(msg["task_description"])
            if not bool(msg.get("rtc_prefix_valid", True)):
                ep.raw_output = None
            self.obs_store[uid] = msg["obs"]
            self.obs_queue.append(uid)
            return

        if mtype == p.W2M_EPISODE_DONE:
            uid = msg["uid"]
            ep = self.episodes.get(uid)
            if ep is None or ep.status in ("done", "crashed") or ep.worker != worker:
                return
            payload = dict(msg.get("result", {}))
            payload.update({
                key: value
                for key, value in msg.items()
                if key not in {"type", "uid", "worker", "num_steps", "result"}
            })
            succ = bool(payload["success"]) if payload.get("success") is not None else None
            self._commit_terminal(
                ep, crashed=False, payload=payload, success=succ,
                num_steps=int(msg.get("num_steps", 0)),
            )
            return

        if mtype == p.W2M_ERROR:
            uid = msg.get("uid")
            ep = self.episodes.get(uid) if uid else None
            if ep is None or ep.status in ("done", "crashed") or ep.worker != worker:
                return
            err_msg = msg.get("msg", "")
            ep.crash_type = "env_error"
            self._commit_terminal(ep, crashed=True, error=err_msg)
            if ep.error:
                logger.warning("crash detail %s: %s", uid, ep.error.splitlines()[0])
            return

        logger.warning("unknown worker message: %s", mtype)

    def _pop_obs_for_model(
        self,
        model: bytes,
        *,
        is_stateful: bool,
        is_multi_ep: bool,
    ) -> tuple[Optional[str], Optional[EpisodeState]]:
        bound_uid = self._model_bound_uid.get(model)
        if bound_uid is not None:
            b_ep = self.episodes.get(bound_uid)
            if b_ep is None or b_ep.status in ("done", "crashed"):
                self._model_bound_uid.pop(model, None)
                bound_uid = None
        kept: deque[str] = deque()
        picked_uid: Optional[str] = None
        picked_ep: Optional[EpisodeState] = None
        while self.obs_queue:
            cand = self.obs_queue.popleft()
            c_ep = self.episodes.get(cand)
            if c_ep is None or c_ep.status != "awaiting_action" or cand not in self.obs_store:
                continue
            if picked_uid is None:
                if bound_uid is not None:
                    if cand == bound_uid:
                        picked_uid, picked_ep = cand, c_ep
                        continue
                elif c_ep.pinned_model is None or c_ep.pinned_model == model:
                    picked_uid, picked_ep = cand, c_ep
                    if is_stateful:
                        c_ep.pinned_model = model
                        if not is_multi_ep:
                            self._model_bound_uid[model] = cand
                    continue
            kept.append(cand)
        self.obs_queue = kept
        return picked_uid, picked_ep

    def _handle_model_msg(self, model: bytes, msg: dict) -> None:
        p = self.protocol
        mtype = msg.get("type")
        if model not in self._models_seen:
            self._models_seen.add(model)
            logger.info(
                "model connected: %s (%d models total)",
                model.hex()[:12],
                len(self._models_seen),
            )

        if mtype == p.P2M_GET_OBS:
            cinfo = msg.get("client_info")
            if isinstance(cinfo, dict):
                self._validate_client_config(cinfo)
                self._model_info[model] = dict(cinfo)
            if self._all_terminal:
                self._send_model(model, {"type": p.M2P_ALL_DONE})
                self._models_done_sent.add(model)
                return
            info = self._model_info.get(model) or {}
            is_stateful = bool(info.get("stateful", False))
            is_multi_ep = bool(info.get("multi_episode_state", False))
            uid, ep = self._pop_obs_for_model(model, is_stateful=is_stateful, is_multi_ep=is_multi_ep)
            if ep is None or uid is None:
                self._send_model(model, {"type": p.M2P_NO_OBS})
                return
            ep.status = "executing"
            ep.awaiting_since = 0.0
            ep.dispatch_id += 1
            ep.assigned_model = model
            ep.dispatched_at = time.time()
            self._in_flight[uid] = ep.dispatched_at
            if self._start_time is None:
                self._start_time = time.time()
                logger.info(
                    "first observation sent to the model, timing started. %d episodes to evaluate.",
                    self.stats.total,
                )
            ep_seed = _extract_episode_seed(ep.spec_dict)
            self._send_model(model, {
                "type": p.M2P_OBS,
                "run_id": self.run_id,
                "dispatch_id": ep.dispatch_id,
                "uid": uid,
                "spec": ep.spec_dict,
                "step_id": ep.step_id,
                "obs": self.obs_store[uid],
                "raw_output": ep.raw_output,
                "executed_steps": ep.executed_steps,
                "context": {
                    "run_id": self.run_id,
                    "uid": uid,
                    "episode_key": self.backend.episode_key(ep.spec_dict),
                    "suite": ep.spec_dict.get("suite"),
                    "bench": ep.spec_dict.get("bench") or getattr(self.backend, "name", None),
                    "arm": ep.arm,
                    "arm_switched": bool(ep.arm_switched),
                    "query_index": int(ep.query_index),
                    "replay_chunks": int(ep.replay_chunks),
                    "replayed_steps": int(ep.replayed_steps),
                    "step_id": int(ep.step_id),
                    "seed": ep_seed,
                    "noise_seed": _derive_noise_seed(ep_seed, int(ep.query_index)),
                    "is_new_episode": bool(ep.is_new_episode),
                },
            })
            return

        def _valid_lease(ep_obj: Optional[EpisodeState], m: dict) -> bool:
            if ep_obj is None or ep_obj.status != "executing" or ep_obj.worker is None:
                return False
            if ep_obj.assigned_model != model:
                return False
            if m.get("step_id") is None or int(m["step_id"]) != ep_obj.step_id:
                return False
            if str(m.get("run_id") or "") != self.run_id:
                return False
            if m.get("dispatch_id") is None or int(m["dispatch_id"]) != ep_obj.dispatch_id:
                return False
            return True

        if mtype == getattr(p, "P2M_INFER_ERROR", "infer_error"):
            uid = msg["uid"]
            ep = self.episodes.get(uid)
            self._send_model(model, {"type": p.M2P_ACK, "uid": uid})
            if not _valid_lease(ep, msg):
                logger.warning("ignoring stale P2M_INFER_ERROR for %s from %s", uid, model.hex()[:8])
                return
            worker = ep.worker
            ep.crash_type = "infer_error"
            self._commit_terminal(
                ep, crashed=True,
                payload={"infer_error": True},
                error=f"model inference error: {msg.get('error', 'unknown')}",
            )
            logger.warning("inference crash %s: %s", uid, ep.error)
            if worker:
                self._send_worker(worker, {
                    "type": getattr(p, "M2W_ABORT", "abort"),
                    "uid": uid,
                })
            return

        if mtype == p.P2M_PUT_ACTION:
            uid = msg["uid"]
            ep = self.episodes.get(uid)
            self._send_model(model, {"type": p.M2P_ACK, "uid": uid})
            if not _valid_lease(ep, msg):
                logger.warning(
                    "ignoring stale/unowned action for %s (got step=%s disp=%s from %s)",
                    uid, msg.get("step_id"), msg.get("dispatch_id"), model.hex()[:8],
                )
                return
            ep.status = "stepping"
            ep.worker_since = time.time()
            ep.assigned_model = None
            self._in_flight.pop(uid, None)
            self.obs_store.pop(uid, None)
            ep.raw_output = msg.get("raw_output")
            delay = max(int(msg.get("delay", 0)), 0)
            max_delay = max(int(msg.get("max_delay", delay)), delay)
            ep.total_delay += delay
            ep.num_infer += 1
            ep.num_model_calls += int(bool(msg.get("model_call", True)))
            # Early stopping: the consecutive-short counter accumulates here.
            # Any non-short round resets it, so the criterion is "consecutive",
            # not "cumulative". Once the worker sees early_stop_ready, it marks
            # the episode failed if the environment still has not succeeded
            # after executing this round -- success must be judged after the
            # actions run, which only the worker can do.
            early_stopping = bool(msg.get("early_stopping", False))
            if early_stopping:
                if bool(msg.get("short_round", False)):
                    ep.consecutive_short += 1
                else:
                    ep.consecutive_short = 0
            else:
                ep.consecutive_short = 0
            step_msg = {
                "type": p.M2W_STEP,
                "uid": uid,
                "action": msg["action"],
                "delay": delay,
                "max_delay": max_delay,
                "raw_action_length": max(int(msg.get("raw_action_length", len(msg["action"]))), 0),
                "async_mode": bool(msg.get("async_mode", delay > 0)),
                "early_stop_ready": bool(early_stopping and ep.consecutive_short >= 2),
            }
            if msg.get("exec_steps") is not None:
                es = max(int(msg["exec_steps"]), 1)
                cfg_es = max(int(msg.get("configured_exec_steps", es)), 1)
                act_len = len(msg["action"]) if hasattr(msg["action"], "__len__") else 1
                if not bool(msg.get("allow_short_chunks", False)) and (act_len < cfg_es or es < cfg_es):
                    err = (
                        f"short action chunk rejected for {uid}: got len={act_len}, exec_steps={es} "
                        f"< configured_exec_steps={cfg_es}"
                    )
                    logger.error("%s", err)
                    worker = ep.worker
                    ep.crash_type = "infer_error"
                    self._commit_terminal(ep, crashed=True, payload={"infer_error": True}, error=err)
                    if worker:
                        self._send_worker(worker, {"type": getattr(p, "M2W_ABORT", "abort"), "uid": uid})
                    return
                step_msg["exec_steps"] = es
                ep.client_exec_steps = cfg_es
                if self._client_config is None:
                    self._validate_client_config({
                        "model_id": str(msg.get("client_model_id") or ""),
                        "exec_steps": cfg_es,
                        "stateful": False,
                        "multi_episode_state": False,
                    })
                elif (
                    os.environ.get("SIM_ALLOW_MIXED_CLIENTS") != "1"
                    and self._client_config.get("exec_steps") is not None
                    and int(self._client_config["exec_steps"]) != cfg_es
                ):
                    raise RuntimeError(
                        f"exec_steps mismatch: expected {self._client_config['exec_steps']}, got {cfg_es}"
                    )
            if msg.get("client_model_id"):
                ep.client_model_id = str(msg["client_model_id"])
            if msg.get("policy_pairing_mode"):
                ep.policy_pairing_mode = str(msg["policy_pairing_mode"])
            self._send_worker(ep.worker, step_msg)
            return

        logger.warning("unknown model message: %s", mtype)

    def _notify_models_done(self) -> None:
        if not self._all_terminal:
            return
        for model in self._models_seen - self._models_done_sent:
            self._send_model(model, {"type": self.protocol.M2P_ALL_DONE})
            self._models_done_sent.add(model)

    def _maybe_shutdown_workers(self) -> None:
        if not self._all_terminal:
            return
        while self.ready_workers:
            worker = self.ready_workers.popleft()
            if worker not in self.shutdown_sent:
                self._send_worker(worker, {"type": self.protocol.M2W_SHUTDOWN})
                self.shutdown_sent.add(worker)

    def _shutdown_complete(self) -> bool:
        if not self._all_terminal:
            return False
        if self.expected_workers > 0:
            return len(self.shutdown_sent) >= self.expected_workers
        return bool(self.known_workers) and self.shutdown_sent >= self.known_workers

    def _reclaim_expired_leases(self) -> None:
        now = time.time()
        if self.infer_timeout_s > 0 and self._in_flight:
            for uid, dispatched_at in list(self._in_flight.items()):
                ep = self.episodes.get(uid)
                if ep is None or ep.status != "executing" or uid not in self.obs_store:
                    self._in_flight.pop(uid, None)
                    continue
                if now - dispatched_at > self.infer_timeout_s:
                    if ep.pinned_model is not None:
                        err = (
                            f"stateful inference lease expired for {uid} step={ep.step_id} "
                            f"dispatch={ep.dispatch_id} after {now - dispatched_at:.1f}s; "
                            "aborting episode to avoid double-stepping or orphaned binding"
                        )
                        logger.error("%s", err)
                        worker = ep.worker
                        ep.crash_type = "infer_timeout"
                        self._commit_terminal(ep, crashed=True, payload={"infer_timeout": True}, error=err)
                        if worker:
                            self._send_worker(worker, {
                                "type": getattr(self.protocol, "M2W_ABORT", "abort"),
                                "uid": uid,
                            })
                    else:
                        logger.warning(
                            "inference lease expired for %s step=%d dispatch=%d (%.1fs); re-queuing",
                            uid, ep.step_id, ep.dispatch_id, now - dispatched_at,
                        )
                        self._in_flight.pop(uid, None)
                        ep.assigned_model = None
                        ep.dispatch_id += 1
                        ep.status = "awaiting_action"
                        ep.awaiting_since = time.time()
                        self.obs_queue.append(uid)
        if self.infer_timeout_s > 0 and self.obs_queue:
            kept_q: deque[str] = deque()
            while self.obs_queue:
                uid = self.obs_queue.popleft()
                ep = self.episodes.get(uid)
                if (
                    ep is not None
                    and ep.status == "awaiting_action"
                    and ep.pinned_model is not None
                    and ep.awaiting_since > 0
                    and (now - ep.awaiting_since) > self.infer_timeout_s
                ):
                    err = (
                        f"pinned stateful client lost for {uid} step={ep.step_id} "
                        f"after waiting {now - ep.awaiting_since:.1f}s in awaiting_action; "
                        "aborting episode so it can be retried from scratch"
                    )
                    logger.error("%s", err)
                    worker = ep.worker
                    ep.crash_type = "pinned_client_lost"
                    self._commit_terminal(ep, crashed=True, payload={"pinned_client_lost": True}, error=err)
                    if worker:
                        self._send_worker(worker, {
                            "type": getattr(self.protocol, "M2W_ABORT", "abort"),
                            "uid": uid,
                        })
                    continue
                kept_q.append(uid)
            self.obs_queue = kept_q
        if self.worker_timeout_s > 0 and self._worker_active:
            for worker, uid in list(self._worker_active.items()):
                ep = self.episodes.get(uid)
                if ep is None or ep.status not in ("assigned", "stepping"):
                    continue
                if ep.worker_since > 0 and (now - ep.worker_since) > self.worker_timeout_s:
                    err = f"worker {worker} timed out in state={ep.status} after {now - ep.worker_since:.1f}s"
                    logger.error("worker timeout %s: %s", uid, err)
                    ep.crash_type = "worker_timeout"
                    self._commit_terminal(ep, crashed=True, error=err)
                    self._send_worker(worker, {"type": getattr(self.protocol, "M2W_ABORT", "abort"), "uid": uid})

    def run(self) -> int:
        if self.stats.total == 0 and self.expected_workers <= 0:
            logger.info("nothing left to run (the checkpoint is complete); exiting.")
            self._report()
            self.env_router.close(linger=2000)
            self.model_router.close(linger=2000)
            return 0
        logger.info("starting evaluation, %d episodes.", self.stats.total)
        while True:
            self._reclaim_expired_leases()
            self._dispatch()
            self._notify_models_done()
            self._maybe_shutdown_workers()
            if self._shutdown_complete():
                break
            events = dict(self.poller.poll(timeout=200))
            if self.env_router in events:
                worker_id, data = self.env_router.recv_multipart()
                self._handle_worker_msg(worker_id.decode(), self.protocol.unpack(data))
            if self.model_router in events:
                model_id, data = self.model_router.recv_multipart()
                self._handle_model_msg(model_id, self.protocol.unpack(data))
        self._report()
        self.env_router.close(linger=2000)
        self.model_router.close(linger=2000)
        return 1 if self.stats.crashed > 0 else 0

    def _report(self) -> None:
        crashed = [ep for ep in self.episodes.values() if ep.status == "crashed"]
        unfinished = [
            (ep.uid, ep.status)
            for ep in self.episodes.values()
            if ep.status not in ("done", "crashed")
        ]
        total_time = time.time() - self._start_time if self._start_time is not None else 0.0
        logger.info("=" * 60)
        logger.info(
            "round finished: success %d / done %d / crashed %d / total %d "
            "(round success %.1f%%) | elapsed %s",
            self.stats.success,
            self.stats.done,
            self.stats.crashed,
            self.stats.total,
            100.0 * self.stats.success / max(self.stats.done, 1),
            self._fmt_hms(total_time),
        )
        if self.skipped:
            all_done = self.prior_done + self.stats.done
            all_success = self.prior_success + self.stats.success
            all_crashed = self.prior_crashed + self.stats.crashed
            logger.info(
                "cumulative (including %d from before): success %d / done %d / crashed %d "
                "(cumulative success %.1f%%)",
                len(self.skipped),
                all_success,
                all_done,
                all_crashed,
                100.0 * all_success / max(all_done, 1),
            )
        for line in self.reporter.final_lines():
            logger.info("%s", line)
        num_infer = sum(ep.num_infer for ep in self.episodes.values())
        total_delay = sum(ep.total_delay for ep in self.episodes.values())
        if num_infer > 0:
            logger.info(
                "inferences %d | cumulative delay %d steps | mean delay %.2f steps/call",
                num_infer,
                total_delay,
                total_delay / num_infer,
            )
        if crashed:
            logger.warning("crashed episodes (%d):", len(crashed))
            for ep in crashed:
                logger.warning(
                    "  %s: %s", ep.uid, self.backend.episode_label(ep.spec_dict))
        if unfinished:
            logger.warning("unfinished episodes: %s", unfinished)


__all__ = [
    "BinarySuccessReporter",
    "DistributedMaster",
    "EpisodeState",
    "MasterBackend",
    "MasterStats",
    "RESULTS_FILENAME",
    "ResultReporter",
    "add_common_master_args",
    "append_result",
    "load_finished_keys",
    "run_master_cli",
    "setup_logging",
]
