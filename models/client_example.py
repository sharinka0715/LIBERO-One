"""Reference model client: attach your own policy to the LIBERO-One simulator.

This is a **runnable minimal example**. The default policy emits zero actions
(gripper held open) to validate networking, observation format and the action
convention; it will not complete any task. To plug in your own model, replace
`ExamplePolicy` with your class.

### The entire interface a policy must implement

    predict(obs, task_description) -> np.ndarray[T, 7]

Any `T >= exec_steps` works; the surplus actions are discarded, which is what
every official evaluation does when it replans.

`obs` is the simulator's standard structure:

| key | contents |
|---|---|
| `obs["images"]["agentview"]` | HWC uint8, **already oriented per `--flip`** |
| `obs["images"]["robot0_eye_in_hand"]` | same |
| `obs["state"]["robot0_eef_pos"]` etc. | raw proprio fields, **not flipped** |

`task_description` is this episode's natural-language instruction, already
resolved by the simulator according to each benchmark's rule (see the
"instruction source" section of docs/conventions.md). Use it as-is.

Actions follow LIBERO's native convention
`[dx, dy, dz, rx, ry, rz, gripper]` (OSC delta axis-angle rotation vector),
where `gripper` is -1 = open / +1 = close.

### Two conventions that are easy to get wrong

1. **Image orientation**: the simulator defaults to `--flip rot180` (matching
   mainstream LIBERO training data such as `lerobot/libero`). If your model was
   trained on geometrically upright unmirrored frames, pass `--flip vflip`.
   Note that under `rot180`, left/right in the image is mirrored relative to
   left/right in the instruction -- see docs/conventions.md.
2. **exec_steps** must be set to the replan_steps your model's official
   evaluation uses, otherwise success rates are not comparable. It decides how
   many steps execute per inference call.
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from models.sim_client import SimModelClient, add_client_args  # noqa: E402

logger = logging.getLogger("libero_one.client_example")


class ExamplePolicy:
    """Zero-action policy. Replace this class to plug in a real model.

    A real implementation usually does three things:
      1. preprocess the two image streams in `obs` as your model expects
         (resize / crop / normalise);
      2. encode `task_description` into the model input;
      3. convert the model's output into LIBERO's 7-dimensional deltas.
    """

    def __init__(self, horizon: int = 10):
        self.horizon = horizon
        self._warned = False

    def predict(self, obs: dict, task_description: str) -> np.ndarray:
        if not self._warned:
            imgs = obs.get("images", {})
            logger.info(
                "first observation: instruction=%r, images=%s, proprio fields=%s",
                task_description,
                {k: np.asarray(v).shape for k, v in imgs.items()},
                sorted(obs.get("state", {}).keys()),
            )
            self._warned = True
        # 7 dims: 6 pose deltas plus the gripper (-1 = open)
        chunk = np.zeros((self.horizon, 7), dtype=np.float32)
        chunk[:, 6] = -1.0
        return chunk


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LIBERO-One reference model client (zero-action policy)")
    # exec_steps has no universal default: use the replan_steps from your
    # model's official evaluation.
    add_client_args(parser, default_exec_steps=10)
    parser.add_argument("--horizon", type=int, default=10,
                        help="how many steps the policy emits at once; must be >= --exec-steps")
    parser.add_argument("--log-every", type=int, default=20)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    if args.exec_steps <= 0:
        parser.error(f"--exec-steps must be > 0, got {args.exec_steps}")
    if args.log_every <= 0:
        parser.error(f"--log-every must be > 0, got {args.log_every}")
    if args.horizon < args.exec_steps:
        parser.error(f"--horizon({args.horizon}) must be >= --exec-steps({args.exec_steps})")
    logger.info("exec_steps(replan_steps)=%d horizon=%d", args.exec_steps, args.horizon)

    SimModelClient(
        ExamplePolicy(horizon=args.horizon),
        exec_steps=args.exec_steps,
        master_addr=args.master_addr,
        addr_file=args.master_addr_file,
        model_port=args.model_port,
        recv_timeout_s=args.recv_timeout,
        max_silence_s=args.max_silence,
        keep_alive=args.keep_alive,
        idle_exit_s=args.idle_exit,
        model_id=args.model_id,
        stateful=args.stateful,
        allow_short_chunks=args.allow_short_chunks,
    ).run(log_every=args.log_every)


if __name__ == "__main__":
    main()
