# Cross-benchmark conventions

The 11 variants each modified a different part of LIBERO, so bolting them
together does not by itself make their numbers comparable. This document
records what we unified, where differences must be preserved, and the
measurement behind each decision.

**Why it matters**: these conventions decide whether success rates can be
compared across benchmarks and models. Getting **image orientation** or
**instruction source** wrong can severely degrade or skew scores without
raising an error.

## The six family-wide settings

Implemented in `integration/libero_one.py`; all benchmarks take the same path.
**Settling after reset is deliberately not on this list** -- it follows each
benchmark's own evaluation script; see [the next section](#settling-after-reset-per-benchmark-not-unified).

| item | unified value | basis |
|---|---|---|
| Image orientation | `--flip rot180` (`[::-1, ::-1]`, default) or `--flip vflip` (`[::-1, :]`) | `rot180` matches mainstream LIBERO training data (`lerobot/libero`, OpenVLA / openpi / FastWAM); `vflip` provides upright unmirrored frames for policies trained on upright images |
| Language / state / action | **never flipped** | Instructions describe the physical scene; actions are issued in the real coordinate frame |
| Control frequency | 20 Hz | Identical across all 11 packages (explicitly pinned to 20 Hz in `libero_dyn`) |
| Action dimension | 7: `[dx,dy,dz,rx,ry,rz,gripper]`, where `[rx,ry,rz]` is robosuite OSC's normalized world-frame **axis-angle rotation vector** (not Euler angles) and `gripper` is −1 = open / +1 = close / 0 = hold | robosuite 1.4.0 `controllers/osc.py` (`axisangle2quat`) |
| Cameras | `agentview` + `robot0_eye_in_hand`, default 256×256 (`--resolution`) | Standard LIBERO rendering resolution |
| Success criterion | each benchmark's own success logic (`env.check_success()` or CF condition library) | Preserves official per-benchmark semantics |

Client observation contract (`EpisodeEnvBase._standardize_obs`): `obs["images"]`
always provides `agentview` and `robot0_eye_in_hand` (HWC `uint8`), and
`obs["state"]` carries the `robot0_*` proprioception fields exposed by the
simulator (e.g. `robot0_eef_pos`, `robot0_eef_quat`, `robot0_gripper_qpos`,
`robot0_joint_pos`), never flipped.

## Image orientation (`rot180` vs `vflip`)

MuJoCo's OpenGL render buffer has its origin at the bottom-left, so raw frames
read from robosuite are vertically inverted (upstream LIBERO issue #11).
LIBERO-One supports **exactly two** orientation modes via `--flip`:

- **`rot180` (default)**: `img[::-1, ::-1]` — a 180° rotation. Composed with
  MuJoCo's bottom-left origin, `raw[::-1, ::-1] == T[:, ::-1]`, where `T` is
  what the camera physically sees. This matches mainstream LIBERO training
  datasets (`lerobot/libero`) and official OpenVLA / openpi / FastWAM eval
  scripts, but **image-left corresponds to *right* in the language instruction**.
- **`vflip`**: `img[::-1, :]` — a vertical flip only, producing the upright,
  geometrically unmirrored camera view (`T`). Use this only for policies trained
  on upright unmirrored images.

**Only the pixel array is affected.** World coordinates, the robot base frame
(+x forward / +y left / +z up, still right-handed), the action space, object
poses inside `obs`, and the success predicate are all unchanged.

> **Match training preprocessing**: evaluating a `rot180`-trained policy with
> `vflip` (or vice versa) swaps left and right silently and drives success near
> zero. Any explicit spatial reasoning *outside* a `rot180` policy (VLM
> planning, external grounding, manual frame inspection) must account for the
> horizontal mirror.

## Instruction source: aligned with standard LIBERO training data

The baseline is **derived from the filename**
(`grab_language_from_filename`: strip the scene prefix, turn underscores into
spaces). That is what vanilla LIBERO's `task.language` returns, and what
standard LIBERO checkpoints (openpi / FastWAM / OpenVLA) are trained on.

> The `:language` field inside vanilla BDDL files uses different phrasing
> ("Pick the akita black bowl…" vs "pick up the black bowl…"). **BDDL text is
> therefore used only where a benchmark intentionally perturbs language.**

| benchmark / suite | source | why |
|---|---|---|
| `libero_plus` & `libero_max` non-language tasks | `task.language` **with the 8 perturbation suffix forms stripped** | Upstream concatenates perturbation metadata into non-language prompts (Plus issue #65). Stripping restores training phrasing on all 8,493 non-language Plus tasks and 4,800 non-language Plus-derived MAX cases (`libero_max` keeps 800 Plus language cases & 2,400 PRO manifest prompts intact, and exposes `--instruction raw` for comparison) |
| `libero_plus` language-rewrite tasks (1,537, `_language_`) | `task.language` verbatim | Registry returns the rewritten BDDL text tested by this axis |
| `libero_pro` `*_lan` and `*_task` | **BDDL `:language`** | Perturbation is written only into the BDDL body while the filename is unchanged (upstream issues #14 / #27); `*_object` and `*_swap` stay filename-derived |
| `libero_pro2` static/runtime cases | Filename-derived for non-language cases; **live `env.language_instruction`** for `S21` and `D20` | Non-language cases stay aligned with vanilla training prompts; `S21` reads the rewritten prompt at reset and `D20` propagates mid-episode instruction switches per step via `current_task_description()` |
| `libero_para` base suites / `libero_para` suite | Filename-derived on base suites; BDDL on `libero_para` | Upstream changed base suites to read BDDL; reverting keeps base suites comparable while `libero_para` preserves the 4,092 paraphrases |
| `libero_rec` | `annotation["task"]` | Matches vanilla LIBERO filename-derived training instructions on 100% of scenes (whereas scene BDDL `:language` drifts in phrasing) |

`tools/verify_lang_fix.py` audits registered tasks (including Plus's 1,537
`_language_` rewrites and PRO's `*_lan` / `*_task` suites) against vanilla
filename baselines; note that one upstream Plus task (`libero_10`
`_language_36`, issue #59) carries an LLM prompt prefix verbatim.

## Episode length: a reference table, plus "the repo's own spec wins"

**Reference table** (from openpi's `examples/libero/main.py`, whose comment
states it is "longest training demo + headroom"):

| base suite | max_steps | longest training demo |
|---|---:|---:|
| `libero_spatial` | 220 | 193 |
| `libero_object` | 280 | 254 |
| `libero_goal` | 300 | 270 |
| `libero_10` (long) | 520 | 505 |

The rule: **if the benchmark's own repo specifies a value, use it; otherwise
apply the table** (mapping suite names onto their base suite).
Settling length is **not** uniform; see the next section.

This is one place where our choice differs from some models' official eval
code, and the consequence has to be stated:

- openpi's official evaluation uses exactly this table, so its numbers compare
  directly against its paper and README.
- **FastWAM's official evaluation uses 400/400/400/700**
  (`_get_max_steps` in `eval_libero_single.py`) with `num_steps_wait` 30.
  Under the unified table it loses 100–180 steps of headroom, so its success
  rate may come out slightly below the 98.55% its README reports for
  `optional_idm`. To align episode budgets and settling with that script, pass
  `--num-steps-wait 30 --max-steps-by-suite libero_spatial=400,libero_object=400,libero_goal=400,libero_10=700`.

Six benchmarks specify their own episode limits upstream and therefore override
the base table (`OVERRIDE_MAX_STEPS` in `integration/libero_one.py`):

| benchmark | value | source |
|---|---|---|
| `libero_cf` | spatial / spatial_focused / **ood** = 220, object = 280, **long = 500** | `eval/main_cf.py:100-109` |
| `libero_para` | 300 flat | `eval_scripts/examples/eval_pi05.py:281` |
| `libero_tl` | spatial / goal OOD = 300 ("ood has longer movement"), object = 280 | `examples/libero/main.py` |
| `libero_safe` | 300, except `safelibero_long` = **550** | `main/main_aegis.py:78-87` |
| `libero_dyn` | 600 flat | `scripts/eval_dynamic_libero_style.py:1101` |
| `libero_rec` | **520 flat** | `eval_libero_custom_scene.py:40` |

> Note: `configs/eval/default.yaml` inside `libero_para` and `libero_rec` lists
> `max_steps: 600`, which is an inherited lifelong-training config from vanilla
> LIBERO and is not used by their evaluation scripts.

## Settling after reset: per benchmark, not unified

After the initial state is set, a few steps are run with the policy idle so
dropped objects can come to rest. **This repo does not unify that step**: each
benchmark uses the number its own evaluation script uses, because that is the
protocol its published numbers were produced under. Settling steps never count
against `max_steps`.

Implemented via `SETTLE_STEPS` / `settle_steps_for()` in
`integration/libero_one.py` and `settle_steps` / `settle_action()` on
`EpisodeEnvBase` (`simulation/environments/_episode_base.py`). Default
`--num-steps-wait -1` selects each benchmark's own setting. Passing a
non-negative integer overrides the settling count for `libero_bench` and
`libero_max` (including `0`); for `libero_dyn` and `libero_rec`, their mandatory
physics preparation runs inside `_do_reset()` and `--num-steps-wait` defaults
to `0` (positive values append extra outer wait steps).

| benchmark | steps | action | source |
|---|---:|---|---|
| `libero_orig` | 10 | `[0]*6+[-1]` | VLA community convention (openpi `examples/libero/main.py:37`, OpenVLA-OFT `run_libero_eval.py`); vanilla `lifelong/evaluate.py` used 5 zero-action steps |
| `libero_plus` | 10 | `[0]*6+[-1]` | README specifies standard LIBERO evaluation |
| `libero_pro` | 10 | `[0]*6+[-1]` | README drives evaluation via OpenVLA-OFT `run_libero_eval.py` |
| `libero_pro2` | 10 | `[0]*6+[-1]` | `LIBERO_SETTLING_STEPS` (`libero_remote/environment/libero.py:20`) and manifest `reset_stabilization_steps = 10` |
| `libero_cf` | 10 | `[0]*6+[-1]` | `num_steps_wait` (`eval/main_cf.py:48`) |
| `libero_para` | 10 | `[0]*6+[-1]` | `eval_scripts/examples/eval_pi05.py:282` |
| `libero_tl` | 10 | `[0]*6+[-1]` | `examples/libero/main.py:43` |
| `libero_max` | 10 | `[0]*6+[-1]` | `warmup_steps` passed into `CosmosInterventionEnv` (`src/libero_max/cosmos_integration.py:74`) |
| **`libero_safe`** | **20** | `[0]*6+[-1]` | `num_steps_wait` (`main/main_aegis.py:53`) |
| **`libero_dyn`** | **80 + 40 + 10 + 40** | **`[0]*7`** | Formal `apply_reviewed_old_physics_profile`: 80 preview settle + 40 platform settle + 10 `[0]*7` warmup + 40 pre-policy dynamic steps (`scripts/eval_dynamic_libero_style.py`) |
| **`libero_rec`** | **0** + 20-step gripper drive | `[0]*6+[±1]` | `NUM_STEPS_WAIT=0` and `GRIPPER_SETTLE_STEPS=20` (`eval_libero_custom_scene.sh`) |

Four benchmarks require extra reset/settle protocol steps beyond a plain step
count:

- **`libero_safe`**: obstacle reference position is recorded *after* the 20
  settling steps finish so resting drift cannot trigger false collisions on
  step 1.
- **`libero_pro2`**: persistent D03 obstacle triggers are suspended during the
  10 settling steps; afterwards the perturbation RNG is re-seeded and
  `begin_perturbation_rollout()` is called so `_perturbation_step` starts at
  `0` on the first policy step and dynamic assets are staged at settled poses.
- **`libero_dyn`**: physical-carrier scenes run the formal four-stage profile
  (80 preview settle + 40 platform settle + 10 `[0]*7` hold warmup + 40
  pre-policy dynamic motion steps with `keep_static_support_contact=True` and
  `1 mm` clearance), while the 30 `carrier='none'` scenes route through
  `env_wrapper` per upstream `should_use_preview_compatible_eval`.
- **`libero_rec`**: after perturbing free objects (±2 cm) and restoring the
  MuJoCo failure snapshot, the OSC goal is re-anchored to the current EEF pose
  and the gripper is driven over 20 steps to the rollout's target state (5
  closed-gripper + 5 open-gripper per scene), with zero trailing `-1` no-ops.

> **Why the gripper dimension matters in a "no-op".** robosuite's Panda gripper
> is incremental and acts on `sign(action)` (`panda_gripper.py:55`), so a
> gripper command of `-1` actively drives the fingers open, whereas `0` holds
> their current opening. That is why `libero_dyn` uses `np.zeros(7)` and
> `libero_rec` sets `NUM_STEPS_WAIT=0`.

## Shared packaging and compatibility changes across all 11 benchmarks

Beyond protocol alignment, four repository-wide compatibility patches allow all
11 upstream forks to coexist cleanly inside one Python environment
(`robosuite==1.4.0`, `mujoco==3.3.2`, `numpy==1.26.4`, `gym==0.25.2`,
`bddl==1.0.1`). Benchmark-specific changes and upstream issue fixes live on
each benchmark's dedicated page under [Benchmark Profiles](benchmarks/index.md):

- **Package isolation** (`scripts/unify_libero.py`): renames 10 upstream forks'
  top-level `libero` package to unique aliases (`libero_orig`, `libero_plus`, …)
  and prefixes `console_scripts`, rewriting internal imports and embedded path
  literals so they coexist with the 11th benchmark (`LIBERO-MAX`, installed as
  an overlay over `libero_plus` and a pinned PRO worktree).
- **Non-interactive in-package config** (`scripts/libero_init_template.py`):
  replaces upstream `~/.libero/config.yaml` interactive `input()` prompts with
  atomic, relative in-package config paths.
- **PyTorch 2.6 pickle & `env_wrapper` reset loop fixes**
  (`scripts/fix_torch_load.py`, `scripts/fix_env_wrapper_reset.py`): adds
  `weights_only=False` across `.pruned_init` `torch.load` call sites and
  replaces upstream `env_wrapper.py` `finally: continue` infinite reset loops
  with bounded 20-attempt `RandomizationError` retries.
- **Unified observation & action wrapper** (`integration/libero_one.py`,
  `simulation/environments/_episode_base.py`): standardizes dual 256×256 RGB
  views, raw unflipped 9-field proprioception, and 20 Hz 7-DoF delta actions.
