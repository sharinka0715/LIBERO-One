# Install and run

From nothing to one benchmark running. No trained model implementations or
weights live here — the repo ships the 11 LIBERO variant environments,
distributed harness, and a zero-action example client; models attach through
a [single interface](#6-plugging-in-your-own-model).

## 1. Why this layer exists

The 11 benchmarks come from 11 upstream repositories. Ten of them are
independent forks that each name their top-level package `libero` with
conflicting robosuite / numpy / mujoco pins, and the 11th (`LIBERO-MAX`)
layers paired interventions onto `libero_plus` and a pinned PRO worktree. This
repo does three things:

1. **Isolates the packages** (renaming 10 forks to `libero_orig` /
   `libero_plus` / `libero_pro` … with prefixed console scripts, plus an
   isolated worktree for `LIBERO-MAX`) so all 11 coexist in one Python
   environment;
2. **Unifies the evaluation conventions** (image orientation `rot180` / `vflip`,
   instruction source, `max_steps`, per-benchmark settling — see
   [conventions.md](conventions.md)) so success rates are comparable across
   benchmarks;
3. **Provides the distributed harness** — simulation on CPU, inference on GPU,
   one model endpoint serving thousands of environment workers.

## 2. Environment

You need **conda** (or micromamba) and a machine that can run EGL. The CPU side
needs no GPU; Mesa llvmpipe software rendering is enough.

```bash
export LIBERO_ONE_ROOT=$PWD            # otherwise derived from script location
export LIBERO_ONE_CONDA=$HOME/miniforge3
export LIBERO_ONE_ENV=liberofam        # conda env name

bash scripts/setup_sim_env.sh          # create the env, install dependencies
```

Dependencies are in `requirements-sim.txt` and `requirements-sim-extra.txt`.
**All 11 variants share one version set**: `robosuite==1.4.0`,
`mujoco==3.3.2`, `numpy==1.26.4`, `gym==0.25.2`, `bddl==1.0.1`. This
combination was found empirically — the versions each repo's README asks for
are mutually incompatible, but every code path we exercise runs on this set.

Two dependencies worth calling out:

- **A CPU-only `torch` suffices** (`2.6.0+cpu`). Each `benchmark/__init__.py`
  uses `torch.load` only to read init_states; simulation never touches the GPU.
  Your policy's GPU torch belongs in your own environment.
- **`Wand==0.6.13` needs the system library `libMagickWand`** (ImageMagick 6
  or 7). LIBERO-Plus imports it at the top of `env_wrapper`, so without it the
  whole package fails to import.

## 3. Clone and install the 11 variants

```bash
bash scripts/install_all.sh
```

This does four things (upstream repos and commits are pinned in
`scripts/repos.tsv`):

1. clones the 11 upstream repositories into `repos/` (verifying pinned
   commits if already present);
2. uses `scripts/unify_libero.py` to rename the 10 forked top-level `libero`
   packages to unique aliases (`libero_orig` / `libero_plus` / …), prefixing
   `console_scripts` and rewriting internal `import libero` statements and path
   literals;
3. runs `pip install -e` for the 10 renamed packages and the `LIBERO-MAX`
   overlay into `LIBERO_ONE_ENV`;
4. runs `scripts/fix_torch_load.py` and verifies real imports plus a
   `torch.load` init-state check.

**Required patches** (applied by `install_all.sh`, `download_hf_data.sh`, or
after downloading external datasets):

| script | what it fixes |
|---|---|
| `scripts/fix_torch_load.py` | torch 2.6 flipped `weights_only` default to `True`, breaking `.pruned_init` numpy pickles without `weights_only=False` (covers all packages plus `worktrees/libero-pro-max/libero`) |
| `scripts/fix_env_wrapper_reset.py` | Replaces upstream `env_wrapper.py` `finally: continue` infinite reset loops with bounded 20-attempt `RandomizationError` retries so non-recoverable exceptions propagate |
| `scripts/fix_pro2_asset_paths.py --apply` | Rewrites hardcoded `libero/libero/assets/perturbation_assets/` XML paths in HF Pro2.0 assets (run automatically by `download_hf_data.sh`) |
| `scripts/fix_recover_{bddl,regions,targets}.py --apply` | Repairs duplicated `:objects`, missing `:regions`, and malformed `(:target)` references in downloaded LIBERO-RECOVER failure snapshots |
| `scripts/setup_libero_max.sh` | Checks out PRO branch commit `2b910b5b` for LIBERO-MAX's PRO substrate and patches `torch.load`; on `master`, `:perturbation_config` is silently ignored |

## 4. External data

The repo ships none of this. Everything lands **inside the corresponding
package directory**, never outside the repo:

| benchmark | source | size |
|---|---|---|
| `libero_plus` | HF `Sylvest/LIBERO-plus`, `assets.zip` | 6.4 GB |
| `libero_pro` | HF `zhouxueyang/LIBERO-Pro` (bddl + init) | 11 MB |
| `libero_pro2` | HF `zhouxueyang/LIBERO-Pro2.0-Eval` (assets + 1,688 bddl) | 462 MB |
| `libero_rec` | ModelScope `ataier/LIBERO_Recovery_FailureScenes` | 41 MB |
| `libero_max` | manifests ship with the repo (18 MB), but its substrate data depends on Plus / PRO above | — |
| `libero_dyn` | 600 vetted configs ship with the repo (`--speeds 0.03 0.06 0.09` expands to 1,800 episodes) | — |

```bash
bash scripts/download_hf_data.sh                  # PRO + Pro2.0 (incl. fix_pro2_asset_paths.py)
bash scripts/copy_plus_assets.sh <unzipped dir>   # Plus, 6.4 GB
# After downloading LIBERO-RECOVER scenes (set LIBERO_RECOVER_SCENES=<dir>):
python -u scripts/fix_recover_bddl.py --apply
python -u scripts/fix_recover_regions.py --apply
python -u scripts/fix_recover_targets.py --apply
```

Vanilla LIBERO's BDDL files and init_states ship with `repos/LIBERO`. You do
**not** need the demonstration HDF5s — this repo only evaluates.

## 5. Verify the loop

A zero-action policy ships with the repo to check networking, observation
format and the action convention:

```bash
# Activate the simulation env (or point to its python) before running client_example.py
tools/local_e2e.sh libero_orig /tmp/e2e 6101 \
  --suites libero_spatial --task-ids 0 --num-trials 1 --workers-per-node 1 \
  -- "$LIBERO_ONE_CONDA/envs/$LIBERO_ONE_ENV/bin/python" -u models/client_example.py \
     --exec-steps 10 --horizon 10
```

> The client command runs in **your current shell environment**; the script
> does not activate conda for it, because the model side usually lives in a
> different environment from the simulator. To run the bundled
> `client_example.py`, use the simulation env's python (it needs `pyzmq`) or
> activate that env first.

Or start the two sides by hand:

```bash
# terminal 1 -- simulator
MUJOCO_GL=egl MASTER_PORT=6100 python -u simulation/run.py \
  --env libero_bench --bench libero_orig \
  --suites libero_spatial --task-ids 0 --num-trials 1 \
  --workers-per-node 1 --model-port 6101 --output-dir /tmp/e2e

# terminal 2 -- model
python -u models/client_example.py \
  --master-addr-file /tmp/e2e/master_addr.txt \
  --model-port 6101 --exec-steps 10 --horizon 10
```

Expected output:

```
first obs: images={'agentview': ((256,256,3),'uint8'),
                   'robot0_eye_in_hand': ((256,256,3),'uint8')} state keys=9
instruction='pick up the black bowl between the plate and the ramekin
             and place it on the plate'
inference 1 done, chunk=(10, 7), executing 10 steps
ALL_DONE. obs=22, episodes=1
```

`/tmp/e2e/results.jsonl` should hold one row with
`success=false, num_steps=220, num_infer=22` — the zero-action policy runs out
`libero_spatial`'s 220-step budget, which is the correct outcome.

## 6. Plugging in your own model

A policy implements **one required method** (plus optional episode context hooks):

```python
predict(obs, task_description) -> np.ndarray[T, 7]                 # required (T >= exec_steps)
# Optional (auto-detected by SimModelClient via inspect.signature):
#   reset(context=None)                                            # called on new episode / MAX arm switch
#   predict(obs, task_description, context) -> np.ndarray[T, 7]    # context carries uid/arm/query_index/seed
```

| `obs` key | contents |
|---|---|
| `obs["images"]["agentview"]` | HWC uint8, **already oriented per `--flip`** |
| `obs["images"]["robot0_eye_in_hand"]` | same |
| `obs["state"][...]` | `robot0_*` proprio fields (default 9 keys: `robot0_eef_pos`, `robot0_eef_quat`, `robot0_gripper_qpos`, `robot0_joint_pos`, …), **not flipped** |

Actions use LIBERO's native `OSC_POSE` convention
`[dx, dy, dz, rx, ry, rz, gripper]` (delta translation + axis-angle rotation
vector, with `gripper` −1 = open / +1 = close). Anything beyond `exec_steps`
in the returned chunk is discarded, which is what every official evaluation
does when it replans.

Copy `models/client_example.py` and change two things: swap `ExamplePolicy`
for your class, and set `--exec-steps` to **the replan_steps your model's
official evaluation uses**.

> **`exec_steps` must be the official value.** It decides how many steps run
> per inference call; change it and success rates stop being comparable.
> openpi's LIBERO example uses 5; some world models use 10.

## 7. Running a full evaluation

### Single machine

```bash
python -u simulation/run.py --env libero_bench \
  --bench libero_orig --suites all \
  --workers-per-node 20 \
  --output-dir results/my_model/libero_orig
```

Common flags (`--help` for the full list):

| flag | default | meaning |
|---|---|---|
| `--bench` | required | one of the 8 `libero_bench` aliases (`libero_orig`, `libero_plus`, `libero_pro`, `libero_pro2`, `libero_safe`, `libero_tl`, `libero_para`, `libero_cf`); the other 3 use dedicated plugins |
| `--suites` | `all` | `all` = that benchmark's default evaluation surface (see [variants.md](variants.md)); or name suites explicitly |
| `--split` | `all` | `libero_pro2` only: `all` (1,688 items), `train`, or official held-out `test` (339 items) |
| `--pro2-seeds` | off | `libero_pro2` only: explicit paired `(seed, init_state)` seed list (e.g. `--split test --pro2-seeds 142 143 144` runs the official 1,017 episodes) |
| `--num-trials` | per-benchmark protocol | override trials per task (must be `>= 1`) |
| `--flip` | `rot180` | image orientation: `rot180` (`[::-1, ::-1]`) or `vflip` (`[::-1, :]`) — **see warning below** |
| `--num-steps-wait` | `-1` | `-1` = use each benchmark's official settling protocol (`SETTLE_STEPS` / manifest); pass `>= 0` to override |
| `--max-steps-by-suite` | per official table | e.g. `libero_spatial=400,libero_10=700` |
| `--workers-per-node` | 2 | environment workers per node; do not exceed available cores |
| `--resume` | off | skip completed episodes in `results.jsonl` after verifying immutable `run_manifest.json` protocol fingerprint (set `SIM_ALLOW_LEGACY_RESUME=1` only for legacy dirs lacking a manifest) |
| `--save-video` / `--save-chunks` | off | record mp4 videos or action chunks (supported across all plugins). **Leave off for full runs** |

> **`--flip` must match the preprocessing your model was trained with.**
> Two modes are supported: default `rot180` (`img[::-1, ::-1]`, matching
> mainstream community LIBERO training data such as `lerobot/libero`) and
> `vflip` (`img[::-1, :]`, upright unmirrored camera view). **Getting it wrong
> drives success to near zero silently.** Details in
> [conventions.md](conventions.md).

### Multiple nodes

Run the same command on every node; they form a group via `WORLD_SIZE` /
`RANK` / `MASTER_ADDR` (usually injected by the scheduler — set them by hand
for local testing). Rank 0 starts the master and writes its reachable address
to `<output-dir>/master_addr.txt`, which the model side reads to connect.

`cloud/sim_server.sh` (plus `sim_server_env.sh` and `sim_server_max.sh`) are
reference multi-node entrypoints. They create `/tmp` if absent, synchronize
node exit via a run-scoped `$OUT/.done/${RUN_TAG}/rank_${RANK}.done` barrier
with exit-code propagation and timeout (`SIM_BARRIER_TIMEOUT_S`), and
atomically publish `master_addr.txt`. The master enforces an inference lease timeout (`SIM_INFER_TIMEOUT_S`, default
`120` s): stateless requests re-queue to another model client and reject late
replies bearing an expired `dispatch_id`, while stateful pinned episodes abort
cleanly and record `crash_type="infer_timeout"` (preventing double-advanced
history or orphaned client bindings; `--resume` retries them from scratch).

**To keep the model side resident** across benchmarks (saving repeated model
loads), pass `--keep-alive` on the model side and set
`SIM_ADDR_PUBLISH=<fixed path>` on the simulation side. Each new round
republishes its master address there, and the client reconnects on its next
timeout.

## 8. Three benchmarks need their own plugin

Most benchmarks go through `--env libero_bench` (one plugin plus
`--bench <alias>`), but three have control flow that a standard episode cannot
express:

| benchmark | plugin | why it cannot share |
|---|---|---|
| `libero_rec` | `--env libero_recover` | What is evaluated is not a task from the registry but a MuJoCo snapshot saved at the moment of failure: load snapshot → perturb objects ±2 cm → two openings (gripper open / closed) |
| `libero_dyn` | `--env libero_dynamic` | Every step must actively drive the scene (a moving platform), and warmup must go through platform hold rather than the base class's settling loop |
| `libero_max` | `--env libero_max` | One case runs **two arms** (control / intervention) that share an action prefix, so the pair has to be executed as a single unit |

### Extra flags for `libero_dyn` and `libero_rec`

- **`libero_dyn` (`--env libero_dynamic`)**: pass `--speeds 0.03 0.06 0.09` to
  run the full 1,800-episode three-speed grid, and select any of the three
  official execution schemes via `--exec-mode {sync,async}` and
  `--latency-ms <ms>`:
  - Sync zero latency (default): `--exec-mode sync --latency-ms 0`
  - Sync calibrated latency: `--exec-mode sync --latency-ms 150`
  - Async action-queue + calibrated latency: `--exec-mode async --latency-ms 150`
    (optional `--async-chunk-threshold 0.5`, `--async-empty-action {zero,hold}`,
    `--no-freeze-on-underflow`)
- **`libero_rec` (`--env libero_recover`)**: point `--scenes-root` (or
  `LIBERO_RECOVER_SCENES`) to the repaired 4,803-scene pack. By default the
  loader rejects incomplete scene packs to prevent silent denominator shrink;
  pass `--allow-partial` only when intentionally running a subset.

### Extra requirements for `libero_max`

Its PRO substrate needs a branch commit, and the Plus / PRO groups must run in
**separate processes** (each with its own `LIBERO_SOURCE_PACKAGE_ROOT`) against
the same unified manifest:

```bash
bash scripts/setup_libero_max.sh   # create & patch the PRO branch worktree
MANIFEST=repos/LIBERO-MAX/benchmark/max8000/libero_max_8000.json

bash tools/run_max_group.sh plus \
  python -u simulation/run.py --env libero_max --source-group plus \
  --manifest "$MANIFEST" --output-dir results/my_model/libero_max_plus
bash tools/run_max_group.sh pro \
  python -u simulation/run.py --env libero_max --source-group pro \
  --manifest "$MANIFEST" --output-dir results/my_model/libero_max_pro
```

Pass `--instruction raw` to compare against unstripped upstream Plus prompts
(default is `strip`). Its metric is a **paired difference**, so pass both group
directories and the manifest to `max_summary.py`:

```bash
python -u tools/max_summary.py \
  results/my_model/libero_max_plus results/my_model/libero_max_pro \
  --manifest "$MANIFEST"
```

## 9. Aggregating results

```bash
python -u tools/summarize.py results/my_model/libero_orig    # one benchmark
python -u tools/final_table.py results/                      # cross-benchmark table
python -u tools/max_summary.py \
  results/my_model/libero_max_plus results/my_model/libero_max_pro \
  --manifest repos/LIBERO-MAX/benchmark/max8000/libero_max_8000.json
python -u tools/pride_score.py ...                           # PRIDE, for Para
```

> **Do not bypass these and tally `results.jsonl` yourself.** Although only
> the master appends to `results.jsonl` (under `flock` with newline repair and
> `fsync`), an append-only log can still contain three kinds of non-trivial
> rows: ① duplicate keys from `--resume` reruns (**keep the last** valid row);
> ② crash records with `crashed=true, success=null` (excluded from accuracy
> numerator **and** denominator, while reported separately); ③ truncated
> trailing lines from an abrupt SIGKILL or filesystem interruption (always
> read as bytes and skip malformed lines).

## 10. Throughput and sizing

Simulation and offscreen rendering are CPU-bound, whereas policy inference
runs on the GPU side. Scale wall-clock throughput primarily by increasing
`--workers-per-node` (within available CPU cores, setting `OMP_NUM_THREADS=1`
per worker) or adding simulation CPU nodes while letting one GPU model server
serve the worker pool. Hardware EGL is substantially faster than software
rendering (`llvmpipe`); for full benchmark runs, keep `--save-video` and
`--save-chunks` disabled.

## 11. Building this documentation

```bash
pip install -r docs/requirements.txt
bash docs/build.sh            # -> docs/_build/html/{en,zh-cn}/latest
bash docs/build.sh --serve    # the same, then serve on 127.0.0.1:8000
```

One `conf.py` serves both languages; the language comes from which source tree
is being built. To publish a new version, set `LIBERO_ONE_DOC_VERSION` and add
an entry to `docs/switcher.json` -- whose `url` fields must point at your
published site, since the version switcher navigates to them directly.

`.readthedocs.yaml` builds the English tree. Read the Docs models each
language as a separate project, so the Chinese tree is a second project that
shares this `conf.py` with `LIBERO_ONE_DOC_LANG=zh_CN` and `docs/zh` as its
source.
