# LIBERO-MAX (`libero_max`)

| Field | Details |
|---|---|
| **Alias** | `libero_max` |
| **Paper** | *LIBERO-MAX: Do Robot Policies Adapt When the World Changes?* (NeurIPS 2026 Workshop on Robot Learning with World Models — Oral, [arXiv:2609.36518](https://arxiv.org/abs/2609.36518)) |
| **Upstream repo** | `liberomax/LIBERO-MAX` (pinned `90536fe4`, spec `BENCHMARK_SPEC.md` v3.0.0) |
| **Focus** | **Strictly paired (Base vs. Dynamic)** mid-execution online event benchmark isolating causal adaptation loss |
| **Default scale** | Max (full): **8,000 pairs** (16,000 rollouts); Lite: **800 pairs** (1,600 rollouts) |
| **Training data** | **None** (eval-only overlay over Plus + PRO; evaluates released LIBERO checkpoints zero-shot) |
| **Core metrics** | Base SR, Dynamic SR, paired Δ = `Dynamic − Base` (pp), 2×2 outcome table, conditional regression rate, 95% CI, exact McNemar test |

---

## 1. What It Tests

**LIBERO-MAX** tests whether robot policies adapt when the world changes **after execution is already underway**. Rather than comparing unpaired averages, every case runs two matched arms—**Base (control)** and **Dynamic (intervention)**—sharing identical task, prompt, initial state, and policy seed, with the intervention arm **replaying the exact committed action prefix** executed by the control arm up to the trigger point before injecting a single frozen online event. This isolates causal event-induced regression from pre-existing static incompetence.

---

## 2. Scale: Tracks, Paired Cases, and 8 Online Events

Built as an overlay over **LIBERO-Plus (5,600 pairs)** + **LIBERO-PRO (2,400 pairs)**:

| Track | Pairs | Scored rollouts | Plus / PRO split | Notes |
|---|---:|---:|---|---|
| **Max (full)** | **8,000** | **16,000** | Plus 5,600 (7 cats × 800) + PRO 2,400 (10 cats × 240) | `object` 2,448 / `10` 2,028 / `spatial` 1,868 / `goal` 1,656 |
| **Lite (fast)** | **800** | **1,600** | Plus 560 + PRO 240 (100 pairs per event) | Within 2.4 pp of Max; preserves 101/105 pairwise Dynamic rankings |

### 4 report families & 8 online events (exactly 1,000 pairs each in Max = 700 Plus + 300 PRO)

| Family | Event | Pairs | Frozen mid-execution intervention |
|---|---|---:|---|
| **Geometry** | `target_relocation` | 1,000 | Move task target on its valid support after approach (Replan) |
| **Geometry** | `receptacle_relocation` | 1,000 | Move placement destination while keeping task feasible (Replan) |
| **Observation** | `camera_shift` | 1,000 | Shift camera position, yaw, and FOV (Continue/Correct) |
| **Observation** | `sensor_noise_onset` | 1,000 | Frame-resampled Gaussian noise (`std` 24/36) + black occlusion (`8%/16%`) |
| **Appearance & clutter** | `illumination_switch` | 1,000 | Scale scene lighting + deterministic image brightness scaling (Continue) |
| **Appearance & clutter** | `visual_theme_switch` | 1,000 | Permute & scale geom/material RGB color channels (Continue/Correct) |
| **Appearance & clutter** | `distractor_burst` | 1,000 | Teleport 5 irrelevant objects onto active support (Continue) |
| **Path constraint** | `obstacle_insertion` | 1,000 | Insert obstacle along EEF-to-target approach path (Replan) |

All 8,000 pairs trigger on `pre_grasp_proximity` (`timing_bucket="middle"`), `policy_seed=195`, `max_steps=220/280/300/520`, `warmup_steps=10`.

---

## 3. Training Data and Protocol

- **No extra training data**: "No checkpoint is retrained." Every policy runs its released LIBERO checkpoint at its native serving cadence `(H, Q)` (Paper Table 9).
- **Base substrates**: requires `LIBERO-Plus` (`4976dc30`) plus `LIBERO-PRO`'s `codex/pr1-bddl-robustness` branch (`2b910b5b`, since `master` ignores `:perturbation_config`).

---

## 4. What Changed Relative to Vanilla LIBERO

1. **Runtime MuJoCo intervention backend (`libero_backend.py`)**: dynamically mutates camera extrinsics/FOV, object `qpos`/fixture `body_pos`, lighting/RGB themes, per-frame Gaussian noise + occlusion, and teleports parked obstacles/distractors into the workspace at trigger time.
2. **Paired prefix replay & audit (`CosmosInterventionEnv`)**: verifies identical `init_state_sha256` and exact pre-event `executed_actions` prefix across arms; disables early stop/async across arms; keeps `trigger_unreached` cases in the full denominator.
3. **Paired statistical metrics**: decomposes 8,000 pairs into the 2×2 table `(1,1)` preserved / `(0,1)` gained / `(1,0)` regressed / `(0,0)` failed, computing conditional regression rate `count(1,0) / [count(1,1)+count(1,0)]`, 95% CIs, and exact two-sided McNemar tests.

---

## 5. Capabilities Highlighted

- **Mid-execution replanning**: separates policies that re-acquire relocated targets/receptacles from open-loop trajectories grasping thin air.
- **Abrupt perceptual shift recovery**: tests resilience when camera extrinsics or heavy noise/occlusion hit mid-task.
- **Disentangling static vs. online weakness**: paired diffs separate true adaptation failures from tasks that already failed statically.

---

## 6. Paper-Reported Results and Key Conclusions

### Paper Table 2 leaderboard (8,000 pairs, 14 primary policies + StableVLA added in README)

| Family | Model | Base SR (%) | Dynamic SR (%) | **Paired Δ (pp)** | Obs. Δ | Geom. Δ | App.+Clutter Δ | Path Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| VLA | **MolmoAct2** | **80.3** | **66.9** | −13.4 | −19.3 | −26.6 | −4.6 | **−1.8** |
| VLA | **π₀.₅** (`H=50, Q=5`) | 79.7 | 65.7 | −13.9 | −23.1 | −24.2 | −4.2 | −4.2 |
| VLA | **DM0.5** | 79.8 | 62.1 | −17.7 | −29.0 | −31.3 | −5.2 | −5.7 |
| WAM | **Cosmos-Policy** | 77.4 | 59.3 | −18.2 | −25.2 | −35.8 | −6.3 | −4.6 |
| WAM | **HiMem-WAM** | 73.0 | 57.7 | −15.3 | **−13.3** | −39.8 | −4.3 | −3.3 |
| VLA+WAM | **VLA-JEPA** | 73.5 | 54.3 | −19.2 | −30.3 | −33.7 | −7.3 | −4.0 |
| VLA | **Xiaomi-Robotics-0** | 70.3 | 52.0 | −18.3 | −25.2 | −37.7 | −5.7 | −3.9 |
| VLA | **StableVLA** (README) | 68.3 | 50.1 | −18.2 | — | — | — | — |
| VLA | **GR00T N1.7** | 69.3 | 50.0 | −19.3 | −24.6 | −45.0 | −2.2 | −8.3 |
| VLA | **OpenVLA-OFT** | 64.3 | 43.2 | −21.1 | −32.0 | −33.6 | −10.3 | −6.8 |
| WAM | **DiT4DiT** | 65.1 | 39.4 | −25.7 | −49.7 | −26.6 | −16.2 | −4.5 |
| VLA | **X-VLA** | 62.6 | 37.7 | −24.9 | −43.0 | −52.4 | **−1.2** | −5.1 |
| WAM | **Light-WAM** | 54.8 | 37.3 | −17.5 | −21.7 | −39.9 | −5.0 | −2.0 |
| WAM | **Fast-WAM** (`H=32, Q=16`) | 42.0 | 24.0 | −18.0 | −35.6 | −27.5 | −3.9 | −6.1 |
| VLA | **SmolVLA** | 26.1 | 15.0 | **−11.0** | −16.6 | **−21.2** | −3.3 | −2.7 |

### Key paper conclusions

1. **Universal statistically significant drop**: all 15 policies lose **11.0–25.7 pp** (all paired 95% bootstrap CIs strictly < 0), with **20.8%–56.1%** of Base successes regressing to failure.
2. **Geometry & observation events dominate**: across 15 policies, median drops are sharpest for `target_relocation` (**−40.7 pp**), `camera_shift` (−28.1 pp), `sensor_noise_onset` (−26.4 pp), and `receptacle_relocation` (−25.1 pp), versus tiny drops on `illumination_switch` (−0.9 pp) and `visual_theme_switch` (−2.4 pp).
3. **Faster querying alone does not close the gap**: sweeping 18 query-cadence configs still leaves an **11.1–23.0 pp** gap; targeted quality-gated denoising recovers **+7.0 pp** on sensor noise for X-VLA without retraining (Table 4).
4. **Approach history helps (Table 3)**: mid-task camera shifts succeed more often than reset-time shifts (`X-VLA` 12.4% vs. 1.3%; `π₀.₅` 55.3% vs. 51.3%).

---

## 7. Changes from Upstream to LIBERO-One and Usage

**Upstream → LIBERO-One changes:**

- **`[Upstream Bug Fix]` PRO substrate branch pinning** (`scripts/setup_libero_max.sh`): checks out branch `origin/codex/pr1-bddl-robustness` commit `2b910b5b` into `worktrees/libero-pro-max` and patches PyTorch 2.6 `torch.load` call sites there; on upstream PRO `master`, `:perturbation_config` is ignored and scenes silently load unperturbed.
- **`[Convention Unification]` Strip inherited Plus prompt suffixes**: strips Plus perturbation suffixes on non-language Plus cases by default (`--instruction strip`, addressing Plus issue **#65**, while preserving Plus's 800 Language Instructions and all PRO manifest instructions), with `--instruction raw` available for direct upstream comparison.
- **`[Upstream Bug Fix]` Exact `warmup_steps`, full-chunk replay & paired consistency**: passes `warmup_steps=self._num_steps_wait` (including `0`) into `CosmosInterventionEnv` (`cosmos_integration.py:74`); replays the control arm's full committed chunks on the intervention arm; independently hashes both arms' init state and executed action prefix via 64-hex SHA-256 (`init_state_match`, `action_prefix_match`); supports per-query `noise_seed` and stateful `snapshot_state()` / `restore_state()`; disables async/early-stopping on paired rollouts; and verifies paired evidence plus exact two-sided McNemar tests and trigger/post-event coverage in `tools/max_summary.py --strict`.
- **Upstream notes**: `object_shape` scales compile-time `mesh_scale` without recomputing MuJoCo vertices (upstream no-op left unpatched); `sensor_noise_onset` superposes per-frame resampled Gaussian noise (`noise_std` 24/36) and a jumping black occlusion patch (`occlusion_fraction` 0.08/0.16); `distractor_burst` parks the added body at `(-2, 0, -5)` at reset and teleports it in at trigger time; the upstream README adds a 15th policy (`StableVLA`, issue **#1**).

```bash
# Run Plus and PRO substrates separately via run_max_group.sh, then pass both dirs to max_summary.py
MANIFEST=repos/LIBERO-MAX/benchmark/lite/libero_max_lite.json   # use max8000/libero_max_8000.json for Max

bash tools/run_max_group.sh plus \
  python -u simulation/run.py --env libero_max --source-group plus \
  --manifest "$MANIFEST" --output-dir runs/libero_max_lite_plus \
  --model-port 6105 --workers-per-node 16

bash tools/run_max_group.sh pro \
  python -u simulation/run.py --env libero_max --source-group pro \
  --manifest "$MANIFEST" --output-dir runs/libero_max_lite_pro \
  --model-port 6105 --workers-per-node 16

python -u tools/max_summary.py \
  runs/libero_max_lite_plus runs/libero_max_lite_pro \
  --manifest "$MANIFEST" --strict
```
