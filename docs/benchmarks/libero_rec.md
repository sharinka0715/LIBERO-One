# LIBERO-RECOVER (`libero_rec`)

| Field | Details |
|---|---|
| **Alias** | `libero_rec` |
| **Paper** | *LIBERO-RECOVER: Beyond Task Success Towards Failure Recovery in Robotic Manipulation Models* ([arXiv:2609.05178](https://arxiv.org/abs/2609.05178)) |
| **Upstream repo** | `liulin815/LIBERO-Recovery` (pinned `832d54df`) |
| **Focus** | Hierarchical (**L1–L4**) autonomous failure recovery starting directly from **replayed real failure snapshots** |
| **Default scale** | Full ModelScope release **4,803 scenes × 10 trials (5 closed + 5 open gripper) = 48,030 episodes** (also 880 fast subset; paper uses 2,178 scenes) |
| **Training data** | Primary protocol is zero-shot; optional human SpaceMouse recovery demos (3,184 episodes / 625,731 frames, ModelScope `ataier/LIBERO_Recovery_Expert`) |
| **Core metrics** | **RSR** (Recovery Success Rate ↑ across L1–L4), **RD** (Relative Degradation ↓), **RC** (Recovery Consistency ↑) |

---

## 1. What It Tests

**LIBERO-RECOVER** shifts evaluation from clean initial states to **autonomous recovery from real execution failures** (dropped objects, missed grasps, toppled targets, or displaced clutter). Episodes initialize directly from MuJoCo state snapshots dumped during failed rollouts, organized into a **4-level recovery taxonomy**:

- **L1 — Action Retry**: configuration nearly intact; repeating the grasp/action suffices;
- **L2 — Action Adaptation**: moderate object displacement requiring observation-conditioned trajectory adjustment;
- **L3 — Object State Recovery**: target toppled, dropped, or pushed off-zone; must restore object state before completing the goal;
- **L4 — Environmental Recovery**: irrelevant objects block or pin the target; must clear workspace obstacles first.

---

## 2. Scale: Three Distinct Dataset Counts

Always specify which scene pack is evaluated:

1. **Full public release `LIBERO_Recovery_FailureScenes` (LIBERO-One default, ModelScope `ataier/LIBERO_Recovery_FailureScenes`)**: **4,803 scenes** = **4,338 natural failure snapshots** + **465 constructed L4 scenes** (`l4i_step_*`, plus 9 natural L4). Each scene runs **10 trials** (5 closed + 5 open gripper) = **48,030 episodes** (`max_steps = 520`):

| Suite | L1 | L2 | L3 | L4 | Scenes | Default episodes (×10) |
|---|---:|---:|---:|---:|---:|---:|
| `libero_spatial` | 3 | 129 | 120 | 17 | **269** | 2,690 |
| `libero_object` | 147 | 794 | 34 | 164 | **1,139** | 11,390 |
| `libero_goal` | 11 | 354 | 148 | 49 | **562** | 5,620 |
| `libero_10` | 11 | 473 | 194 | 48 | **726** | 7,260 |
| `libero_90` | 120 | 871 | 920 | 196 | **2,107** | 21,070 |
| **Total** | **292** | **2,621** | **1,416** | **474** | **4,803** | **48,030** |

2. **Fast curated subset `LIBERO_Recovery_Assets`** (upstream launcher default): 880 scenes (`spatial 168 / goal 91 / object 77 / 10 207 / 90 337`; upstream issue #6 notes missing L1–L4 tags in this subset).
3. **Paper evaluation set (`arXiv:2609.05178`)**: **2,178 natural failure scenes** covering all 130 tasks across `Spatial / Object / Goal / LIBERO-100`.

---

## 3. Training Data and Protocol

- **Primary protocol (zero-shot recovery)**: policies trained strictly on standard LIBERO demonstrations are evaluated directly on recovery scenes.
- **Critical checkpoint caveat (Paper Table 6)**: the 6 models in Paper Table 1 (`π₀`, `π₀-Fast`, `GR00T-N1.5`, `OpenVLA-OFT`, `Wan2-Policy`, `Cosmos-Predict2-Policy`) were **all retrained inside StarVLA with `Qwen3-VL-4B-Instruct` / `Qwen2.5-VL-3B-Instruct` backbones** on the same 6,193 standard LIBERO demos (including `libero_90`)—they are **not** the original openpi / upstream checkpoints.
- **Optional human recovery training set**: ModelScope `ataier/LIBERO_Recovery_Expert` provides **3,184 SpaceMouse human recovery trajectories** (625,731 frames @ 20 Hz across 413 failure scenes) plus `LIBERO_10_LL` pre-failure histories for `Combined` fine-tuning (Paper Table 2).

---

## 4. What Changed Relative to Vanilla LIBERO

1. **Snapshot restoration (`<stem>.bddl` + `<stem>_sim_state.npy`)**: restores raw MuJoCo `flat_state`, re-anchors the OSC controller target to the current EEF pose (`reset_controller_goal_to_current`), and skips standard waiting (`NUM_STEPS_WAIT = 0`).
2. **Open/closed gripper starts + ±2 cm free-object noise**: applies fresh uniform ±2 cm xy perturbation to free objects on every rollout; runs **5 closed-gripper + 5 open-gripper starts** per scene via 20 pure gripper actuation steps (closed-gripper starts are strongly OOD for vanilla LIBERO policies).
3. **Upstream data & state-offset bugs (fixed in LIBERO-One)**:
   - Repairs **1,167 duplicate `:objects`**, **108 missing `:regions`**, and **975 wrong `:target`** declarations across the 4,803 raw scenes (`scenes_fixed/`);
   - Fixes the `flat_state[0]` (timestamp) off-by-one bug (`adr + 1`), adds deterministic SHA-256 RNG perturbations, 12-retry placement handling, and dataset completeness validation.

---

## 5. Capabilities Highlighted

- **Closed-loop error recovery**: exposes imitation learning's compounding-error weakness when starting from off-distribution failure states absent from expert demos.
- **Reasoning depth across L1–L4**: separates local retry (L1/L2) from multi-step object-state correction (L3) and obstacle clearing (L4).
- **Sensitivity to chunk size & history**: highlights why shorter action chunks and temporal context sharply improve recovery.

---

## 6. Paper-Reported Results and Key Conclusions

### Paper Table 1: 6 StarVLA-retrained policies across L1–L4 (RSR %, 2,178 scenes)

| Model (Type) | Spatial (L1/L2/L3/L4) | Object (L1/L2/L3/L4) | Goal (L1/L2/L3/L4) | LIBERO-100 (L1/L2/L3/L4) |
|---|---|---|---|---|
| **OpenVLA-OFT** (VLA) | **40.8** / 12.1 / 12.8 / 8.6 | **56.4 / 41.9** / 25.1 / 7.9 | **56.9** / 30.8 / **8.9 / 3.9** | **39.4 / 20.6** / 10.1 / 0.0 |
| **π₀** (VLA) | **40.8** / 11.2 / 13.7 / 6.0 | **56.4 / 41.9** / 24.6 / 8.4 | 50.6 / 21.9 / 5.9 / 2.7 | **39.4 / 20.6** / 10.1 / 0.0 |
| **π₀-Fast** (VLA) | 29.3 / 13.1 / 6.9 / 3.2 | 49.2 / 41.7 / **35.2 / 12.2** | **56.9** / 25.8 / 5.6 / 0.0 | 24.5 / 10.8 / 16.2 / 0.0 |
| **GR00T-N1.5** (VLA) | 7.4 / **13.2** / 7.3 / 3.4 | 47.9 / 26.8 / 30.6 / 1.8 | 51.9 / **41.8** / 5.8 / 0.0 | 14.3 / **20.6 / 17.6** / 0.0 |
| **Wan2-Policy** (WAM) | 16.7 / 3.6 / 11.8 / **12.4** | 9.3 / 33.1 / 20.1 / 0.0 | 34.4 / 20.8 / 4.2 / 2.9 | 10.7 / 7.6 / 13.9 / 0.0 |
| **Cosmos-Predict2** (WAM) | 7.4 / 4.4 / **14.2** / 0.0 | 10.8 / 24.5 / 8.5 / 0.0 | 30.7 / 19.4 / 5.7 / 0.0 | 11.9 / 10.9 / 11.2 / 0.0 |

### Paper Tables 2 & 3: Mixed recovery fine-tuning (`+Combined`) & initial-frame temporal context (`+temporal`)

| Model & condition | Spatial | Object | Goal | LIBERO-100 |
|---|---:|---:|---:|---:|
| GR00T-N1.5 (base) | 0.057 | 0.260 | 0.263 | 0.133 |
| GR00T-N1.5 (`+Combined`) | **0.116** | 0.262 | 0.264 | **0.206** |
| GR00T-N1.5 (`+temporal`) | 0.066 | 0.260 | 0.264 | 0.166 |
| OpenVLA-OFT (base) | 0.156 | 0.326 | 0.246 | 0.193\* |
| OpenVLA-OFT (`+Combined`) | 0.178 | **0.333** | 0.270 | 0.236 |
| OpenVLA-OFT (`+temporal`) | **0.193** | **0.333** | **0.300** | **0.247** |

> \* `arXiv:2609.05178` Tables 2–3 report `0.193` for OpenVLA-OFT base on LIBERO-100 (the repo website `index.html` lists `0.103`).

### Key paper conclusions

1. **Standard success does not imply recovery**: all 6 models drop **>50%** from standard LIBERO and exhibit cross-model ranking reversals (e.g., `Wan2-Policy` leads `GR00T-N1.5` by +14.4% on vanilla LIBERO-100 but trails by −5.0% on recovery).
2. **Sharp cliff from L2 to L3; universal 0% on LIBERO-100 L4**: local retries reach up to 56.9%, but state and environmental recovery collapse sharply—all 6 models score **0.0%** on LIBERO-100 L4.
3. **Higher WAM consistency & shorter-chunk advantage**: WAMs show higher Recovery Consistency (`Cosmos-Predict2` `0.884`, `Wan2` `0.870` vs. VLAs `0.749–0.798`); increasing chunk size from 4 to 32 monotonically lowers RSR across all suites.
4. **Recovery fine-tuning and temporal prompts both help**: mixing the 3,184 human recovery trajectories or supplying initial-frame temporal context consistently raises RSR without hurting vanilla LIBERO performance.

---

## 7. Changes from Upstream to LIBERO-One and Usage

**Upstream → LIBERO-One changes:**

- **`[Upstream Bug Fix]` BDDL & scene repair patches** (applied to the released 4,803-scene pack):
  - `scripts/fix_recover_bddl.py`: normalizes duplicated `:objects` declarations in 1,167 of 4,803 raw scenes that otherwise drop objects.
  - `scripts/fix_recover_regions.py`: restores missing `:regions` definitions in 108 scenes via balanced-parenthesis S-expression parsing.
  - `scripts/fix_recover_targets.py`: repairs malformed `(:target)` references in 975 `libero_object` scenes (including layered `main_table -> floor` cases and `:init`/`:goal` region references).
- **`[Upstream Bug Fix]` Snapshot restore offset, validation & post-settle obs** (background: upstream issue **#2**): corrects the upstream MuJoCo `flat_state[0]` (`time`) off-by-one bug (`adr + 1`) when restoring joint states, validates state length/finiteness, and returns the true post-settle observation.
- **`[Upstream Bug Fix]` Deterministic RNG, dataset completeness & retries**: uses a collision-free SHA-256 `SeedSequence` per `(seed, scene_id, trial_idx)` for ±2 cm free-object perturbations (recording `applied_obj_noise`), fails fast if the scenes directory is incomplete unless `--allow-partial` is passed, and wraps `self._env.reset()` with 12-attempt `RandomizationError` retries (rare persistent placement conflicts are logged as crashes and excluded from accuracy denominators).
- **`[Convention Unification]` Official `max_steps`, settling & instructions**: sets `max_steps = 520` (`eval_libero_custom_scene.py:40`), `NUM_STEPS_WAIT = 0`, OSC goal re-anchor, and 20-step physical gripper drive (5 closed + 5 open per scene, `eval_libero_custom_scene.sh`). Uses `annotation["task"]` as the policy instruction (matching vanilla LIBERO training prompts), and `tools/summarize.py` reports **RSR** by suite, L1–L4 difficulty (upstream issue **#6** notes 880-subset difficulty labeling), and gripper state (paper `RD`/`RC` require separate stage/task-variance computation).

```bash
python -u simulation/run.py --env libero_recover \
  --scenes-root /path/to/recover_scenes \
  --output-dir runs/libero_rec --model-port 6111 --workers-per-node 16
```
