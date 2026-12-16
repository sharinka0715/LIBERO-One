# LIBERO-OOD (`libero_tl`)

| Field | Details |
|---|---|
| **Alias** | `libero_tl` |
| **Paper** | *VLAs Are Confined yet Capable of Generalizing to Novel Instructions* (formerly *Task Reconstruction and Extrapolation for π₀ using Text Latent*, [arXiv:2505.03500](https://arxiv.org/abs/2505.03500)) |
| **Upstream repo** | `QuanyiLi/pi0-text-latent` (pinned `587a6cbf`) |
| **Focus** | **Compositional skill extrapolation**: novel object–goal pairings composed exclusively from familiar atomic LIBERO skills |
| **Default scale** | Official 2 suites (`libero_spatial_ood` + `libero_goal_ood`) = **20 tasks × 50 trials = 1,000 episodes** (paper uses 10 trials = 200 ep) |
| **Training data** | **None** (zero-shot evaluation of base-LIBERO checkpoints; paper's TLI method extracts hidden latents from vanilla LIBERO data) |
| **Core metrics** | 2-suite OOD SR (`goal_ood`, `spatial_ood`, and overall average) |

---

## 1. What It Tests

**LIBERO-OOD** asks whether fine-tuned VLAs learn **composable skills** (object identity + placement goal) or merely memorize fixed training object–goal pairs. Without introducing novel assets or unseen motor primitives, it recombines familiar objects and destinations into novel instructions (e.g., placing `cream_cheese` on the `stove`, `wine_bottle` on the `plate`, or `butter`/`milk` on the `plate`).

---

## 2. Scale: Suites, Tasks, and Episodes

Three `*_ood` suites are registered; the paper's main extrapolation benchmark (`run_extrapolation_exp()`, Table 3) evaluates the **first 2 official suites (20 tasks)**:

| Suite | Tasks | Paper trials / ep | LIBERO-One default | `max_steps` | Construction |
|---|---:|---:|---:|---:|---|
| `libero_spatial_ood` | 10 | 10 / 100 | 50 / 500 | 300 | 6 spatial-to-goal cross-combinations (black bowl → stove/cabinet) + 4 cross-object placements onto plate (`butter/pudding/milk/juice`) |
| `libero_goal_ood` | 10 | 10 / 100 | 50 / 500 | 300 | Novel object–goal pairs in the Goal kitchen (`cream_cheese` → basket/plate/stove/cabinet; `wine_bottle` → bowl/plate/stove; etc.) |
| **Official 2-suite total** | **20** | **200 ep** | **1,000 ep** | — | LIBERO-One `--suites all` default (use `--num-trials 10` for 200 ep) |
| `libero_object_ood` (non-main ablation) | 10 | — | opt-in | 280 | Swaps target and distractor object types in `libero_object` (floor scene) to create OOD initial positions (Paper Table 4 `OOD-position`; excluded by default) |

---

## 3. Training Data and Protocol

- **No extra training data**: evaluates standard LIBERO checkpoints (`π₀`, `π₀-FAST`, `OpenVLA-OFT`, `UniVLA`) **zero-shot**.
- **TLI inference method**: extracts task-specific text latents from standard LIBERO trajectories and interpolates them at inference time to probe latent composability; the author explicitly recommends evaluating native generalization without TLI.

---

## 4. What Changed Relative to Vanilla LIBERO

1. **Reset-only initialization**: no `.pruned_init` files exist for `*_ood`; upstream calls `env.reset()` directly without `set_init_state()`.
2. **Relaxed placement tolerances (documented in upstream README)**:
   - `check_ontop` xy threshold in `base_object_states.py` widened from `0.03` to `0.1`;
   - Stove placement goals use `flat_stove_1_base_region` instead of `cooking_region` (~5% SR impact if reverted).
3. **Longer horizon**: `libero_spatial_ood` increased from 220 to **`300`** ("ood has longer movement"); `libero_goal_ood = 300`, `libero_object_ood = 280`, `settle = 10`.
4. **Instructions**: derived from filenames (`grab_language_from_filename`), matching actual BDDL goals even where inline `:language` has leftover text.

---

## 5. Capabilities Highlighted

- **Compositional language-skill binding**: tests whether policies disentangle object nouns from destination targets instead of treating prompts as opaque task IDs.
- **Spatial position generalization (`libero_object_ood` ablation)**: swapping target/distractor slots on the floor collapses all 4 tested VLAs to 0%.

---

## 6. Paper-Reported Results and Key Conclusions

### Paper Table 3 extrapolation benchmark (20 tasks × 10 trials = 200 ep, normalized SR `0.00–1.00`)

| Suite | OpenVLA-OFT | π₀ | π₀-FAST | UniVLA | π₀-TLI\* (retrieval) | π₀-S (prompt switch) | **π₀-TLI (latent interp.)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `libero_goal_ood` | 0.01 | 0.02 | 0.13 | **0.32** | 0.33 | 0.72 | **0.85** |
| `libero_spatial_ood` | 0.00 | 0.16 | **0.17** | 0.11 | 0.18 | 0.66 | **0.81** |
| **All (2-suite avg)** | **0.01** | **0.09** | **0.15** | **0.21** | 0.25 | 0.69 | **0.83** |

- **Table 4 (`OOD-position` swap ablation)**: `π₀`, `π₀-FAST`, `OpenVLA-OFT`, and `UniVLA` all score **`0.00`** (vs. `0.86–0.99` on the `Two-prompt` control).

### Key paper conclusions

1. **Severe zero-shot extrapolation collapse**: models scoring 95%–98% in-distribution plunge to `1%` (`OpenVLA-OFT`), `9%` (`π₀`), `15%` (`π₀-FAST`), and `21%` (`UniVLA`) on novel object–goal compositions.
2. **Confinement is in the language interface, not motor skills**: interpolating existing text latents at inference (`π₀-TLI`) lifts `π₀` from **9% to 83%** without any new training, proving composable motor skills already reside inside the weights.

---

## 7. Changes from Upstream to LIBERO-One and Usage

**Upstream → LIBERO-One changes:**

- **`[Upstream Bug Fix]` Reset-only init protocol with per-trial seeding** (`examples/libero/main.py:42-44,328-335,362-375,614`, paper Table 3): upstream OOD suites intentionally omit `get_task_init_states()` / `set_init_state()` and sample states via `env.reset()` alone. `is_reset_only_suite()` skips `.pruned_init` automatically and calls deterministic per-trial `env.seed(trial_seed)` before `reset()` so distinct trials sample genuinely distinct initial layouts instead of repeating trial 0.
- **`[Convention Unification]` Official 2-suite surface & `max_steps`**: `--suites all` defaults to `("libero_spatial_ood", "libero_goal_ood")`, excluding the non-main `libero_object_ood` ablation suite (which swaps target and distractor object types on the floor for Paper Table 4 `OOD-position`; still runnable explicitly). Sets `max_steps = 300` for spatial/goal OOD (`280` for object) and defaults to 50 trials (1,000 ep; pass `--num-trials 10` for the paper's 200 ep).
- **Upstream notes**: issue **#1** documents the upstream broken submodule setup; LIBERO-One preserves upstream's relaxed `check_ontop` tolerance (`0.03 -> 0.1`) inside `libero_tl`.

```bash
python -u simulation/run.py --env libero_bench --bench libero_tl --suites all \
  --output-dir runs/libero_tl --model-port 6107 --workers-per-node 16
```
