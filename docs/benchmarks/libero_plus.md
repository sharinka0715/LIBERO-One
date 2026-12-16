# LIBERO-Plus (`libero_plus`)

| Field | Details |
|---|---|
| **Alias** | `libero_plus` |
| **Paper** | *LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models* (CVPR 2026, [arXiv:2510.13626](https://arxiv.org/abs/2510.13626)) |
| **Upstream repo** | `sylvestf/LIBERO-plus` (pinned `4976dc30`) |
| **Focus** | Large-scale 7-axis static OOD robustness & compositional degradation benchmark for VLAs |
| **Default scale** | 4 suites × 7 perturbation axes = **10,030 tasks × 1 trial = 10,030 episodes** |
| **Training data** | Primary protocol is zero-shot; optional multi-perturbation training set (>20k replayed trajectories, HF `Sylvest/libero_plus_*`) |
| **Core metrics** | Overall Total SR and per-axis SR across 7 perturbation dimensions (%) |

---

## 1. What It Tests

**LIBERO-Plus** challenges the near-saturation of vanilla LIBERO (95%–98% SR) by applying systematic, automated static perturbations across **seven environmental and interface dimensions**, plus pairwise compositional perturbation probes and blank-instruction / goal-swap diagnostics to test whether VLAs possess genuine visuomotor robustness or brittle overfitting.

---

## 2. Scale: Suites, Perturbation Dimensions, and Episodes

Expanding the 40 base tasks across the 4 standard suites yields **10,030 variants**, evaluated at **1 trial per task = 10,030 episodes** (`libero_90` and `libero_mix` are excluded):

| Dimension | Tasks | Share | Sub-categories (from `task_classification.json`) |
|---|---:|---:|---|
| **Camera Viewpoints** | 1,599 | 15.94% | Distance 992, Spherical Position 313, Orientation 294 |
| **Robot Initial States** | 1,550 | 15.45% | Initial Arm Pose 1,550 |
| **Language Instructions** | 1,537 | 15.32% | Common Sense Distraction 546, Reasoning Chain 491, Paraphrasing 261, Original 239 |
| **Light Conditions** | 1,142 | 11.38% | Diffuse 285, Direction 285, Specular 286, Shadows 286 |
| **Background Textures** | 1,076 | 10.72% | Surface Appearance 613, Scene Theme 463 |
| **Sensor Noise** | 1,601 | 15.96% | Glass Blur 364, Gaussian Blur 341, Motion Blur 336, Zoom Blur 288, Fog 272 |
| **Objects Layout** | 1,525 | 15.20% | Confounding Objects 829, Target Object Pose 696 |
| **Total** | **10,030** | **100%** | `spatial` 2,402 / `object` 2,518 / `goal` 2,591 / `libero_10` 2,519 |

> Note: Paper Table 7 and `task_classification.json` swap the `Spatial` vs. `Long` counts for `Objects Layout` (312 vs. 385, upstream issue #76), while total counts match at 10,030. Tasks are also tagged Level 1–5 (with 121 `null` entries in Light, issue #52).

---

## 3. Training Data and Protocol

- **Primary protocol (zero-shot)**: evaluate publicly released base-LIBERO checkpoints directly on all 10,030 tasks.
- **Optional training dataset**: trajectories collected by replaying original LIBERO actions inside perturbed environments and filtering successes (excluding robot initial-state perturbations; camera training views shifted by 5° from test views; website cites >20,000 trajectories while HF release contains ~14,347, issue #43):
  - Assets (6.4 GB): `Sylvest/LIBERO-plus`
  - Training sets: `Sylvest/libero_plus_rlds`, `Sylvest/libero_plus_lerobot`, `Sylvest/libero_plus_data_4suite`
- **Leaderboard caveat**: `OpenVLA-OFT+ (Ours)` is fine-tuned on this LIBERO-Plus training mix and sits in the same official table as zero-shot baselines—always separate it when comparing zero-shot models.

---

## 4. What Changed Relative to Vanilla LIBERO

1. **Extensive new assets & BDDL variants**: 6.4 GB HF `assets.zip` adds hundreds of custom objects, scene themes, and textures; Layout, Light, Background, and Language produce concrete variant BDDL files.
2. **Virtual BDDL filenames**: Camera, Robot, and Noise do not exist on disk as separate BDDLs—parameters are encoded in virtual filenames (`..._view_..._initstate_..._noise_...bddl`) parsed dynamically by `env_wrapper`.
3. **Robot initial-state variants**: registers `Panda<k>` robot classes via `mounted_panda_variants.txt` and `ground_panda_variants.txt`.
4. **Post-render image corruptions**: "Sensor Noise" applies 5 low-pass blur/fog filters across 50 severity slots (`motion_blur` via `Wand`/`libMagickWand`, `gaussian_blur`, `zoom_blur`, `fog` targeting 256×256, `glass_blur`) strictly to **`agentview_image`**, leaving the wrist view clean.
5. **Upstream prompt-leakage bug (fixed in LIBERO-One)**: upstream leaks virtual filename suffixes (`view 0 0 100 2 352 initstate 0`, etc.) into prompts for all 6 non-language dimensions (costing π₀.₅ 8.08 pp on Camera in issue #65). LIBERO-One strips all 8 suffix patterns across the 8,493 non-language tasks while keeping all 1,537 `_language_` rewrites verbatim.

---

## 5. Capabilities Highlighted

- **3D viewpoint & camera-extrinsic invariance**: exposes models overfitted to a single fixed third-person camera pose.
- **Arm initialization robustness**: tests closed-loop recovery when starting far from the canonical home joint state.
- **Wrist-camera reliance & visual degradation resilience**: shows how heavily models lean on the clean wrist view when third-person RGB is shifted or blurred.
- **Compositional robustness**: reveals super-linear collapse when two perturbations co-occur.

---

## 6. Paper-Reported Results and Key Conclusions

### Paper Table 2 leaderboard (10,030 tasks SR %, with Table 1 vanilla LIBERO reference)

| Model | Orig (T1) | Camera | Robot | Language | Light | Background | Noise | Layout | **Total (T2)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenVLA | 76.5 | 0.8 | 3.5 | 23.0 | 8.1 | 34.8 | 15.2 | 28.5 | **15.6** |
| WorldVLA | 79.1 | 0.1 | 27.9 | 41.6 | 43.7 | 17.1 | 10.9 | 38.0 | **25.0** |
| NORA | 87.9 | 2.2 | 37.0 | 65.1 | 45.7 | 58.6 | 12.8 | 62.1 | **39.0** |
| UniVLA | 95.2 | 1.8 | 46.2 | 69.6 | 69.0 | 81.0 | 21.2 | 31.9 | **42.9**\* |
| π₀ | 94.2 | 13.8 | 6.0 | 58.8 | 85.0 | 81.4 | 79.0 | 68.9 | **53.6** |
| OpenVLA-OFT\_w (no wrist) | 95.3 | 10.4 | 38.7 | 70.5 | 76.8 | 93.6 | 49.9 | 69.9 | **55.8** |
| π₀-Fast | 85.5 | 65.1 | 21.6 | 61.0 | 73.2 | 73.2 | 74.4 | 68.8 | **61.6** |
| OpenVLA-OFT\_m (4-suite mix) | 97.6 | 55.6 | 21.7 | 81.0 | 92.7 | 91.0 | 78.6 | 68.7 | **67.9** |
| RIPT-VLA | 97.5 | 55.2 | 31.2 | 77.6 | 88.4 | 91.6 | 73.5 | 74.2 | **68.4** |
| OpenVLA-OFT (per-suite) | 97.1 | 56.4 | 31.9 | 79.5 | 88.7 | 93.3 | 75.8 | 74.2 | **69.6** |
| **OpenVLA-OFT+ (Ours, Plus data)** | — | **92.8** | 30.3 | **85.8** | **94.9** | **93.9** | **89.3** | **77.6** | **79.5**\* |

> \* In `arXiv:2510.13626` Table 2, UniVLA Total is `42.9` and Ours is `79.5` (the repo README lists `43.9` and `79.6`). No π₀.₅ row appears in the official table.

### Key paper conclusions

1. **Camera viewpoint & robot initial state are the sharpest failure modes**: zero-shot VLAs drop 37–91 pp on these two axes (e.g., OpenVLA Camera `0.8%`, π₀ Robot `6.0%`).
2. **Wrist camera masks third-person fragility**: removing wrist input (`OpenVLA-OFT_w`) collapses Camera SR from `56.4%` to `10.4%` and Noise SR from `75.8%` to `49.9%`.
3. **Language-ignorance phenomenon**: relatively small drops on Language occur largely because policies ignore instructions—blank prompts barely hurt performance, while goal-replacement collapses near zero.
4. **Negative compositional interaction (Table 8)**: combining two axes (e.g., `Camera + Robot` → `19.05%`) degrades far more steeply than independent additive drops.
5. **Diverse data augmentation works**: fine-tuning on perturbed trajectories lifts `OpenVLA-OFT+` by +11.6 pp overall (+37.2 pp on Camera to `92.8%`).

---

## 7. Changes from Upstream to LIBERO-One and Usage

**Upstream → LIBERO-One changes:**

- **`[Upstream Bug Fix]` + `[Convention Unification]` Strip perturbation suffixes from non-language prompts** (upstream issues **#65**, **#64**): upstream `benchmark/__init__.py` derives instructions from perturbed filenames on all 6 non-language axes, leaking tokens like `view 0 0 100 2 352 initstate 0` into the prompt (issue #65 shows an 8.08 pp drop on π₀.₅ Camera). `get_language()` strips all 8 suffix forms on the 8,493 non-language tasks so every prompt matches vanilla LIBERO training data verbatim, while keeping the 1,537 `_language_` rewritten prompts intact.
- **`[Upstream Bug Fix]` Virtual suffixed BDDL paths & sensor-noise fixes** (upstream issue **#60**): Camera, Language, Robot, and Noise tasks encode perturbation specs in virtual BDDL filenames (`..._view_..._initstate_...bddl`) never materialized on disk; `_bddl_exists()` validates the underlying base BDDL instead. Also fixes missing first-frame sensor noise when `wait=0` and guards fog crashes at `resolution > 256`.
- **`[Upstream Bug Fix]` Exclude broken `libero_90` / `libero_mix`**: upstream `benchmark/__init__.py:242` raises `UnboundLocalError` on `libero_90`; `--suites all` runs strictly the 4 official suites (10,030 tasks × 1 trial, `settle = 10`, `max_steps = 220/280/300/520`).
- **`[Packaging / Compat]` External assets & `Wand` dependency**: `assets/` is empty in git; `scripts/copy_plus_assets.sh` deploys the 6.4 GB HF `Sylvest/LIBERO-plus` pack into `libero_plus`, and `requirements-sim-extra.txt` records `Wand==0.6.13` (`libMagickWand`).
- **Upstream notes**: issue **#76** notes a Spatial Objects Layout count discrepancy (312 vs 385 in paper Table 10); issue **#61** discusses Sensor Noise reproduction (Plus applies 5 low-pass blur/fog corruptions to `agentview` only, not additive Gaussian noise); issue **#59** reports BDDL `(:language ...)` LLM prompt preambles — 1 task in the default 4-suite surface (`libero_10` `LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket_language_36.bddl`) is affected and kept verbatim for upstream compatibility.

```bash
python -u simulation/run.py --env libero_bench --bench libero_plus --suites all \
  --output-dir runs/libero_plus --model-port 6102 --workers-per-node 16
```
