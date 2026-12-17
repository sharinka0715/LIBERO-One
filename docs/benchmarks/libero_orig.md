# LIBERO (`libero_orig`)

| Field | Details |
|---|---|
| **Alias** | `libero_orig` |
| **Paper** | *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning* (NeurIPS 2023 Datasets & Benchmarks, [arXiv:2306.03310](https://arxiv.org/abs/2306.03310)) |
| **Upstream repo** | `Lifelong-Robot-Learning/LIBERO` (pinned `8f1084e3`) |
| **Focus** | Vanilla multi-task tabletop manipulation & lifelong learning; standard calibration baseline for VLA / WAM models |
| **Default scale** | 4 standard suites × 10 tasks × 50 trials = **2,000 episodes** (plus optional `libero_90`, 90 tasks) |
| **Training data** | Official 130-task human teleoperation demonstrations (`yifengzhu-hf/LIBERO-datasets`) |
| **Core metrics** | Paper: FWT ↑ / NBT ↓ / AUC ↑; VLA community: 4-suite task success rate (SR ↑) |

---

## 1. What It Tests

**LIBERO** was created to study **Lifelong Learning in Decision-Making (LLDM)**, separating knowledge transfer into two axes:

- **Declarative knowledge**: object concepts, appearances, and spatial relations;
- **Procedural knowledge**: manipulation skills such as grasping, placing, opening/closing drawers, and operating appliances.

In the modern VLA and WAM literature, its four primary suites serve as the standard benchmark for evaluating multi-task language-conditioned manipulation under clean visual scenes, canonical instructions, and tight initial-state distributions.

---

## 2. Scale: Suites, Tasks, and Episodes

Vanilla LIBERO defines **130 language-conditioned tasks** across 5 registered suites (`libero_100` is split into `libero_90` and `libero_10`):

| Suite | Tasks | Distribution shift / focus | VLA default trials | Default episodes | `max_steps` |
|---|---:|---|---:|---:|---:|
| `libero_spatial` | 10 | Same objects, varying spatial layouts & target relations | 50 | 500 | 220 |
| `libero_object` | 10 | Same layout template, varying target object categories | 50 | 500 | 280 |
| `libero_goal` | 10 | Same kitchen scene & objects, varying task goals | 50 | 500 | 300 |
| `libero_10` (LIBERO-Long) | 10 | Multi-step long-horizon tasks combining declarative & procedural transfer | 50 | 500 | 520 |
| **Default total** | **40** | **Standard 4-suite VLA evaluation surface** | **50** | **2,000** | — |
| `libero_90` (optional) | 90 | Pretraining / lifelong curriculum suite across kitchen, living room, study | 50 | 4,500 | 520 |

- The original lifelong-learning evaluation config defaults to 20 rollouts/task, `max_steps = 600`, and 5 zero-action settling steps;
- The VLA community standard (OpenVLA / openpi / LIBERO-One) evaluates the 4 core suites over **50 pre-generated `.pruned_init` states per task = 2,000 episodes**, with 10 settling steps and `max_steps = 220 / 280 / 300 / 520`.

---

## 3. Training Data and Protocol

**LIBERO provides the shared base training dataset for all 11 benchmarks**:

- **Official dataset**: hosted on HuggingFace [`yifengzhu-hf/LIBERO-datasets`](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets) (CC BY 4.0), containing 130 human teleoperation HDF5 files (commonly repacked for VLAs as `lerobot/libero` or `physical-intelligence/libero`).
- **Two common fine-tuning scopes**:
  1. **Per-suite checkpoints** (e.g., original OpenVLA and OpenVLA-OFT release 4 separate checkpoints, one per suite);
  2. **Joint 4-suite checkpoints** (e.g., `pi0_libero`, `pi05_libero`, `OpenVLA-OFT_m`, `FastWAM`).
- All other 10 integrated derivatives evaluate these base-LIBERO checkpoints **zero-shot** in their primary protocols.

---

## 4. Reference Specification (Baseline for All Derivatives)

- **Physics & control**: `robosuite 1.4.0` + `MuJoCo`, 7-DoF Franka Panda, 20 Hz `OSC_POSE` 7-D delta actions `[dx, dy, dz, rx, ry, rz, gripper]` (`-1` = open, `+1` = close).
- **Observations**: dual RGB (`agentview` third-person + `robot0_eye_in_hand` wrist camera; raw MuJoCo framebuffer has bottom-left origin) plus 9 proprioceptive keys.
- **Language & task specs**: BDDL files define objects, regions, and goal predicates; policy prompts come from `grab_language_from_filename()` (stripping scene prefix and replacing underscores with spaces), which differs slightly from the inline BDDL `(:language ...)` text.
- **Success**: sparse binary completion via `env.check_success()` against the BDDL `(:goal ...)` predicate.

---

## 5. Capabilities Highlighted

- **Core visuomotor precision & multi-task capacity**: accurate grasping, placement, articulated-object manipulation (drawers, stoves, microwaves), and 200–520 step sequential execution.
- **Long-horizon separation**: modern VLAs saturate `Spatial / Object / Goal` at 95%–99%, leaving `LIBERO-10` as the main differentiator.
- **Key limitation**: fixed cameras, narrow init distributions, and fixed prompt templates make vanilla LIBERO unable to separate true language/physical generalization from trajectory memorization—motivating the 10 derivative benchmarks.

---

## 6. Paper-Reported Results and Key Conclusions

### Original NeurIPS 2023 lifelong learning baselines (`arXiv:2306.03310`, Table 3, `ResNet-T`)

| Algorithm | LIBERO-Long (FWT↑ / NBT↓ / AUC↑) | LIBERO-Spatial (FWT↑ / NBT↓ / AUC↑) | LIBERO-Object (FWT↑ / NBT↓ / AUC↑) | LIBERO-Goal (FWT↑ / NBT↓ / AUC↑) |
|---|---|---|---|---|
| `SeqL` | **0.54** / 0.63 / 0.15 | **0.72** / 0.81 / 0.20 | **0.78** / 0.76 / 0.26 | **0.77** / 0.82 / 0.22 |
| `ER` | 0.48 / 0.32 / **0.32** | 0.65 / 0.27 / 0.56 | 0.67 / 0.43 / 0.44 | 0.64 / 0.34 / 0.49 |
| `EWC` | 0.13 / 0.22 / 0.02 | 0.23 / 0.33 / 0.06 | 0.56 / 0.69 / 0.16 | 0.32 / 0.48 / 0.06 |
| `PackNet` | 0.22 / **0.08** / 0.25 | 0.55 / **0.07** / **0.63** | 0.60 / **0.17** / **0.60** | 0.63 / **0.06** / **0.75** |
| `MTL` (upper bound) | — / — / 0.48 | — / — / 0.83 | — / — / 0.54 | — / — / 0.80 |

### Representative VLA community baselines (4-suite SR %)

| Model | Spatial | Object | Goal | LIBERO-10 | Avg | Source |
|---|---:|---:|---:|---:|---:|---|
| OpenVLA | 84.7 | 88.4 | 79.2 | 53.7 | 76.5 | OpenVLA / LIBERO-Plus summary |
| π₀-FAST (30k) | 96.4 | 96.8 | 88.6 | 60.2 | 85.5 | openpi / `LIBERO-OOD` README |
| π₀ (30k) | 96.8 | 98.8 | 95.8 | 85.2 | 94.2 | openpi / VLA-CF Table 1 |
| π₀.₅ (`pi05_libero`) | 98.8 | 98.2 | 98.0 | 92.4 | **96.85** | openpi `examples/libero/README.md` |
| OpenVLA-OFT | 97.6 | 98.4 | 97.9 | 94.5 | **97.1** | OpenVLA-OFT / VLA-CF Table 1 |
| FastWAM (`optional_idm`) | — | — | — | — | 97.75 / 98.55 | FastWAM README (`400/400/400/700` steps) |

### Key paper conclusions

1. **Sharp FWT vs. NBT trade-off**: simple sequential fine-tuning (`SeqL`) maximizes forward transfer (FWT) at the cost of catastrophic forgetting; `PackNet` minimizes forgetting (NBT) via frozen subnetworks but hits capacity bottlenecks on long streams; `ER` achieves the best AUC on `LIBERO-Long`.
2. **Architecture sensitivity**: Transformer policies (`ResNet-T`, `ViT-T`) decisively outperform `ResNet-RNN`, with `ViT-T` excelling on object generalization and multi-task learning.
3. **Naive pretraining can hurt plasticity**: standard supervised BC pretraining on `LIBERO-90` sometimes degrades subsequent forward transfer in lifelong learning.

---

## 7. Changes from Upstream to LIBERO-One and Usage

**Upstream → LIBERO-One changes:**

- **`[Convention Unification]` Image orientation** (upstream issue **#11**): applies explicit `--flip rot180` (`img[::-1, ::-1]`, matching community LIBERO training data) or `--flip vflip` (`img[::-1, :]`, upright unmirrored) to MuJoCo's bottom-left OpenGL buffer; see [Cross-benchmark conventions](../conventions.md).
- **`[Convention Unification]` Settling & episode limits**: uses the VLA community standard of `10` `[0]*6+[-1]` settling steps (vs `5` zero-action steps in upstream `lifelong/evaluate.py`) and `max_steps = 220 / 280 / 300 / 520` (`spatial / object / goal / 10`).
- **`[Convention Unification]` Default surface**: excludes `libero_90` from `--suites all` so zero-shot 4-suite checkpoints evaluate the standard 40 tasks directly (still selectable via `--suites libero_90`).
- **Upstream notes**: issue **#157** documents BDDL success predicate edge cases; LIBERO-One preserves upstream `env.check_success()` unmodified.
- **Verified LIBERO-One calibration**: `pi05_libero` **97.15%** (openpi official `96.85%`), `FastWAM libero_uncond_2cam224` **96.30%**, `pi0_libero` **91.85%** — see [Benchmark results](../results.md).

```bash
python -u simulation/run.py --env libero_bench --bench libero_orig --suites all \
  --output-dir runs/libero_orig --model-port 6101 --workers-per-node 16
```
