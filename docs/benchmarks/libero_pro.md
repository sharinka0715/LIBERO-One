# LIBERO-PRO (`libero_pro`)

| Field | Details |
|---|---|
| **Alias** | `libero_pro` |
| **Paper** | *LIBERO-PRO: Towards Robust and Fair Evaluation of Vision-Language-Action Models Beyond Memorization* ([arXiv:2510.03827](https://arxiv.org/abs/2510.03827)) |
| **Upstream repo** | `Zxy-MLlab/LIBERO-PRO` (pinned `eafdb809`) |
| **Focus** | Anti-memorization static generalization across object appearance, swapped positions, semantic paraphrase, and inverted task goals |
| **Default scale** | 4 released official dimensions × 4 base suites = **16 suites / 160 tasks × 50 trials = 8,000 episodes** |
| **Training data** | **None** (eval-only; HF hosts BDDL & init files only) |
| **Core metrics** | Per-dimension × per-suite SR and macro-average Total (0.00–1.00 or %) |

---

## 1. What It Tests

**LIBERO-PRO** argues that >90% success rates on vanilla LIBERO largely reflect **rote trajectory memorization**—showing that models often repeat identical grasping trajectories even under gibberish prompts or missing objects. It introduces structured static perturbations to break memorization shortcuts across objects, spatial placements, language phrasing, and goal semantics.

---

## 2. Scale: Suites, Dimensions, and Episodes

While the paper defines 5 axes (`Object`, `Position`, `Semantic`, `Task`, `Environment`), **`*_env` BDDLs and init files were never released** in the pinned commit or HF dataset (upstream issue #9). The complete released official surface consists of **16 suites = 160 tasks × 50 trials = 8,000 episodes**:

| Dimension | Suite suffix | Suites | Tasks | Trials | Episodes | Perturbation mechanism |
|---|---|---:|---:|---:|---:|---|
| **Object** | `*_object` | 4 | 40 | 50 | 2,000 | Replace target object appearance/color/scale |
| **Position** | `*_swap` | 4 | 40 | 50 | 2,000 | Swap initial positions of scene objects in feasible space |
| **Semantic** | `*_lan` | 4 | 40 | 50 | 2,000 | Paraphrase language prompt while preserving physical goal |
| **Task** | `*_task` | 4 | 40 | 50 | 2,000 | Redefine task goal semantics & `(:goal)` (e.g., `between` → `not between`) |
| **Official total** | **16 suites** | **16** | **160** | **50** | **8,000** | `max_steps = 220 / 280 / 300 / 520`, `settle = 10` |

> Non-leaderboard distractor suites (`*_with_*`, some missing XML assets), translation ablations (`libero_object_temp_{x,y}0.1..0.5`), and scratch suites (`libero_mine`, etc.) are excluded by default in LIBERO-One.

---

## 3. Training Data and Protocol

- **No extra training data**: pure zero-shot evaluation of base-LIBERO checkpoints.
- **External assets**: [`zhouxueyang/LIBERO-Pro`](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro) (CC BY 4.0) hosts only evaluation `bddl_files` and `init_files`.

---

## 4. What Changed Relative to Vanilla LIBERO

1. **Offline BDDL perturbation pipeline**: adds `perturbation.py` and `libero_ood/ood_*.yaml` to rewrite objects, initial regions, language, and goal predicates.
2. **~35 custom object variants**: `self_designed_object.py` adds recolored/resized assets (`yellow_moka_pot`, `red_basket`, `bigger_alphabet_soup`, etc.). Unseeded generation paths occasionally pick `bigger_alphabet_soup` (width `0.0993 m` > Panda max gripper opening `0.0800 m`); LIBERO-One preserves upstream BDDLs unchanged.
3. **Goal predicates**: `*_task` modifies BDDL `(:goal ...)`; simulator physics are unchanged.
4. **Critical upstream prompt bug (issues #14 & #27, fixed in LIBERO-One)**: upstream wrote `_lan` and `_task` rewrites only inside the BDDL `(:language ...)` field while leaving filenames unchanged, so `task.language` still fed the unperturbed original prompt. LIBERO-One reads BDDL `(:language ...)` for `*_lan` and `*_task`, keeping filename-derived prompts for `*_object` and `*_swap`.

---

## 5. Capabilities Highlighted

- **Breaking trajectory memorization (`Position` / `_swap`)**: swapping object positions immediately defeats coordinate-memorizing policies.
- **True language-to-goal binding (`Task` / `_task`)**: inverting spatial relations tests whether policies actually parse goal semantics rather than relying on visual layout habits.
- **Visual object generalization (`Object` / `_object`)**: measures robustness to object recoloring and scaling.

---

## 6. Paper-Reported Results and Key Conclusions

### Official README leaderboard (`repos/LIBERO-PRO/README.md`, normalized SR `0.00–1.00`)

| Model | Goal (Obj/Pos/Sem/Task/Env) | Spatial (Obj/Pos/Sem/Task/Env) | LIBERO-10 (Obj/Pos/Sem/Task/Env) | Object (Obj/Pos/Sem/Task/Env) | **Total** |
|---|---|---|---|---|---:|
| **OpenVLA** | 0.96 / 0.00 / 0.98 / 0.00 / 0.98 | 0.97 / 0.00 / 0.97 / 0.00 / 0.89 | 0.81 / 0.00 / 0.96 / 0.00 / 0.85 | 0.98 / 0.00 / 0.98 / 0.00 / 0.00 | **0.52** |
| **π₀** | 0.94 / 0.00 / 0.93 / 0.00 / 0.39 | 0.95 / 0.00 / 0.97 / 0.00 / 0.60 | 0.79 / 0.00 / 0.82 / 0.00 / 0.27 | 0.94 / 0.00 / 0.90 / 0.00 / 0.29 | **0.44** |
| **π₀.₅** | 0.97 / **0.38** / 0.97 / 0.00 / 0.46 | 0.97 / **0.20** / 0.97 / 0.01 / 0.46 | 0.92 / **0.08** / 0.93 / 0.01 / 0.46 | 0.98 / **0.17** / 0.96 / 0.01 / 0.73 | **0.53** |
| **MolmoAct** | 0.68 / 0.00 / 0.85 / 0.00 / — | 0.90 / 0.00 / 0.88 / 0.00 / — | 0.54 / 0.00 / 0.74 / 0.06 / — | 0.92 / 0.06 / 0.96 / 0.00 / — | **0.41** |
| **NORA** | 0.58 / 0.00 / 0.88 / 0.00 / — | 0.92 / 0.00 / 0.91 / 0.00 / — | 0.46 / 0.00 / 0.74 / 0.00 / — | 0.86 / 0.00 / 0.92 / 0.00 / — | **0.40** |
| **x-VLA** | 0.68 / 0.01 / 0.98 / **0.09** / — | 0.97 / 0.00 / 0.96 / 0.00 / — | 0.62 / 0.00 / 0.95 / **0.10** / — | 0.89 / 0.02 / 0.98 / **0.08** / — | **0.46** |

> **Protocol caveat**: Upstream numbers reflect the unpatched language bug (issues #14/#27), which kept `Task` near `0.00` because policies never received the inverted prompt; once patched (see issue #15), `Task` scores rise noticeably.

### Key paper conclusions

1. **Widespread memorization collapse**: models scoring >90% on vanilla LIBERO fall to 0.40–0.53 overall, collapsing near zero on `Position` and `Task`.
2. **Only π₀.₅ shows partial spatial adaptability**: π₀.₅ retains `0.08–0.38` on `Position` swaps, whereas OpenVLA, π₀, MolmoAct, NORA, and x-VLA are almost completely zeroed out.
3. **Object & simple paraphrase shifts are insufficient probes**: models sustain 0.74–0.98 on `Obj` and `Sem`, showing that spatial swaps and goal redefinitions are essential to expose memorization.

---

## 7. Changes from Upstream to LIBERO-One and Usage

**Upstream → LIBERO-One changes:**

- **`[Upstream Bug Fix]` Read BDDL `(:language ...)` for `*_lan` and `*_task`** (upstream issues **#14**, **#27**): upstream writes semantic (`_lan`) and goal-negation (`_task`) perturbations exclusively into BDDL `:language` while leaving filenames unchanged, so upstream `task.language` returns the unperturbed original instruction and both axes test nothing. `get_language()` reads BDDL `(:language ...)` for `*_lan` and `*_task` while keeping filename-derived training instructions for `*_object` and `*_swap`.
- **`[Upstream Bug Fix]` Restrict default surface to the 16 official suites** (upstream issue **#9**): `resolve_suites()` includes only `*_lan`, `*_task`, `*_object`, and `*_swap` (4 released axes × 4 base suites = 8,000 ep; `*_env` BDDLs are absent from both the pinned revision and HF dataset per issue #9), excluding extra `*_with_*` distractor suites (missing XML assets) and scratch suites (`libero_mine`, `libero_study_table`, `*_temp_*`, `*_episode*`), and computes 16-suite macro averages automatically.
- **`[Packaging / Compat]` External HF data**: `scripts/download_hf_data.sh` fetches and deploys BDDL + init files from `zhouxueyang/LIBERO-Pro` into `libero_pro`.
- **Upstream notes**: issue **#8** reports a missing key in `ood_object.yaml`, issue **#28** reports unbalanced parentheses in `ood_task.yaml`; issue **#38** reports swapped left/right moka pot labels in `KITCHEN_SCENE8`; issue **#15** is a third-party `pi05_libero` reproduction discussion on Pos/Task; `perturbation.py:144-160` leaves `random.choice` unseeded along some generation paths (at generation time, not eval time), which can select `bigger_alphabet_soup` (0.0993 m width vs 0.0800 m Panda gripper span) — kept unpatched to stay faithful to released BDDLs.

```bash
python -u simulation/run.py --env libero_bench --bench libero_pro --suites all \
  --output-dir runs/libero_pro --model-port 6103 --workers-per-node 16
```
