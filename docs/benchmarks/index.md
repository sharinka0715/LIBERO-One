# Benchmark Profiles

This section provides a dedicated profile for each of the **11 LIBERO-family benchmarks** integrated into LIBERO-One, detailing:

- **What it tests**: design motivation, perturbation/evaluation axes, and target failure modes;
- **Scale**: suites, tasks/scenes, trials, and total episodes (including optional splits and evaluation modes);
- **Training data & protocol**: whether the main benchmark is zero-shot, whether optional training datasets exist, and checkpoint comparability caveats;
- **What changed relative to vanilla LIBERO**: BDDL/assets, initial states, instructions, observation/rendering corruptions, runtime physics/interventions, and metrics;
- **Capabilities highlighted**: which VLA / WAM competencies or failure modes the benchmark exposes;
- **Paper-reported results & conclusions**: representative official baselines and key findings verified directly from the original papers, supplementary tables, and official repositories;
- **Upstream-to-LIBERO-One changes & usage**: exact change records from the pinned upstream commit (`scripts/repos.tsv`) tagged as `[Upstream Bug Fix]` / `[Convention Unification]` / `[Packaging / Compat]` with upstream issue references, plus recommended launch commands.

> For cross-benchmark protocol alignment and shared packaging patches see [Cross-benchmark conventions](../conventions.md); for the 11-variant summary and default scale table see [Integrated variants](../variants.md).

## Quick index of the 11 benchmarks

| Alias | Benchmark | Paper / Venue | What it tests | Extra training set | Default scale |
|---|---|---|---|---|---:|
| [`libero_orig`](libero_orig.md) | **LIBERO** | NeurIPS 2023 (`2306.03310`) | Original 4 suites (lifelong learning & VLA standard) | Base dataset (130 human teleop tasks) | 2,000 ep |
| [`libero_plus`](libero_plus.md) | **LIBERO-Plus** | CVPR 2026 (`2510.13626`) | 7-axis static OOD robustness & compositionality gap | Optional (>20k replayed trajectories) | 10,030 ep |
| [`libero_pro`](libero_pro.md) | **LIBERO-PRO** | arXiv `2510.03827` | Static anti-memorization across Obj/Pos/Sem/Task | None (eval-only) | 8,000 ep |
| [`libero_pro2`](libero_pro2.md) | **LIBERO-Pro2.0** | arXiv `2610.24587` | 22 static + 20 runtime perturbations (6 axes) | Optional (32-task 37k+ oracle demos) | 1,688 / 339 ep |
| [`libero_max`](libero_max.md) | **LIBERO-MAX** | NeurIPS 2026 WS Oral (`2609.36518`) | 8 mid-execution events (paired Base vs Dynamic) | None (eval-only overlay) | 8,000 pairs |
| [`libero_safe`](libero_safe.md) | **SafeLIBERO** | IROS 2026 (`2512.11891`) | Obstacle-avoidance safety under Level I & II | None (eval-only) | 1,600 ep |
| [`libero_tl`](libero_tl.md) | **LIBERO-OOD** | arXiv `2505.03500` | Skill composition & novel instruction extrapolation | None (eval-only) | 1,000 ep |
| [`libero_para`](libero_para.md) | **LIBERO-Para** | EMNLP 2026 Oral (`2603.28301`) | 43-cell linguistic paraphrase robustness (PRIDE) | None (eval-only) | 4,092 ep |
| [`libero_cf`](libero_cf.md) | **VLA-CF (LIBERO-CF)** | CoRL 2026 Spotlight (`2602.17659`) | Counterfactual instruction faithfulness vs visual priors | None (eval-only) | 3,250 ep |
| [`libero_dyn`](libero_dyn.md) | **LIBERO-Dynamic** | arXiv `2610.24579` | Moving targets, calibrated latency & sync/async control | Optional (1,800 non-eval dynamic demos) | 600 / 1,800 ep |
| [`libero_rec`](libero_rec.md) | **LIBERO-RECOVER** | arXiv `2609.05178` | Hierarchical (L1–L4) recovery from real failure states | Optional (3,184 SpaceMouse recovery demos) | 48,030 ep |

```{toctree}
:maxdepth: 1
:caption: The 11 Benchmarks

libero_orig
libero_plus
libero_pro
libero_pro2
libero_max
libero_safe
libero_tl
libero_para
libero_cf
libero_dyn
libero_rec
```
