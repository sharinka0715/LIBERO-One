# Integrated LIBERO variants

This page lists the **11 LIBERO-family benchmarks** integrated into LIBERO-One
and their default evaluation scale. Cross-benchmark settings live in
[Cross-benchmark conventions](conventions.md); per-benchmark modifications from
vanilla LIBERO, excluded suites, upstream bug fixes, and published paper
baselines live on each benchmark's dedicated page in
[Benchmark Profiles](benchmarks/index.md).

## The 11 integrated variants

LIBERO-One integrates **11** benchmarks (including vanilla LIBERO) that can all
be evaluated **zero-shot from an original-LIBERO checkpoint**:

| alias | benchmark | repository | ★ | paper | built on | class |
|---|---|---|---:|---|---|---|
| [`libero_orig`](benchmarks/libero_orig.md) | LIBERO | Lifelong-Robot-Learning/LIBERO | — | NeurIPS 2023 | — | baseline |
| [`libero_plus`](benchmarks/libero_plus.md) | LIBERO-Plus | sylvestf/LIBERO-plus | 511 | 2510.13626 (CVPR 2026) | 4 suites / 40 tasks | A+B |
| [`libero_pro`](benchmarks/libero_pro.md) | LIBERO-PRO | Zxy-MLlab/LIBERO-PRO | 376 | 2510.03827 | 4 suites | A |
| [`libero_max`](benchmarks/libero_max.md) | LIBERO-MAX | liberomax/LIBERO-MAX | 341 | 2609.36518 (NeurIPS 2026 WS oral) | Plus 5600 + PRO 2400 | A |
| [`libero_safe`](benchmarks/libero_safe.md) | SafeLIBERO | THU-RCSCT/vlsa-aegis | 146 | 2512.11891 (IROS 2026) | 16 tasks from 4 suites | A |
| [`libero_tl`](benchmarks/libero_tl.md) | LIBERO-OOD | QuanyiLi/pi0-text-latent | 122 | 2505.03500 | goal / spatial / object | A |
| [`libero_para`](benchmarks/libero_para.md) | LIBERO-Para | cau-hai-lab/LIBERO-Para | 51 | 2603.28301 (EMNLP 2026) | LIBERO-Goal only | A |
| [`libero_rec`](benchmarks/libero_rec.md) | LIBERO-RECOVER | liulin815/LIBERO-Recovery | 41 | 2609.05178 | failure snapshots from 5 suites | B |
| [`libero_pro2`](benchmarks/libero_pro2.md) | LIBERO-Pro2.0 | LIBERO-Pro-Team/LIBERO-Pro2.0 | 29 | 2610.24587 | 40 tasks split 32/8 | B |
| [`libero_cf`](benchmarks/libero_cf.md) | VLA-CF | yuffish/VLA-CF | 19 | 2602.17659 (CoRL 2026) | LIBERO scene layouts | A |
| [`libero_dyn`](benchmarks/libero_dyn.md) | LIBERO-Dynamic | renshaojie233/LIBERO-Dynamic | 14 | 2610.24579 | 40 tasks | B |

**A** = pure evaluation extension, ships no training data. **B** = same primary
protocol as A, but additionally ships an *optional* training set or defines a
train/held-out split. **The primary protocol of all 10 derivatives is
zero-shot** — none requires training on its own data first.
`scripts/install_all.sh` clones only these 11 pinned repositories from
`scripts/repos.tsv` (★ counts snapshot: 2026-12-08).

## Default evaluation scale

Figures below correspond to each benchmark's default LIBERO-One evaluation
surface (`tools/bench_tables.py`).

| benchmark | suites / groups | tasks / scenes | trials | episodes | notes |
|---|---:|---:|---:|---:|---|
| `libero_orig` | 4 | 40 | 50 | 2,000 | spatial / object / goal / 10 |
| `libero_plus` | 4 | 10,030 | 1 | 10,030 | 7 OOD axes |
| `libero_pro` | 16 | 160 | 50 | 8,000 | 4 official axes (`_lan`, `_task`, `_object`, `_swap`) × 4 base suites |
| `libero_pro2` | 43 cases | 1,688 | 1 | 1,688 | `--split test`: 339 items (with `--pro2-seeds 142 143 144`: 1,017 ep) |
| `libero_cf` | 5 | 65 | 50 | 3,250 | 4-suite main table = 50 tasks (2,500 ep); `spatial_focused` adds 15 tasks |
| `libero_para` | 1 | 4,092 | 1 | 4,092 | paper averages 5 seeds |
| `libero_tl` | 2 | 20 | 50 | 1,000 | official `spatial_ood` + `goal_ood` (paper uses 10 trials = 200 ep) |
| `libero_safe` | 4 × 2 levels | 16 (32 scenes) | 50 | 1,600 | Level I + Level II |
| `libero_dyn` | 4 suites × 3 levels | 600 scenes | 1 | 600 | pass `--speeds 0.03 0.06 0.09` for the 1,800-ep 3-speed grid; supports sync (0 / fixed latency) & async |
| `libero_rec` | 5 | 4,803 scenes | 10 | 48,030 | full ModelScope pack (4,338 natural + 465 injected L4), 5 closed + 5 open per scene |
| **subtotal (10)** | — | — | — | **80,290** | single-arm default surface |
| `libero_max` | 8 events × 4 families | 8,000 cases | 1 | 8,000 pairs<br>= **16,000 rollouts** | paired Base/Dynamic arms (Lite = 800 pairs) |

`libero_max` counts differently from the rest: one case runs **two arms**
(control / intervention), so one row in `results.jsonl` = one case = two
rollouts. Its metric is a **paired difference** rather than a standalone
success rate, so it is listed separately from the single-arm subtotal.

Per-benchmark changes from vanilla LIBERO, `--suites all` exclusions, upstream
issue fixes, and published paper baselines are documented on each benchmark's
dedicated page under [Benchmark Profiles](benchmarks/index.md).
