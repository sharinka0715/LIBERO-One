# 接入的 LIBERO 变体

本页列出 LIBERO-One 接入的全部 **11 个 LIBERO 家族基准**及其默认评测规模。
跨基准的统一约定见 [跨 bench 统一与规范](conventions.md)；每个 benchmark 相对原版的具体改动、默认评测面排除项、上游问题修复记录及官方论文基线详见 [Benchmark 逐项介绍](benchmarks/index.md)。

## 11 个接入变体总览

LIBERO-One 聚焦可用**原始 LIBERO checkpoint 零样本评测**的衍生基准（共 11 个，含原版）：

| 别名 | Benchmark | 仓库 | ★ | 论文 | 基于 | 类 |
|---|---|---|---:|---|---|---|
| [`libero_orig`](benchmarks/libero_orig.md) | LIBERO | Lifelong-Robot-Learning/LIBERO | — | NeurIPS 2023 | — | 基准 |
| [`libero_plus`](benchmarks/libero_plus.md) | LIBERO-Plus | sylvestf/LIBERO-plus | 511 | 2510.13626（CVPR 2026） | 4 suite / 40 task | A+B |
| [`libero_pro`](benchmarks/libero_pro.md) | LIBERO-PRO | Zxy-MLlab/LIBERO-PRO | 376 | 2510.03827 | 4 suite | A |
| [`libero_max`](benchmarks/libero_max.md) | LIBERO-MAX | liberomax/LIBERO-MAX | 341 | 2609.36518（NeurIPS 2026 WS oral） | Plus 5600 + PRO 2400 | A |
| [`libero_safe`](benchmarks/libero_safe.md) | SafeLIBERO | THU-RCSCT/vlsa-aegis | 146 | 2512.11891（IROS 2026） | 4 suite 选 16 task | A |
| [`libero_tl`](benchmarks/libero_tl.md) | LIBERO-OOD | QuanyiLi/pi0-text-latent | 122 | 2505.03500 | goal/spatial/object | A |
| [`libero_para`](benchmarks/libero_para.md) | LIBERO-Para | cau-hai-lab/LIBERO-Para | 51 | 2603.28301（EMNLP 2026） | 仅 LIBERO-Goal | A |
| [`libero_rec`](benchmarks/libero_rec.md) | LIBERO-RECOVER | liulin815/LIBERO-Recovery | 41 | 2609.05178 | 5 suite 的失败快照 | B |
| [`libero_pro2`](benchmarks/libero_pro2.md) | LIBERO-Pro2.0 | LIBERO-Pro-Team/LIBERO-Pro2.0 | 29 | 2610.24587 | 40 task 划 32/8 | B |
| [`libero_cf`](benchmarks/libero_cf.md) | LIBERO-CF | yuffish/VLA-CF | 19 | 2602.17659（CoRL 2026） | LIBERO 场景布局 | A |
| [`libero_dyn`](benchmarks/libero_dyn.md) | LIBERO-Dynamic | renshaojie233/LIBERO-Dynamic | 14 | 2610.24579 | 40 task | B |

A = 纯评测扩展，不提供训练数据；B = 主协议同 A，但另附**可选**训练集或有
train/held-out 划分。**10 个衍生基准的主协议均为零样本**，均不要求先在各自数据上训练。
`scripts/install_all.sh` 只 clone `scripts/repos.tsv` 中锁定的这 11 个仓库（★ 数为 2026-12-08 快照）。

## 默认评测规模

下表对应各 bench 在 LIBERO-One 中的默认评测面（由 `tools/bench_tables.py` 统计）。

| bench | suite / 分组 | 任务 / 场景 | trial | episode | 说明 |
|---|---:|---:|---:|---:|---|
| `libero_orig` | 4 | 40 | 50 | 2,000 | spatial / object / goal / 10 |
| `libero_plus` | 4 | 10,030 | 1 | 10,030 | 7 维 OOD |
| `libero_pro` | 16 | 160 | 50 | 8,000 | 4 个官方维度（`_lan` / `_task` / `_object` / `_swap`）× 4 基础 suite |
| `libero_pro2` | 43 case | 1,688 | 1 | 1,688 | `--split test` 选出 339 项（配合 `--pro2-seeds 142 143 144` 为 1,017 ep） |
| `libero_cf` | 5 | 65 | 50 | 3,250 | 4-suite 主表 50 任务（2,500 ep）；另含 `spatial_focused` 15 任务 |
| `libero_para` | 1 | 4,092 | 1 | 4,092 | 论文取 5 seed 均值 |
| `libero_tl` | 2 | 20 | 50 | 1,000 | 官方 `spatial_ood` + `goal_ood`（论文用 10 trial = 200 ep） |
| `libero_safe` | 4 × 2 level | 16（32 场景） | 50 | 1,600 | Level I + Level II |
| `libero_dyn` | 4 suite × 3 level | 600 场景 | 1 | 600 | 传 `--speeds 0.03 0.06 0.09` 可展开为 1,800 ep；支持同步零延迟 / 标定延迟 / 异步队列 |
| `libero_rec` | 5 | 4,803 场景 | 10 | 48,030 | 完整 ModelScope 场景包（4,338 自然 + 465 注入 L4），每场景 5 闭合 + 5 张开 |
| **小计（10 个）** | — | — | — | **80,290** | 单臂默认评测面 |
| `libero_max` | 8 事件 × 4 族 | 8,000 case | 1 | 8,000 对<br>= **16,000 rollout** | 配对 Base / Dynamic 双臂（Lite = 800 对） |

`libero_max` 的计数单位与其他 bench 不同：一个 case 跑 **两条 arm**
（control / intervention），`results.jsonl` 一行 = 一个 case = 两条 rollout。
它的核心指标是**配对差**而非单臂成功率，因此单独列出、不并入单臂小计。

各 benchmark 相对原版 LIBERO 的改动详情、`--suites all` 排除项、上游 issue 修复记录及论文官方基线均收录在各自的档案页中，见 [Benchmark 逐项介绍](benchmarks/index.md)。
