# Benchmark 逐项介绍

本目录为 LIBERO-One 接入的全部 **11 个 LIBERO 家族基准**分别提供一份独立档案，系统说明：

- **测什么**：设计动机、核心评测维度与失败模式；
- **规模**：套件、任务/场景、trial 与总 episode 数（含可选子集与协议档位）；
- **训练数据**：主协议是否为零样本、是否附带可选训练集及排行榜权重口径差异；
- **相对原版 LIBERO 改了什么**：BDDL/资产、初态、语言指令、观测/噪声、运行时物理/干预与评测指标；
- **凸显模型什么能力**：区分 VLA / WAM 模型的核心能力轴；
- **论文原始成绩与结论**：严格核对自原论文表格、附表与官方 README 的代表性官方基线数字与核心发现；
- **LIBERO-One 改动记录与运行命令**：从上游锁定提交（`scripts/repos.tsv`）到 LIBERO-One 最终版的精确改动（标注 `[修复上游 Bug]` / `[统一规范]` / `[打包与兼容]` 及上游 issue 编号）与标准启动命令。

> 跨基准的统一协议与共性打包兼容改动见 [跨 bench 统一与规范](../conventions.md)；接入的 11 个变体总览与默认规模见 [接入的变体](../variants.md)。

## 11 个基准速查

| 别名 | Benchmark | 论文 / 发表 | 测什么 | 额外训练集 | 默认规模 |
|---|---|---|---|---|---:|
| [`libero_orig`](libero_orig.md) | **LIBERO** | NeurIPS 2023（`2306.03310`） | 原版四套件基准（终身学习 / VLA 标准基准） | 基准本体（130 任务人类遥操作） | 2,000 ep |
| [`libero_plus`](libero_plus.md) | **LIBERO-Plus** | CVPR 2026（`2510.13626`） | 7 维静态 OOD 鲁棒性与组合退化 | 可选（>20k 扰动重放轨迹） | 10,030 ep |
| [`libero_pro`](libero_pro.md) | **LIBERO-PRO** | arXiv `2510.03827` | 物体/位置/语义/任务静态泛化与反记忆化 | 无（纯评测） | 8,000 ep |
| [`libero_pro2`](libero_pro2.md) | **LIBERO-Pro2.0** | arXiv `2610.24587` | 22 静态 + 20 运行时扰动（6 大维度） | 可选（32 任务 37k+ 预言机轨迹） | 1,688 / 339 ep |
| [`libero_max`](libero_max.md) | **LIBERO-MAX** | NeurIPS 2026 WS Oral（`2609.36518`） | 执行中途 8 类事件（配对 Base vs Dynamic） | 无（纯评测 overlay） | 8,000 对 |
| [`libero_safe`](libero_safe.md) | **SafeLIBERO** | IROS 2026（`2512.11891`） | 障碍物安全约束下的避障与任务完成（Level I & II） | 无（纯评测） | 1,600 ep |
| [`libero_tl`](libero_tl.md) | **LIBERO-OOD** | arXiv `2505.03500` | 已学技能的新目标与新空间组合外推 | 无（纯评测） | 1,000 ep |
| [`libero_para`](libero_para.md) | **LIBERO-Para** | EMNLP 2026 Oral（`2603.28301`） | 43 类精细指令改写鲁棒性（PRIDE 指标） | 无（纯评测） | 4,092 ep |
| [`libero_cf`](libero_cf.md) | **VLA-CF (LIBERO-CF)** | CoRL 2026 Spotlight（`2602.17659`） | 熟悉视觉场景下的反事实指令忠实度 | 无（纯评测） | 3,250 ep |
| [`libero_dyn`](libero_dyn.md) | **LIBERO-Dynamic** | arXiv `2610.24579` | 移动目标操作、推理时延与同步/异步执行策略 | 可选（1,800 严格非评测动态轨迹） | 600 / 1,800 ep |
| [`libero_rec`](libero_rec.md) | **LIBERO-RECOVER** | arXiv `2609.05178` | 从真实失败状态的分级（L1–L4）自主恢复 | 可选（3,184 条人类 SpaceMouse 恢复轨迹） | 48,030 ep |

```{toctree}
:maxdepth: 1
:caption: 11 个 Benchmark 档案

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
