# 基准校验结果（`libero_orig`）

本页暂仅发布经严格核验的 **`libero_orig`**（原版 LIBERO）端到端校准成绩。各 benchmark
的论文官方基线成绩、改动记录与评测协议详见 [Benchmark 逐项介绍](benchmarks/index.md)。

> **本仓库不含任何已训练模型实现与权重。** 仓库仅负责 11 个 LIBERO 变体环境、
> 统一评测框架与示例客户端，模型通过[统一接口](running.md#6-接入自己的模型)接入。
> 其余 10 个基准已按 [conventions.md](conventions.md) 与各自档案页完成统一规范
> 与集成修复，待基于最终版本完成全量重跑后陆续补充至本页。

## 经验证的 `libero_orig` 校准结果

在 LIBERO-One 统一协议下评测（`--flip rot180`、`settle = 10` 步 `[0]*6+[-1]`、
`max_steps = 220 / 280 / 300 / 520`，40 任务 × 50 trial = 2,000 ep）：

| checkpoint | replan（`exec_steps`） | Spatial | Object | Goal | LIBERO-10 | 平均 |
|---|---:|---:|---:|---:|---:|---:|
| **π₀.₅**（`pi05_libero`，LIBERO-One） | 5 | 98.60% (493/500) | 99.00% (495/500) | 97.20% (486/500) | 92.60% (463/500) | **96.85%** |
| π₀.₅（`pi05_libero`，openpi README 官方） | 5 | 98.8% | 98.2% | 98.0% | 92.4% | **96.85%** |
| **FastWAM**（`libero_uncond_2cam224`，LIBERO-One） | 10 | 96.80% (484/500) | 99.00% (495/500) | 96.60% (483/500) | 91.80% (459/500) | **96.05%** |
| **π₀**（`pi0_libero`，LIBERO-One） | 5 | 97.80% (489/500) | 97.60% (488/500) | 92.20% (461/500) | 79.80% (399/500) | **91.85%** |

对照说明：

- **π₀.₅（`pi05_libero`）**：总均值与 openpi `examples/libero/README.md` 官方值
  一致（`96.85%` vs `96.85%`，2,000 回合零崩溃），4 个 suite 逐格偏差均在 ±0.8 pp
  以内（处于 500-episode 正常采样方差范围）。该结果可作为原版 LIBERO 主链路的
  回归校准，但不能单靠均值本身代替其余 10 个变体的各自验证。
- **FastWAM**：FastWAM README 公布的 `98.55%`（IDM 模式）/ `97.75%`（首帧模式）
  对应的是另一个权重 `optional_idm`，且其官方脚本采用更长的步数上限
  （`400/400/400/700`，`num_steps_wait=30`）；上表结果对应公开权重
  `libero_uncond_2cam224` 在统一规范表下的表现。
- **π₀（`pi0_libero`）**：openpi README 未单列 `pi0_libero` 表格；我们的 `91.85%`
  正好落在两份同权重第三方复现之间（VLA-CF Table 1：`94.2%`；LIBERO-PRO README：
  `90.5%`）。
