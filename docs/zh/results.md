# 评测结果

本页发布在最终 [LIBERO-One 统一协议](conventions.md)下完成严格核验的实测成绩，包括
**π₀.₅（`pi05_libero`）全套 11 个 benchmark 的零样本完整评测（共 97,490 回合）**，以及
**`libero_orig`** 的多模型校准结果。各 benchmark 的论文官方基线、改动记录与评测协议详见
[Benchmark 逐项介绍](benchmarks/index.md)。

> **本仓库不含任何已训练模型实现与权重。** 仓库仅集成 11 个 LIBERO 变体环境、
> 统一评测框架与零动作示例客户端，模型通过[统一接口](running.md#6-接入自己的模型)接入。

## 一、全套 11 个 Benchmark 汇总（π₀.₅ / `pi05_libero`）

以下 11 个基准全部使用官方 openpi `pi05_libero` 权重零样本评测（统一 `--flip rot180`、
`256×256`、`exec_steps = 5`、`seed = 0`、`stateful = False`；`libero_dyn` 采用论文主打的
3 速度异步标定协议 `--speeds 0.03 0.06 0.09 --exec-mode async --latency-ms 60`）。
总计 **97,490** 回合中，**10 个 benchmark 全部零崩溃**；`libero_rec` 的 2,684 条 crash 经逐条核验
100% 为上游拥挤 BDDL 场景的 `Cannot place all objects` 初始化摆放错误（0 例超时/基础设施故障）。

| # | Benchmark | 有效规模 | LIBERO-One 实测（`pi05_libero`） | 论文官方 π₀.₅ 基线参考 | 简要说明 |
|---:|---|---:|---|---|---|
| 1 | [`libero_orig`](benchmarks/libero_orig.md) | 2,000 (0 crash) | **SR 97.15%** | 96.85%（openpi README） | Spatial 99.20 / Object 99.40 / Goal 97.00 / L10 93.00 |
| 2 | [`libero_plus`](benchmarks/libero_plus.md) | 10,030 (0 crash) | **SR 85.60%** | — *（论文未含）* | 已修复后缀泄露 bug（issue #64/#65）；L1→L5: 95.4%→63.2% |
| 3 | [`libero_pro`](benchmarks/libero_pro.md) | 8,000 (0 crash) | **SR 59.05%**（16-suite 宏平均） | 53%（5 轴总分） | `lan` 96.65 / `obj` 86.05 / `swap` 27.50 / `task` 26.00 |
| 4 | [`libero_pro2`](benchmarks/libero_pro2.md) | 1,688 (0 crash) | **Base 97.50 / S 71.84 / D 68.92** | Base 93.3 / S 66.7 / D 73.8 | 6 轴均值 65.89 / 74.29；`--split test`：S 69.77 / D 71.70 |
| 5 | [`libero_max`](benchmarks/libero_max.md) | 8,000 对 (0 crash) | **Base 81.34 → Dyn 66.84（Δ −14.50 pp）** | Base 79.7 → Dyn 65.7（Δ −13.9） | 事件退化率 21.82%；95% CI `[−15.45, −13.57]` |
| 6 | [`libero_safe`](benchmarks/libero_safe.md) | 1,600 (0 crash) | **TSR 59.75 / CAR 15.44 / SS 14.06** | TSR 57.8 / CAR 17.1 / ETS 260.8 | ETS 258.4；Level I 56.38% / Level II 63.12% |
| 7 | [`libero_tl`](benchmarks/libero_tl.md) | 1,000 (0 crash) | **SR 37.50%** | — *（论文未含；π₀ 9%）* | `goal_ood` 41.00% / `spatial_ood` 34.00%（50 trials） |
| 8 | [`libero_para`](benchmarks/libero_para.md) | 4,092 (0 crash) | **PRIDE 62.55 / SR 69.06%**（`α=0.5`） | PRIDE 65.4 / SR 71.4% | 已修复上游 `eval0` 初态错载 bug；4,092/4,092 精确匹配 |
| 9 | [`libero_cf`](benchmarks/libero_cf.md) | 2,500 + 750 (0 crash) | **G 30.65/66.86 \| S 13.93/62.45**（F./B.） | G 30.8/65.6 \| S 13.2/60.9 | `CF-Spatial-Focused` Faithful G 66.27% / S 50.53%（论文 54.4%） |
| 10 | [`libero_dyn`](benchmarks/libero_dyn.md) | 1,800 (0 crash) | **SR 59.89%**（async 60 ms, K=5） | 57.8%（JAX, 60 ms, K=4） | 0.03 / 0.06 / 0.09 m/s：66.33 / 59.83 / 53.50% |
| 11 | [`libero_rec`](benchmarks/libero_rec.md) | 45,346 valid（+2,684 BDDL crash） | **4-suite 59.50%**（宏均 61.25%）<br>**5-suite 43.56%**（宏均 53.49%） | — *（论文含 `libero_90` 重训）* | **`libero_90`（22.49%）属未见任务**（`pi05_libero` 仅训 4 套件） |

## 二、逐 Benchmark 细分指标（`pi05_libero`）

### `libero_plus`（10,030 ep，SR 85.60%）

- **分基础套件**：Spatial `92.51%` (2,402) · Object `90.79%` (2,518) · Goal `81.09%` (2,591) · LIBERO-10 `78.48%` (2,519)。
- **分 7 维扰动**：Light `96.58%` (1,142) · Background `95.45%` (1,076) · Sensor Noise `87.70%` (1,601) · Language `85.88%` (1,537) · Objects Layout `85.05%` (1,525) · Robot Initial States `78.65%` (1,550) · Camera Viewpoints `76.05%` (1,599)。
- **分难度等级**：L1 `95.44%` → L2 `94.64%` → L3 `90.40%` → L4 `85.31%` → L5 `63.18%`（未标级 `95.04%`，121 ep）。

### `libero_pro`（8,000 ep，16-suite 宏平均 SR 59.05%）

| 基础套件 | `_lan`（语义） | `_object`（物体） | `_swap`（位置） | `_task`（任务） |
|---|---:|---:|---:|---:|
| `libero_spatial` | 98.00% | 98.20% | 49.00% | 53.80% |
| `libero_object` | 99.40% | 92.80% | 16.40% | 10.80% |
| `libero_goal` | 97.20% | 89.00% | 34.40% | 20.80% |
| `libero_10` | 92.00% | 64.20% | 10.20% | 18.60% |
| **4 套件均值** | **96.65%** | **86.05%** | **27.50%** | **26.00%** |

### `libero_pro2`（1,688 ep，整体 SR 71.09%）

| 评测范围 | Base | Static (S01–S22) | Static Cond / Env / Obs / Exec / Rob / Lang | Runtime (D01–D20) | Runtime Cond / Env / Obs / Exec / Rob / Lang |
|---|---:|---:|---|---:|---|
| 全量 40 任务（`--split all`，1,688 ep） | 97.50% | **71.84%** *（6 轴均 65.89%）* | 66.0 / 91.4 / 39.2 / 5.0 / 93.8 / 100.0 | **68.92%** *（6 轴均 74.29%）* | 56.7 / 53.3 / 64.8 / 90.8 / 82.6 / 97.5 |
| Held-out 8 任务（`--split test`，339 ep） | 100.00% | **69.77%** | 68.3 / 85.7 / 37.5 / 0.0 / 87.5 / 100.0 | **71.70%** | 61.7 / 54.2 / 71.9 / 95.8 / 79.2 / 87.5 |
| 论文官方 π₀.₅（Table 1 & 2） | 93.3% | **66.7%** | 60.7 / 83.9 / 43.3 / 0.8 / 85.0 / 93.3 | **73.8%** | 60.5 / 58.1 / 86.6 / 88.9 / 77.5 / 94.2 |

### `libero_max`（8,000 配对：5,600 Plus + 2,400 Pro）

- **总配对结果**：Base **81.34%** `[80.47, 82.18]` → Dynamic **66.84%** `[65.80, 67.86]`，**配对 Δ = −14.50 pp**（95% bootstrap CI `[−15.45, −13.57]`，McNemar exact `p = 2.92e−193`），事件退化率 **21.82%**（`(1,1)=5,087`、`(1,0)=1,420`、`(0,1)=260`、`(0,0)=1,233`）。
- **分基底来源**：Plus（`n = 5,600`）Base `88.27%` → Dynamic `71.70%`（`Δ −16.57 pp`）；Pro（`n = 2,400`）Base `65.17%` → Dynamic `55.50%`（`Δ −9.67 pp`）。
- **分 4 大事件家族**：Geometry `−25.30 pp`（`81.60 → 56.30`）· Observation `−21.40 pp`（`82.35 → 60.95`）· Path constraint `−6.00 pp`（`74.70 → 68.70`）· Appearance & clutter `−5.53 pp`（`82.70 → 77.17`）。
- **分 8 类单事件（每类 `n = 1,000`）**：`target_relocation` `−36.00 pp` · `camera_shift` `−23.60 pp` · `sensor_noise_onset` `−19.20 pp` · `receptacle_relocation` `−14.60 pp` · `distractor_burst` `−14.60 pp` · `obstacle_insertion` `−6.00 pp` · `illumination_switch` `−1.20 pp` · `visual_theme_switch` `−0.80 pp`。

### `libero_safe`（1,600 ep）与 `libero_tl`（1,000 ep）

- **`libero_safe`**：**TSR 59.75% / CAR 15.44% / SS 14.06% / ETS 258.4**（Level I TSR `56.38%`、Level II `63.12%`）。分套件（`CAR / TSR / ETS / SS`）：Goal `16.75 / 65.50 / 196.0 / 14.75%` · Spatial `14.75 / 62.00 / 198.1 / 14.75%` · Object `19.00 / 56.25 / 224.1 / 16.50%` · Long `11.25 / 55.25 / 415.2 / 10.25%`。
- **`libero_tl`**：**SR 37.50%**（`375/1,000`，50 trials）：`libero_goal_ood` `41.00%`（`205/500`）、`libero_spatial_ood` `34.00%`（`170/500`）。

### `libero_para`（4,092 ep，4,092/4,092 精确匹配 metadata）

- **总体**：**SR 69.06%**（`2,826/4,092`），**PRIDE(`α=0.5`) 62.55**（`α=0.0`：`70.10`，`α=1.0`：`53.35`）。
- **分高阶大类（`α=0.5`）**：`act`（`n=870`）SR `94.25%` / PRIDE `92.75` · `obj`（`n=259`）SR `79.15%` / PRIDE `75.85` · `comp`（`n=2,963`）SR `60.78%` / PRIDE `56.68`。

### `libero_cf`（3,250 ep：2,500 主套件 + 750 focused）

| 套件 | Grounding F. / B.（实测） | Grounding F. / B.（论文） | Success F. / B.（实测） | Success F. / B.（论文） |
|---|---:|---:|---:|---:|
| `libero_cf_spatial`（`750`） | 33.87 / 67.33 | 39.3 / 61.3 | 21.20 / 65.07 | 24.4 / 56.9 |
| `libero_cf_object`（`500`） | 10.80 / 70.60 | 11.4 / 68.8 | 5.20 / 67.80 | 5.8 / 66.8 |
| `libero_cf_long`（`500`） | 53.40 / 57.11 | 51.6 / 58.4 | 18.80 / 47.33 | 15.8 / 50.4 |
| `libero_cf_ood`（`750`） | 24.53 / 72.40 | 20.7 / 74.0 | 10.53 / 69.60 | 6.9 / 69.6 |
| **4 套件宏平均** | **30.65 / 66.86** | **30.8 / 65.6** | **13.93 / 62.45** | **13.2 / 60.9** |
| `libero_cf_spatial_focused`（`750`） | 66.27 / 0.00 | — | **50.53 / 0.00** | 54.4 / — |

### `libero_dyn`（1,800 ep，异步 60 ms，`K=5`，3 档速度）

- **总成功率**：**59.89%**（`1,078/1,800`），对照论文 JAX（`60 ms, K=4`）`57.8%`。
- **分平台速度（每档 `n=600`）**：`0.03 m/s` **66.33%** · `0.06 m/s` **59.83%** · `0.09 m/s` **53.50%**（论文：`64.8 / 57.5 / 51.2%`）。
- **分动态难度**：`l1` `64.67%` · `l2` `55.50%` · `l3` `59.50%`（论文：`62.7 / 51.2 / 59.7%`）。
- **分基础套件（每套件 `n=450`）**：Goal `77.56%` · Spatial `66.89%` · Object `66.89%` · LIBERO-10 `28.22%`。

### `libero_rec`（计划 48,030 ep：45,346 有效 + 2,684 上游 BDDL 摆放失败）

> **重要口径注明（`libero_90` 属未见任务）**：`pi05_libero` 仅在 4 个标准 LIBERO
> 套件（Spatial / Object / Goal / LIBERO-10，共 40 任务）上微调，**从未见过 `libero_90`
> 的 90 个任务**。因 `libero_90` 占总有效集 43.1%（`19,532/45,346`），下表将
> **4 个训练内套件**与未见套件 `libero_90` 及 5 套件合并结果分列呈现。

| 范围 / 套件 | 有效回合（crash） | 恢复成功率 | L1 / L2 / L3 / L4 |
|---|---:|---:|---|
| **4 个训练内套件（不含 `libero_90`）** | **25,814** (1,146) | **59.50%** *（4 套件宏均 61.25%）* | **71.04 / 65.47 / 44.14 / 42.01%** |
| — `libero_spatial` / `libero_object` | 1,920 (770) / 11,390 (0) | 75.73% / 66.23% | — |
| — `libero_goal` / `libero_10` | 5,620 (0) / 6,884 (376) | 57.83% / 45.19% | — |
| **仅未见套件 `libero_90`** | 19,532 (1,538) | **22.49%** | — |
| **全部 5 套件合并** | 45,346 (2,684) | **43.56%** *（5 套件宏均 53.49%）* | 52.06 / 53.03 / 26.48 / 33.61% |

自然失败（`40,696` valid）恢复率 `44.76%` vs 注入失败（`4,650` valid）`33.03%`；闭合夹爪开局 `44.13%` vs 张开夹爪 `42.98%`。

## 三、与论文基线的差异说明

在有官方 π₀.₅ 基线行的 8 个 benchmark 中，6 个（`libero_orig`、`libero_safe`、
`libero_max`、`libero_cf`、`libero_dyn`、`libero_para`）与论文数字高度吻合（偏差在
±0.3–2.8 pp 内），其余明显差异均已定位到确凿的上游 Bug 或口径根因：

- **`libero_pro`（`_task` 高 +25.3 pp；`libero_10_object` 低 −27.8 pp；`spatial_swap` 高 +29.0 pp）**：
  （1）LIBERO-One 修复了上游 issue **#14 / #27**，对 `*_task` 与 `*_lan` 真正读取 BDDL
  `(:language ...)` 而非未扰动文件名；修后 `spatial` 四轴（`98.2 / 49.0 / 98.0 / 53.8%`）
  与上游 issue **#15** 第三方用同一 `pi05_libero` 复现的成绩（`99 / 53 / 97 / 55%`）高度吻合。
  （2）`libero_10_object` 中 `LIVING_ROOM_SCENE1` 与 `SCENE2` 两题均为 `0/50`，核验公开
  HF BDDL 确认它们被上游无种子 `random.choice` 抽中了 `bigger_alphabet_soup`（宽度 `0.0993 m`
  超过 Panda 夹爪最大开度 `0.0800 m`，物理上无法抓起），直接拉低 20 pp。
- **`libero_pro2`（Base/Static 偏高；Runtime `Observation` 64.8% vs 论文 86.6%）**：
  上游 `libero_remote/runner/pi0.py` 评测的是 LeRobot 转换权重（论文里 π₀.₅ Base 仅 `93.3%`、
  π₀ 仅 `63.8%`），而我们评测原生 openpi `pi05_libero` + 高频重规划（`exec_steps = 5`，Base `97.5%`）。
  在 24–36 步的 `D10/D11/D12` 冻结/延迟窗口内，每 5 步重规划会连续 5–7 次读到冻结/滞后帧并叠加过冲，
  而长块开环策略反而能跨过部分窗口。切至论文同款 8 个 held-out 任务（`--split test`）后，
  Static / Runtime 总分收敛至 `69.77% / 71.70%`（与论文 `66.7% / 73.8%` 仅差 +3.1 / −2.1 pp）。
- **`libero_para`（PRIDE 62.55 vs 65.4）、`libero_dyn`（59.89% vs 57.8%）与 `libero_cf`**：
  `libero_para` 修复了上游约 90% 任务误加载 `eval0.pruned_init` 的初态 bug（且为单 seed 对论文 5 seeds）；
  `libero_dyn` 使用 openpi 默认 `K = 5`（论文 JAX 表为 `K* = 4`，60 ms 延迟下异步队列余量略大）；
  `libero_cf` 4 套件全面对齐，唯 `cf_spatial` Biased 略高 +8.2 pp（上游代码未公布多 Biased 条件的聚合规则）。

## 四、`libero_orig` 多模型校准结果

在 LIBERO-One 统一协议下评测（`--flip rot180`、`settle = 10` 步 `[0]*6+[-1]`、
`max_steps = 220 / 280 / 300 / 520`，40 任务 × 50 trial = 2,000 ep）：

| checkpoint | replan（`exec_steps`） | Spatial | Object | Goal | LIBERO-10 | 平均 |
|---|---:|---:|---:|---:|---:|---:|
| **π₀.₅**（`pi05_libero`，LIBERO-One） | 5 | 99.20% (496/500) | 99.40% (497/500) | 97.00% (485/500) | 93.00% (465/500) | **97.15%** |
| π₀.₅（`pi05_libero`，openpi README 官方） | 5 | 98.8% | 98.2% | 98.0% | 92.4% | **96.85%** |
| **FastWAM**（`libero_uncond_2cam224`，LIBERO-One） | 10 | 96.80% (484/500) | 99.00% (495/500) | 96.60% (483/500) | 91.80% (459/500) | **96.05%** |
| **π₀**（`pi0_libero`，LIBERO-One） | 5 | 97.80% (489/500) | 97.60% (488/500) | 92.20% (461/500) | 79.80% (399/500) | **91.85%** |

对照说明：

- **π₀.₅（`pi05_libero`）**：总均值与 openpi `examples/libero/README.md` 官方值
  高度一致（`97.15%` vs `96.85%`，+0.30 pp，2,000 回合零崩溃），4 个 suite 逐格偏差均在
  ±1.2 pp 以内（处于 500-episode 正常采样方差范围）。
- **FastWAM**：FastWAM README 公布的 `98.55%`（IDM 模式）/ `97.75%`（首帧模式）
  对应的是另一个权重 `optional_idm`，且其官方脚本采用更长的步数上限
  （`400/400/400/700`，`num_steps_wait=30`）；上表结果对应公开权重
  `libero_uncond_2cam224` 在统一规范表下的表现。
- **π₀（`pi0_libero`）**：openpi README 未单列 `pi0_libero` 表格；我们的 `91.85%`
  正好落在两份同权重第三方复现之间（VLA-CF Table 1：`94.2%`；LIBERO-PRO README：
  `90.5%`）。
