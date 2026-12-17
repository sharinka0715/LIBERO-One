# 评测结果

本页发布在最终 [LIBERO-One 统一协议](conventions.md)下完成严格核验的实测成绩，包括
**π₀.₅（`pi05_libero`）与 FastWAM（`libero_uncond_2cam224`）全套 11 个 benchmark
的零样本完整评测对比（各 97,490 回合）**，以及 **`libero_orig`** 的多模型校准结果。
各 benchmark 的论文官方基线、改动记录与评测协议详见 [Benchmark 逐项介绍](benchmarks/index.md)。

> **本仓库不含任何已训练模型实现与权重。** 仓库仅集成 11 个 LIBERO 变体环境、
> 统一评测框架与零动作示例客户端，模型通过[统一接口](running.md#6-接入自己的模型)接入。

## 一、全套 11 个 Benchmark 对比汇总（π₀.₅ vs FastWAM）

两个模型均采用标准 4-suite LIBERO 权重在统一框架下零样本评测（`--flip rot180`、
`256×256`、`seed = 0`、`stateful = False`）：**π₀.₅**（`pi05_libero`，`exec_steps = 5`，
`libero_dyn` 异步 `60 ms`）与 **FastWAM**（`libero_uncond_2cam224`，`exec_steps = 10`，
`sigma_shift = 5.0`，`libero_dyn` 按论文 Table 2 采用异步 `63 ms`）。两套各 **97,490**
回合中，**10 个 benchmark 全部零崩溃**；`libero_rec` 的 2,684 条 crash（两模型完全一致）
100% 核验为上游拥挤 BDDL 的 `Cannot place all objects` 摆放错误（0 例超时/基础设施故障）。

| # | Benchmark | 有效规模 | **π₀.₅**（`pi05_libero`） | **FastWAM**（`uncond_2cam224`） | 论文官方基线参考 |
|---:|---|---:|---|---|---|
| 1 | [`libero_orig`](benchmarks/libero_orig.md) | 2,000 (0 crash) | **SR 97.15%** | **SR 96.30%** | π₀.₅ `96.85%`；FastWAM `97.75%` *（`optional_idm`）* |
| 2 | [`libero_plus`](benchmarks/libero_plus.md) | 10,030 (0 crash) | **SR 85.60%** | **SR 70.65%** | — *（论文均未含；已修后缀泄露 bug）* |
| 3 | [`libero_pro`](benchmarks/libero_pro.md) | 8,000 (0 crash) | **SR 59.05%** *（16-suite）* | **SR 44.62%** *（16-suite）* | π₀.₅ `53%` *（5 轴总分）* |
| 4 | [`libero_pro2`](benchmarks/libero_pro2.md) | 1,688 (0 crash) | **B 97.5 / S 71.8 / D 68.9** | **B 100.0 / S 58.5 / D 61.5** | π₀.₅ `93.3 / 66.7 / 73.8`；FastWAM `97.8 / 55.9 / 70.1` |
| 5 | [`libero_max`](benchmarks/libero_max.md) | 8,000 对 (0 crash) | **81.34 → 66.84（Δ −14.50）** | **62.05 → 36.25（Δ −25.80）** | π₀.₅ `79.7→65.7 (−13.9)`；FastWAM `42.0→24.0 (−18.0, Q=16)` |
| 6 | [`libero_safe`](benchmarks/libero_safe.md) | 1,600 (0 crash) | **TSR 59.75 / CAR 15.44 / SS 14.06** | **TSR 28.88 / CAR 6.75 / SS 4.88** | π₀.₅ `TSR 57.8 / CAR 17.1 / ETS 260.8` |
| 7 | [`libero_tl`](benchmarks/libero_tl.md) | 1,000 (0 crash) | **SR 37.50%** | **SR 15.60%** | — *（论文未含；π₀ 9%，UniVLA 21%）* |
| 8 | [`libero_para`](benchmarks/libero_para.md) | 4,092 (0 crash) | **PRIDE 62.55 / SR 69.06%** | **PRIDE 44.99 / SR 54.86%** | π₀.₅ `PRIDE 65.4 / SR 71.4%` *（已修 `eval0` bug）* |
| 9 | [`libero_cf`](benchmarks/libero_cf.md) | 2,500 + 750 (0 crash) | **G 30.65/66.86 \| S 13.93/62.45** | **G 27.42/64.37 \| S 8.00/47.35** | π₀.₅ `G 30.8/65.6 \| S 13.2/60.9` |
| 10 | [`libero_dyn`](benchmarks/libero_dyn.md) | 1,800 (0 crash) | **SR 59.89%** *（60 ms, K=5）* | **SR 33.50%** *（63 ms, K=10）* | π₀.₅ `57.8%` *（60 ms, K=4）*；FastWAM `32.1%` *（63 ms, K=8）* |
| 11 | [`libero_rec`](benchmarks/libero_rec.md) | 45,346 valid（+2,684 BDDL） | **4-suite 59.50%** *（宏均 61.25%）*<br>**5-suite 43.56%** *（宏均 53.49%）* | **4-suite 48.92%** *（宏均 45.83%）*<br>**5-suite 34.13%** *（宏均 39.59%）* | — *（两权重均未训 `libero_90`）* |

## 二、逐 Benchmark 细分指标（π₀.₅ vs FastWAM）

### `libero_plus`（10,030 ep）

| 模型 | 总 SR | Spatial / Object / Goal / L10 | Light / Bg / Sensor / Lang / Layout / Robot / Cam | L1 → L5 |
|---|---:|---|---|---|
| **π₀.₅** | **85.60%** | 92.5 / 90.8 / 81.1 / 78.5 | 96.6 / 95.5 / 87.7 / 85.9 / 85.1 / 78.7 / 76.1 | 95.4 / 94.6 / 90.4 / 85.3 / 63.2 |
| **FastWAM** | **70.65%** | 74.7 / 76.8 / 71.6 / 59.8 | 91.3 / 68.0 / 70.6 / 70.6 / 77.4 / 75.3 / **46.8** | 87.7 / 82.1 / 75.7 / 66.0 / 43.1 |

### `libero_pro`（8,000 ep，16-suite 宏平均）

| 基础套件 | `_lan`（π₀.₅ / FWAM） | `_object`（π₀.₅ / FWAM） | `_swap`（π₀.₅ / FWAM） | `_task`（π₀.₅ / FWAM） |
|---|---:|---:|---:|---:|
| `libero_spatial` | 98.0 / 60.0 | 98.2 / 96.4 | 49.0 / 0.6 | 53.8 / 35.0 |
| `libero_object` | 99.4 / 100.0 | 92.8 / 94.0 | 16.4 / 0.0 | 10.8 / 9.2 |
| `libero_goal` | 97.2 / 93.2 | 89.0 / 73.0 | 34.4 / 1.8 | 20.8 / 9.4 |
| `libero_10` | 92.0 / 78.8 | 64.2 / 53.4 | 10.2 / 0.0 | 18.6 / 9.2 |
| **4 套件均值** | **96.65 / 83.00** | **86.05 / 79.20** | **27.50 / 0.60** | **26.00 / 15.70** |

### `libero_pro2`（1,688 ep 全量 / 339 ep test）

| 模型与评测范围 | Base | Static (S01–S22) | Static Cond / Env / Obs / Exec / Rob / Lang | Runtime (D01–D20) | Runtime Cond / Env / Obs / Exec / Rob / Lang |
|---|---:|---:|---|---:|---|
| **π₀.₅**（`--split all`） | 97.50% | **71.84%** *（6 轴均 65.89%）* | 66.0 / 91.4 / 39.2 / 5.0 / 93.8 / 100.0 | **68.92%** *（6 轴均 74.29%）* | 56.7 / 53.3 / 64.8 / 90.8 / 82.6 / 97.5 |
| **π₀.₅**（`--split test`） | 100.00% | **69.77%** | 68.3 / 85.7 / 37.5 / 0.0 / 87.5 / 100.0 | **71.70%** | 61.7 / 54.2 / 71.9 / 95.8 / 79.2 / 87.5 |
| *论文官方 π₀.₅（Table 1 & 2）* | *93.3%* | *66.7%* | *60.7 / 83.9 / 43.3 / 0.8 / 85.0 / 93.3* | *73.8%* | *60.5 / 58.1 / 86.6 / 88.9 / 77.5 / 94.2* |
| **FastWAM**（`--split all`） | **100.00%** | **58.52%** *（6 轴均 53.56%）* | 45.9 / 89.6 / **5.8** / 2.5 / 90.0 / 87.5 | **61.53%** *（6 轴均 67.34%）* | 45.9 / 49.2 / 63.5 / 81.7 / 71.3 / 92.5 |
| **FastWAM**（`--split test`） | **100.00%** | **58.14%** | 48.3 / 87.5 / **4.2** / 0.0 / 87.5 / 87.5 | **67.30%** | 53.2 / 58.3 / 78.1 / 75.0 / 75.0 / 87.5 |
| *论文官方 FastWAM（Table 1 & 2）* | *97.8%* | *55.9%* | *43.8 / 84.7 / 5.2 / 2.8 / 87.5 / 90.3* | *70.1%* | *43.6 / 67.1 / 90.7 / 89.9 / 71.4 / 93.2* |

### `libero_max`（8,000 配对：5,600 Plus + 2,400 Pro）

- **π₀.₅**：Base **81.34%** → Dynamic **66.84%**，**配对 Δ = −14.50 pp**（95% CI `[−15.45, −13.57]`，事件退化率 **21.82%**；Plus `88.27→71.70`，Pro `65.17→55.50`）。分家族：Geometry `−25.30` · Observation `−21.40` · Path `−6.00` · Appearance `−5.53`（最重事件：`target_relocation −36.00 pp`、`camera_shift −23.60 pp`、`sensor_noise_onset −19.20 pp`）。
- **FastWAM**：Base **62.05%** → Dynamic **36.25%**，**配对 Δ = −25.80 pp**（95% CI `[−26.90, −24.70]`，事件退化率 **46.33%**；Plus `69.86→40.61`，Pro `43.83→26.08`）。分家族：**Observation `−52.00`** · Geometry `−37.85` · Path `−8.20` · Appearance `−6.17`（最重事件：**`sensor_noise_onset` `67.0→0.9%`（`−66.10 pp`）**、`target_relocation −42.00 pp`、`camera_shift −37.90 pp`、`receptacle_relocation −33.70 pp`；`LIBERO-PRO/visual_noise_glare` `0.00%`）。

### `libero_safe`（1,600 ep）、`libero_tl`（1,000 ep）与 `libero_para`（4,092 ep）

- **`libero_safe`**：
  - **π₀.₅**：**TSR 59.75% / CAR 15.44% / SS 14.06% / ETS 258.4**（Level I `56.38%`、Level II `63.12%`；Goal `65.5` · Spatial `62.0` · Object `56.3` · Long `55.3`）。
  - **FastWAM**：**TSR 28.88% / CAR 6.75% / SS 4.88% / ETS 314.0**（Level I `22.38%`、Level II `35.38%`；Spatial `49.5` · Goal `30.0` · Object `25.3` · Long `10.8`）。
- **`libero_tl`**（50 trials × 20 任务）：**π₀.₅** **37.50%**（`goal_ood` `41.0%`、`spatial_ood` `34.0%`）；**FastWAM** **15.60%**（`goal_ood` `20.6%`、`spatial_ood` `10.6%`）。
- **`libero_para`**（`4,092/4,092` 精确匹配）：**π₀.₅** **SR 69.06% / PRIDE(`α=0.5`) 62.55**（`act` `92.75` · `obj` `75.85` · `comp` `56.68`）；**FastWAM** **SR 54.86% / PRIDE(`α=0.5`) 44.99**（`act` `66.92` · `obj` `60.10` · `comp` `40.56`）。

### `libero_cf`（3,250 ep：2,500 主套件 + 750 focused）

| 套件 | π₀.₅ Grounding F./B. | π₀.₅ Success F./B. | FastWAM Grounding F./B. | FastWAM Success F./B. | 论文 π₀.₅ S F./B. |
|---|---:|---:|---:|---:|---:|
| `libero_cf_spatial`（`750`） | 33.87 / 67.33 | 21.20 / 65.07 | **56.27 / 50.13** | **25.60 / 29.87** | 24.4 / 56.9 |
| `libero_cf_object`（`500`） | 10.80 / 70.60 | 5.20 / 67.80 | 2.80 / 76.00 | 0.00 / 70.20 | 5.8 / 66.8 |
| `libero_cf_long`（`500`） | 53.40 / 57.11 | 18.80 / 47.33 | 45.40 / 66.67 | 5.20 / 46.00 | 15.8 / 50.4 |
| `libero_cf_ood`（`750`） | 24.53 / 72.40 | 10.53 / 69.60 | 5.20 / 64.67 | 1.20 / 43.33 | 6.9 / 69.6 |
| **4 套件宏平均** | **30.65 / 66.86** | **13.93 / 62.45** | **27.42 / 64.37** | **8.00 / 47.35** | **13.2 / 60.9** |
| `libero_cf_spatial_focused`（`750`） | 66.27 / 0.00 | **50.53 / 0.00** | 84.53 / 0.00 | **44.13 / 0.00** | 54.4 / — |

### `libero_dyn`（1,800 ep，3 速异步）

| 模型（协议） | 总 SR | 0.03 / 0.06 / 0.09 m/s | L1 / L2 / L3 | Goal / Spatial / Object / L10 | 论文 Table 2 |
|---|---:|---|---|---|---|
| **π₀.₅**（`async 60 ms, K=5`） | **59.89%** | 66.33 / 59.83 / 53.50% | 64.7 / 55.5 / 59.5% | 77.6 / 66.9 / 66.9 / 28.2% | `57.8%`（`64.8/57.5/51.2`） |
| **FastWAM**（`async 63 ms, K=10`） | **33.50%** | 35.83 / 32.33 / 32.33% | 35.5 / 32.8 / 32.2% | 44.2 / 34.0 / 44.0 / 11.8% | `32.1%`（`34.2/32.5/29.5`） |

### `libero_rec`（计划 48,030 ep：45,346 有效 + 2,684 上游 BDDL 摆放失败）

> **重要口径注明（`libero_90` 属未见任务）**：`pi05_libero` 与 `libero_uncond_2cam224`
> 均仅在 4 个标准 LIBERO 套件（40 任务）上微调，**从未见过 `libero_90` 的 90 个任务**
> （占有效集 43.1%）。下表将 **4 个训练内套件**与未见套件 `libero_90` 分列呈现。

| 范围 / 套件 | 有效回合（crash） | **π₀.₅** 恢复率（L1/L2/L3/L4） | **FastWAM** 恢复率（L1/L2/L3/L4） |
|---|---:|---|---|
| **4 个训练内套件（不含 `libero_90`）** | **25,814** (1,146) | **59.50%** *（宏均 61.25%；71.0/65.5/44.1/42.0）* | **48.92%** *（宏均 45.83%；61.8/55.4/29.8/33.9）* |
| — `libero_spatial` / `libero_object` | 1,920 (770) / 11,390 (0) | 75.73% / 66.23% | 41.77% / 58.69% |
| — `libero_goal` / `libero_10` | 5,620 (0) / 6,884 (376) | 57.83% / 45.19% | 44.68% / 38.19% |
| **仅未见套件 `libero_90`** | 19,532 (1,538) | **22.49%** | **14.60%** |
| **全部 5 套件合并** | 45,346 (2,684) | **43.56%** *（宏均 53.49%；自然 44.8 / 注入 33.0）* | **34.13%** *（宏均 39.59%；自然 35.0 / 注入 26.5）* |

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
- **`libero_para`（PRIDE 62.55 vs 65.4）、`libero_dyn`（π₀.₅ 59.89% vs 57.8%；FastWAM 33.50% vs 32.1%）与 `libero_cf`**：
  `libero_para` 修复了上游约 90% 任务误加载 `eval0.pruned_init` 的初态 bug（且为单 seed 对论文 5 seeds）；
  `libero_dyn` 使用默认 `K = 5` / `K = 10`（论文 Table 2 为 `K* = 4` / `K* = 8`，两模型均与论文误差仅 +1.4–2.1 pp）；
  `libero_cf` 4 套件全面对齐，唯 `cf_spatial` Biased 略高 +8.2 pp（上游未公布多 Biased 聚合规则）。
- **FastWAM 论文对照与双模型核心观察（`libero_pro2` & `libero_max`）**：
  实测完整复现了 LIBERO-Pro2.0 论文的“名义排名反转”——FastWAM 在 Base 上领先（`100.0%` vs π₀.₅ `97.5%`），
  但在 Static（`58.5%` vs `71.8%`）与 Runtime（`61.5%` / test `67.3%` vs `68.9%` / `71.7%`）均被反超，
  且 Static `Observation` 骤降至 `5.8%`（`test` `4.2%`，与论文 `5.2%` 几乎一致）。在 `libero_max` 上，
  因使用官方 `exec_steps = 10`、`sigma_shift = 5.0` 并修复 `libero_plus` 后缀泄露，FastWAM 的
  Base / Dynamic（`62.05% / 36.25%`）显著高于论文 `Q = 16` 行（`42.0% / 24.0%`），同时再次印证了
  FastWAM 对强视觉噪声（`sensor_noise_onset` `67.0 → 0.9%`、`visual_noise_glare` `0.0%`）与
  空间位置重排（`libero_pro` `_swap` `0.6%`）的高度敏感。

## 四、`libero_orig` 多模型校准结果

在 LIBERO-One 统一协议下评测（`--flip rot180`、`settle = 10` 步 `[0]*6+[-1]`、
`max_steps = 220 / 280 / 300 / 520`，40 任务 × 50 trial = 2,000 ep）：

| checkpoint | replan（`exec_steps`） | Spatial | Object | Goal | LIBERO-10 | 平均 |
|---|---:|---:|---:|---:|---:|---:|
| **π₀.₅**（`pi05_libero`，LIBERO-One） | 5 | 99.20% (496/500) | 99.40% (497/500) | 97.00% (485/500) | 93.00% (465/500) | **97.15%** |
| π₀.₅（`pi05_libero`，openpi README 官方） | 5 | 98.8% | 98.2% | 98.0% | 92.4% | **96.85%** |
| **FastWAM**（`libero_uncond_2cam224`，LIBERO-One） | 10 | 96.60% (483/500) | 99.00% (495/500) | 96.60% (483/500) | 93.00% (465/500) | **96.30%** |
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
