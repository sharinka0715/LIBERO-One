# LIBERO-Pro2.0（`libero_pro2`）

| 项目 | 说明 |
|---|---|
| **别名** | `libero_pro2` |
| **论文** | *LIBERO-Pro2.0: A Benchmark for Evaluating the Robustness of Embodied Foundation Models*（[arXiv:2610.24587](https://arxiv.org/abs/2610.24587)） |
| **上游仓库** | `LIBERO-Pro-Team/LIBERO-Pro2.0`（锁定提交 `4e77e764`） |
| **核心定位** | 覆盖 **42 种扰动（22 静态 + 20 运行时）** 的全谱系具身基础模型（VLA + WAM）鲁棒性基准 |
| **默认规模** | 全量 `all`：**1,688 episodes**（40 base + 863 static + 785 dynamic）；`test` 划分：**339 项**（配 3 组种子示例 = **1,017 episodes**） |
| **训练集** | 主榜零样本；另提供**可选** 32 任务扰动训练集（40,470 条存储 / 37,396 条唯一特权预言机轨迹） |
| **核心指标** | Static 与 Runtime 两档在全部有效 suite–扰动项上的平均 SR、6 大类别分项 SR、Base SR 及降幅 `Δ = Avg − Base`（pp） |

---

## 一、测的是什么

**LIBERO-Pro2.0** 是 LIBERO-PRO 的全面升级版，核心突破是将评测从**回合开始前的静态分布偏移（Static Distribution Shifts）**拓展到**任务执行中途的运行时干预（Runtime Interventions）**。整个基准经历了 6 轮人工审校（共审阅 19,776 条 rollout），旨在统一评估 VLA、WAM（世界-动作模型）以及鲁棒增强策略在泛化、闭环在线反馈利用与失败恢复方面的真实能力。

---

## 二、任务规模、42 种扰动与划分

所有评测实例由 `assets/task_manifest.json` 统一驱动（带全部 1,688 项 SHA-256 校验），跨 4 个基础套件（`libero_spatial` 422、`libero_object` 430、`libero_goal` 408、`libero_10` 428）：

### 1. 6 大排行榜维度与 42 种扰动分组（严格对应论文 Table 1 & Table 2）

| 维度 | 静态扰动（22 类，863 实例） | 运行时动态扰动（20 类，785 实例） |
|---|---|---|
| **Condition**（任务条件） | `S01–S05, S07–S09`（目标/容器位姿、支撑面抬高、互换、路径挡板、功能几何、尺度、容器间隙） | `D01–D06`（接近/抓取后目标瞬移、放置前障碍占据、动态遮挡屏、路径突发障碍、干扰物移动） |
| **Environment**（环境外观） | `S06, S10–S14, S22`（同类资产替换、无关/相似杂物、遮挡屏、颜色纹理、对比度、桌面纹理） | `D07–D09`（相机抖动/漂移、相机短暂丢帧、光照/曝光突变并恢复） |
| **Observation**（观测链路） | `S15–S16, S19`（相机外参偏移、内参/FOV/裁剪畸变、噪声/模糊/曝光故障） | `D10–D13`（帧丢弃/冻结、时间戳/状态冻结、推理延迟尖峰、动作延迟抖动） |
| **Execution**（执行链路） | `S20`（固定动作延迟或受限动作窗口） | `D14–D16`（控制指令丢弃/重复、过期动作块、约 6 步有界动作接管） |
| **Robot**（本体与接触） | `S17–S18`（初始关节/夹爪位姿偏移、基座/TCP/关节零点标定偏差） | `D17–D19`（抓取失败脱手、搬运中无碰撞掉落、碰撞诱发关节偏移） |
| **Language**（语言指令） | `S21`（开局语言语义改写） | `D20`（执行中途等价重述/澄清语言切换） |

### 2. 官方 Train / Test 划分与运行规模

- **`--split all`（默认全量）**：40 个基础任务，共 **1,688 条**（40 base + 863 static + 785 dynamic）。
- **`--split test`（官方主榜划分，`benchmark_split_v1.json`）**：8 个 held-out 基础任务（每套件 2 个：Spatial `[0,8]`、Object `[1,8]`、Goal `[3,6]`、LIBERO-10 `[5,8]`），共 **339 条**（8 base + 172 static + 159 dynamic）。配合上游 README 的 3 组配对 `(seed, init_state)` = `(142,0), (143,1), (144,2)` 共运行 **1,017 episodes**（注：上游 `docs/remote-evaluation-guide.md` 亦另列 30-seed 示例日程）。
- **`--split train`**：其余 32 个基础任务，共 1,349 条。

---

## 三、是否有额外训练集与训练协议

- **主榜协议（零样本）**：榜单上全部 17 个具身基础模型均直接评测各官方公开的 LIBERO checkpoint（注意：其中 `OpenVLA-OFT+` 使用了 LIBERO-Plus 混合数据，并非 Pro2.0 训练集；且这 8 个 held-out 任务的*原始* demo 仍在各模型原始训练集中，held-out 仅针对 Pro2.0 扰动训练集而言）。
- **可选扰动训练集**：托管于 [`zhouxueyang/LIBERO-Pro2.0-Train`](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro2.0-Train)，覆盖 32 个训练基础任务的 1,349 个实例，包含 **40,470 条存储轨迹**（去重声明副本后为 **37,396 条唯一源轨迹**），由**特权状态预言机（privileged-state oracle）**自动生成（非人类遥操作）。论文 Table 6 用其做扰动迁移微调实验。

---

## 四、相对于原版 LIBERO 改了什么

1. **Manifest + Schema v6 BDDL**：抛弃遗留注册表，全部 BDDL 内嵌 `(:perturbation_config (:schema_version 6) ...)`，由 `task_manifest.json` 严格管控资产与哈希。
2. **运行时非物理/物理干预引擎**：新增 6,215 行 `nonphysical_perturbations.py`（`NonPhysicalPerturbationRuntime`），在每步 `before_simulation_step` 依据步数窗口（默认 `48–72` 步）或抓持触发条件动态注入/恢复场景变化、帧冻结、延迟抖动、脱手掉落及 `D20` 回合中途指令切换。
3. **新增几何与 YCB/PRL 资产**：由 HF `zhouxueyang/LIBERO-Pro2.0-Eval` 的 `assets.zip` 提供替换物体以及 `support_riser`、`barrier_panel`、`occlusion_screen` 等结构资产。
4. **上游触发器边界说明（Issue #7）**：上游 `nonphysical_perturbations.py` 中 `D18`、`D17` 及启用 `require_grasp_for_trigger` 的 `D03` 要求 `previous_action[-1] > 0.0`，而夹爪 `0` 表示保持抓持，可能导致部分保持轨迹未触发。为与论文完全一致，LIBERO-One 保留上游触发逻辑不变，并在每条结果中显式记录 `perturbation_triggered`、`perturbation_trigger_step` 与 `language_history` 供审计。

---

## 五、凸显模型什么能力

- **静动态鲁棒性分化与“名义排名反转”**：直接揭示高名义分（Base > 97%）模型在观测畸变、固定延迟和动态干预下如何剧烈掉分。
- **在线闭环反馈利用（Feedback Utilization）**：区分模型遇到物体瞬移、抓空掉落或遮挡时，是机械播完旧动作块，还是真正利用最新观测重新规划。
- **时序与动作链路耐受性**：`S20`（固定延迟/受限窗口）和 `D12–D15` 极强地区分具备显式时序建模/延迟鲁棒性的策略（如 `LingBot-VA`、`X-VLA`）与常规开环块执行模型。

---

## 六、论文原始汇报的模型成功率与主要结论

### 1. 论文 Table 1 & Table 2 代表性模型成绩（17 策略主榜节选，成功率 %）

| 模型（类型） | Base | **Static Avg (Δ)** | Static Cond/Env/Obs/Exec/Rob/Lang | **Runtime Avg (Δ)** | Runtime Cond/Env/Obs/Exec/Rob/Lang |
|---|---:|---:|---|---:|---|
| **LingBot-VA** (WAM) | **98.5** | 68.7 (−29.7) | 52.2 / 86.1 / 35.7 / **86.7** / **98.3** / **97.1** | **81.8** (−16.7) | **77.3** / 81.5 / 90.5 / **96.8** / 59.3 / **96.7** |
| **MolmoAct2** (VLA) | 97.2 | **71.2** (−26.0) | **63.8** / 85.0 / 65.1 / 0.0 / 85.0 / 94.6 | 76.9 (−20.3) | 58.6 / 74.2 / 90.3 / 90.4 / **79.0** / 94.2 |
| **π₀.₅** (VLA) | 93.3 | 66.7 (−26.6) | 60.7 / 83.9 / 43.3 / 0.8 / 85.0 / 93.3 | 73.8 (−19.5) | 60.5 / 58.1 / 86.6 / 88.9 / 77.5 / 94.2 |
| **Cosmos Policy** (WAM) | 97.5 | 70.8 (−26.7) | 56.9 / **89.3** / **70.8** / 4.2 / 82.5 / 93.3 | 72.2 (−25.3) | 45.6 / **84.7** / 87.9 / 85.6 / 70.6 / 95.8 |
| **FastWAM** (WAM) | 97.8 | 55.9 (−41.8) | 43.8 / 84.7 / 5.2 / 2.8 / 87.5 / 90.3 | 70.1 (−27.6) | 43.6 / 67.1 / 90.7 / 89.9 / 71.4 / 93.2 |
| **X-VLA** (VLA) | 95.0 | 61.2 (−33.8) | 42.1 / 81.7 / 49.3 / 71.7 / 61.7 / 90.8 | 66.0 (−29.0) | 41.7 / 59.7 / **93.6** / 70.1 / 70.1 / 95.0 |
| **OpenVLA-OFT** (VLA) | 97.1 | 58.9 (−38.2) | 44.1 / 82.0 / 46.3 / 0.0 / 66.5 / 94.6 | 64.6 (−32.5) | 42.8 / 63.1 / 80.4 / 85.3 / 57.6 / 95.4 |
| **GR00T N1.7** (VLA) | 90.4 | 60.0 (−30.4) | 46.6 / 79.2 / 48.5 / 0.0 / 77.9 / 88.8 | 63.9 (−26.6) | 41.7 / 66.0 / 77.9 / 82.4 / 60.3 / 89.6 |
| **OpenVLA-OFT+** (Plus 数据) | 92.1 | 59.2 (−32.9) | 47.2 / 78.5 / 45.0 / 0.0 / 73.8 / 90.0 | 63.8 (−28.3) | 41.3 / 56.9 / 79.8 / 84.2 / 64.0 / 93.8 |
| **π₀** (VLA) | 63.8 | 38.6 (−25.1) | 25.0 / 53.8 / 60.0 / 5.0 / 19.2 / 46.3 | 35.3 (−28.4) | 24.9 / 56.9 / 52.7 / 30.8 / 7.2 / 61.3 |

> 注：论文 Table 1 / Table 2 的 `Avg` 为全部有效 suite–扰动项上的平均成功率（并非 6 个类别列的等权算术平均，因各维度所含扰动种类数不等）。

### 2. 论文核心结论

1. **普遍存在巨大鲁棒性落差与排名反转**：静态扰动使 17 个策略平均下降 25.1–41.8 pp，运行时扰动下降 16.7–32.5 pp。例如 FastWAM 名义分（97.8%）高于 π₀.₅（93.3%），但静态（55.9% vs 66.7%）与运行时（70.1% vs 73.8%）均被反超。
2. **静态执行延迟（`S20`）呈极端两极分化**：17 个模型中有 15 个在静态 `Execution` 维落在 `0.0%–5.0%`，仅 `LingBot-VA`（86.7%）与 `X-VLA`（71.7%）保持可用。
3. **鲁棒性高度不可组合（Table 5）**：即便 5 个主流模型在单项扰动 `S09 / S13 / D13 / S22` 上均达 70%–99%，一旦组合成 `S09+S13`、`S09+D13` 或三项叠加，成功率全部集体塌陷至 **9.2%–12.9%**。
4. **扰动数据微调可跨任务迁移（Table 6）**：在 32 个训练任务上用 Pro2.0 扰动轨迹微调 π₀.₅，在 8 个 held-out 任务上的平均成功率可从 **47.9%** 提升至 **70.1%**（+22.2 pp，其中路径障碍提升 +76.5 pp）。

---

## 七、在 LIBERO-One 中的改动记录与运行

**从原始仓库到 LIBERO-One 的改动：**

- **`[修复上游 Bug]` 走 manifest 驱动并支持 `--split`**：跳过继承自 PRO 的 42 个遗留注册 suite（仅覆盖 464 项的死代码），直接以 `assets/task_manifest.json`（1,688 项：40 base + 863 static + 785 dynamic）驱动评测，并通过 `assets/benchmark_split_v1.json` 支持 `--split {all,train,test}`；manifest 指向缺失 BDDL 时显式抛出 `FileNotFoundError` 而非静默回退。
- **`[修复上游 Bug]` 沉降后启动扰动时钟、配对种子与挂起 D03**：严格对齐上游 `libero_remote/environment/libero.py:107-120`，在 10 步沉降期间挂起常驻 D03 障碍物触发器，通过 `--pro2-seeds` 对 `env.seed(seed)` 与 `set_perturbation_seed(seed)` 施加配对种子（如 `--split test --pro2-seeds 142 143 144` 即对应官方 1,017 ep 的 `(142, 0)`、`(143, 1)`、`(144, 2)`），并调用 `begin_perturbation_rollout()`，保证策略第 1 步开始时 `_perturbation_step = 0` 且动态资产按沉降后位姿布置。
- **`[修复上游 Bug]` + `[统一规范]` S21/D20 实时语言与 6 维分档汇总**：非语言类 case 沿用文件名派生的标准训练指令；`S21` 在 reset 后读取改写后的 `env.language_instruction`，`D20` 通过 `worker.py` 在取观测的同一时刻调用 `current_task_description()` 将回合中切换的指令实时同步给策略，并记录 `language_history`、`perturbation_triggered` 与 `perturbation_trigger_step`；汇总脚本按论文 Table 1/2 将全部 42 个扰动码精确映射至 6 大维度并分档输出 Static 与 Runtime。
- **`[打包与兼容]` 资产解压与硬编码路径修正**（`scripts/download_hf_data.sh`、`scripts/fix_pro2_asset_paths.py --apply`）：安全解压 HF `zhouxueyang/LIBERO-Pro2.0-Eval` 的 `assets.zip`（避免双层 `assets/assets/`），保留 Git 锁定的 `task_manifest.json` 与 BDDL 并校验全部 1,688 项 SHA-256，重写 XML 中硬编码的 `libero/libero/assets/perturbation_assets/` 路径。
- **上游说明**：issue **#4** 涉及论文 Table 6 的训练背景说明；issue **#7** 报告 `nonphysical_perturbations.py` 中 `D18`、`D17` 及启用 `require_grasp_for_trigger` 的 `D03` 要求 `previous_action[-1] > 0.0`，而 `models.py:144` 将夹爪 `0` 定义为保持，导致保持抓持轨迹可能漏触发。为保持与论文一致，LIBERO-One 刻意不改上游触发逻辑，并在每条回合记录中保存触发状态字段。

```bash
# held-out split + 3 组配对种子（339 × 3 = 1,017 episodes）
python -u simulation/run.py --env libero_bench --bench libero_pro2 --split test \
  --pro2-seeds 142 143 144 --output-dir runs/libero_pro2_test \
  --model-port 6104 --workers-per-node 16

# 或全量 40 任务单种子（1,688 episodes）
python -u simulation/run.py --env libero_bench --bench libero_pro2 --split all \
  --output-dir runs/libero_pro2_all --model-port 6104 --workers-per-node 16
```
