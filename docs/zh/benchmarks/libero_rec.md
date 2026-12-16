# LIBERO-RECOVER（`libero_rec`）

| 项目 | 说明 |
|---|---|
| **别名** | `libero_rec` |
| **论文** | *LIBERO-RECOVER: Beyond Task Success Towards Failure Recovery in Robotic Manipulation Models*（[arXiv:2609.05178](https://arxiv.org/abs/2609.05178)） |
| **上游仓库** | `liulin815/LIBERO-Recovery`（锁定提交 `832d54df`） |
| **核心定位** | **真实策略执行失败快照重启**的分级（L1–L4）自主失败恢复评测基准 |
| **默认规模** | 完整 ModelScope 发布包 **4,803 场景 × 10 trial（5 闭合 + 5 张开夹爪）= 48,030 episodes**（另有 880 精选子集；论文版为 2,178 场景） |
| **训练集** | 主协议零样本；另提供**可选**人类 SpaceMouse 恢复演示（3,184 条轨迹 / 625,731 帧，ModelScope `ataier/LIBERO_Recovery_Expert`） |
| **核心指标** | **RSR**（恢复成功率 ↑，按 L1–L4 分层）、**RD**（失败后相对退化 ↓）、**RC**（恢复一致性 ↑） |

---

## 一、测的是什么

**LIBERO-RECOVER** 填补了一个长期空白：**机器人一旦在执行中途抓偏、滑落、撞歪物体或制造了桌面混乱，还能不能自己救回来？**

与从干净初始状态起跑的所有标准基准不同，LIBERO-RECOVER 直接从策略在原版 LIBERO 上的**真实失败 rollout 中截取可回放的 MuJoCo 物理状态快照**作为评测起点，并按恢复所需的最小认知与干预深度定义了 **L1–L4 四级恢复分类体系**：

- **L1 — Action Retry（动作重试）**：物体与构型基本未变，只需重新执行原动作（闭环重抓）；
- **L2 — Action Adaptation（动作调整）**：物体发生有限偏移但仍可操作，需依据当前观测调整接近轨迹；
- **L3 — Object State Recovery（物体状态恢复）**：目标物体翻倒、掉落或移出正常操作区，需先纠正物体姿态/位置再完成任务；
- **L4 — Environmental Recovery（环境障碍恢复）**：无关物体被扰动并压住或挡住目标，需先搬开环境障碍再执行主任务。

---

## 二、任务规模与 Episode 构成（注意三个公开口径的区别）

LIBERO-RECOVER 存在**三个不同规模的数据集合**，引用或对比时务必区分：

1. **完整发布库 `LIBERO_Recovery_FailureScenes`（LIBERO-One 默认评测面，ModelScope `ataier/LIBERO_Recovery_FailureScenes`）**：共 **4,803 个场景** = **4,338 个真实策略失败快照** + **465 个合成注入 L4 场景**（`l4i_step_*`，另含 9 个自然 L4）。每场景运行 **10 trials**（5 次闭合夹爪 + 5 次张开夹爪），共 **48,030 episodes**（`max_steps = 520`）：

| 套件 | L1 | L2 | L3 | L4 | 场景总数 | 默认 episodes (×10) |
|---|---:|---:|---:|---:|---:|---:|
| `libero_spatial` | 3 | 129 | 120 | 17 | **269** | 2,690 |
| `libero_object` | 147 | 794 | 34 | 164 | **1,139** | 11,390 |
| `libero_goal` | 11 | 354 | 148 | 49 | **562** | 5,620 |
| `libero_10` | 11 | 473 | 194 | 48 | **726** | 7,260 |
| `libero_90` | 120 | 871 | 920 | 196 | **2,107** | 21,070 |
| **合计** | **292** | **2,621** | **1,416** | **474** | **4,803** | **48,030** |

2. **快速子集 `LIBERO_Recovery_Assets`（上游 launcher 默认）**：880 个精选场景（`spatial 168 / goal 91 / object 77 / 10 207 / 90 337`；注意上游 issue #6 指出该子集缺少 L1–L4 标注）。
3. **论文实验版（`arXiv:2609.05178`）**：覆盖 4 个基础套件 130 个子任务（`Spatial / Object / Goal / LIBERO-100`）的 **2,178 个自然失败场景**（论文主表即基于此版）。

---

## 三、是否有额外训练集与训练协议

- **主协议（零样本恢复）**：论文明确说明标准 LIBERO-RECOVER 评测只需要在原版 LIBERO 演示上训练好的模型，无需恢复数据。
- **重要权重口径警示（论文 Table 6）**：论文 Table 1 评测的 6 个模型（`π₀`、`π₀-Fast`、`GR00T-N1.5`、`OpenVLA-OFT`、`Wan2-Policy`、`Cosmos-Predict2-Policy`）**均是作者在 StarVLA 统一代码库中以 `Qwen3-VL-4B-Instruct` / `Qwen2.5-VL-3B-Instruct` 为主干、用同一批 6,193 条原始 LIBERO 演示（含 `libero_90`）重新训练的版本**，与 openpi 等官方原版权重不同，不可直接混比。
- **可选人类恢复训练集**：ModelScope `ataier/LIBERO_Recovery_Expert` 提供 **3,184 条 SpaceMouse 人类遥操作恢复轨迹**（625,731 帧 @ 20 Hz，覆盖 413 个失败场景），另附 `LIBERO_10_LL` 失败前历史轨迹，用于论文 Table 2 的 `Combined` 混合微调实验。

---

## 四、相对于原版 LIBERO 改了什么

1. **快照状态还原协议（`<stem>.bddl` + `<stem>_sim_state.npy`）**：绕过标准 `.pruned_init`，直接将 MuJoCo `flat_state` 还原到失败瞬间，重锚定 OSC 控制器末端目标至当前机械臂位姿（`reset_controller_goal_to_current`），并跳过常规 `wait` 步（`NUM_STEPS_WAIT = 0`）。
2. **双夹爪开合起点 + ±2 cm 自由物体随机扰动**：每次 rollout 对自由刚体施加均匀随机 ±2 cm 的 xy 平面扰动（测试泛化而非背诵快照）；每场景 10 次 trial 中 **5 次闭合夹爪起跑、5 次张开夹爪起跑**（以 20 步纯夹爪驱动到位；对惯于张开夹爪开局的 LIBERO 策略而言，闭合夹爪起跑本身即强 OOD 挑战）。
3. **上游数据与加载 Bug（LIBERO-One 已全面修复）**：
   - 完整 4,803 原始场景包中存在 **1,167 个重复 `:objects` 声明**、**108 个缺失 `:regions`** 和 **975 个 `libero_object` 错误 `:target` 引用**，LIBERO-One 提供三套修复脚本生成干净的 `scenes_fixed/`；
   - 修复上游恢复关节状态未跳过 `flat_state[0]`（仿真时间戳）导致越位 1 格的 bug（`adr + 1`），并加入 12 次摆放碰撞重试与数据集完整性校验。

---

## 五、凸显模型什么能力

- **真正的闭环纠错与状态感知**：标准演示全是“一帆风顺的专家轨迹”，模型从未见过自己犯错后的画面；从失败快照起跑直接暴露模仿学习中的**分布外累积误差（Compounding Error）死穴**。
- **多层级推理深度分化（L1/L2 vs L3/L4）**：能重抓（L1）不代表能把倒下的物体扶正（L3）或先移开压在上面的干扰物（L4）。
- **动作块长度与时序上下文敏感度**：高频短动作块与失败前历史上下文在恢复任务中的优势被显著放大。

---

## 六、论文原始汇报的模型成功率与主要结论

### 1. 论文 Table 1：6 个 StarVLA 统一重训基线的分级恢复成功率 RSR（%，2,178 场景）

| 模型（VLA / WAM） | Spatial (L1/L2/L3/L4) | Object (L1/L2/L3/L4) | Goal (L1/L2/L3/L4) | LIBERO-100 (L1/L2/L3/L4) |
|---|---|---|---|---|
| **OpenVLA-OFT** (VLA) | **40.8** / 12.1 / 12.8 / 8.6 | **56.4 / 41.9** / 25.1 / 7.9 | **56.9** / 30.8 / **8.9 / 3.9** | **39.4 / 20.6** / 10.1 / 0.0 |
| **π₀** (VLA) | **40.8** / 11.2 / 13.7 / 6.0 | **56.4 / 41.9** / 24.6 / 8.4 | 50.6 / 21.9 / 5.9 / 2.7 | **39.4 / 20.6** / 10.1 / 0.0 |
| **π₀-Fast** (VLA) | 29.3 / 13.1 / 6.9 / 3.2 | 49.2 / 41.7 / **35.2 / 12.2** | **56.9** / 25.8 / 5.6 / 0.0 | 24.5 / 10.8 / 16.2 / 0.0 |
| **GR00T-N1.5** (VLA) | 7.4 / **13.2** / 7.3 / 3.4 | 47.9 / 26.8 / 30.6 / 1.8 | 51.9 / **41.8** / 5.8 / 0.0 | 14.3 / **20.6 / 17.6** / 0.0 |
| **Wan2-Policy** (WAM) | 16.7 / 3.6 / 11.8 / **12.4** | 9.3 / 33.1 / 20.1 / 0.0 | 34.4 / 20.8 / 4.2 / 2.9 | 10.7 / 7.6 / 13.9 / 0.0 |
| **Cosmos-Predict2** (WAM) | 7.4 / 4.4 / **14.2** / 0.0 | 10.8 / 24.5 / 8.5 / 0.0 | 30.7 / 19.4 / 5.7 / 0.0 | 11.9 / 10.9 / 11.2 / 0.0 |

### 2. 论文 Table 2 & Table 3：混合恢复微调（`+Combined`）与初始帧时间提示（`+temporal`）增益（RSR）

| 模型与配置 | Spatial | Object | Goal | LIBERO-100 |
|---|---:|---:|---:|---:|
| GR00T-N1.5 (base) | 0.057 | 0.260 | 0.263 | 0.133 |
| GR00T-N1.5 (`+Combined`) | **0.116** | 0.262 | 0.264 | **0.206** |
| GR00T-N1.5 (`+temporal`) | 0.066 | 0.260 | 0.264 | 0.166 |
| OpenVLA-OFT (base) | 0.156 | 0.326 | 0.246 | 0.193\* |
| OpenVLA-OFT (`+Combined`) | 0.178 | **0.333** | 0.270 | 0.236 |
| OpenVLA-OFT (`+temporal`) | **0.193** | **0.333** | **0.300** | **0.247** |

> \* 注：`arXiv:2609.05178` Table 2/3 中 OpenVLA-OFT base 在 LIBERO-100 为 `0.193`（仓库主页 `index.html` 表格记为 `0.103`）。

### 3. 论文核心结论

1. **标准高成功率完全不等于恢复能力**：所有 6 个模型从真实失败状态重启时均暴跌 **50% 以上**，且发生跨模型排名反转（例如 Wan2-Policy 在标准 LIBERO-100 领先 GR00T-N1.5 +14.4%，但在失败恢复上反而落后 −5.0%）。
2. **L2 → L3 存在能力断崖，L4 长程全线归零**：模型对局部重试（L1，最高 56.9%）尚有一定能力，但在需要纠正物体状态（L3）与清理环境障碍（L4）时急剧恶化；在 `LIBERO-100` 的 L4 上全部 6 个模型恢复率均为 **0.0%**。
3. **WAM 恢复更一致、短动作块更利恢复**：世界动作模型（Cosmos-Predict2 RC=0.884、Wan2 RC=0.870）的跨失败状态稳定性高于常规 VLA（0.749–0.798）；将动作块从 4 增大到 32 会使所有套件的恢复率单调下降。
4. **恢复数据混训与时间上下文均有效**：加入 3,184 条人类恢复演示混训或仅在输入中补给初始帧时间上下文，均可稳定提升跨套件 RSR（且几乎不损伤原版 LIBERO 成功率）。

---

## 七、在 LIBERO-One 中的改动记录与运行

**从原始仓库到 LIBERO-One 的改动：**

- **`[修复上游 Bug]` 失败场景 BDDL 修复补丁**（面向 4,803 场景发布包）：
  - `scripts/fix_recover_bddl.py`：归一化 4,803 个原始场景中 1,167 个存在重复 `:objects` 声明而丢物体的 BDDL。
  - `scripts/fix_recover_regions.py`：基于括号配平解析为 108 个缺失 `:regions` 定义的场景补全区域声明。
  - `scripts/fix_recover_targets.py`：修复 975 个 `libero_object` 场景中错误的 `(:target)` 引用（含多层 `main_table -> floor` 与 `:init`/`:goal` 区域引用）。
- **`[修复上游 Bug]` 快照恢复偏移量、有效性校验与沉降后观测**（背景：上游 issue **#2**）：修正上游恢复关节状态时未跳过 MuJoCo `flat_state[0]`（`time`）的越位 bug（`adr + 1`），校验状态长度与有限性，并返回沉降后的真实观测。
- **`[修复上游 Bug]` 确定性 RNG、数据集完整性校验与摆放重试**：以无碰撞的 SHA-256 `SeedSequence`（绑定 `(seed, scene_id, trial_idx)`）施加 ±2 cm 自由物体扰动并记录 `applied_obj_noise`；场景目录不完整时默认拒绝运行（显式传 `--allow-partial` 方可跑子集）；为 `self._env.reset()` 增加 12 次 `RandomizationError` 重试，极少数仍因几何冲突失败的场景计入 crash 并从准确率分母中剔除。
- **`[统一规范]` 官方 `max_steps`、沉降协议与训练指令对齐**：设置 `max_steps = 520`（`eval_libero_custom_scene.py:40`）、`NUM_STEPS_WAIT = 0`、OSC 末端目标重锚定与 20 步物理夹爪驱动（每场景 5 闭合 + 5 张开，`eval_libero_custom_scene.sh`）。策略指令取自 `annotation["task"]`，与原版 LIBERO 文件名训练指令一致；`tools/summarize.py` 输出按 suite、L1–L4 难度（上游 issue **#6** 涉及 880 子集分级说明）与夹爪开合状态分层的 **RSR**（论文另定义的 `RD` / `RC` 需基于阶段对比或按任务标准差离线计算）。

```bash
python -u simulation/run.py --env libero_recover \
  --scenes-root /path/to/recover_scenes \
  --output-dir runs/libero_rec --model-port 6111 --workers-per-node 16
```
