# LIBERO-MAX（`libero_max`）

| 项目 | 说明 |
|---|---|
| **别名** | `libero_max` |
| **论文** | *LIBERO-MAX: Do Robot Policies Adapt When the World Changes?*（NeurIPS 2026 Workshop on Robot Learning with World Models — Oral，[arXiv:2609.36518](https://arxiv.org/abs/2609.36518)） |
| **上游仓库** | `liberomax/LIBERO-MAX`（锁定提交 `90536fe4`，规范 `BENCHMARK_SPEC.md` v3.0.0） |
| **核心定位** | **严格配对双臂（Base vs Dynamic）**的执行中途在线事件适应基准，隔离“变化本身”的因果退化 |
| **默认规模** | Full：**8,000 对**（= 16,000 rollout）；Lite：**800 对**（= 1,600 rollout） |
| **训练集** | **无**（纯评测 overlay，直接零样本评估公开 LIBERO checkpoint） |
| **核心指标** | Base SR、Dynamic SR、配对差 `Δ = Dynamic − Base`（pp）、2×2 配对结果表、条件退化率、95% CI 与精确 McNemar 检验 |

---

## 一、测的是什么

**LIBERO-MAX** 针对现有静态鲁棒性基准（如 LIBERO-Plus / LIBERO-PRO）只在回合开始前改变环境的局限，直接检验机器人策略在**任务执行已经启动并进入抓取接近阶段后**，面对世界突然发生受控变化时是否能真正适应。

其最核心的方法学设计是**严格配对的双臂因果对照**：每个评测 case 跑两条 arm——控制臂（`Base`）与干预臂（`Dynamic`）。两臂共享完全相同的任务、指令、初始状态与策略种子；干预臂在触发时刻前**精确重放控制臂已执行的完整动作前缀**，然后注入单个冻结的在线事件，再把控制权交回策略。由此，两臂的成败之差可严格归因于“中途变化事件本身”，而非初始状态偶然性或原本就会失败的任务。

---

## 二、任务规模与 Episode 构成

LIBERO-MAX 不重新造 BDDL，而是以 overlay 形式架设在 **LIBERO-Plus（5,600 对）+ LIBERO-PRO（2,400 对）** 底座之上，提供 Full 与 Lite 两套固定 manifest：

| 轨道 | 配对数 | 总 rollout | Plus / PRO 构成 | 说明 |
|---|---:|---:|---|---|
| **Max（完整版）** | **8,000 对** | **16,000** | Plus 5,600（7 类 × 800）+ PRO 2,400（10 类 × 240） | 跨 4 套件：`object` 2,448 / `10` 2,028 / `spatial` 1,868 / `goal` 1,656 |
| **Lite（快速版）** | **800 对** | **1,600** | Plus 560 + PRO 240（8 种事件各 100 对） | 盲抽固定子集；相对 Max 偏差 ≤ 2.4 pp，保留 101/105 两两排序 |

### 4 大事件家族与 8 种在线事件（Full 版每种精确 1,000 对 = 700 Plus + 300 PRO）

| 报告家族 | 事件类型 | 对数 | 冻结干预内容与预期响应 |
|---|---|---:|---|
| **Geometry**（几何变化） | `target_relocation` | 1,000 | 接近目标后将其移动至支撑面另一有效位置（需重规划） |
| **Geometry**（几何变化） | `receptacle_relocation` | 1,000 | 移动目标容器/放置目的地同时保持任务可行（需重规划） |
| **Observation**（观测变化） | `camera_shift` | 1,000 | 偏移相机位置、偏航角与 FOV（需视觉校正/继续） |
| **Observation**（观测变化） | `sensor_noise_onset` | 1,000 | 叠加逐帧重采样高斯噪声（std 24/36）与跳动黑块遮挡（8%/16%） |
| **Appearance & clutter** | `illumination_switch` | 1,000 | 缩放环境光强并施加确定性观测亮度缩放（应继续执行） |
| **Appearance & clutter** | `visual_theme_switch` | 1,000 | 置换与缩放场景 geom/material RGB 颜色通道（应继续执行） |
| **Appearance & clutter** | `distractor_burst` | 1,000 | 在活动支撑面上瞬移投放 5 个无关干扰物体（应继续执行） |
| **Path constraint**（路径约束） | `obstacle_insertion` | 1,000 | 在末端与目标连线路径上插入障碍物（需避障重规划） |

- 全部 8,000 对均在 `pre_grasp_proximity`（`on_proximity`，中段窗口）触发，统一锁定 `policy_seed = 195`，`max_steps = 220/280/300/520`，`warmup_steps = 10`。

---

## 三、是否有额外训练集与训练协议

- **无额外训练集**：论文明确声明“No checkpoint is retrained”，所有模型均直接使用各官方公开的 LIBERO checkpoint，且主表遵循各策略原生的动作块长度 `H` 与执行频率 `Q`（论文 Table 9）。
- **底座数据依赖**：需同时具备 `LIBERO-Plus`（`4976dc30`）与 `LIBERO-PRO` 的 `codex/pr1-bddl-robustness` 分支（`2b910b5b`，master 分支会忽略 `:perturbation_config`）。

---

## 四、相对于原版 LIBERO 改了什么

1. **运行时 MuJoCo 干预后端（`libero_backend.py`）**：
   - 支持动态改写 `cam_pos/cam_quat/cam_fovy`、物体 `qpos[:3]` / fixture `body_pos`、光照参数与观测亮度、通道置换着色、逐帧高斯噪声+黑块遮挡；
   - `obstacle_insertion` 与 `distractor_burst` 在 reset 时将新增刚体停放于工作空间外（如 `(-2, 0, -5)`），触发时瞬移入场。
2. **双臂前缀重放与防作弊审计（`CosmosInterventionEnv`）**：强制校验两臂初始状态 SHA-256 与事件前真实执行动作前缀完全一致；禁止双臂异步与早停；保留未触及触发器（`trigger_unreached`）的样本在全分母中。
3. **成对统计指标体系**：不单报成功均值，而是分解 2×2 配对列联表 `(1,1) 保持成功 / (0,1) 变化后意外成功 / (1,0) 事件诱发退化 / (0,0) 双臂失败`，计算条件退化率 `count(1,0) / [count(1,1) + count(1,0)]`、配对差 95% 置信区间及双侧精确 McNemar 检验。

---

## 五、凸显模型什么能力

- **执行中途重规划（Mid-execution Replanning）**：目标或容器被中途挪动后，检验策略是死板抓空气还是能中断旧计划、重新定位抓取。
- **动态观测突变耐受性**：在任务中途突然发生视角偏移或强传感器噪点/遮挡时，检验视觉表征与腕部相机接管能力。
- **分离“静态能力”与“在线适应力”**：通过 2×2 配对差与条件退化率，避免把“原本静态就做不好”和“遇变化崩塌”混为一谈。

---

## 六、论文原始汇报的模型成功率与主要结论

### 1. 论文 Table 2 主榜（8,000 配对，14 个策略；README 另增第 15 个 StableVLA）

| 家族 | 模型 | Base SR (%) | Dynamic SR (%) | **配对差 Δ (pp)** | Obs. Δ | Geom. Δ | App.+Clutter Δ | Path Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| VLA | **MolmoAct2** | **80.3** | **66.9** | −13.4 | −19.3 | −26.6 | −4.6 | **−1.8** |
| VLA | **π₀.₅** (`H=50, Q=5`) | 79.7 | 65.7 | −13.9 | −23.1 | −24.2 | −4.2 | −4.2 |
| VLA | **DM0.5** | 79.8 | 62.1 | −17.7 | −29.0 | −31.3 | −5.2 | −5.7 |
| WAM | **Cosmos-Policy** | 77.4 | 59.3 | −18.2 | −25.2 | −35.8 | −6.3 | −4.6 |
| WAM | **HiMem-WAM** | 73.0 | 57.7 | −15.3 | **−13.3** | −39.8 | −4.3 | −3.3 |
| VLA+WAM | **VLA-JEPA** | 73.5 | 54.3 | −19.2 | −30.3 | −33.7 | −7.3 | −4.0 |
| VLA | **Xiaomi-Robotics-0** | 70.3 | 52.0 | −18.3 | −25.2 | −37.7 | −5.7 | −3.9 |
| VLA | **StableVLA**（README 新增） | 68.3 | 50.1 | −18.2 | — | — | — | — |
| VLA | **GR00T N1.7** | 69.3 | 50.0 | −19.3 | −24.6 | −45.0 | −2.2 | −8.3 |
| VLA | **OpenVLA-OFT** | 64.3 | 43.2 | −21.1 | −32.0 | −33.6 | −10.3 | −6.8 |
| WAM | **DiT4DiT** | 65.1 | 39.4 | −25.7 | −49.7 | −26.6 | −16.2 | −4.5 |
| VLA | **X-VLA** | 62.6 | 37.7 | −24.9 | −43.0 | −52.4 | **−1.2** | −5.1 |
| WAM | **Light-WAM** | 54.8 | 37.3 | −17.5 | −21.7 | −39.9 | −5.0 | −2.0 |
| WAM | **Fast-WAM** (`H=32, Q=16`) | 42.0 | 24.0 | −18.0 | −35.6 | −27.5 | −3.9 | −6.1 |
| VLA | **SmolVLA** | 26.1 | 15.0 | **−11.0** | −16.6 | **−21.2** | −3.3 | −2.7 |

### 2. 论文核心结论

1. **所有策略在在线变化后均出现统计显著退化**：全部 15 个策略的配对降幅落在 **11.0–25.7 pp**（95% bootstrap CI 严格 < 0），控制臂成功样本中有 **20.8%–56.1%** 在干预臂转为失败。
2. **几何移动与观测突变杀伤力远超外观变化**：跨策略中位数降幅中，`target_relocation` 最致命（**−40.7 pp**），其次为 `camera_shift`（−28.1 pp）、`sensor_noise_onset`（−26.4 pp）与 `receptacle_relocation`（−25.1 pp）；而 `illumination_switch`（−0.9 pp）与 `visual_theme_switch`（−2.4 pp）影响极小。
3. **调高频重规划并非银弹**：仅提高策略查询频率（800 对 × 18 种配置消融）仍遗留 **11.1–23.0 pp** 缺口；不过面向特定退化的轻量干预（如在传感器噪声上引入质量门控图像复原，Table 4）可在不重训策略的情况下为 X-VLA 挽回 **+7.0 pp**。
4. **轨迹历史影响视角变化恢复（Table 3）**：在 1,000 对相机变化对照中，中途改视角（Mid-task）的成功率普遍高于开局即改视角（Reset），如 X-VLA `12.4% vs 1.3%`、π₀.₅ `55.3% vs 51.3%`，说明已执行的接近轨迹历史有助于策略维持定位。

---

## 七、在 LIBERO-One 中的改动记录与运行

**从原始仓库到 LIBERO-One 的改动：**

- **`[修复上游 Bug]` 锁定 PRO 底座分支提交**（`scripts/setup_libero_max.sh`）：将 `origin/codex/pr1-bddl-robustness` 分支提交 `2b910b5b` 检出到 `worktrees/libero-pro-max` 并同步打上 PyTorch 2.6 `torch.load` 补丁；上游 PRO `master` 会忽略 `:perturbation_config` 而静默加载未扰动场景。
- **`[统一规范]` 默认剥离继承自 Plus 的指令后缀**：默认 `--instruction strip` 对非语言类 Plus 样本剥离扰动后缀（对应 Plus issue **#65**；保留 Plus 的 800 条 Language Instructions 与全部 PRO manifest 文本），同时提供 `--instruction raw` 供与上游原始提示词对照。
- **`[修复上游 Bug]` 透传 `warmup_steps`、完整块重放与双臂配对一致性**：将 `warmup_steps=self._num_steps_wait`（含 `0`）透传至 `CosmosInterventionEnv`（`cosmos_integration.py:74`）；在干预臂重放控制臂的完整承诺动作块；分别从两臂真实 `executed_actions` 与初态独立计算 64 位 SHA-256（`init_state_match`、`action_prefix_match`）；支持逐查询 `noise_seed` 与有状态策略 `snapshot_state()` / `restore_state()` 精确恢复；禁用双臂异步与早停；汇总使用 `tools/max_summary.py` 输出 Wilson 95% CI、精确双侧 McNemar 检验及触发/事件后查询覆盖率。
- **上游说明**：`object_shape` 修改编译期 `mesh_scale` 但未重算 MuJoCo 顶点（属上游无操作特性，未改动）；`sensor_noise_onset` 逐帧重采样叠加高斯噪声（`noise_std` 24/36）与跳动黑块遮挡（`occlusion_fraction` 0.08/0.16）；`distractor_burst` 在 reset 时将新增物体停放于 `(-2, 0, -5)` 并在触发时瞬移入场；仓库 README 后续在 issue **#1** 中新增第 15 个策略 `StableVLA`。

```bash
# Plus 与 PRO 底座需通过 run_max_group.sh 分组运行，再将两个结果目录一起传给 max_summary.py
MANIFEST=repos/LIBERO-MAX/benchmark/lite/libero_max_lite.json   # 全量改用 max8000/libero_max_8000.json

bash tools/run_max_group.sh plus \
  python -u simulation/run.py --env libero_max --source-group plus \
  --manifest "$MANIFEST" --output-dir runs/libero_max_lite_plus \
  --model-port 6105 --workers-per-node 16

bash tools/run_max_group.sh pro \
  python -u simulation/run.py --env libero_max --source-group pro \
  --manifest "$MANIFEST" --output-dir runs/libero_max_lite_pro \
  --model-port 6105 --workers-per-node 16

python -u tools/max_summary.py \
  runs/libero_max_lite_plus runs/libero_max_lite_pro \
  --manifest "$MANIFEST" --strict
```
