# LIBERO（`libero_orig`）

| 项目 | 说明 |
|---|---|
| **别名** | `libero_orig` |
| **论文** | *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning*（NeurIPS 2023 Datasets & Benchmarks，[arXiv:2306.03310](https://arxiv.org/abs/2306.03310)） |
| **上游仓库** | `Lifelong-Robot-Learning/LIBERO`（锁定提交 `8f1084e3`） |
| **核心定位** | 原版多任务桌面操作与终身学习基准；当前 VLA / WAM 社区最常用的基础能力校准集 |
| **默认规模** | 4 个标准套件 × 10 任务 × 50 trial = **2,000 episodes**（另有 `libero_90` 90 任务） |
| **训练集** | 自带官方 130 任务高质量人类遥操作演示（`yifengzhu-hf/LIBERO-datasets`） |
| **核心指标** | 原论文：FWT ↑ / NBT ↓ / AUC ↑；VLA 社区：4-suite 任务成功率 SR ↑ |

---

## 一、测的是什么

**LIBERO** 最初为研究**机器人终身决策学习（Lifelong Learning in Decision-Making, LLDM）**而设计，聚焦策略在连续学习任务流时如何迁移两类知识：

- **声明式知识（Declarative Knowledge）**：物体概念、外观属性与空间关系；
- **程序式知识（Procedural Knowledge）**：抓取、放置、开关抽屉、拧开炉灶等运动与操作技能。

在 2024 年后的 VLA（Vision-Language-Action）与 WAM（World-Action Model）浪潮中，社区普遍将其四个核心评测套件用作**标准多任务指令操作能力基线**，用来验证模型在熟悉视觉布局、标准指令和干净初始条件下的基础操作精度。

---

## 二、任务规模与 Episode 构成

原版 LIBERO 共包含 **130 个语言条件操作任务**，分布在 5 个注册套件中（`libero_100` 拆分为 `libero_90` 与 `libero_10`）：

| 套件 | 任务数 | 分布偏移 / 设计重点 | VLA 默认 trial | 默认 episode | `max_steps` |
|---|---:|---|---:|---:|---:|
| `libero_spatial` | 10 | 相同物体集合，改变空间布局与目标关系 | 50 | 500 | 220 |
| `libero_object` | 10 | 相同布局模板，切换不同待抓取物体类别 | 50 | 500 | 280 |
| `libero_goal` | 10 | 相同厨房场景与物体，切换不同任务目标 | 50 | 500 | 300 |
| `libero_10`（LIBERO-Long） | 10 | 多步骤长程组合任务，融合声明式与程序式迁移 | 50 | 500 | 520 |
| **默认评测面合计** | **40** | **4-suite 标准零样本 / 多任务评测面** | **50** | **2,000** | — |
| `libero_90`（可选） | 90 | 原论文预训练 / 终身课程套件（覆盖厨房、客厅、书房多场景） | 50 | 4,500 | 520 |

- 原版终身学习脚本默认每任务评 20 个 episode、`max_steps = 600`、5 步全零沉降；
- VLA 社区（OpenVLA / openpi 等）通用评测面为上述 4 个套件共 **40 任务 × 50 个预生成 `.pruned_init` 初始状态 = 2,000 episodes**，沉降 10 步，步数上限按各套件最长训练演示留余量设为 `220 / 280 / 300 / 520`。

---

## 三、是否有额外训练集与训练协议

**LIBERO 本身即全部 11 个基准的共同训练数据底座**：

- **官方数据集**：托管于 HuggingFace [`yifengzhu-hf/LIBERO-datasets`](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets)（CC BY 4.0），包含 130 个任务的 130 份人类遥操作 HDF5 演示（社区常用 4-suite 约 1,693–2,000 条清洗轨迹，或 `lerobot/libero` / `physical-intelligence/libero` 重打包版本）。
- **社区两种常见训练范围**：
  1. **分套件单独微调**（如原版 OpenVLA、OpenVLA-OFT 按 4 个 suite 分别发布 4 个 checkpoint）；
  2. **4-suite 联合微调**（如 `pi0_libero`、`pi05_libero`、`OpenVLA-OFT_m`、`FastWAM` 等单一权重通测 4 个 suite）。
- 其余 10 个衍生基准的主协议均要求直接使用在此原始数据上训练的 checkpoint 进行零样本评测。

---

## 四、相对于原版 LIBERO 改了什么（基准参考规范）

作为所有衍生基准的参照基座，原版 LIBERO 的核心仿真与评测机制如下：

- **仿真与控制**：`robosuite 1.4.0` + `MuJoCo`，Franka Emika Panda 7-DoF 机械臂，`OSC_POSE` 20 Hz 7 维增量动作 `[dx, dy, dz, rx, ry, rz, gripper]`（夹爪 `-1` 张开、`+1` 闭合）。
- **观测**：双目 RGB（`agentview` 第三人称 + `robot0_eye_in_hand` 腕部相机，MuJoCo 原始渲染原点在左下角）与 9 项本体感觉状态（末端位置、四元数、关节角与夹爪状态）。
- **语言与任务定义**：场景对象、初始区域与成功条件由 BDDL 文件定义；评测时喂给策略的指令来自 `grab_language_from_filename()`（去场景前缀、下划线换空格），注意这与 BDDL 正文内 `(:language ...)` 措辞并不完全相同。
- **成功判定**：稀疏二值指标，任务任意步满足 BDDL `(:goal ...)` 谓词（`env.check_success()`）即成功并提前结束。

---

## 五、凸显模型什么能力

- **基础视动控制与多任务拟合**：验证策略是否具备精确抓取、对齐、开关关节物体（抽屉/微波炉/炉灶）和完成 200–520 步多阶段长程操作的能力。
- **长程与复合任务差距**：现代 VLA 在 `Spatial / Object / Goal` 上普遍达到 95%–99% 饱和区间，主要区分度集中在 `LIBERO-10`（长程多子目标切换）。
- **局限（衍生基准诞生的原因）**：由于训练与评测共享固定视角、干净照明、极小物体初态范围与固定模板指令，原版 LIBERO **难以区分“真正理解语言和物理”与“对场景-轨迹的机械记忆”**。

---

## 六、论文原始汇报的模型成功率与主要结论

### 1. 原论文（NeurIPS 2023，Table 2 & Table 3）终身学习基线

原论文评测 3 种网络架构（`ResNet-RNN`、`ResNet-T`、`ViT-T`）与 4 种终身学习策略（顺序微调 `SeqL`、经验回放 `ER`、`EWC`、`PackNet`）及多任务上限 `MTL`（下表摘自 `arXiv:2306.03310` Table 3，`ResNet-T` 架构，均值 ± 标准差）：

| 算法 | LIBERO-Long (FWT↑ / NBT↓ / AUC↑) | LIBERO-Spatial (FWT↑ / NBT↓ / AUC↑) | LIBERO-Object (FWT↑ / NBT↓ / AUC↑) | LIBERO-Goal (FWT↑ / NBT↓ / AUC↑) |
|---|---|---|---|---|
| `SeqL` | **0.54** / 0.63 / 0.15 | **0.72** / 0.81 / 0.20 | **0.78** / 0.76 / 0.26 | **0.77** / 0.82 / 0.22 |
| `ER` | 0.48 / 0.32 / **0.32** | 0.65 / 0.27 / 0.56 | 0.67 / 0.43 / 0.44 | 0.64 / 0.34 / 0.49 |
| `EWC` | 0.13 / 0.22 / 0.02 | 0.23 / 0.33 / 0.06 | 0.56 / 0.69 / 0.16 | 0.32 / 0.48 / 0.06 |
| `PackNet` | 0.22 / **0.08** / 0.25 | 0.55 / **0.07** / **0.63** | 0.60 / **0.17** / **0.60** | 0.63 / **0.06** / **0.75** |
| `MTL`（上限） | — / — / 0.48 | — / — / 0.83 | — / — / 0.54 | — / — / 0.80 |

### 2. 后续 VLA 社区代表性公开基线（4-suite 成功率 %）

| 模型 | Spatial | Object | Goal | LIBERO-10 | 平均 | 出处 |
|---|---:|---:|---:|---:|---:|---|
| OpenVLA | 84.7 | 88.4 | 79.2 | 53.7 | 76.5 | OpenVLA / LIBERO-Plus 汇总 |
| π₀-FAST（30k） | 96.4 | 96.8 | 88.6 | 60.2 | 85.5 | openpi / `LIBERO-OOD` 继承 README |
| π₀（30k） | 96.8 | 98.8 | 95.8 | 85.2 | 94.2 | openpi / VLA-CF Table 1 |
| π₀.₅（`pi05_libero`） | 98.8 | 98.2 | 98.0 | 92.4 | **96.85** | openpi `examples/libero/README.md` |
| OpenVLA-OFT | 97.6 | 98.4 | 97.9 | 94.5 | **97.1** | OpenVLA-OFT / VLA-CF Table 1 |
| FastWAM（`optional_idm`） | — | — | — | — | 97.75 / 98.55 | FastWAM README（步数上限 400/400/400/700） |

### 3. 原论文核心结论

1. **前向迁移与防遗忘存在强烈权衡**：简单顺序微调 `SeqL` 的前向迁移（FWT）最高但遗忘严重；`PackNet` 通过子网冻结将遗忘（NBT）压到最低，但在长序列上容量受限；`ER` 在复杂 `LIBERO-Long` 上 AUC 最优。
2. **视觉与时序架构高度影响迁移类型**：Transformer 架构（`ResNet-T` / `ViT-T`）整体远优于 `ResNet-RNN`，其中 `ViT-T` 在新物体泛化（`LIBERO-Object`）与多任务学习上优势明显。
3. **朴素有监督预训练并非总有益处**：在 `LIBERO-90` 上做标准行为克隆预训练有时反而会损害下游终身学习阶段的可塑性与前向迁移。

---

## 七、在 LIBERO-One 中的改动记录与运行

**从原始仓库到 LIBERO-One 的改动：**

- **`[统一规范]` 图像朝向**（上游 issue **#11**）：对 MuJoCo 左下角原点的渲染缓冲显式提供 `--flip rot180`（`img[::-1, ::-1]`，对齐主流 LIBERO 训练数据）与 `--flip vflip`（`img[::-1, :]`，正立无镜像物理视角）两种模式，详见 [跨 bench 统一与规范](../conventions.md)。
- **`[统一规范]` 沉降步数与步数上限**：采用 VLA 社区通行的 `10` 步 `[0]*6+[-1]` 沉降（原版 `lifelong/evaluate.py` 为 `5` 步全零动作），以及 `220 / 280 / 300 / 520`（`spatial / object / goal / 10`）步数上限。
- **`[统一规范]` 默认评测面**：`--suites all` 默认排除 `libero_90`（主流零样本 VLA checkpoint 仅在 4 个主 suite 上训练，仍可通过 `--suites libero_90` 显式启用）。
- **上游说明**：issue **#157** 记录了少量 BDDL 成功谓词边界情况；LIBERO-One 保持上游 `env.check_success()` 原样不变。
- **在 LIBERO-One 的已验证校准成绩**：`pi05_libero` 为 **97.15%**（openpi 官方 `96.85%`）、`FastWAM libero_uncond_2cam224` 为 **96.30%**、`pi0_libero` 为 **91.85%**，详见 [评测结果](../results.md)。

```bash
python -u simulation/run.py --env libero_bench --bench libero_orig --suites all \
  --output-dir runs/libero_orig --model-port 6101 --workers-per-node 16
```
