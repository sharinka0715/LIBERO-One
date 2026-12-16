# LIBERO-OOD（`libero_tl`）

| 项目 | 说明 |
|---|---|
| **别名** | `libero_tl` |
| **论文** | *VLAs Are Confined yet Capable of Generalizing to Novel Instructions*（原名 *Task Reconstruction and Extrapolation for π₀ using Text Latent*，[arXiv:2505.03500](https://arxiv.org/abs/2505.03500)） |
| **上游仓库** | `QuanyiLi/pi0-text-latent`（锁定提交 `587a6cbf`） |
| **核心定位** | **技能组合与新指令外推（Task Extrapolation）**基准：将训练中见过的原子物体与目标位置重新组合为未见任务 |
| **默认规模** | 官方 2 套件（`libero_spatial_ood` + `libero_goal_ood`）= **20 任务 × 50 trial = 1,000 episodes**（论文用 10 trial = 200 ep） |
| **训练集** | **无**（零样本评测官方 LIBERO checkpoint；作者的 TLI 推理技巧仅从原版 LIBERO 数据抽取隐层表示） |
| **核心指标** | 2-suite OOD 任务成功率（`goal_ood`、`spatial_ood` 及总体平均 SR %） |

---

## 一、测的是什么

**LIBERO-OOD**（出自 `pi0-text-latent`）研究一个核心问题：**微调后的 VLA 究竟是真的掌握了可组合的技能（物体认知 + 放置动作），还是被锁死在训练见过的“物体–目标”固定配对上？**

为此，作者在不引入全新资产或陌生技能的前提下，把原版 LIBERO 中**各自单独见过**的物体与放置目的地重新配对（例如把 `cream_cheese` 放到 `stove` 上、把 `wine_bottle` 放到 `plate` 上、把 `butter` 或 `milk` 放到 `plate` 上），构建出需要**零样本技能组合外推**的新指令任务。

---

## 二、任务规模与 Episode 构成

仓库共注册 3 个 `*_ood` 套件，其中论文主外推实验（`run_extrapolation_exp()`，Table 3）评估前 **2 个官方套件（20 任务）**：

| 套件 | 任务数 | 论文 trial / ep | LIBERO-One 默认 trial / ep | `max_steps` | 构造方式 |
|---|---:|---:|---:|---:|---|
| `libero_spatial_ood` | 10 | 10 / 100 | 50 / 500 | 300 | 6 个空间-目标跨组合（不同位置的黑碗放炉灶/柜顶）+ 4 个跨物体放到盘子（`butter / chocolate_pudding / milk / orange_juice`） |
| `libero_goal_ood` | 10 | 10 / 100 | 50 / 500 | 300 | 原版 Goal 场景中的未见物体–目标配对（如 `cream_cheese` 放篮子/盘子/炉灶/柜顶、`wine_bottle` 放碗/盘/炉灶等） |
| **官方 2-suite 合计** | **20** | **200 ep** | **1,000 ep** | — | LIBERO-One `--suites all` 默认评测面（加 `--num-trials 10` 可对齐论文 200 ep） |
| `libero_object_ood`（非主表消融） | 10 | — | 可显式指定 | 280 | 在原版 `libero_object`（地板场景）中将目标物体与干扰物体类型互换以制造未见初始位置（对应论文 Table 4 的 `OOD-position` 消融，默认排除） |

---

## 三、是否有额外训练集与训练协议

- **无额外训练数据**：全部基线模型（`π₀`、`π₀-FAST`、`OpenVLA-OFT`、`UniVLA`）均使用各自在标准 LIBERO 上训练的官方 checkpoint 进行**零样本评测**。
- **关于作者方法 TLI（Text Latent Interpolation）**：论文通过从原版 LIBERO 数据集中提取模型内部文本隐向量并在推理期做时间插值，证明 VLA 内部表征其实蕴含可组合技能；作者明确希望社区将 LIBERO-OOD 用作评测模型原生组合泛化能力的基准，而非依赖推理期干预技巧。

---

## 四、相对于原版 LIBERO 改了什么

1. **纯 `env.reset()` 随机初态采样**：`*_ood` 套件刻意不提供 `.pruned_init` 离线初态文件，上游 `examples/libero/main.py` 注释了 `set_init_state()`，每次 trial 直接调用 `env.reset()` 随机采样初始物体布局。
2. **两项成功判定容差放宽（上游 README 明确说明）**：
   - 将 `base_object_states.py` 中 `check_ontop` 的 xy 距离阈值由原版 `0.03` 放宽至 `0.1`；
   - 涉及炉灶的 OOD 任务，BDDL 目标改用更宽的 `flat_stove_1_base_region` 而非 `cooking_region`（作者注：取消这两项放宽会使成功率下降约 5%）。
3. **步数上限延长**：因跨区域组合任务移动路径更长，`libero_spatial_ood` 的 `max_steps` 由原版 Spatial 的 220 提高到 **300**（`libero_goal_ood` 同为 **300**，`libero_object_ood` 为 **280**），沉降保持 10 步。
4. **指令来源**：尽管少量 OOD BDDL 正文内 `(:language ...)` 存在残留旧文本（如 `put_the_orange_juice_on_the_stove.bddl` 内写 `on the rack`），上游与 LIBERO-One 均从文件名派生指令（`grab_language_from_filename`），与实际 BDDL 目标一致。

---

## 五、凸显模型什么能力

- **组合泛化与技能解耦（Compositional Generalization）**：检验模型是否真正将“抓什么物体”和“放到哪里”解耦为可自由拼接的技能，而不是把完整句子当作离散任务 ID 死记硬背。
- **跨位置物体定位（`libero_object_ood` 消融）**：即使指令不变，只要目标物体与干扰物互换到未见初始区域，几乎所有常规微调 VLA 的成功率都会骤降至 0%。

---

## 六、论文原始汇报的模型成功率与主要结论

### 1. 论文 Table 3 主外推实验（20 任务 × 10 trials = 200 ep，归一化成功率 `0.00–1.00`）

| 套件 | OpenVLA-OFT | π₀ | π₀-FAST | UniVLA | π₀-TLI\*（提示词检索） | π₀-S（提示词切换） | **π₀-TLI（隐向量插值）** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `libero_goal_ood` | 0.01 | 0.02 | 0.13 | **0.32** | 0.33 | 0.72 | **0.85** |
| `libero_spatial_ood` | 0.00 | 0.16 | **0.17** | 0.11 | 0.18 | 0.66 | **0.81** |
| **All（2-suite 平均）** | **0.01** | **0.09** | **0.15** | **0.21** | 0.25 | 0.69 | **0.83** |

- **Table 4（`OOD-position` 物体位置互换消融）**：`π₀`、`π₀-FAST`、`OpenVLA-OFT`、`UniVLA` 四个模型的成功率**全部为 `0.00`**（对照组同套件 `Two-prompt` 任务为 `0.86–0.99`）。

### 2. 论文核心结论

1. **主流零样本 VLA 的任务外推能力极度受限**：尽管在原版 LIBERO 上达到 95%–98%，直接面对新物体–目标组合指令时，`OpenVLA-OFT` 跌至 **1%**、`π₀` 跌至 **9%**、`π₀-FAST` 仅 **15%**，最高的 `UniVLA` 也仅 **21%**。
2. **瓶颈在“指令到动作的映射坍缩”而非运动技能缺失**：通过推理期时间插值组合已有任务的文本隐向量（`π₀-TLI`），无需任何新训练即可把 `π₀` 的外推成功率从 **9%** 飙升至 **83%**——证明 VLA 内部并非不会操作，而是标准微调把语言接口锁死在了训练句子集合上。

---

## 七、在 LIBERO-One 中的改动记录与运行

**从原始仓库到 LIBERO-One 的改动：**

- **`[修复上游 Bug]` 仅 reset 协议与逐 trial 独立播种**（`examples/libero/main.py:42-44,328-335,362-375,614`、论文 Table 3）：上游 OOD suite 刻意省略 `get_task_init_states()` / `set_init_state()` 而仅依赖 `env.reset()` 采样初态。`is_reset_only_suite()` 自动跳过 `.pruned_init` 加载，并在每次 `reset()` 前调用确定性的逐 trial `env.seed(trial_seed)`，确保不同 trial 生成真正不同的初始布局。
- **`[统一规范]` 默认仅评测官方 2 suite 与步数上限**：`--suites all` 默认锁定为 `("libero_spatial_ood", "libero_goal_ood")`，排除非主表消融的 `libero_object_ood`（在地板场景中互换目标与干扰物类型，对应论文 Table 4 `OOD-position` 消融，仍可显式指定运行）；按上游 `examples/libero/main.py` 将 spatial / goal OOD 步数上限设为 `300`（object 为 `280`）；默认跑 50 trial（1,000 ep）以降低方差，传 `--num-trials 10` 可严格对齐论文 200 ep。
- **上游说明**：issue **#1** 记录了上游损坏子模块的背景；LIBERO-One 保留上游在 `libero_tl` 中放宽的 `check_ontop` 容差（`0.03 -> 0.1`）。

```bash
# LIBERO-One 默认 50 trials（1,000 ep）；加 --num-trials 10 对齐论文 200 ep
python -u simulation/run.py --env libero_bench --bench libero_tl --suites all \
  --output-dir runs/libero_tl --model-port 6107 --workers-per-node 16
```
