# LIBERO-Para（`libero_para`）

| 项目 | 说明 |
|---|---|
| **别名** | `libero_para` |
| **论文** | *LIBERO-Para: A Diagnostic Benchmark and Metrics for Paraphrase Robustness in VLA Models*（EMNLP 2026 Main Oral，[arXiv:2603.28301](https://arxiv.org/abs/2603.28301)） |
| **上游仓库** | `cau-hai-lab/LIBERO-Para`（锁定提交 `6338dd06`） |
| **核心定位** | 细粒度、语言学理论驱动的 VLA **指令改写（Paraphrase）鲁棒性诊断基准** |
| **默认规模** | 基于 LIBERO-Goal 10 场景 × 43 类改写组合 = **4,092 条指令 × 1 trial = 4,092 episodes**（论文取 5 seed 均值） |
| **训练集** | **无**（纯评测基准；作者明确不提供改写训练集以避免与测试分布重叠） |
| **核心指标** | **PRIDE**（改写难度加权鲁棒性指数，默认 `α=0.5`）与原始成功率 **SR**（%） |

---

## 一、测的是什么

**LIBERO-Para** 专注于隔离并精确诊断 VLA 策略的**语言指令改写鲁棒性**。不同于将视觉、布局与语言混在一起测试的综合基准，LIBERO-Para **完全冻结物理场景与初始状态，只改变自然语言指令的表述方式**，回答以下问题：当用户换一种说法表达同一个操作需求（同义词替换、复杂从句、礼貌请求甚至间接暗示）时，VLA 能否稳定执行？

论文依托语言学中的 **Extended Paraphrase Typology (EPT)** 与 **Directive Types** 理论，将指令改写正交分解为 **Object-referring（物体指称）** 与 **Action-referring（动作/语用表达）** 两条轴，使每个失败案例都能精确定位到具体语言现象。

---

## 二、任务规模与 Episode 构成

基于 **LIBERO-Goal 的全部 10 个基础场景**（`eval0`–`eval9`），按两条正交轴交叉生成 **43 个改写单元（cells）**（去除原句 `None × None`），共计 **4,092 个 BDDL 任务**（对应 3,889 条唯一改写文本）：

- **Object 轴（4 档）**：`None`（不变）、`Addition/Deletion`（修饰增删）、`Same-Polarity Contextual`（语境同义替换，如 `cream cheese → cheese spread`）、`Same-Polarity Habitual`（习惯同义替换，如 `stove → range`）。
- **Action 轴（11 档）**：`None` + 词汇级 3 类（增删/语境同义/习惯同义）+ 句法结构 2 类（并列 `coordination`、从属 `subordination`）+ 语用指令 5 类（个人需求 `need`、嵌入式祈使 `embedded imperative`、许可请求 `permission`、疑问指令 `question`、间接暗示 `hint`，如 `"Is the range hot yet?"`）。

| 改写大类 | 单元数（cells） | 任务 / episode 数（单 seed） | 说明 |
|---|---:|---:|---|
| **Object-only**（仅改物体指称） | 3 | 259 | 动作动词与句式保持原样 |
| **Action-only**（仅改动作/句法/语用） | 10 | 870 | 词汇 253 + 句法 173 + 语用 444 |
| **Compositional**（物体 × 动作组合） | 30 | 2,963 | 词+词 898 / 词+句法 590 / 词+语用 1,475 |
| **总计（`libero_para`）** | **43** | **4,092** | 分布在 10 个 LIBERO-Goal 场景（每场景 386–423 条），单 seed 1 trial/任务；论文跨 5 seeds 平均 |

> 论文附录 E 还用同一套 43-cell 框架构建了跨模拟器验证集 **CALVIN-Para**（15 任务 × 43 cells × 3 = 1,935 条指令）。

---

## 三、是否有额外训练集与训练协议

- **无额外训练集**：作者明确声明“不做改写数据增广”，全部基线直接评测在原版 LIBERO（仅 Goal 或 4-suite 混训）上微调的公开 checkpoint。
- **论文内的 1 个作者重训消融模型**：主表中的 `π₀.₅ (expert-only)` 为作者从 `pi05_base` 冻结 VLM、仅微调 Action Expert 得到的对照变体（用于检验冻结 VLM 语言能力对改写鲁棒性的影响）；其余 6 个模型均为官方公开权重。
- 数据集托管于 HuggingFace [`HAI-Lab/LIBERO-Para`](https://huggingface.co/datasets/HAI-Lab/LIBERO-Para)。

---

## 四、相对于原版 LIBERO 改了什么

1. **纯语言变体 BDDL**：完全不修改物理动力学、物体布局与成功谓词，仅将 10 个 LIBERO-Goal 任务复制扩展为 4,092 个带有改写 `(:language ...)` 的 BDDL 文件，复用对应的 10 份 `eval0..9.pruned_init`（每任务固定取第 0 个初态）。
2. **上游初态加载 Bug（LIBERO-One 已修）**：上游注册表误将所有任务都硬编码指向 `eval0.pruned_init`，导致约 90% 的任务加载错位初态；LIBERO-One 按文件名解析并精确加载对应的 `eval{0..9}.pruned_init`。
3. **全新诊断指标 PRIDE（Paraphrase Robustness Index in Robotic Instructional DEviation）**：
   - 论文发现普通均匀成功率（SR）会严重高估模型语言鲁棒性（因为大量简单修饰增删拉高了均值）；
   - PRIDE 先基于关键词语义相似度 `S_K`（spaCy 内容词 + Sentence-BERT 余弦最大匹配）和依存句法树编辑距离相似度 `S_T`（Zhang-Shasha TED）计算每条改写的偏离难度 `PD_i = 1 - (α·S_{K,i} + (1 - α)·S_{T,i})`（默认 `α = 0.5`），再以难度加权求成功得分：`PRIDE(α) = 100 × Σ(success_i · PD_i) / Σ(PD_i)`。

---

## 五、凸显模型什么能力

- **跨词汇与跨语用的真实语言理解**：检验 VLA 在经下游机器人数据微调后，是否保留了底层 VLM 原本的同义词泛化、句法解析与间接语用推理能力（而非退化为表面关键词模板匹配）。
- **物体名词接地（Object Lexical Grounding）**：当把 `"stove"` 换成 `"range"`、`"cream cheese"` 换成 `"cheese spread"` 时，直接测试策略能否把新指称词绑定到正确视觉实体。
- **区分规划失败与控制失败**：结合轨迹 DTW 分析，暴露语言混淆是在动作起步规划阶段就走偏，还是执行末端的微操失误。

---

## 六、论文原始汇报的模型成功率与主要结论

### 1. 论文 Table 2、Table 3 与 Table 5 完整结果（7 个 VLA 配置，5 seeds 均值）

| 模型（参数量） | LIBERO-Goal SR (%) | **LIBERO-Para SR (%)** | 降幅 (pp) | **PRIDE (`α=0.5`)** | SR 高估率 (%) | 规划层失败占比 Far-GT (%) |
|---|---:|---:|---:|---:|---:|---:|
| **Xiaomi-Robotics-0** (4.7B) | 98.8 | **76.0** | −22.8 | **69.2** | 8.9% | 92.5% |
| **π₀.₅** (3.3B) | 97.6 | 71.4 | −26.2 | 65.4 | **8.4%** | 91.6% |
| **OpenVLA-OFT (goal)** (7.5B) | 97.9 | 64.7 | −33.2 | 58.8 | 9.1% | 95.5% |
| **OpenVLA-OFT (mixed)** (7.5B) | 96.1 | 63.7 | −32.4 | 56.3 | 11.6% | 90.9% |
| **X-VLA** (0.9B) | 97.8 | 62.1 | −35.7 | 52.7 | 15.1% | 86.3% |
| **VLA-Adapter** (0.6B) | 98.2 | 46.3 | −51.9 | 36.1 | 22.0% | 92.2% |
| **π₀.₅ (expert-only)** (冻结 VLM) | 78.6 | 39.1 | −39.5 | 32.0 | 18.2% | 79.5% |

- **按改写大类均值（Table 4，7 模型平均）**：原句 `95.0%` → 仅动作改写 `82.1%`（−12.9 pp）→ 仅物体改写 `78.6%`（−16.4 pp）→ **物体×动作组合改写 `52.4%`（−42.6 pp）**。

### 2. 论文核心结论

1. **改写脆弱性在全规模 VLA 中普遍存在**：原版 Goal 上高达 96%–99% 的主流模型在改写指令下集体暴跌 **22.8–51.9 pp**，且大参数量并不自动免疫（7.5B OpenVLA-OFT 低于 3.3B π₀.₅ 与 4.7B Xiaomi-Robotics-0）。
2. **物体词汇替换是首要瓶颈，且与动作/语用改写强烈耦合**：仅改物体名词即造成 −16.4 pp 降幅；叠加语用改写（如间接暗示）时平均崩塌至 52.4%。
3. **80%–96% 的失败源自规划层偏离（Far-GT）而非执行微操失误**：一旦指令措辞偏离训练模板，策略在轨迹起始阶段就走错了目标方向。
4. **PRIDE 比普通 SR 与通用 NLP 指标更准确刻画语言鲁棒性**：PRIDE 与 43 个单元成功率的相关性达 `r = −0.802` / `ρ = −0.831`（优于 METEOR/BERTScore/BLEU），并揭示均匀 SR 会将弱模型的真实改写鲁棒性高估 **8.4%–22.0%**。

---

## 七、在 LIBERO-One 中的改动记录与运行

**从原始仓库到 LIBERO-One 的改动：**

- **`[修复上游 Bug]` 正确加载对应的 `eval{0..9}.pruned_init`**：上游注册表把全部任务硬编码指向 `eval0.pruned_init`，导致约 90% 的任务加载了错误的初态。`LF.get_task_init_states()` 根据任务文件名精确解析并加载对应的 `eval{0..9}.pruned_init`。
- **`[统一规范]` 基础 suite 与 `libero_para` 指令分流**（`integration/libero_one.py`）：上游把基础 suite 也改成了读 BDDL `:language`；`get_language()` 将基础 suite 恢复为文件名派生以与 `libero_orig` 可比，同时完整保留 `libero_para` 的 4,092 条改写文本。
- **`[统一规范]` 官方 `max_steps` 与离线 PRIDE 脚本**：设置 `max_steps = 300`（`eval_scripts/examples/eval_pi05.py:281`）、`settle = 10`，并在 `tools/pride_score.py` 中实现离线 PRIDE 汇总（优先按 `task_name` / `task_id` 精确匹配 `libero_para_metadata.csv` 的全部 4,092 行 `{high}_{mid}_{low}_eval{eval}_ver{batch_idx}`，避免重复指令造成分类错位，旧日志回退文本匹配并含 `max(0, pd)` 截断保护）。

```bash
python -u simulation/run.py --env libero_bench --bench libero_para --suites all \
  --output-dir runs/libero_para --model-port 6108 --workers-per-node 16

python -u tools/pride_score.py runs/libero_para/results.jsonl
```
