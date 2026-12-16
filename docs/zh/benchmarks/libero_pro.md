# LIBERO-PRO（`libero_pro`）

| 项目 | 说明 |
|---|---|
| **别名** | `libero_pro` |
| **论文** | *LIBERO-PRO: Towards Robust and Fair Evaluation of Vision-Language-Action Models Beyond Memorization*（[arXiv:2510.03827](https://arxiv.org/abs/2510.03827)） |
| **上游仓库** | `Zxy-MLlab/LIBERO-PRO`（锁定提交 `eafdb809`） |
| **核心定位** | 面向 VLA“反机械记忆”的静态泛化评测套件，重点拆解物体替换、位置交换、语义改写与任务逻辑改写 |
| **默认规模** | 4 个官方已发布维度 × 4 基础套件 = **16 suites / 160 任务 × 50 trial = 8,000 episodes** |
| **训练集** | **无**（纯评测扩展；HF 仅托管评测 BDDL 与初态文件） |
| **核心指标** | 4 维度 × 4 套件成功率与宏平均 Total（0.00–1.00 或 %） |

---

## 一、测的是什么

**LIBERO-PRO** 提出尖锐质疑：主流 VLA 模型在原版 LIBERO 上超过 90% 的成功率，很大程度上源于对训练轨迹与固定场景布局的**机械记忆（rote memorization）**。论文指出，许多模型甚至在输入乱码指令或物体被移除后仍机械执行原抓放轨迹。

为此，LIBERO-PRO 构造了一套结构化、可独立开关的静态扰动维度，逐一打断策略可投机的快捷路径：更换操作物体外观/尺寸、交换场景内物体位置、改写语言表述以及反转/重定义任务目标逻辑。

---

## 二、任务规模与 Episode 构成

论文设计了 5 个维度（Object、Position、Semantic、Task、Environment），但 **`*_env`（环境替换）的 BDDL 与初态文件在锁定提交与 HF 数据集中均未发布**（上游 issue #9）。实际完整发布且可评测的官方评测面覆盖 **4 个维度 × 4 个基础套件 = 16 suites**：

| 扰动维度 | 套件后缀 | 套件数 | 任务数 | trial | episode | 扰动机制 |
|---|---|---:|---:|---:|---:|---|
| **Object**（物体替换） | `*_object` | 4 | 40 | 50 | 2,000 | 替换目标物体颜色/外观或尺寸变体 |
| **Position**（位置交换） | `*_swap` | 4 | 40 | 50 | 2,000 | 在可行空间内交换场景物体初始位置 |
| **Semantic**（语义改写） | `*_lan` | 4 | 40 | 50 | 2,000 | 同义改写自然语言指令，保持物理目标不变 |
| **Task**（任务逻辑改写） | `*_task` | 4 | 40 | 50 | 2,000 | 重定义任务目标（如 `between` → `not between`）及 `(:goal)` |
| **官方合计** | **16 suites** | **16** | **160** | **50** | **8,000** | `max_steps = 220 / 280 / 300 / 520`，`settle = 10` |

> 说明：仓库内另含部分缺 XML 资产的 `*_with_*` 干扰物套件、Figure 6 平移消融目录 `libero_object_temp_{x,y}0.1..0.5` 及作者临时目录（`libero_mine` 等），均不属于官方榜单评测面，LIBERO-One 默认排除。

---

## 三、是否有额外训练集与训练协议

- **无额外训练数据**：纯零样本评测基准，要求直接用原版 LIBERO 训练的官方 checkpoint 评测。
- **HF 托管资产**：[`zhouxueyang/LIBERO-Pro`](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro) 仅存放预生成的 `bddl_files` 与 `init_files`（CC BY 4.0）。

---

## 四、相对于原版 LIBERO 改了什么

1. **离线 BDDL 扰动生成器**：新增 `perturbation.py` 与 `libero_ood/ood_*.yaml`，自动批量改写物体声明、区域位置、语言指令与成功目标谓词。
2. **自定义颜色与尺寸物体资产**：在 `envs/objects/self_designed_object.py` 中新增约 35 种新外观/尺寸物体（如 `yellow_moka_pot`、`red_basket`、`bigger_alphabet_soup` 等）。注意上游生成时部分路径未设随机种子，偶尔抽中宽度 0.0993 m（超过 Panda 夹爪 0.0800 m 最大开度）的 `bigger_alphabet_soup`，LIBERO-One 保持上游已发布 BDDL 原样不改。
3. **成功谓词改动**：`*_task` 维度修改了 BDDL `(:goal ...)` 谓词与 `obj_of_interest`；其余维度沿用原版 `env.check_success()`，不修改物理仿真器。
4. **必须修复的上游致命 Bug（issue #14 / #27）**：上游将 `_lan` 和 `_task` 的新指令仅写入 BDDL 正文的 `(:language ...)` 而未修改文件名，而上游加载器仍从文件名派生 `task.language`——导致这两个维度传给策略的仍是**一字未改的原版指令**，测试完全失效。LIBERO-One 已对 `*_lan` 与 `*_task` 改读 BDDL `(:language ...)`，同时保留 `*_object` / `*_swap` 的标准文件名指令。

---

## 五、凸显模型什么能力

- **脱离轨迹记忆的空间重定位（Position / `_swap`）**：当两个碗或目标物体交换位置后，只会背诵固定坐标轨迹的策略会抓空或抓错。
- **真正的语言-目标绑定（Task / `_task`）**：当指令把目标条件反转或重指（如从“拿两物体之间的碗”改为“拿不在两物体之间的碗”）时，最直接暴露“视觉覆盖语言 / 无视指令”问题。
- **跨外观物体泛化（Object / `_object`）**：检验策略对物体颜色与几何变化的视觉泛化能力。

---

## 六、论文原始汇报的模型成功率与主要结论

### 1. 官方 README 排行榜（`repos/LIBERO-PRO/README.md`，归一化成功率 `0.00–1.00`）

| 模型 | Goal (Obj/Pos/Sem/Task/Env) | Spatial (Obj/Pos/Sem/Task/Env) | LIBERO-10 (Obj/Pos/Sem/Task/Env) | Object (Obj/Pos/Sem/Task/Env) | **Total** |
|---|---|---|---|---|---:|
| **OpenVLA** | 0.96 / 0.00 / 0.98 / 0.00 / 0.98 | 0.97 / 0.00 / 0.97 / 0.00 / 0.89 | 0.81 / 0.00 / 0.96 / 0.00 / 0.85 | 0.98 / 0.00 / 0.98 / 0.00 / 0.00 | **0.52** |
| **π₀** | 0.94 / 0.00 / 0.93 / 0.00 / 0.39 | 0.95 / 0.00 / 0.97 / 0.00 / 0.60 | 0.79 / 0.00 / 0.82 / 0.00 / 0.27 | 0.94 / 0.00 / 0.90 / 0.00 / 0.29 | **0.44** |
| **π₀.₅** | 0.97 / **0.38** / 0.97 / 0.00 / 0.46 | 0.97 / **0.20** / 0.97 / 0.01 / 0.46 | 0.92 / **0.08** / 0.93 / 0.01 / 0.46 | 0.98 / **0.17** / 0.96 / 0.01 / 0.73 | **0.53** |
| **MolmoAct** | 0.68 / 0.00 / 0.85 / 0.00 / — | 0.90 / 0.00 / 0.88 / 0.00 / — | 0.54 / 0.00 / 0.74 / 0.06 / — | 0.92 / 0.06 / 0.96 / 0.00 / — | **0.41** |
| **NORA** | 0.58 / 0.00 / 0.88 / 0.00 / — | 0.92 / 0.00 / 0.91 / 0.00 / — | 0.46 / 0.00 / 0.74 / 0.00 / — | 0.86 / 0.00 / 0.92 / 0.00 / — | **0.40** |
| **x-VLA** | 0.68 / 0.01 / 0.98 / **0.09** / — | 0.97 / 0.00 / 0.96 / 0.00 / — | 0.62 / 0.00 / 0.95 / **0.10** / — | 0.89 / 0.02 / 0.98 / **0.08** / — | **0.46** |

> **关键口径提醒**：上表为上游作者原始汇报值。由于上游评测代码存在 issue #14/#27 的指令读取 bug，上表中几乎全为 `0.00` 的 `Task` 列和极高的 `Sem` 列很大程度上受“策略实际收到的是未扰动原指令”的影响；上游 issue #15 的第三方复现与修 bug 后测得的 `Task` 成功率显著高于 `0.01`。

### 2. 论文核心结论

1. **“记忆化幻觉”普遍存在**：所有在原版 LIBERO 上得分 >90% 的 VLA（OpenVLA、π₀、π₀.₅、UniVLA、NORA 等），在位置交换和任务目标变化下均出现断崖式崩塌，总分落至 0.40–0.53。
2. **位置泛化仅 π₀.₅ 展现有限韧性**：除 π₀.₅ 在 Position 维拿到 `0.08–0.38` 外，其余模型在物体互换位置后几乎全面归零。
3. **仅靠外观与同义词替换不足以检验泛化**：Object 与 Semantic 维度往往维持 0.74–0.98 的高分，真正能区分策略是否脱离机械记忆的是空间位置（Pos）与任务逻辑（Task）扰动。

---

## 七、在 LIBERO-One 中的改动记录与运行

**从原始仓库到 LIBERO-One 的改动：**

- **`[修复上游 Bug]` 对 `*_lan` 与 `*_task` 改读 BDDL `(:language ...)`**（上游 issue **#14**、**#27**）：上游仅将语义改写（`_lan`）与目标反转（`_task`）写入 BDDL 正文而保持文件名不变，导致上游 `task.language` 仍返回未扰动的原指令，两个维度完全失效。`get_language()` 对 `*_lan` / `*_task` 读取 BDDL `(:language ...)`，同时对 `*_object` / `*_swap` 维持文件名派生的标准训练指令。
- **`[修复上游 Bug]` 将默认评测面收窄至 16 个官方 suite**（上游 issue **#9**）：`resolve_suites()` 默认仅包含 `*_lan`、`*_task`、`*_object`、`*_swap`（4 个已发布维度 × 4 基础套件共 8,000 ep；论文 Table 1 与 README 另列有 `Env` 一列，但对应 `*_env` BDDL 在锁定提交与 HF 数据集中均未发布，见 issue #9），同时排除部分缺失 XML 资产的 `*_with_*` 干扰物 suite 及作者临时产物（`libero_mine`、`libero_study_table`、`*_temp_*`、`*_episode*`），并自动计算 16-suite 宏平均。
- **`[打包与兼容]` 外部 HF 数据**：由 `scripts/download_hf_data.sh` 从 `zhouxueyang/LIBERO-Pro` 拉取并部署 BDDL 与初态文件至 `libero_pro`。
- **上游说明**：issue **#8** 报告 `ood_object.yaml` 缺键，issue **#28** 报告 `ood_task.yaml` 目标表达式括号不平衡；issue **#38** 报告 `KITCHEN_SCENE8` 左右摩卡壶标签颠倒；issue **#15** 为第三方用 `pi05_libero` 复现 Pos/Task 的讨论；`perturbation.py:144-160` 生成时部分路径对 `random.choice` 未设种子（生成期而非评测期），可能选入宽度 0.0993 m 超过 Panda 夹爪 0.0800 m 最大开度的 `bigger_alphabet_soup`，此处保持上游已发布 BDDL 不变。

```bash
python -u simulation/run.py --env libero_bench --bench libero_pro --suites all \
  --output-dir runs/libero_pro --model-port 6103 --workers-per-node 16
```
