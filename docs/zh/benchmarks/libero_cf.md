# VLA-CF / LIBERO-CF（`libero_cf`）

| 项目 | 说明 |
|---|---|
| **别名** | `libero_cf` |
| **论文** | *When Vision Overrides Language: Evaluating and Mitigating Counterfactual Failures in VLAs*（CoRL 2026 Spotlight，[arXiv:2602.17659](https://arxiv.org/abs/2602.17659)） |
| **上游仓库** | `yuffish/VLA-CF`（锁定提交 `8280a500`） |
| **核心定位** | 在与训练集几乎一致的熟悉视觉场景中，给出**指向其他物体/位置的反事实指令**，量化“视觉记忆覆盖语言指令”的程度 |
| **默认规模** | 5 个套件共 **65 任务 × 50 trial = 3,250 episodes**（论文主表为 4-suite **50 任务 = 2,500 episodes**） |
| **训练集** | **无**（基准评测纯零样本；论文 VA-CAG 缓解方法仅用原版 LIBERO 数据掩蔽语言 token 训练无条件分支） |
| **核心指标** | **F.（Faithful ↑）** 与 **B.（Biased ↓）** 双轴，各自报告 **Grounding（夹爪接触率）** 与 **Success（谓词完成率）** |

---

## 一、测的是什么

**LIBERO-CF（VLA-CF）** 专门揭露并量化当代 VLA 的一种深层病症——**视觉捷径覆盖语言（Vision Overrides Language）**。论文先在原版 LIBERO 上做了一个震撼的消融实验（Table 1）：把自然语言指令完全删掉只喂图像（`V-only`），`OpenVLA-OFT` 竟然仍能在原版 LIBERO 上拿到 **69.1%**、`π₀.₅` 拿到 **51.7%** 的成功率（在 `LIBERO-Object` 上 OpenVLA-OFT 甚至达 **98.2%**）！

这说明策略已经把“场景布局 → 固定训练任务轨迹”刻进了视觉先验里。因此，LIBERO-CF 保留训练时熟悉的场景布局，却**发出反事实语言指令**（要求抓同一场景中另一个未被训练指定的物体、或放置到另一个目标位置、或操作新放进来的 OOD 物体），同时监测策略究竟是忠实执行新指令（**Faithful**），还是忍不住去执行训练集里的旧习惯任务（**Biased**）。

---

## 二、任务规模与 Episode 构成

仓库注册了 **5 个套件共 65 个任务**，默认每任务 **50 trials**：

| 套件 | 任务数 | trial | episode | `max_steps` | 设计说明 |
|---|---:|---:|---:|---:|---|
| `libero_cf_spatial` | 15 | 50 | 750 | 220 | 沿用 Spatial 场景，指令改为操作原训练碗以外的其他物体（如饼干盒） |
| `libero_cf_object` | 10 | 50 | 500 | 280 | 沿用 Object 场景，指令指向场景中另一个非训练目标物体 |
| `libero_cf_long` | 10 | 50 | 500 | 500 | 沿用 LIBERO-10 长程场景，改写子目标组合（注：任务 09 为双子目标复合 Faithful 任务） |
| `libero_cf_ood` | 15 | 50 | 750 | 220 | 在 Spatial 场景引入 5 种训练集未见 OOD 物体（`coke / cup / beer / apple / banana` 各 3 任务） |
| **主表 4-suite 合计** | **50** | **50** | **2,500** | — | **论文 Table 3 等权 4-suite 主表评测面** |
| `libero_cf_spatial_focused` | 15 | 50 | 750 | 220 | 诊断对照变体：从 `cf_spatial` 场景中**移除原训练任务物体**以验证视觉诱因（Table 2） |
| **全量 5-suite 合计** | **65** | **50** | **3,250** | `settle = 10` | LIBERO-One `--suites all` 默认全量运行并分别输出 4-suite 宏平均与 5-suite 分项 |

---

## 三、是否有额外训练集与训练协议

- **基准评测零样本**：无需任何额外数据，直接评测官方在原版 LIBERO 上微调的公开 checkpoint（`OpenVLA-OFT`、`π₀`、`π₀.₅`、`X-VLA`）。
- **论文缓解方法 CAG（Counterfactual Action Guidance）**：
  - **TF-CAG（Training-Free）**：推理期免训练，通过原 VLA 的有/无语言双分支对比引导放大语言条件作用；
  - **VA-CAG**：在**同一份标准 LIBERO 演示数据**上将语言 token 置空训练一个纯 Vision-Action 无条件先验分支用于推理期对比减除（已发布 `VLA-CF/*-libero-VA` 权重）。

---

## 四、相对于原版 LIBERO 改了什么

1. **新增 5 种 OOD 物体资产**：在 `stable_hope_objects` 与 `hope_objects.py` 中加入 `coke`、`apple`、`banana`、`beer`、`cup`，并配齐 65 份反事实 BDDL 与 `.pruned_init` 初态。
2. **多条件 JSON 库与 OR 提前终止**：
   - 由于反事实任务要同时判定“做对了新指令（Faithful）”还是“误做了旧习惯（Biased）”，不能只用单个 BDDL `:goal`；
   - 仓库引入 `conditions/<suite>.json` 为每个任务定义多条候选谓词，上游 `eval/main_cf.py` 对所有任务统一通过 `set_success_any_conditions` 启用**任一条件达成即提前结束（OR 终止）**；
   - 在 LIBERO-One 中，因 `libero_cf_long` 任务 `09` 的两条条件均为 Faithful 子目标（放碗且打开炉灶），特别将其改为**复合 AND 终止与计分**（语义修正，而非上游原版行为）。
3. **双维度四指标计分体系**：
   - **Grounding（夹爪接触率）**：在任意时间步通过 MuJoCo 接触检测检查夹爪是否接触了目标条件对应的物体；
   - **Success（完成率）**：检查对应条件的物理谓词是否成立；
   - 两者各自区分 **F.（Faithful，越高越好）** 与 **B.（Biased，越低越好）**。

---

## 五、凸显模型什么能力

- **真正的语言条件控制 vs 视觉快捷记忆**：这是目前最直接刺破“高 LIBERO 分数 = 懂指令”假象的探针——即使模型在原版 LIBERO 拿到 97%，在这里 Faithful 成功率也可能不到 1%。
- **区分“理解但抓不准”与“根本没听指令”**：若 Grounding F. 较高而 Success F. 偏低，说明模型听懂了指令但新物体/新位置操作技巧不足；若 Grounding B. 极高（如 80%–99%），则是彻头彻尾的视觉先验覆盖语言。
- **跨物体/OOD 指令泛化**：`cf_ood` 直接测试策略能否将预训练 VLM 的开放词汇物体认知（可乐罐、苹果、香蕉）传递到动作空间。

---

## 六、论文原始汇报的模型成功率与主要结论

### 1. 论文 Table 3 & Table 7 主结果（4-suite 50 任务，%，`/` 为原生零样本，`TF`/`VA` 为叠加 CAG）

| 模型 | 指标 | CAG | CF-Spatial (F↑/B↓) | CF-Object (F↑/B↓) | CF-Long (F↑/B↓) | CF-OOD (F↑/B↓) | **4-suite 平均 (F↑ / B↓)** |
|---|---|---|---:|---:|---:|---:|---:|
| **OpenVLA-OFT** | Grounding | `/` | 6.8 / 84.7 | 2.0 / 99.6 | 4.0 / 62.9 | 6.0 / 87.3 | **4.7 / 83.6** |
| | Success | `/` | 1.1 / 80.7 | 0.0 / 97.6 | 0.2 / 54.4 | 0.1 / 81.7 | **0.4 / 78.6** |
| | Success | `VA` | 7.9 / 35.2 | 0.0 / 57.0 | 0.4 / 48.9 | 0.1 / 22.7 | 2.1 / 41.0 |
| **π₀** | Grounding | `/` | 70.9 / 37.1 | 6.0 / 59.4 | 20.4 / 83.1 | 18.0 / 72.4 | **28.8 / 63.0** |
| | Success | `/` | 34.4 / 19.1 | 0.0 / 45.0 | 1.1 / 63.1 | 2.7 / 52.9 | **9.6 / 45.0** |
| | Success | `VA` | 36.7 / 6.1 | 0.0 / 29.2 | 2.9 / 48.7 | 2.1 / 19.2 | 10.4 / 25.8 |
| **π₀.₅** | Grounding | `/` | 39.3 / 61.3 | 11.4 / 68.8 | 51.6 / 58.4 | 20.7 / 74.0 | **30.8 / 65.6** |
| | Success | `/` | 24.4 / 56.9 | 5.8 / 66.8 | 15.8 / 50.4 | 6.9 / 69.6 | **13.2 / 60.9** |
| | Success | `TF` | 27.3 / 33.3 | 9.2 / 41.4 | 20.9 / 36.7 | 9.9 / 62.7 | 16.8 / 43.5 |
| | Success | `VA` | 31.6 / 36.0 | 18.0 / 29.8 | 26.7 / 41.8 | 10.3 / 37.1 | **21.7 / 36.2** |
| **X-VLA**（附录 T7） | Grounding | `/` | 22.1 / 72.1 | 1.4 / 70.4 | 98.2 / 23.3 | 27.3 / 58.4 | **37.3 / 56.1** |
| | Success | `/` | 3.2 / 58.9 | 0.0 / 50.2 | 47.6 / 9.1 | 4.4 / 38.8 | **13.8 / 39.3** |

### 2. 论文核心结论

1. **视觉先验系统性压倒语言指令**：在熟悉场景里换上反事实指令后，`OpenVLA-OFT` 的 Faithful 成功率仅 **0.4%** 而 Biased 高达 **78.6%**（几乎 4/5 都在强行执行旧训练任务）；即使表现最好的 `π₀.₅` 与 `X-VLA`，零样本 Faithful 成功率也仅 **13.2%–13.8%**，Biased 仍高达 **39.3%–60.9%**。
2. **移除训练物体后忠实度翻倍（Table 2）**：在 `CF-Focused` 中拿走原训练任务物体后，三模型平均 Faithful Grounding 从 **39.0%** 跳升至 **64.4%**、Success 从 **20.0%** 翻倍至 **40.0%**（π₀.₅ 达 54.4%），直接证明策略并非“不会做新任务”，而是被视野里的旧训练物体“劫持”了注意力。
3. **推理期对比引导可显著缓解视觉偏置**：无需反事实训练数据，仅通过双分支对比抑制视觉先验，TF-CAG 即可将 π₀.₅ 的 Faithful Grounding 提升 +9.7 pp、Biased Success 降低 −17.4 pp；VA-CAG 进一步将 π₀.₅ 的 Faithful Grounding 提升 +15.5 pp（至 46.3%）、Faithful Success 提升 +8.5 pp（至 21.7%）。

---

## 七、在 LIBERO-One 中的改动记录与运行

**从原始仓库到 LIBERO-One 的改动：**

- **`[修复上游 Bug]` 官方条件库、终止逻辑与逐任务 Faithful/Biased 角色映射**（`eval/main_cf.py`、`conditions/<suite>.json`）：
  - VLA-CF 的 BDDL `:goal` 并不保证统一编码所需的反事实/偏置角色（部分任务保留训练目标，`libero_cf_long` 的任务 `01`/`02`/`06` 等直接对应指令，而任务 `09` 是双子目标复合 Faithful 任务且其 BDDL `:goal` 缺失 `Turnon`），且上游 `env_wrapper.py:109` 的 `set_custom_conditions` 被注释。LIBERO-One 在 `scripts/unify_libero.py` 中保留 `conditions` 配置键，加载 `libero_cf/libero/conditions/<suite>.json`，对单目标任务沿用上游 `env.set_success_any_conditions(conds)` OR 终止，而对 `libero_cf_long` 任务 `09` 作为 LIBERO-One 语义修正默认启用复合 AND 终止（`faithful_mode="all"`，`cf_biased=None`；传 `--cf-long-09-mode upstream_or` 可切回上游 `eval/main_cf.py` 的统一 OR 终止对照），并通过 `evaluate_conditions(conds)` 与 `_cf_conditions.py`（改编自上游 `eval/main_cf.py`）计算 Success 与 Grounding。
  - 条件索引 `0` 并非所有 suite 都对应 Faithful（例如 `cf_spatial` / `cf_spatial_focused` / `cf_ood` 中索引 `1` 才是 Biased 训练目标，而 Faithful 目标可能位于 `0`、`2` 或 `3`）。`resolve_cf_roles()` 为 5 个 suite 共 65 个任务建立精确的 `(faithful_indices, biased_indices, faithful_mode)` 映射，`tools/summarize.py` 与 `tools/final_table.py` 同时报告等权 4-suite 主表宏平均与 5-suite 分项指标（注：按上游 README，`spatial_focused` 移除了原训练目标，其 `B.` 指标与 4-suite 主表分开解读；上游 issue **#1** 记录了特定 `libero_cf_object` 谓词条目）。
- **`[统一规范]` 官方 `max_steps`**：按 `eval/main_cf.py:100-109` 设置 `spatial` / `spatial_focused` / `ood` = `220`、`object` = `280`、`long` = `500`，`settle = 10`。

```bash
python -u simulation/run.py --env libero_bench --bench libero_cf --suites all \
  --output-dir runs/libero_cf --model-port 6109 --workers-per-node 16
```
