# LIBERO-Plus（`libero_plus`）

| 项目 | 说明 |
|---|---|
| **别名** | `libero_plus` |
| **论文** | *LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models*（CVPR 2026，[arXiv:2510.13626](https://arxiv.org/abs/2510.13626)） |
| **上游仓库** | `sylvestf/LIBERO-plus`（锁定提交 `4976dc30`） |
| **核心定位** | 覆盖 7 个静态分布偏移维度的大规模 VLA 鲁棒性诊断基准（当前社区引用最广的 LIBERO 鲁棒性扩展） |
| **默认规模** | 4 个套件 × 7 个扰动维度 = **10,030 任务 × 1 trial = 10,030 episodes** |
| **训练集** | 主协议零样本；另提供**可选**多扰动训练集（>20,000 条重放轨迹，HF `Sylvest/libero_plus_*`） |
| **核心指标** | 总成功率（Total SR）与 7 维度分项成功率（%） |

---

## 一、测的是什么

**LIBERO-Plus** 针对原版 LIBERO 上主流 VLA 动辄 95%–98% 接近饱和的现象，提出系统性的 **7 维静态分布偏移压力测试**，回答一个核心问题：*模型在原版 LIBERO 上的高分，是真正泛化的具身能力，还是对固定环境条件的脆弱过拟合？*

除单维度评估外，论文还设计了**两两组合扰动实验**以及**空指令 / 目标替换探测**，专门检验视觉-语言依赖、腕部相机捷径以及组合鲁棒性缺口。

---

## 二、任务规模与 Episode 构成

基于原版 4 个标准套件（40 基础任务）自动化生成 **10,030 个变体任务**，每任务评测 **1 trial**（总计 **10,030 episodes**；`libero_90` 与 `libero_mix` 不在正式评测面内）：

### 1. 按 7 个扰动维度与子类型分布（实测 `task_classification.json`）

| 扰动维度 | 任务数 | 占比 | 具体扰动子类型与数量 |
|---|---:|---:|---|
| **Camera Viewpoints**（相机视角） | 1,599 | 15.94% | 相机距离 992、球面位置 313、相机朝向 294 |
| **Robot Initial States**（机械臂初态） | 1,550 | 15.45% | 机械臂初始关节位姿 1,550 |
| **Language Instructions**（语言指令） | 1,537 | 15.32% | 常识干扰 546、推理链扰动 491、同义改写 261、原文对照 239 |
| **Light Conditions**（光照条件） | 1,142 | 11.38% | 漫反射 285、方向光 285、高光 286、阴影 286 |
| **Background Textures**（背景纹理） | 1,076 | 10.72% | 表面外观 613、场景主题 463 |
| **Sensor Noise**（传感器退化） | 1,601 | 15.96% | 玻璃模糊 364、高斯模糊 341、运动模糊 336、变焦模糊 288、雾效 272 |
| **Objects Layout**（物体布局） | 1,525 | 15.20% | 干扰物体 829、目标物体位姿 696 |
| **合计** | **10,030** | **100%** | 跨 4 套件：`spatial` 2,402 / `object` 2,518 / `goal` 2,591 / `libero_10` 2,519 |

> 注：论文 Table 7 与仓库 `task_classification.json` 在 `Spatial` / `Long` 套件的 `Objects Layout` 任务数上存在已知对调（312 vs 385，见上游 issue #76），但 7 维总计均为 10,030；任务难度分为 Level 1–5（另有 121 条 Light 任务标注为 `null`，issue #52）。

---

## 三、是否有额外训练集与训练协议

- **主评测协议（零样本）**：直接加载在原版 LIBERO 上微调的公开 checkpoint 评测全部 10,030 任务（无需额外训练）。
- **可选额外训练集**：作者另发布了基于原版 LIBERO 动作在扰动场景中重放筛选得到的多扰动训练集（主页称 >20,000 条成功轨迹，不含机械臂初态扰动，相机视角与测试集错开 5° 避免泄漏；HF 实测约 14,347 条，上游 issue #43）：
  - 资产包（6.4 GB）：`Sylvest/LIBERO-plus`
  - 训练集：`Sylvest/libero_plus_rlds`、`Sylvest/libero_plus_lerobot`、`Sylvest/libero_plus_data_4suite`
- **排行榜口径提醒**：官方排行榜将使用了该额外训练集混合微调的 **`OpenVLA-OFT+ (Ours)`** 与其他零样本模型放在同一张表内，横向对比时必须单独标注。

---

## 四、相对于原版 LIBERO 改了什么

1. **大量新资产与 BDDL 变体**：通过 HF 6.4 GB `assets.zip` 新增数百种自定义物体、场景主题与桌面纹理；`Objects Layout` / `Light` / `Background` / `Language` 落地为真实变体 BDDL 文件。
2. **虚拟文件名动态解析**：`Camera`、`Robot`、`Noise` 三个维度并未落盘独立 BDDL，而是把参数编码进虚拟文件名（`..._view_..._initstate_..._noise_...bddl`），由 `env_wrapper` 动态解析并回退加载基础 BDDL。
3. **机械臂初态变体**：通过 `mounted_panda_variants.txt` 与 `ground_panda_variants.txt` 注册大量不同初始关节构型的 `Panda<k>` 变体。
4. **渲染后处理图像退化**：名为“Sensor Noise”，实际并非加性像素高斯噪声，而是在每步渲染后**仅对第三人称 `agentview_image`** 施加 5 类共 50 档低通模糊/雾效（`motion_blur` 需 `Wand` / `libMagickWand`，`fog` 固定面向 256×256 尺寸），腕部相机不受影响。
5. **上游语言提示词 Bug（重要）**：上游注册表把非语言扰动的参数后缀（如 `view 0 0 100 2 352 initstate 0`）原样拼接进了喂给策略的指令文本中（issue #65 实测仅该泄露就令 π₀.₅ 在 Camera 维度掉 8.08 pp）。LIBERO-One 已对全部 8,493 条非语言任务精确剥离后缀，仅原样保留 1,537 条 `_language_` 改写指令。

---

## 五、凸显模型什么能力

- **3D 几何与相机外参不变性**：暴露严重依赖第三人称固定相机标定的策略。
- **本体状态分布泛化**：检验机械臂不在默认起点出发时，策略能否闭环回到有效抓取轨道。
- **双相机协同与视觉鲁棒性**：当第三人称视角剧烈偏移或被模糊/雾效污染时，能否利用腕部相机完成闭环补偿。
- **抗复合扰动退化**：揭示单个维度看似“及格”的模型，在双维度叠加时往往呈现非加性骤降。

---

## 六、论文原始汇报的模型成功率与主要结论

### 1. 论文 Table 2 完整榜单（10,030 任务成功率 %，对照 Table 1 原版 LIBERO）

| 模型 | Orig (T1) | Camera | Robot | Language | Light | Background | Noise | Layout | **Total (T2)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenVLA | 76.5 | 0.8 | 3.5 | 23.0 | 8.1 | 34.8 | 15.2 | 28.5 | **15.6** |
| WorldVLA | 79.1 | 0.1 | 27.9 | 41.6 | 43.7 | 17.1 | 10.9 | 38.0 | **25.0** |
| NORA | 87.9 | 2.2 | 37.0 | 65.1 | 45.7 | 58.6 | 12.8 | 62.1 | **39.0** |
| UniVLA | 95.2 | 1.8 | 46.2 | 69.6 | 69.0 | 81.0 | 21.2 | 31.9 | **42.9**\* |
| π₀ | 94.2 | 13.8 | 6.0 | 58.8 | 85.0 | 81.4 | 79.0 | 68.9 | **53.6** |
| OpenVLA-OFT\_w（无腕部相机） | 95.3 | 10.4 | 38.7 | 70.5 | 76.8 | 93.6 | 49.9 | 69.9 | **55.8** |
| π₀-Fast | 85.5 | 65.1 | 21.6 | 61.0 | 73.2 | 73.2 | 74.4 | 68.8 | **61.6** |
| OpenVLA-OFT\_m（4-suite 混训） | 97.6 | 55.6 | 21.7 | 81.0 | 92.7 | 91.0 | 78.6 | 68.7 | **67.9** |
| RIPT-VLA | 97.5 | 55.2 | 31.2 | 77.6 | 88.4 | 91.6 | 73.5 | 74.2 | **68.4** |
| OpenVLA-OFT（分 suite 4 权重） | 97.1 | 56.4 | 31.9 | 79.5 | 88.7 | 93.3 | 75.8 | 74.2 | **69.6** |
| **OpenVLA-OFT+（Ours，含 Plus 训练集）** | — | **92.8** | 30.3 | **85.8** | **94.9** | **93.9** | **89.3** | **77.6** | **79.5**\* |

> \* 注：论文 `arXiv:2510.13626` Table 2 中 UniVLA Total 为 `42.9`、Ours 为 `79.5`（仓库 README 表格分别记为 `43.9` 与 `79.6`）；官方榜单不含 π₀.₅。

### 2. 论文核心结论

1. **相机视角与机械臂初态是最致命瓶颈**：几乎所有零样本 VLA 在这两维均暴跌 37–91 个百分点（如 OpenVLA 相机维 0.8%，π₀ 初态维 6.0%）。
2. **腕部相机是视觉鲁棒性的关键“救生索”**：去掉腕部相机后（`OpenVLA-OFT_w` vs `OpenVLA-OFT`），Camera 维度从 56.4% 断崖式跌至 10.4%，Sensor Noise 从 75.8% 跌至 49.9%。
3. **语言不敏感现象（退化为 VA 模型）**：语言维度看似降幅较小，实则是因为模型在很大程度上忽视语言指令——空指令测试几乎不掉分，而目标替换探测成功率趋近于零。
4. **组合扰动存在显著负交互**：两两叠加扰动（Table 8）时，如 `Camera + Robot` 联手可将成功率压低至 19.05%，远低于线性叠加预期。
5. **多样化数据增广立竿见影**：用 Plus 扰动轨迹混合微调后，`OpenVLA-OFT+` 相对基线 `OpenVLA-OFT_m` 总分提升 +11.6 pp，其中 Camera 维度从 55.6% 跃升至 92.8%（+37.2 pp）。

---

## 七、在 LIBERO-One 中的改动记录与运行

**从原始仓库到 LIBERO-One 的改动：**

- **`[修复上游 Bug]` + `[统一规范]` 剥离非语言任务的扰动参数后缀**（上游 issue **#65**、**#64**）：上游 `benchmark/__init__.py` 对全部 6 个非语言扰动维度都从带参数的文件名拼接指令，把 `view 0 0 100 2 352 initstate 0` 等元数据直接泄露进策略提示词（issue #65 实测这导致 π₀.₅ 在 Camera 子样本下降 8.08 pp）。`get_language()` 对全部 8,493 条非语言任务精确剥离 8 种后缀形态，使其与原版 LIBERO 训练指令逐字一致；同时原样保留 1,537 条 `_language_` 改写指令。
- **`[修复上游 Bug]` 虚拟后缀 BDDL 路径校验与噪声/雾效修复**（上游 issue **#60**）：Camera、Language、Robot、Noise 四个维度把扰动参数编码在虚拟 BDDL 文件名（`..._view_..._initstate_...bddl`）中，磁盘上并不存在该文件；`_bddl_exists()` 对此类虚拟路径跳过直接磁盘存在检查，转而校验底层基础 BDDL。同时修复 `wait=0` 时首帧未叠加传感器噪声的问题，并在 `resolution > 256` 时拦截雾效崩溃。
- **`[修复上游 Bug]` 默认排除损坏的 `libero_90` / `libero_mix`**：上游 `benchmark/__init__.py:242` 加载 `libero_90` 初态会抛出 `UnboundLocalError`；`--suites all` 严格仅覆盖 4 个官方 suite（10,030 任务 × 1 trial，`settle = 10`，`max_steps = 220/280/300/520`）。
- **`[打包与兼容]` 外部资产与依赖**：git 仓库内 `assets/` 为空，由 `scripts/copy_plus_assets.sh` 部署 HF `Sylvest/LIBERO-plus` 的 6.4 GB 资产包；`requirements-sim-extra.txt` 记录 `env_wrapper` 依赖的 `Wand==0.6.13`（需系统库 `libMagickWand`）。
- **上游说明**：issue **#76** 指出 Spatial 的 Objects Layout 任务数差异（312 vs 论文 Table 10 的 385）；issue **#61** 讨论 Sensor Noise 复现问题（Plus 的 "Sensor Noise" 实际是对 `agentview` 施加 5 种低通模糊/雾效，而非加性高斯噪声）；issue **#59** 报告部分 BDDL 的 `(:language ...)` 带有 LLM 提示词前言——默认 4-suite 评测面中有 1 条任务受影响（`libero_10` 的 `LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket_language_36.bddl`），为保持上游兼容按原文保留。

```bash
python -u simulation/run.py --env libero_bench --bench libero_plus --suites all \
  --output-dir runs/libero_plus --model-port 6102 --workers-per-node 16
```
