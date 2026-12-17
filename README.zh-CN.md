<div align="center">

<h1>LIBERO-One</h1>

<p>
  <strong>LIBERO 家族一站式统一评测套件</strong><br>
  11 个 LIBERO 基准 · 1 套 Python 环境 · 1 套统一协议 · 默认 96,290 条 Rollout
</p>

<p>
  <a href="https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/"><img src="https://img.shields.io/badge/%E6%96%87%E6%A1%A3%E7%AB%99-LIBERO--One-4F46E5?style=flat-square&logo=readthedocs&logoColor=white" alt="文档站"></a>
  <a href="https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/variants.html"><img src="https://img.shields.io/badge/Benchmarks-11%20%E4%B8%AA%20LIBERO%20%E5%8F%98%E4%BD%93-2563EB?style=flat-square" alt="11 个变体"></a>
  <img src="https://img.shields.io/badge/%E9%BB%98%E8%AE%A4%E8%A7%84%E6%A8%A1-96%2C290%20Rollouts-059669?style=flat-square" alt="96,290 Rollouts">
  <img src="https://img.shields.io/badge/MuJoCo-3.3.2%20%7C%20robosuite%201.4.0-D97706?style=flat-square" alt="MuJoCo 3.3.2">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License: MIT"></a>
</p>

<p>
  📖 <a href="https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/"><strong>文档</strong></a> &nbsp;|&nbsp;
  🚀 <a href="#快速开始"><strong>快速开始</strong></a> &nbsp;|&nbsp;
  🇺🇸 <a href="README.md"><strong>English</strong></a>
</p>

<p>
  <img src="assets/teaser.png" alt="LIBERO-One 整体架构与 11 个接入基准" width="100%">
</p>

</div>

---

## 概览

LIBERO 的衍生 benchmark 已经有几十个，但它们是几十个独立的 fork：包名都叫
`libero`，依赖的 robosuite / mujoco / numpy 版本互不兼容，装一个会覆盖另一个。

更麻烦的是**评测协议不一致** —— 指令从哪里取、episode 上限多少、reset 后沉降
几步、图像要不要翻转，每个仓库都不同，有的还和自己 README 写的不一样。
结果是同一个 checkpoint 在两个 bench 上的成功率没法直接比较。

这个仓库解决这件事：

| | |
|---|---|
| **包共存** | 10 个 fork 改名装进同一个 Python 环境（外加 LIBERO-MAX 独立 overlay），共用 `robosuite==1.4.0` / `mujoco==3.3.2` / `numpy==1.26.4` |
| **协议统一** | 图像朝向（`rot180` / `vflip`）、指令来源、`max_steps`、逐 bench 沉降、观测键、动作维度全部对齐，每处有意保留的差异都记录在案 |
| **分布式评测** | CPU 跑仿真、GPU 跑推理，一个模型端可服务多个环境 worker |
| **模型无关** | 仓库仅附零动作示例客户端，不含已训练模型实现或权重；策略只需实现 `predict(obs, task_description)` |

## 接入的 11 个变体

| 别名 | Benchmark | 测什么 | episode |
|---|---|---|---:|
| [`libero_orig`](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/benchmarks/libero_orig.html) | LIBERO | 原版四套件 | 2,000 |
| [`libero_plus`](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/benchmarks/libero_plus.html) | LIBERO-Plus | 7 维静态 OOD 鲁棒性 | 10,030 |
| [`libero_pro`](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/benchmarks/libero_pro.html) | LIBERO-PRO | 4 个官方维度的静态任务泛化 | 8,000 |
| [`libero_pro2`](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/benchmarks/libero_pro2.html) | LIBERO-Pro2.0 | 静态 + 运行时扰动（`all` / `--split test`） | 1,688 / 339 |
| [`libero_max`](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/benchmarks/libero_max.html) | LIBERO-MAX | **执行中途**的事件（配对 Base/Dynamic） | 8,000 对<br>= 16,000 |
| [`libero_safe`](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/benchmarks/libero_safe.html) | SafeLIBERO | 安全约束下的任务完成（Level I & II） | 1,600 |
| [`libero_tl`](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/benchmarks/libero_tl.html) | LIBERO-OOD | 任务级 OOD（`goal_ood` + `spatial_ood`） | 1,000 |
| [`libero_para`](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/benchmarks/libero_para.html) | LIBERO-Para | 指令改写的鲁棒性（PRIDE 指标） | 4,092 |
| [`libero_cf`](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/benchmarks/libero_cf.html) | VLA-CF | 反事实指令的忠实度 | 3,250 |
| [`libero_dyn`](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/benchmarks/libero_dyn.html) | LIBERO-Dynamic | 移动平台上的操作（`--speeds` 可跑 3 档速度） | 600 / 1,800 |
| [`libero_rec`](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/benchmarks/libero_rec.html) | LIBERO-RECOVER | 从失败状态恢复（张开 + 闭合夹爪开局） | 48,030 |

全部可用**原始 LIBERO checkpoint 零样本评测**，不需要额外训练数据。
11 个变体总览与默认规模见[接入的变体](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/variants.html)，各基准的详细改动记录与论文官方基线见[逐项基准档案](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/benchmarks/index.html)。

## 快速开始

```bash
# 1. 建 conda 环境
export LIBERO_ONE_CONDA=$HOME/miniforge3
bash scripts/setup_sim_env.sh

# 2. clone + 改名安装 10 个包 + 配置 MAX overlay，并打上必需补丁
bash scripts/install_all.sh

# 3. 下外部数据（Plus 的 assets 有 6.4 GB，详见文档站「安装与运行」）
bash scripts/download_hf_data.sh

# 4. 用自带的零动作策略验证整条链路（使用仿真环境的 python）
tools/local_e2e.sh libero_orig /tmp/e2e 6101 \
  --suites libero_spatial --task-ids 0 --num-trials 1 --workers-per-node 1 \
  -- "$LIBERO_ONE_CONDA/envs/liberofam/bin/python" -u models/client_example.py --exec-steps 10 --horizon 10
```

详细步骤见文档站 **[安装与运行](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/running.html)**。

## 接入自己的模型

策略只需实现一个方法，其余（组网、派发、重试、断点续跑、汇总）由框架负责：

```python
class MyPolicy:
    def predict(self, obs, task_description) -> np.ndarray:  # [T, 7], T >= exec_steps
        img   = obs["images"]["agentview"]             # HWC uint8，已按 --flip 处理
        wrist = obs["images"]["robot0_eye_in_hand"]
        eef   = obs["state"]["robot0_eef_pos"]         # proprio 原始字段，未翻转
        ...
        return chunk   # [dx, dy, dz, rx, ry, rz, gripper]（OSC 增量轴角旋转向量，gripper -1=开/+1=合）
```

照 `models/client_example.py` 改两处即可：替换策略类，把 `--exec-steps`
设成**你的模型官方评测用的 replan_steps**。

## 两个最容易踩的坑

> **图像朝向（`--flip`）必须和你的训练预处理一致。** 支持两种模式：默认 `rot180`
> （`img[::-1, ::-1]`，对应 `lerobot/libero` 等社区主流 LIBERO 训练数据）与
> `vflip`（`img[::-1, :]`，正立无镜像的物理视角）。用错不会报错，但成功率接近归零。
> 注意在 `rot180` 下，画面左右与指令里的 left/right **相反** —— 在 180° 数据上训练的
> 策略会学到这一映射，但策略之外的显式空间推理必须考虑这一点。

> **不要自己统计 `results.jsonl`。** 它是追加写的，含重复 key（resume 重跑）、
> 崩溃占位行、并发产生的半行碎片。用 `tools/summarize.py`，漏掉去重会让成功率
> 算低几十个点。

## 文档站

完整中英文文档托管在 **[https://sharinka0715.github.io/LIBERO-One](https://sharinka0715.github.io/LIBERO-One)**（[中文首页](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/)）：

| 页面 | 内容 |
|---|---|
| [安装与运行](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/running.html) | 安装、下载数据、跑评测、接模型、汇总、吞吐配比 |
| [接入的变体](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/variants.html) | **接入的 11 个变体**与默认 suite / 任务 / episode 规模总览 |
| [跨 bench 统一与规范](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/conventions.html) | 图像朝向（`rot180` / `vflip`）、指令来源、`max_steps`、逐 bench 沉降及共性打包兼容改动 |
| [Benchmark 逐项介绍](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/benchmarks/index.html) | **11 篇完整档案**：每个 bench 测什么、规模、训练集、相对原版改动、凸显能力、论文官方基线及 LIBERO-One 改动记录 |
| [评测结果](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/results.html) | **π₀.₅**（`pi05_libero`）与 **FastWAM**（`libero_uncond_2cam224`）全套 11 个 benchmark 零样本实测对比（各 97,490 回合）及 `libero_orig` 校准结果 |

## 关于结果的说明

文档站[评测结果](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/results.html)已发布 **π₀.₅**（`pi05_libero`）与 **FastWAM**（`libero_uncond_2cam224`）
在最终统一协议下的全套 11 个 benchmark 零样本实测对比（各 97,490 回合，零基础设施崩溃）：
`libero_orig`（`97.15%` / `96.30%`）、`libero_plus`（`85.60%` / `70.65%`）、
`libero_pro`（`59.05%` / `44.62%`）、`libero_pro2`（`S 71.8% D 68.9%` / `S 58.5% D 61.5%`）、
`libero_max`（`Δ −14.50 pp` / `Δ −25.80 pp`）、`libero_safe`（TSR `59.75%` / `28.88%`）、
`libero_tl`（`37.50%` / `15.60%`）、`libero_para`（PRIDE `62.55` / `44.99`）、
`libero_cf`（S F./B. `13.93/62.45` / `8.00/47.35`）、`libero_dyn`（`59.89%` / `33.50%`）、
`libero_rec`（4 训练内套件 `59.50%` / `48.92%`；5 套件 `43.56%` / `34.13%`），
以及 `libero_orig` 上 π₀（`91.85%`）的校准成绩与逐项论文差异解析。**模型接入代码与权重不在本仓库内。**

## License 与引用

本仓库自研部分（`integration/` `simulation/` `models/` `scripts/` `tools/`
`cloud/` 和文档）采用 MIT，见 [LICENSE](LICENSE)。

**11 个 benchmark 各有自己的 license 与引用要求。** `scripts/install_all.sh`
从各自的上游仓库 clone，本仓库不随附完整上游代码仓库、模型权重或数据集（少量内联
改编辅助函数已在 [NOTICE](NOTICE) 中注明出处）。使用某个 bench 时请引用它自己的
论文 —— 上游清单见 [NOTICE](NOTICE)，论文对应关系见[接入的变体](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/variants.html)。
