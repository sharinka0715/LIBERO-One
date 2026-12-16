# LIBERO-One

**LIBERO 家族的 all-in-one 评测仓库：11 个 LIBERO 衍生 benchmark 装在同一个环境里，
用同一套协议评测。**

[English](README.md)

📖 **文档站**：本地构建用 `bash docs/build.sh`（见 [docs/zh/](docs/zh/)），
也可以直接在 GitHub 上读 Markdown 源文件 —— 下面表格里的链接两种方式都有效。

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
| [`libero_orig`](docs/zh/benchmarks/libero_orig.md) | LIBERO | 原版四套件 | 2,000 |
| [`libero_plus`](docs/zh/benchmarks/libero_plus.md) | LIBERO-Plus | 7 维静态 OOD 鲁棒性 | 10,030 |
| [`libero_pro`](docs/zh/benchmarks/libero_pro.md) | LIBERO-PRO | 4 个官方维度的静态任务泛化 | 8,000 |
| [`libero_pro2`](docs/zh/benchmarks/libero_pro2.md) | LIBERO-Pro2.0 | 静态 + 运行时扰动（`all` / `--split test`） | 1,688 / 339 |
| [`libero_max`](docs/zh/benchmarks/libero_max.md) | LIBERO-MAX | **执行中途**的事件（配对 Base/Dynamic） | 8,000 对<br>= 16,000 |
| [`libero_safe`](docs/zh/benchmarks/libero_safe.md) | SafeLIBERO | 安全约束下的任务完成（Level I & II） | 1,600 |
| [`libero_tl`](docs/zh/benchmarks/libero_tl.md) | LIBERO-OOD | 任务级 OOD（`goal_ood` + `spatial_ood`） | 1,000 |
| [`libero_para`](docs/zh/benchmarks/libero_para.md) | LIBERO-Para | 指令改写的鲁棒性（PRIDE 指标） | 4,092 |
| [`libero_cf`](docs/zh/benchmarks/libero_cf.md) | VLA-CF | 反事实指令的忠实度 | 3,250 |
| [`libero_dyn`](docs/zh/benchmarks/libero_dyn.md) | LIBERO-Dynamic | 移动平台上的操作（`--speeds` 可跑 3 档速度） | 600 / 1,800 |
| [`libero_rec`](docs/zh/benchmarks/libero_rec.md) | LIBERO-RECOVER | 从失败状态恢复（张开 + 闭合夹爪开局） | 48,030 |

全部可用**原始 LIBERO checkpoint 零样本评测**，不需要额外训练数据。
11 个变体总览与默认规模见 [docs/zh/variants.md](docs/zh/variants.md)，各基准的详细改动记录与论文官方基线见
[docs/zh/benchmarks/index.md](docs/zh/benchmarks/index.md)。

## 快速开始

```bash
# 1. 建 conda 环境
export LIBERO_ONE_CONDA=$HOME/miniforge3
bash scripts/setup_sim_env.sh

# 2. clone + 改名安装 10 个包 + 配置 MAX overlay，并打上必需补丁
bash scripts/install_all.sh

# 3. 下外部数据（Plus 的 assets 有 6.4 GB，见 docs/zh/running.md）
bash scripts/download_hf_data.sh

# 4. 用自带的零动作策略验证整条链路（使用仿真环境的 python）
tools/local_e2e.sh libero_orig /tmp/e2e 6101 \
  --suites libero_spatial --task-ids 0 --num-trials 1 --workers-per-node 1 \
  -- "$LIBERO_ONE_CONDA/envs/liberofam/bin/python" -u models/client_example.py --exec-steps 10 --horizon 10
```

详细步骤见 **[docs/zh/running.md](docs/zh/running.md)**。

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

## 文档

| 文档 | 内容 |
|---|---|
| [docs/zh/running.md](docs/zh/running.md) | 安装、下载数据、跑评测、接模型、汇总、吞吐配比 |
| [docs/zh/variants.md](docs/zh/variants.md) | **接入的 11 个变体**与默认 suite / 任务 / episode 规模总览 |
| [docs/zh/conventions.md](docs/zh/conventions.md) | **跨 bench 统一与规范**：图像朝向（`rot180` / `vflip`）、指令来源、`max_steps`、逐 bench 沉降及共性打包兼容改动 |
| [docs/zh/benchmarks/index.md](docs/zh/benchmarks/index.md) | **Benchmark 逐项介绍（11 篇完整档案）**：每个 bench 测什么、规模、训练集、相对原版改动、凸显能力、论文官方基线及 LIBERO-One 改动记录 |
| [docs/zh/results.md](docs/zh/results.md) | **基准校验结果**：经严格核验的 `libero_orig` 端到端校准成绩 |

## 关于结果的说明

[docs/zh/results.md](docs/zh/results.md) 仅保留经严格核验的 `libero_orig` 复现成绩
（π₀.₅-LIBERO `96.85%`、FastWAM `96.05%`、π₀-LIBERO `91.85%`），用于端到端校验本仓库
与 openpi 官方 `96.85%` 基准的一致性。**模型接入代码不在本仓库内。** 其余 10 个
benchmark 均已整理好官方基线与最终统一协议，待按当前版本重新评测。

## License 与引用

本仓库自研部分（`integration/` `simulation/` `models/` `scripts/` `tools/`
`cloud/` 和文档）采用 MIT，见 [LICENSE](LICENSE)。

**11 个 benchmark 各有自己的 license 与引用要求。** `scripts/install_all.sh`
从各自的上游仓库 clone，本仓库不随附完整上游代码仓库、模型权重或数据集（少量内联
改编辅助函数已在 [NOTICE](NOTICE) 中注明出处）。使用某个 bench 时请引用它自己的
论文 —— 上游清单见 [NOTICE](NOTICE)，论文对应关系见 [docs/zh/variants.md](docs/zh/variants.md)。
