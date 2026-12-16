# LIBERO-Dynamic（`libero_dyn`）

| 项目 | 说明 |
|---|---|
| **别名** | `libero_dyn` |
| **论文** | *LIBERO-Dynamic: Benchmarking Robotic Manipulation in Dynamic Environments*（[arXiv:2610.24579](https://arxiv.org/abs/2610.24579)） |
| **上游仓库** | `renshaojie233/LIBERO-Dynamic`（锁定提交 `fd459616`） |
| **核心定位** | **物理接触驱动的持续运动目标** + **显式推理延迟建模** + **同步/异步执行策略**综合动态操作基准 |
| **默认规模** | 40 任务 × 3 运动族 × 5 轨迹 = **600 配置**（沿用上游逐配置原生速度，如 `0.06`/`0.055`/`0.035`/`0.03 m/s` 或 `0.18–0.21 rad/s`）；配合 `--speeds 0.03 0.06 0.09` 展开为论文完整 **1,800 episodes** |
| **训练集** | 主协议零样本；另发布**可选**严格非评测动态训练集（1,800 条动态轨迹，HF `rsj2003/libero-dynamic-strict-nonbenchmark-1800`） |
| **核心指标** | 按速度档位（`0.03 / 0.06 / 0.09 m/s`）× 运动族 × 执行模式分格报告 SR（%）及时间/路径/推理效率（`E_T / E_P / E_I`） |

---

## 一、测的是什么

**LIBERO-Dynamic** 瞄准传统仿真评测中两大脱离现实的假设：**假设世界在操作期间静止不动**，以及**假设策略推理零耗时（推理期间世界暂停）**。

该基准把原版 LIBERO 的全部 40 个标准任务搬到**持续物理运动**的工作环境中：目标物体放在由隐藏物理载台驱动的运动平台上（或抽屉/炉灶沿轨移动），靠真实的 MuJoCo 接触摩擦随平台持续移动；与此同时，仿真器显式模拟模型的**标定推理延迟 τ**——策略思考期间物理世界照常向前推进，全面检验动态追踪、观测过时耐受度与动作块调度策略。

---

## 二、任务规模、运动族与执行方案

### 1. 评测网格（600 配置 × 3 速度 = 1,800 episodes）

- **基础任务**：全部 **40 个**标准 LIBERO 任务（`spatial / object / goal / 10` 各 10 个）。
- **3 种运动族（并非速度档位）**：
  - `l1`：**直线往返（Linear ping-pong）**（200 配置）
  - `l2`：**曲线样条（Catmull-Rom spline）**（200 配置）
  - `l3`：**多路点折线（Multi-waypoint zigzag）**（200 配置）
- **轨迹与速度**：每 `(任务, 运动族)` 配 **5 条人工审核轨迹**（`traj00`–`traj04`），合 **600 个配置**；叠加 **3 档线速度**（`0.03`、`0.06`、`0.09 m/s`），构成论文全部跨模型与执行策略对比共享的 **1,800 episodes** 固定总体（`max_steps = 600`）。

### 2. 三种官方执行方案（`realtime_eval/runtime.py`）

| 执行方案 | 物理时钟与机械臂行为 | LIBERO-One CLI 参数 |
|---|---|---|
| **1. 同步零延迟（Sync Zero-Latency）** | 推理耗时视为 0 ms，队列耗尽时瞬时获取下一块动作，作为理想延迟上限对照 | `--exec-mode sync --latency-ms 0` |
| **2. 同步标定延迟（Sync Hold）** | 队列耗尽时发起请求，推理耗时 `τ` 期间**机械臂冻结保持当前位姿，但世界与移动平台按精确连续物理时间推进** | `--exec-mode sync --latency-ms <ms>` |
| **3. 异步动作队列（Async Queue）** | 动作执行与下一次推理并行重叠；队列剩余达 `ceil(K × threshold)` 时提前触发预取，新旧重叠动作以 `0.3/0.7` 融合，队列下溢时默认冻结机械臂等待 | `--exec-mode async --latency-ms <ms>` |

> 论文另对比了服务端实时动作块条件化（`RTC`）及独立延迟感知模型 `VLASH`。

---

## 三、是否有额外训练集与训练协议

- **主评测协议（零样本）**：论文主表 6 个策略（`π₀.₅`、`FastWAM-Joint`、`VLA-JEPA`、`FastWAM`、`π₀`、`OpenVLA-OFT`）全部使用**静态 LIBERO 预训练/官方权重零样本评测**，不经动态数据训练。
- **可选动态微调训练集**：作者通过回放成功静态演示并按目标实时位移做末端补偿、再经 6 项严格物理稳定性检验（表 3）过滤，生成了 9,000 条动态轨迹（5 个运动相位）；剔除评测相位后，从其余 4 个相位均衡抽取 **1,800 条严格非评测动态轨迹（284,502 帧 @ 20 Hz）**，发布于 HF [`rsj2003/libero-dynamic-strict-nonbenchmark-1800`](https://huggingface.co/datasets/rsj2003/libero-dynamic-strict-nonbenchmark-1800)（以及 9 个微调权重 `rsj2003/libero-dynamic-paper-models`）。

---

## 四、相对于原版 LIBERO 改了什么

1. **物理接触载台驱动（非瞬移）**：保留原版 40 个 BDDL 与初始状态；在 **570** 条 preview 自由物体场景下注入仅与对应目标建立接触对的隐藏载台（`physical_conveyor_patch`），以 **500 Hz（0.002 s）物理子步** 靠真实摩擦力、惯性与滑移带动目标运动（`zigzag_waypoints`、`polynomial_spline`）；在 **30** 条 `carrier='none'` wrapper 场景下对固定件/刚体施加平滑运动学轨迹（其中 15 条为平移运动 `body_translation_zigzag_waypoints` / `body_translation_polynomial_spline`，15 条为由 `alpha_yaw_rad_per_s` 驱动的绕轴旋转 `body_yaw_pingpong` / `body_yaw_polynomial_spline` / `body_yaw_zigzag_waypoints`）。
2. **专用正式物理沉降与预运动流程**：对齐上游 `apply_reviewed_old_physics_profile`，`570` 条 preview 物理载台路径执行 `SETTLE_STEPS = 80` → `PLATFORM_SETTLE_STEPS = 40` → `WARMUP_STEPS = 10`（平台锁止执行零动作）→ `PRE_POLICY_DYNAMIC_STEPS = 40`（总计约 **4.500 s** 初始仿真时间），`30` 条 `carrier='none'` wrapper 路径跳过额外载台阶段直接执行预热与 40 步预运动（总计约 **2.500 s**），再交由策略以 20 Hz 控制最多 **600 步**。
3. **实时解耦时钟引擎（Realtime Runtime V2）**：将 500 Hz 物理推进、20 Hz 策略控制与标定推理延迟（如空载 RTX 5090 测得的固定 `τ`）完全解耦，并记录稳态队列下溢率、末端加速度、动作平滑度及时间/路径/推理效率指标。

---

## 五、凸显模型什么能力

- **动态预测与实时闭环伺服能力**：目标持续移动时，只会对静态单帧做“开环长动作块回放”的策略必然抓在物体离开后的空位上。
- **推理速度与动作块视野 `K` 的工程耦合**：推理越慢（延迟 `τ` 越大），无下溢所需的最小动作块临界长度 `K*` 越长，导致动作越陈旧、越难追上高速目标。
- **时序历史输入对运动估计的价值**：单帧策略无法从一张静态图直接看出目标的速度与运动方向，而引入历史帧 + 历史动作输入可让策略隐式估计目标速度并提前预判拦截点。

---

## 六、论文原始汇报的模型成功率与主要结论

### 1. 论文 Table 2 & Table 4：6 个静态预训练策略异步评测（1,800 ep，各模型最佳实测 `K*`）

| 模型 | 标定 `τ` (ms) | `K*` | 静态基线 (%) | **0.03 m/s** | **0.06 m/s** | **0.09 m/s** | **总 SR (%)** | 保持率 Ret. (%) | L1 / L2 / L3 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **π₀.₅ (JAX)** | 60 | 4 | 96.9 | **64.8** | **57.5** | **51.2** | **57.8** | **59.6%** | 62.7 / 51.2 / 59.7 |
| **FastWAM-Joint** | 64 | 8 | 98.5 | 49.3 | 39.5 | 33.0 | **40.6** | 41.2% | 45.2 / 36.3 / 40.3 |
| **VLA-JEPA** | 56 | 4 | 97.2 | 41.0 | 37.5 | 28.7 | **35.7** | 36.7% | 39.3 / 33.3 / 34.5 |
| **FastWAM** | 63 | 8 | 97.6 | 34.2 | 32.5 | 29.5 | **32.1** | 32.9% | 34.8 / 29.8 / 31.5 |
| **π₀ (JAX)** | 57 | 8 | 94.2 | 36.2 | 32.7 | 25.7 | **31.5** | 33.4% | 37.5 / 27.5 / 29.5 |
| **OpenVLA-OFT** | 93 | 4 | 97.1 | 34.3 | 26.8 | 20.7 | **27.3** | 28.1% | 30.8 / 25.0 / 26.0 |

### 2. 论文 Table 5：执行策略对比（固定 `π₀.₅ PyTorch` 权重，1,800 ep；VLASH 为独立延迟感知参考）

| 执行策略 | `τ` (ms) | 最佳 `K` | 0.03 m/s | 0.06 m/s | 0.09 m/s | **总 SR (%)** |
|---|---:|---:|---:|---:|---:|---:|
| VLASH（独立延迟感知参考） | 104 | 4 | 65.7 | 54.7 | 46.0 | **55.4** |
| **Sync Hold（零延迟上限）** | 0 | 8 | 57.7 | 49.8 | 43.7 | **50.4** |
| **Async Queue（异步队列）** | 147 | 6 | 55.7 | 45.2 | 44.3 | **48.4** |
| **Sync Hold（标定延迟）** | 147 | 10 | 48.7 | 42.5 | 38.0 | **43.1** |
| RTC (`fixed=10`) | 170 | 16 | 44.7 | 38.3 | 30.5 | **37.8** |

### 3. 论文 Table 8：动态数据微调与历史上下文增益（异步执行，1,800 ep）

- **π₀.₅ (JAX)**：静态 `57.8%` → 动态单训 `59.6%`（1,500 步）→ **动静混训 `69.3%`**（3,000 步）；
- **History FastWAM-Joint（5 帧观测 + 16 动作前缀）**：静态 `45.4%` → **动态微调 `67.1%`**（+21.7 pp，实机追车与传送带任务同样大幅领先单帧版本）。

### 4. 论文核心结论

1. **所有静态高分策略在动态世界均大幅失血**：静态高达 94%–98.5% 的 6 个模型在异步动态评测下全部跌至 **27.3%–57.8%**，且随速度从 `0.03` 升至 `0.09 m/s` 单调下降；曲线轨迹（`l2`）普遍最难。
2. **异步执行优于同步等待，但受限于无下溢临界块长 `K*`**：在同等 147 ms 推理时延下，异步队列（48.4%）显著优于同步等待（43.1%）并逼近零延迟同步（50.4%）；当 `K` 小于临界点时队列频繁下溢导致成功率骤降（如 π₀.₅ JAX 在 `K=1` 仅 2.67%），跨越临界点后越短的 `K` 闭环越及时、效果越好。
3. **动态演示微调 + 历史时序输入带来跨越式提升**：仅靠单帧静态模型难以推断物体速度，引入多帧历史输入与动态数据微调可把 FastWAM-Joint 从 40.6% 推升至 67.1%。

---

## 七、在 LIBERO-One 中的改动记录与运行

**从原始仓库到 LIBERO-One 的改动：**

- **`[修复上游 Bug]` 正式物理 profile 与物理动态步进**（`scripts/eval_dynamic_libero_style.py`）：对齐上游 `apply_reviewed_old_physics_profile`，配置 `preview_compatible_eval=True`、`preview_compatible_scope="all"`、`keep_static_support_contact=True`、`static_support_clearance_m=0.001`、`SETTLE_STEPS=80`、`PLATFORM_SETTLE_STEPS=40`、`WARMUP_STEPS=10`（经 `step_with_platform_hold` 执行 `np.zeros(7)`）、`PRE_POLICY_DYNAMIC_STEPS=40` 及 `control_freq=20`；策略执行阶段调用 `step_with_physical_dynamic` 及所需的每步状态同步。
- **`[修复上游 Bug]` 路由与补齐 30 条 `carrier='none'` 场景钩子**：按上游 `should_use_preview_compatible_eval()` 将 30 条 `carrier='none'` 场景路由至 `env_wrapper` 路径（并补全上游平台停放与固定物承载乘客钩子，避免 preview 载具覆盖崩溃），在 preview 路径上隔离 `LIBERO_DYNAMIC_CONFIG`，同时分离记录线速度（`configured_speeds_mps`）、角速度（`configured_angular_speeds_rad_s`）及请求/实际物理推进延迟。
- **`[统一规范]` 真实三速网格、三种官方执行方案与 `max_steps`**：设置 `max_steps = 600`（`eval_dynamic_libero_style.py:1101`）；`--speeds 0.03 0.06 0.09` 同时改写深拷贝 `item["task_cfg"]`（570 条 preview 路径）与 wrapper 临时 YAML（30 条 wrapper 路径，并关闭冲突的上游原生日志）。严格对齐上游 `realtime_eval/runtime.py` 支持全部三种官方评测方案：（1）同步零延迟（`--exec-mode sync --latency-ms 0`），（2）同步标定连续物理延迟（`--exec-mode sync --latency-ms <S>`），（3）异步动作队列 + 标定延迟（`--exec-mode async --latency-ms <S>`，对齐 `ceil(K*threshold)` 触发边界、`0.3/0.7` 重叠融合与 `freeze_robot_on_underflow`）；汇总脚本按完整协议与速度档位分组输出。

```bash
# 完整 3 速度（1,800 ep）+ 异步标定延迟（如 60 ms）
python -u simulation/run.py --env libero_dynamic --speeds 0.03 0.06 0.09 \
  --exec-mode async --latency-ms 60 --output-dir runs/libero_dyn_async60 \
  --model-port 6110 --workers-per-node 16

# 同步零延迟 / 同步标定延迟只需切换 --exec-mode sync --latency-ms 0 或 <ms>
```
