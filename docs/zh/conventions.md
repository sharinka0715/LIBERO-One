# 跨 bench 的统一与规范

11 个变体各自改过 LIBERO 的不同部分，直接拼在一起无法比较。本文记录我们
统一了什么、在哪些地方必须保留差异，以及每条约定的实测依据。

**为什么重要**：这些约定决定成功率能否跨 bench、跨模型比较。其中
**图像朝向**和**指令来源**配错会严重压低或扭曲成绩，且不会抛异常。


## 全家族统一的六条

实现在 `integration/libero_one.py`，所有 bench 走同一条路径。
**reset 后的沉降刻意不在这张表里**——它按各 bench 自己的评测脚本走，见
[下面那节](#reset-后沉降按-bench-各自的来不统一)。

| 项目 | 统一取值 | 依据 |
|---|---|---|
| 图像朝向 | `--flip rot180`（`[::-1, ::-1]`，默认）或 `--flip vflip`（`[::-1, :]`） | `rot180` 与主流 LIBERO 训练数据（`lerobot/libero`、OpenVLA / openpi / FastWAM）一致；`vflip` 提供正立无镜像视角，供在正立图像上训练的模型使用 |
| 语言 / state / action | **永不翻转** | 指令描述物理场景；动作下在真实坐标系里 |
| 控制频率 | 20 Hz | 11 个包一致（`libero_dyn` 中显式锁定为 20 Hz） |
| 动作维度 | 7 维 `[dx,dy,dz,rx,ry,rz,gripper]`，其中 `[rx,ry,rz]` 为 robosuite OSC 世界系归一化**增量轴角旋转向量**（非欧拉角），gripper −1=open / +1=close / 0=hold | robosuite 1.4.0 `controllers/osc.py`（`axisangle2quat`） |
| 相机 | `agentview` + `robot0_eye_in_hand`，默认 256×256（`--resolution` 可调） | 标准 LIBERO 渲染分辨率 |
| 成功判定 | 各 bench 自身的判定逻辑（`env.check_success()` 或 CF 条件库） | 完整保留各 bench 官方语义 |

客户端观测契约（`EpisodeEnvBase._standardize_obs`）：`obs["images"]` 固定包含
`agentview` 与 `robot0_eye_in_hand`（HWC `uint8`），`obs["state"]` 包含仿真器提供的
`robot0_*` 本体感知字段（如 `robot0_eef_pos`、`robot0_eef_quat`、`robot0_gripper_qpos`、
`robot0_joint_pos`），永不翻转。

## 图像朝向（`rot180` 与 `vflip`）

MuJoCo 的 OpenGL 渲染缓冲原点在左下角，因此 robosuite 返回的原始帧天然上下颠倒
（上游 LIBERO issue #11）。LIBERO-One 通过 `--flip` 仅提供**两种**图像朝向模式：

- **`rot180`（默认）**：`img[::-1, ::-1]`，即 180° 中心旋转。与 MuJoCo 原点叠加后
  等价于水平镜像（`raw[::-1, ::-1] == T[:, ::-1]`，`T` 为相机真实画面）。这与主流
  LIBERO 训练数据（`lerobot/libero`）及 OpenVLA / openpi / FastWAM 官方评测脚本一致，
  但**画面上的左对应语言指令中的 right**。
- **`vflip`**：`img[::-1, :]`，仅做上下翻转，得到正立且无左右镜像的真实相机画面
  （`T`）。仅用于明确在正立无镜像图像上训练的策略。

**受影响的只有像素数组。** 世界坐标、机器人基座坐标系（+x 前 / +y 左 / +z 上，
仍是右手系）、动作空间、obs 里的物体坐标与成功判定均不变。

> **必须与训练预处理一致**：用 `vflip` 评测在 `rot180` 数据上训练的策略（或反之）
> 会导致左右整体颠倒且不报错，成功率直接归零。策略之外的一切显式空间推理（VLM 规划、
> 外部 grounding、人工看图核对）在 `rot180` 模式下都必须考虑水平镜像关系。

## 指令来源：默认与标准 LIBERO 训练数据对齐

默认来源为**文件名派生**（`grab_language_from_filename`：去场景前缀、下划线换空格）。
这与原版 LIBERO 的 `task.language` 以及 openpi / FastWAM / OpenVLA 等标准 LIBERO
训练数据完全一致。

> 原版 BDDL 正文里的 `:language` 字段措辞与文件名不同（如 `"Pick the akita black bowl..."`
> vs `"pick up the black bowl..."`），因此**仅在 benchmark 有意扰动语言时才读取 BDDL 或动态指令**。

| bench / suite | 来源 | 原因 |
|---|---|---|
| `libero_plus` 与 `libero_max` 非语言扰动任务 | `task.language` **剥离 8 类扰动后缀** | 上游把扰动参数拼进了非语言提示词（Plus issue #65）。剥离后恢复 8,493 条 Plus 非语言任务与 4,800 条 MAX Plus 底座非语言任务的训练原文（MAX 的 800 条 Plus 语言任务与 2,400 条 PRO manifest 指令原样保留，另提供 `--instruction raw` 对照） |
| `libero_plus` 语言改写任务（1,537，名含 `_language_`） | `task.language` 原样 | 注册表已返回改写后的 BDDL 文本，即该维度测试目标 |
| `libero_pro` 的 `*_lan`、`*_task` | **改读 BDDL `:language`** | 扰动只写进 BDDL 正文而文件名未变（上游 issue #14 / #27）；`*_object` 与 `*_swap` 保持文件名派生 |
| `libero_pro2` 静态 / 运行时 case | 非语言类用文件名派生；`S21` / `D20` 用**实时 `env.language_instruction`** | 非语言类与标准训练指令对齐；`S21` 在 reset 时读改写指令，`D20` 在回合中通过 `current_task_description()` 逐帧同步变更后的指令 |
| `libero_para` 基础 suite / `libero_para` suite | 基础 suite 强制文件名派生；`libero_para` 读 BDDL | 上游把基础 suite 也改成了读 BDDL，改回文件名派生以与原版可比；`libero_para` 保留 4,092 条改写指令 |
| `libero_rec` | `annotation["task"]` | 与原版 LIBERO 文件名训练指令 100% 一致，避免失败快照 BDDL `:language` 的措辞偏移 |

`tools/verify_lang_fix.py` 对各已注册包（含 Plus 1,537 条 `_language_` 改写与
PRO `*_lan` / `*_task`）对照原版文件名基线做审计；注意上游 Plus 中有 1 条默认清单
任务（`libero_10` `_language_36`，issue #59）原文自带 LLM 提示词前缀，按兼容原则保留。

## episode 长度：规范表 + 「仓库有规范的用它」

**基线规范表**（源自 openpi `examples/libero/main.py`，注释写明是「最长训练 demo
的步数 + 余量」）：

| 基础 suite | max_steps | 最长训练 demo |
|---|---:|---:|
| `libero_spatial` | 220 | 193 |
| `libero_object` | 280 | 254 |
| `libero_goal` | 300 | 270 |
| `libero_10`（long） | 520 | 505 |

规则：**bench 仓库自己有规范的用它，没有的套上表**（按 suite 名归入基础 suite）。
沉降步数**不统一**，见下一节。

这与部分模型的官方评测脚本有所不同，需注意其影响：

- openpi 官方评测用的就是这张表 → 它的数字可直接和论文/README 比。
- **FastWAM 官方评测用 400/400/400/700**（`eval_libero_single.py` 的 `_get_max_steps`），
  `num_steps_wait` 用 30。统一后它少了 100~180 步余量，成功率可能略低于 README 中
  `optional_idm` 的 98.55%。要对齐其步数与沉降参数时加
  `--num-steps-wait 30 --max-steps-by-suite libero_spatial=400,libero_object=400,libero_goal=400,libero_10=700`。

以下六个 bench 上游自有步数上限，直接沿用其仓库规范（见 `integration/libero_one.py`
的 `OVERRIDE_MAX_STEPS`）：

| bench | 取值 | 出处 |
|---|---|---|
| `libero_cf` | spatial / spatial_focused / **ood** 均 220，object 280，**long 500** | `eval/main_cf.py:100-109` |
| `libero_para` | 固定 300 | `eval_scripts/examples/eval_pi05.py:281` |
| `libero_tl` | spatial / goal OOD 均为 300（"ood has longer movement"），object 280 | `examples/libero/main.py` |
| `libero_safe` | 300，但 `safelibero_long` 为 **550** | `main/main_aegis.py:78-87` |
| `libero_dyn` | 固定 600 | `scripts/eval_dynamic_libero_style.py:1101` |
| `libero_rec` | **固定 520** | `eval_libero_custom_scene.py:40` |

> 说明：`libero_para` 与 `libero_rec` 内的 `configs/eval/default.yaml` 写有
> `max_steps: 600`，那是继承自原版 LIBERO 的 lifelong 训练配置，不在评测路径上。

## reset 后沉降：按 bench 各自的来，不统一

设好初始状态后，先让策略空转几步，等掉落的物体静止。**本仓库不统一这一步**：
每个 bench 用它自己评测脚本里的值，因为那才是它公布数字所用的协议。沉降步
一律不计入 `max_steps`。

实现在 `integration/libero_one.py` 的 `SETTLE_STEPS` / `settle_steps_for()` 以及
`EpisodeEnvBase` 的 `settle_steps` / `settle_action()`。默认 `--num-steps-wait -1`
按各 bench 自身配置执行；传入非负整数（含 `0`）可覆盖 `libero_bench` 与 `libero_max`
的沉降步数。对于 `libero_dyn` 与 `libero_rec`，其专属物理准备在 `_do_reset()` 内部
完成，外层 `--num-steps-wait` 默认为 `0`（传正数会额外追加外层等待步）。

| bench | 步数 | 动作 | 出处 |
|---|---:|---|---|
| `libero_orig` | 10 | `[0]*6+[-1]` | VLA 社区标准（openpi `examples/libero/main.py:37`、OpenVLA-OFT `run_libero_eval.py`）；原版 `lifelong/evaluate.py` 为 5 步全零 |
| `libero_plus` | 10 | `[0]*6+[-1]` | README 明确评测方式与标准 LIBERO 一致 |
| `libero_pro` | 10 | `[0]*6+[-1]` | README 通过 OpenVLA-OFT 的 `run_libero_eval.py` 驱动评测 |
| `libero_pro2` | 10 | `[0]*6+[-1]` | `LIBERO_SETTLING_STEPS`（`libero_remote/environment/libero.py:20`）与 manifest 的 `reset_stabilization_steps = 10` |
| `libero_cf` | 10 | `[0]*6+[-1]` | `num_steps_wait`（`eval/main_cf.py:48`） |
| `libero_para` | 10 | `[0]*6+[-1]` | `eval_scripts/examples/eval_pi05.py:282` |
| `libero_tl` | 10 | `[0]*6+[-1]` | `examples/libero/main.py:43` |
| `libero_max` | 10 | `[0]*6+[-1]` | `warmup_steps` 透传至 `CosmosInterventionEnv`（`src/libero_max/cosmos_integration.py:74`） |
| **`libero_safe`** | **20** | `[0]*6+[-1]` | `num_steps_wait`（`main/main_aegis.py:53`） |
| **`libero_dyn`** | **80 + 40 + 10 + 40** | **`[0]*7`** | 正式 `apply_reviewed_old_physics_profile`：80 preview 沉降 + 40 平台沉降 + 10 步 `[0]*7` 预热 + 40 步预运动（`scripts/eval_dynamic_libero_style.py`） |
| **`libero_rec`** | **0** + 20 步夹爪驱动 | `[0]*6+[±1]` | `NUM_STEPS_WAIT=0` 与 `GRIPPER_SETTLE_STEPS=20`（`eval_libero_custom_scene.sh`） |

其中四个 bench 在步数之外还有特定的 reset/沉降流程要求：

- **`libero_safe`**：在 20 步沉降完全结束后记录障碍物参照位置，避免静止前的轻微漂移
  在第 1 步误判为碰撞。
- **`libero_pro2`**：在 10 步沉降期间挂起常驻 D03 障碍物触发器，沉降后重设扰动随机
  种子并调用 `begin_perturbation_rollout()`，保证策略第 1 步开始时 `_perturbation_step`
  为 `0` 且动态资产按沉降后的位姿摆放。
- **`libero_dyn`**：物理载具场景遵循正式四阶段物理 profile（80 preview + 40 平台
  沉降 + 10 步 `[0]*7` 保持预热 + 40 步预运动，`keep_static_support_contact=True`、
  `1 mm` 间隙）；30 条 `carrier='none'` 场景按上游 `should_use_preview_compatible_eval`
  走 `env_wrapper` 路径。
- **`libero_rec`**：对自由物体施加 ±2 cm 扰动并恢复失败快照后，将 OSC 目标重新锚定到
  当前末端位姿，再用 20 步驱动夹爪到目标开合（每场景 5 次闭合 + 5 次张开），之后不再执行
  含 `-1` 夹爪信号的 no-op。

> **为什么「no-op」里的夹爪维度要紧。** robosuite 的 Panda 夹爪是增量控制、按
> `sign(action)` 动作（`panda_gripper.py:55`），所以 gripper 给 `-1` 会持续把手指
> 驱开，给 `0` 才是保持当前开度。这就是 `libero_dyn` 用 `np.zeros(7)`、`libero_rec`
> 设 `NUM_STEPS_WAIT=0` 的根本原因。

## 跨 11 个基准的共性打包与兼容改动

除上述协议统一外，为让 11 个上游仓库在同一 Python 环境（`robosuite==1.4.0`、`mujoco==3.3.2`、`numpy==1.26.4`、`gym==0.25.2`、`bddl==1.0.1`）内无冲突共存并稳定运行，LIBERO-One 对所有上游包应用了四项共性改造（各基准专属改动与上游 issue 修复见 [Benchmark 逐项介绍](benchmarks/index.md)）：

- **包名隔离**（`scripts/unify_libero.py`）：将 10 个上游 fork 的顶层 `libero` 重命名为唯一别名（`libero_orig`、`libero_plus`、…）并隔离 `console_scripts` 入口，同步重写包内 `import` 与路径字面量，与第 11 个基准（`LIBERO-MAX`，以 overlay 形式运行于 `libero_plus` 与锁定分支的 PRO worktree 之上）无冲突共存。
- **非交互式包内配置**（`scripts/libero_init_template.py`）：消除上游 import 时读取 `~/.libero/config.yaml` 触发 `input()` 阻塞的问题，改为原子写入包内相对路径配置。
- **PyTorch 2.6 反序列化与 `env_wrapper` 重置死循环修复**（`scripts/fix_torch_load.py`、`scripts/fix_env_wrapper_reset.py`）：为所有 `.pruned_init` 的 `torch.load` 调用点补齐 `weights_only=False`，并将上游 `env_wrapper.py` 的 `finally: continue` 无限重试替换为有界 20 次 `RandomizationError` 重试。
- **统一观测与动作封装**（`integration/libero_one.py`、`simulation/environments/_episode_base.py`）：提供一致的 256×256 双目 RGB、9 项未翻转 proprio 状态与 20 Hz 7 维增量动作接口。
