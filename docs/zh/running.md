# 安装与运行

从零到跑通一个 bench。本仓库不含任何已训练模型实现与权重——仅提供 11 个
LIBERO 变体环境、分布式评测框架与零动作示例客户端，模型通过
[统一接口](#6-接入自己的模型)接入。

## 1. 为什么需要这一层

11 个基准来自 11 个上游仓库：其中 10 个独立 fork 都把顶层包命名为 `libero` 且
robosuite / numpy / mujoco 版本互不兼容，第 11 个（`LIBERO-MAX`）以 overlay 形式
叠在 `libero_plus` 与锁定分支的 PRO worktree 之上。本仓库做三件事：

1. **隔离全部包**（将 10 个 fork 改名为 `libero_orig` / `libero_plus` /
   `libero_pro` … 并隔离 `console_scripts`，另为 `LIBERO-MAX` 建立独立 PRO
   worktree），使全部 11 个基准装进同一个 Python 环境共存；
2. **统一评测约定**（图像朝向 `rot180` / `vflip`、指令来源、`max_steps`、逐
   bench 沉降…见 [conventions.md](conventions.md)），让成功率可以跨 bench 比较；
3. **提供分布式评测框架**，CPU 跑仿真、GPU 跑推理，一个模型端可服务上千
   环境 worker。

## 2. 环境

需要 **conda**（或 micromamba）和能跑 EGL 的机器。CPU 侧不需要 GPU，
用 Mesa llvmpipe 软件渲染即可。

```bash
export LIBERO_ONE_ROOT=$PWD          # 不设则从脚本位置推导
export LIBERO_ONE_CONDA=$HOME/miniforge3   # conda 安装位置
export LIBERO_ONE_ENV=liberofam            # 环境名

bash scripts/setup_sim_env.sh           # 建环境、装依赖
```

依赖见 `requirements-sim.txt` 和 `requirements-sim-extra.txt`。
**11 个变体共用同一套版本**：`robosuite==1.4.0`、`mujoco==3.3.2`、
`numpy==1.26.4`、`gym==0.25.2`、`bddl==1.0.1`。这套组合是实测出来的——
各仓库 README 要求的版本互不兼容，但实际代码路径都能在这一套上跑通。

两个需要注意的依赖：

- **`torch` 用 CPU 版就够**（`2.6.0+cpu`）。各 `benchmark/__init__.py` 只用
  `torch.load` 读 init_states，仿真不碰 GPU。模型侧的 GPU torch 装在你自己的
  策略环境里。
- **`Wand==0.6.13` 需要系统库 `libMagickWand`**（ImageMagick 6 或 7）。
  LIBERO-Plus 的 `env_wrapper` 顶层 import 它，缺了整个包都 import 不进来。

## 3. Clone 并安装 11 个变体

```bash
bash scripts/install_all.sh
```

这一步做四件事（源仓库与 commit 钉在 `scripts/repos.tsv`）：

1. clone 11 个上游仓库到 `repos/`（若已存在则校验当前提交与锁定提交一致）；
2. 用 `scripts/unify_libero.py` 把 10 个 fork 的顶层包 `libero` 改名成唯一别名
   （`libero_orig` / `libero_plus` / …），按别名隔离 `console_scripts` 并重写
   包内 `import libero` 与路径字面量；
3. 对 10 个改名包与 `LIBERO-MAX` overlay 执行 `pip install -e` 安装进
   `LIBERO_ONE_ENV`；
4. 自动执行 `scripts/fix_torch_load.py`，并校验包真实 import 与 `.pruned_init`
   `torch.load` 加载。

**必需补丁**（由 `install_all.sh`、`download_hf_data.sh` 或下载外部数据后应用）：

| 脚本 | 修什么 |
|---|---|
| `scripts/fix_torch_load.py` | torch 2.6 把 `weights_only` 默认值改为 `True`，加载 `.pruned_init` 需 `weights_only=False`（覆盖全部包及 `worktrees/libero-pro-max/libero`） |
| `scripts/fix_env_wrapper_reset.py` | 替换上游 `env_wrapper.py` 的 `finally: continue` 死循环为有界 20 次 `RandomizationError` 重试，避免吞掉其他异常 |
| `scripts/fix_pro2_asset_paths.py --apply` | 重写 HF Pro2.0 XML 中写死的 `libero/libero/assets/perturbation_assets/` 路径（`download_hf_data.sh` 会自动执行） |
| `scripts/fix_recover_{bddl,regions,targets}.py --apply` | 修复 LIBERO-RECOVER 失败场景快照中重复 `:objects`、缺失 `:regions` 与错误的 `(:target)` 引用 |
| `scripts/setup_libero_max.sh` | 检出 LIBERO-MAX 所需的 PRO 分支 commit `2b910b5b` 并修补 `torch.load`；master 会静默忽略 `:perturbation_config` |

## 4. 下载外部数据

仓库不含这些，**一律落到各自的包目录内**，不放仓库外：

| bench | 来源 | 大小 |
|---|---|---|
| `libero_plus` | HF `Sylvest/LIBERO-plus` 的 `assets.zip` | 6.4 GB |
| `libero_pro` | HF `zhouxueyang/LIBERO-Pro`（bddl + init） | 11 MB |
| `libero_pro2` | HF `zhouxueyang/LIBERO-Pro2.0-Eval`（assets + 1,688 bddl） | 462 MB |
| `libero_rec` | ModelScope `ataier/LIBERO_Recovery_FailureScenes` | 41 MB |
| `libero_max` | manifest 随仓库自带（18 MB），但底座数据依赖上面的 Plus / PRO | — |
| `libero_dyn` | 仓库自带 600 个审核过的配置（传 `--speeds 0.03 0.06 0.09` 可扩展为 1,800 ep） | — |

```bash
bash scripts/download_hf_data.sh                     # PRO + Pro2.0（自动运行 fix_pro2_asset_paths.py）
bash scripts/copy_plus_assets.sh <assets 解压目录>    # Plus 的 6.4 GB
# 下载 LIBERO-RECOVER 场景后（设置 LIBERO_RECOVER_SCENES=<目录>）：
python -u scripts/fix_recover_bddl.py --apply
python -u scripts/fix_recover_regions.py --apply
python -u scripts/fix_recover_targets.py --apply
```

原版 LIBERO 的 BDDL 和 init_states 随 `repos/LIBERO` 自带，**不需要**下载
训练用的 demo HDF5（本仓库只做评测）。

## 5. 跑通最小例子

仓库自带一个零动作策略，用来验证链路、观测格式和动作约定：

```bash
# 终端 1：仿真端。1 个 worker 跑 libero_spatial 的 task 0
MUJOCO_GL=egl MASTER_PORT=6100 python -u simulation/run.py \
  --env libero_bench --bench libero_orig \
  --suites libero_spatial --task-ids 0 --num-trials 1 \
  --workers-per-node 1 --model-port 6101 \
  --output-dir /tmp/e2e_example

# 终端 2：模型端
python -u models/client_example.py \
  --master-addr-file /tmp/e2e_example/master_addr.txt \
  --model-port 6101 --exec-steps 10 --horizon 10
```

预期输出：

```
收到第 1 个 obs: 图像={'agentview': ((256,256,3),'uint8'),
                      'robot0_eye_in_hand': ((256,256,3),'uint8')} state 键数=9
首次收到观测：指令='pick up the black bowl between the plate and the ramekin
                   and place it on the plate'
第 1 次推理完成，chunk=(10, 7)，下发执行 10 步
收到 ALL_DONE。本轮 obs=22, episode=1
```

`/tmp/e2e_example/results.jsonl` 里应有一条
`success=false, num_steps=220, num_infer=22` —— 零动作策略跑满
`libero_spatial` 的 220 步上限，这是正确的。

也可以用一行把两端一起起起来（`--` 之前给 `run.py`，之后是 client 命令）：

```bash
# 运行自带 client_example.py 需使用仿真环境 python（或先激活仿真环境）
tools/local_e2e.sh libero_orig /tmp/e2e 6101 \
  --suites libero_spatial --task-ids 0 --num-trials 1 --workers-per-node 1 \
  -- "$LIBERO_ONE_CONDA/envs/$LIBERO_ONE_ENV/bin/python" -u models/client_example.py \
     --exec-steps 10 --horizon 10
```

> client 命令在**当前 shell 环境**里执行，脚本不替它激活 conda —— 模型端
> 通常和仿真端在不同环境里。跑自带的 `client_example.py` 要用仿真环境的
> python（它需要 `pyzmq`），或先激活该环境。

## 6. 接入自己的模型

策略只需实现**一个必需方法**（另支持可选的回合上下文钩子）：

```python
predict(obs, task_description) -> np.ndarray[T, 7]                 # 必需（T >= exec_steps）
# 可选（由 SimModelClient 自动探测，不影响已有模型）：
#   reset(context=None)                                            # 新回合或 MAX 切换双臂时调用
#   predict(obs, task_description, context) -> np.ndarray[T, 7]    # context 含 uid/arm/query_index/seed
```

| `obs` 的键 | 内容 |
|---|---|
| `obs["images"]["agentview"]` | HWC uint8，**已按 `--flip` 处理过朝向** |
| `obs["images"]["robot0_eye_in_hand"]` | 同上 |
| `obs["state"][...]` | `robot0_*` proprio 字段（默认 9 项：`robot0_eef_pos`、`robot0_eef_quat`、`robot0_gripper_qpos`、`robot0_joint_pos` …），**未翻转** |

动作采用 LIBERO 原生 `OSC_POSE` 约定 `[dx, dy, dz, rx, ry, rz, gripper]`
（增量平移 + 轴角旋转向量，`gripper` 为 -1=张开 / +1=闭合）。

照 `models/client_example.py` 改两处即可：把 `ExamplePolicy` 换成你的类，
把 `--exec-steps` 的默认值设成**你的模型官方评测用的 replan_steps**。

> **`exec_steps` 必须用官方值**，它决定「推理一次执行几步」，改了成功率就不可比。
> 例如 openpi 的 LIBERO 示例用 5，有的世界模型用 10。

## 7. 跑完整评测

### 单机

```bash
python -u simulation/run.py --env libero_bench \
  --bench libero_orig --suites all \
  --workers-per-node 20 \
  --output-dir results/my_model/libero_orig
```

常用参数（完整列表见 `--help`）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--bench` | 必填 | `libero_bench` 覆盖的 8 个别名之一（`libero_orig`、`libero_plus`、`libero_pro`、`libero_pro2`、`libero_safe`、`libero_tl`、`libero_para`、`libero_cf`）；另外 3 个用独立插件 |
| `--suites` | `all` | `all` = 该 bench 的默认评测面（见 [variants.md](variants.md)）；也可显式给 suite 名 |
| `--split` | `all` | 仅 `libero_pro2`：`all`（1,688 项）、`train` 或官方 held-out `test`（339 项） |
| `--pro2-seeds` | 关 | 仅 `libero_pro2`：显式指定配对 `(seed, init_state)` 种子列表（如 `--split test --pro2-seeds 142 143 144` 即官方 1,017 ep） |
| `--num-trials` | 按 bench 协议 | 覆盖每 task 的 trial 数（须 `>= 1`） |
| `--flip` | `rot180` | 图像朝向：`rot180`（`[::-1, ::-1]`）或 `vflip`（`[::-1, :]`）——**见下方警告** |
| `--num-steps-wait` | `-1` | `-1` = 按各 bench 官方沉降协议执行（`SETTLE_STEPS` / manifest）；传 `>= 0` 可覆盖 |
| `--max-steps-by-suite` | 按规范表 | 如 `libero_spatial=400,libero_10=700` |
| `--workers-per-node` | 2 | 每节点环境 worker 数，不要超过可用核数 |
| `--resume` | 关 | 校验 `run_manifest.json` 协议指纹后跳过 `results.jsonl` 中已完成 episode（仅遗留无 manifest 目录可显式设 `SIM_ALLOW_LEGACY_RESUME=1`） |
| `--save-video` / `--save-chunks` | 关 | 录 mp4 或保存动作块（所有插件均支持）。**全量评测别开** |

> **`--flip` 必须和你的模型训练时的预处理一致。** 仅支持两种模式：默认 `rot180`
> （`img[::-1, ::-1]`，对应 `lerobot/libero` 等主流 LIBERO 训练数据）与 `vflip`
> （`img[::-1, :]`，正立无镜像物理视角）。**用错会让成功率接近归零**，而且不报错。
> 详见 [conventions.md](conventions.md)。

### 多节点

每个节点跑同样的命令，靠 `WORLD_SIZE` / `RANK` / `MASTER_ADDR` 自动组网
（这三个变量通常由调度平台注入；本地测试需手动设置）。RANK 0 起 Master
并把可达地址写进 `<output-dir>/master_addr.txt`，模型端读它连过来。

`cloud/sim_server.sh`（以及 `sim_server_env.sh`、`sim_server_max.sh`）是参考
多节点入口：若容器缺少 `/tmp` 会自动创建，通过按轮次隔离的
`$OUT/.done/${RUN_TAG}/rank_${RANK}.done` 屏障同步全部节点退出（支持非零退出码
传播与 `SIM_BARRIER_TIMEOUT_S` 超时），并以原子写方式发布 `master_addr.txt`。
Master 同时内置推理租约超时（`SIM_INFER_TIMEOUT_S`，默认 `120` 秒）：无状态请求超时后会在途重排给其他模型客户端并拒绝旧 `dispatch_id` 的过期延迟回包；有状态绑定 episode 超时后会干净中止并记录 `crash_type="infer_timeout"`（避免重复推进历史状态或残留客户端绑定，`--resume` 会从头重跑该 episode）。

**让模型端常驻**（跑多个 bench 时省掉重复加载模型）：模型端加
`--keep-alive`，仿真端设 `SIM_ADDR_PUBLISH=<固定路径>`，这样每轮换 bench
时 client 会自动重连到新 master。

## 8. 三个 bench 需要独立插件

多数 bench 走 `--env libero_bench`（一个插件 + `--bench <别名>`），但有三个
的控制流与标准 episode 不同，各有专用插件：

| bench | 插件 | 为什么不能共用 |
|---|---|---|
| `libero_rec` | `--env libero_recover` | 评测对象不是注册表里的 task，而是失败时存下的 MuJoCo 快照：加载快照 → 物体 ±2 cm 扰动 → 夹爪开/合两种开局 |
| `libero_dyn` | `--env libero_dynamic` | 每一步都要主动驱动场景（移动平台），并且 warmup 必须走 platform hold，不能用基类的沉降循环 |
| `libero_max` | `--env libero_max` | 一个 case 要跑 **两条 arm**（control / intervention），共享动作前缀，必须作为一个单元跑完 |

### `libero_dyn` 与 `libero_rec` 的专用参数

- **`libero_dyn`（`--env libero_dynamic`）**：传 `--speeds 0.03 0.06 0.09`
  运行完整 1,800 ep 三速度网格，并通过 `--exec-mode {sync,async}` 与
  `--latency-ms <ms>` 选择全部三种官方评测方案：
  - 同步零延迟（默认）：`--exec-mode sync --latency-ms 0`
  - 同步标定延迟：`--exec-mode sync --latency-ms 150`
  - 异步动作队列 + 标定延迟：`--exec-mode async --latency-ms 150`
    （可选 `--async-chunk-threshold 0.5`、`--async-empty-action {zero,hold}`、
    `--no-freeze-on-underflow`）
- **`libero_rec`（`--env libero_recover`）**：通过 `--scenes-root`（或
  `LIBERO_RECOVER_SCENES`）指向修补后的 4,803 场景包。默认拒绝不完整的场景目录
  以防止静默缩分母；仅在刻意运行子集时显式传 `--allow-partial`。

### `libero_max` 的额外要求

它的 PRO 底座要用分支 commit，而且 Plus / PRO 两组必须**分进程**跑（各自的
`LIBERO_SOURCE_PACKAGE_ROOT` 指向不同源码树），共用同一份主 manifest：

```bash
bash scripts/setup_libero_max.sh   # 建 PRO 分支 worktree 并打 torch.load 补丁
MANIFEST=repos/LIBERO-MAX/benchmark/max8000/libero_max_8000.json

bash tools/run_max_group.sh plus \
  python -u simulation/run.py --env libero_max --source-group plus \
  --manifest "$MANIFEST" --output-dir results/my_model/libero_max_plus
bash tools/run_max_group.sh pro \
  python -u simulation/run.py --env libero_max --source-group pro \
  --manifest "$MANIFEST" --output-dir results/my_model/libero_max_pro
```

如需对照上游未剥离后缀的原始 Plus 指令，可加 `--instruction raw`（默认 `strip`）。
它的指标是**配对差**，将两组目录与同一份 manifest 传给 `max_summary.py`：

```bash
python -u tools/max_summary.py \
  results/my_model/libero_max_plus results/my_model/libero_max_pro \
  --manifest "$MANIFEST"
```

## 9. 汇总结果

```bash
python -u tools/summarize.py results/my_model/libero_orig    # 单个 bench
python -u tools/final_table.py results/                      # 跨 bench 总表
python -u tools/max_summary.py \
  results/my_model/libero_max_plus results/my_model/libero_max_pro \
  --manifest repos/LIBERO-MAX/benchmark/max8000/libero_max_8000.json
python -u tools/pride_score.py ...                           # Para 的 PRIDE
```

> **不要绕开这些脚本自己统计 `results.jsonl`。** 虽然仅由 Master 单进程持
> `flock` 追加写入（并做尾换行修复与 `fsync`），追加日志仍可能包含三类特殊行：
> ①`--resume` 重跑产生的重复 key（**保留最后一条**有效记录）；
> ②`crashed=true, success=null` 的崩溃记录（从准确率分子**和**分母排除，
> 同时单独汇报崩溃数）；③ 强杀进程或存储中断导致的截断残行（必须按字节读取并
> 跳过损坏行）。

## 10. 吞吐与资源配比

仿真与离屏渲染属于 CPU 密集型，策略推理运行在 GPU 侧。提升评测吞吐主要依赖
增加 `--workers-per-node`（不超过可用 CPU 核数，每个 worker 建议设
`OMP_NUM_THREADS=1`）或扩展仿真 CPU 节点，由单机 GPU 模型服务统一响应 worker
池。硬件 EGL 明显快于软件渲染（`llvmpipe`）；全量评测请关闭 `--save-video` 与
`--save-chunks`。

## 11. 构建这份文档

```bash
pip install -r docs/requirements.txt
bash docs/build.sh            # -> docs/_build/html/{en,zh-cn}/latest
bash docs/build.sh --serve    # 同上，再在 127.0.0.1:8000 起服务
```

一份 `conf.py` 服务两种语言，语言由「构建哪个源目录」决定。要发布新版本，
设 `LIBERO_ONE_DOC_VERSION` 并在 `docs/switcher.json` 里加一条 —— 其中的
`url` 必须填实际发布地址，因为版本切换器是直接跳转过去的。

`.readthedocs.yaml` 构建英文树。Read the Docs 把每种语言当成独立项目，
所以中文树是第二个项目，共用这份 `conf.py`，设 `LIBERO_ONE_DOC_LANG=zh_CN`、
源目录为 `docs/zh`。
