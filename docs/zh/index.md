---
sd_hide_title: true
---

(landing)=

# LIBERO-One

```{raw} html
<div class="lo-hero">
  <span class="lo-hero__mark" aria-hidden="true">L1</span>
  <h1 class="lo-hero__title">LIBERO-One</h1>
  <p class="lo-hero__subtitle">
    <strong>LIBERO 家族一站式统一评测套件</strong><br>
    11 个 LIBERO 基准 · 1 套 Python 环境 · 1 套统一协议 · 默认 96,290 条 Rollout
  </p>
  <div class="lo-hero__badges">
    <a href="variants.html"><img src="https://img.shields.io/badge/Benchmarks-11%20%E4%B8%AA%20LIBERO%20%E5%8F%98%E4%BD%93-2563EB?style=flat-square" alt="11 个变体"></a>
    <img src="https://img.shields.io/badge/%E9%BB%98%E8%AE%A4%E8%A7%84%E6%A8%A1-96%2C290%20Rollouts-059669?style=flat-square" alt="96,290 Rollouts">
    <img src="https://img.shields.io/badge/MuJoCo-3.3.2%20%7C%20robosuite%201.4.0-D97706?style=flat-square" alt="MuJoCo 3.3.2">
    <a href="https://github.com/sharinka0715/LIBERO-One/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License: MIT"></a>
  </div>
  <div class="lo-hero__links">
    <a href="running.html">🚀 快速开始</a>
    <a href="variants.html">📦 接入的变体</a>
    <a href="benchmarks/index.html">📊 逐项基准档案</a>
    <a href="https://github.com/sharinka0715/LIBERO-One" target="_blank" rel="noopener">💻 GitHub</a>
    <a href="../../en/latest/index.html">🌐 English Docs</a>
  </div>
  <div class="lo-hero__teaser">
    <img src="_static/teaser.png" alt="LIBERO-One 整体架构与 11 个接入基准">
  </div>
</div>
```

LIBERO 的衍生 benchmark 已经有几十个，但它们是几十个独立的 fork：包名都叫
`libero`，依赖的 robosuite / mujoco / numpy 版本互不兼容，装一个会覆盖另一个。

更麻烦的是**评测协议不一致** —— 指令从哪里取、episode 上限多少、reset 后沉降
几步、图像要不要翻转，每个仓库都不同，有的还和自己 README 写的不一样。
结果是同一个 checkpoint 在两个 bench 上的成功率没法直接比较。

这个项目解决这件事：把各变体改名使其在同一个 Python 环境里共存，统一评测约定
并逐条记录判断依据，再用一套分布式框架让 CPU 跑仿真、一个模型端服务上千个
环境 worker。仓库不含任何模型代码 —— 策略只需实现一个
`predict(obs, task_description)`。

## 从哪里开始

```{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} 安装与运行
:link: running
:link-type: doc

从一台空机器到跑通一个 bench：建环境、clone 并改名、下外部数据、最小例子，
以及怎么接自己的模型。
:::

:::{grid-item-card} 接入的变体
:link: variants
:link-type: doc

接入了哪 11 个零样本 LIBERO 变体，以及每个贡献多少 suite / 任务 / episode。
:::

:::{grid-item-card} 跨 bench 统一与规范
:link: conventions
:link-type: doc

跨基准统一了什么 —— 图像朝向、指令来源、`max_steps`、沉降步数及共性打包兼容改动。
:::

:::{grid-item-card} Benchmark 逐项介绍
:link: benchmarks/index
:link-type: doc

11 个 benchmark 的独立完整档案：测什么、规模、训练数据、相对原版改动、
凸显能力、论文官方基线与 LIBERO-One 改动记录。
:::

:::{grid-item-card} 基准校验结果
:link: results
:link-type: doc

经严格核验的 `libero_orig` 端到端校准成绩。
:::
```

## 接入的 11 个变体

| 别名 | Benchmark | 测什么 | episode |
|---|---|---|---:|
| [`libero_orig`](benchmarks/libero_orig.md) | LIBERO | 原版四套件 | 2,000 |
| [`libero_plus`](benchmarks/libero_plus.md) | LIBERO-Plus | 7 维静态 OOD 鲁棒性 | 10,030 |
| [`libero_pro`](benchmarks/libero_pro.md) | LIBERO-PRO | 4 个官方维度的静态任务泛化 | 8,000 |
| [`libero_pro2`](benchmarks/libero_pro2.md) | LIBERO-Pro2.0 | 静态 + 运行时扰动（`all` / `--split test`） | 1,688 / 339 |
| [`libero_max`](benchmarks/libero_max.md) | LIBERO-MAX | **执行中途**的事件（配对 Base/Dynamic） | 8,000 对 |
| [`libero_safe`](benchmarks/libero_safe.md) | SafeLIBERO | 安全约束下的任务完成（Level I & II） | 1,600 |
| [`libero_tl`](benchmarks/libero_tl.md) | LIBERO-OOD | 任务级 OOD（`goal_ood` + `spatial_ood`） | 1,000 |
| [`libero_para`](benchmarks/libero_para.md) | LIBERO-Para | 指令改写的鲁棒性（PRIDE 指标） | 4,092 |
| [`libero_cf`](benchmarks/libero_cf.md) | VLA-CF | 反事实指令的忠实度 | 3,250 |
| [`libero_dyn`](benchmarks/libero_dyn.md) | LIBERO-Dynamic | 移动平台上的操作（`--speeds` 可跑 3 档速度） | 600 / 1,800 |
| [`libero_rec`](benchmarks/libero_rec.md) | LIBERO-RECOVER | 从失败状态恢复（张开 + 闭合夹爪开局） | 48,030 |

全部可用**原始 LIBERO checkpoint 零样本评测**，不需要额外训练数据。

```{toctree}
:hidden:
:caption: 快速上手

running
```

```{toctree}
:hidden:
:caption: 参考

variants
conventions
benchmarks/index
```

```{toctree}
:hidden:
:caption: 结果

results
```
