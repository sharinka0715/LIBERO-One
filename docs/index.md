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
    <strong>All-in-One Unified Evaluation Suite for the LIBERO Benchmark Family</strong><br>
    11 LIBERO benchmarks · 1 Python environment · 1 unified protocol · 96,290 default rollouts
  </p>
  <div class="lo-hero__badges">
    <a href="variants.html"><img src="https://img.shields.io/badge/Benchmarks-11%20LIBERO%20Variants-2563EB?style=flat-square" alt="11 Benchmarks"></a>
    <img src="https://img.shields.io/badge/Scale-96%2C290%20Rollouts-059669?style=flat-square" alt="96,290 Rollouts">
    <img src="https://img.shields.io/badge/MuJoCo-3.3.2%20%7C%20robosuite%201.4.0-D97706?style=flat-square" alt="MuJoCo 3.3.2">
    <a href="https://github.com/sharinka0715/LIBERO-One/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License: MIT"></a>
  </div>
  <div class="lo-hero__links">
    <a href="running.html">🚀 Quick Start</a>
    <a href="variants.html">📦 Integrated Variants</a>
    <a href="benchmarks/index.html">📊 Benchmark Profiles</a>
    <a href="https://github.com/sharinka0715/LIBERO-One" target="_blank" rel="noopener">💻 GitHub</a>
    <a href="../../zh-cn/latest/index.html">🇨🇳 中文文档</a>
  </div>
  <div class="lo-hero__teaser">
    <img src="_static/teaser.png" alt="LIBERO-One Architecture and 11 Integrated Benchmarks">
  </div>
</div>
```

Dozens of LIBERO-derived benchmarks exist by now, but they are dozens of
independent forks. Every one of them names its top-level package `libero`, and
they pin mutually incompatible versions of robosuite / mujoco / numpy, so
installing one clobbers another.

The harder problem is that **their evaluation protocols disagree**: where the
language instruction comes from, what the episode step limit is, how many
settling steps to take after `reset()`, whether the image needs flipping --
each repo does it differently, and several disagree with their own README.
The result is that one checkpoint's success rates are not comparable across
two benchmarks.

This project fixes that: the variants are renamed so they coexist in one
Python environment, the evaluation conventions are aligned with the
measurement behind each decision recorded, and a distributed harness runs
simulation on CPU while one model endpoint serves thousands of environment
workers. No model code lives here -- a policy implements a single
`predict(obs, task_description)`.

## Where to start

```{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} Install and run
:link: running
:link-type: doc

From an empty machine to one benchmark running: environment, clone and rename,
external data, the minimal example, and how to attach your own model.
:::

:::{grid-item-card} Integrated variants
:link: variants
:link-type: doc

Which 11 zero-shot LIBERO variants are integrated, and how many suites, tasks,
and episodes each contributes.
:::

:::{grid-item-card} Cross-benchmark conventions
:link: conventions
:link-type: doc

What we unified across all 11 benchmarks -- image orientation, instruction
source, `max_steps`, settling boundaries, and shared packaging patches.
:::

:::{grid-item-card} Benchmark profiles
:link: benchmarks/index
:link-type: doc

One self-contained guide per benchmark: what it probes, scale, training data,
changes from vanilla LIBERO, capabilities highlighted, official paper
baselines, and LIBERO-One change logs.
:::

:::{grid-item-card} Verified results
:link: results
:link-type: doc

Verified end-to-end calibration numbers on `libero_orig`.
:::
```

## The 11 integrated variants

| alias | benchmark | what it probes | episodes |
|---|---|---|---:|
| [`libero_orig`](benchmarks/libero_orig.md) | LIBERO | the original four suites | 2,000 |
| [`libero_plus`](benchmarks/libero_plus.md) | LIBERO-Plus | 7 axes of static OOD robustness | 10,030 |
| [`libero_pro`](benchmarks/libero_pro.md) | LIBERO-PRO | 4 official axes of static task generalization | 8,000 |
| [`libero_pro2`](benchmarks/libero_pro2.md) | LIBERO-Pro2.0 | static + runtime perturbations (`all` / `--split test`) | 1,688 / 339 |
| [`libero_max`](benchmarks/libero_max.md) | LIBERO-MAX | events **mid-execution** (paired Base/Dynamic) | 8,000 pairs |
| [`libero_safe`](benchmarks/libero_safe.md) | SafeLIBERO | task completion under safety constraints (Level I & II) | 1,600 |
| [`libero_tl`](benchmarks/libero_tl.md) | LIBERO-OOD | task-level OOD (`goal_ood` + `spatial_ood`) | 1,000 |
| [`libero_para`](benchmarks/libero_para.md) | LIBERO-Para | robustness to instruction paraphrase (PRIDE) | 4,092 |
| [`libero_cf`](benchmarks/libero_cf.md) | VLA-CF | faithfulness to counterfactual instructions | 3,250 |
| [`libero_dyn`](benchmarks/libero_dyn.md) | LIBERO-Dynamic | manipulation on a moving platform (`--speeds` for 3 speeds) | 600 / 1,800 |
| [`libero_rec`](benchmarks/libero_rec.md) | LIBERO-RECOVER | recovery from failure states (open + closed gripper) | 48,030 |

All 11 are evaluated **zero-shot from an original-LIBERO checkpoint** -- none
requires extra training data.

```{toctree}
:hidden:
:caption: Getting started

running
```

```{toctree}
:hidden:
:caption: Reference

variants
conventions
benchmarks/index
```

```{toctree}
:hidden:
:caption: Results

results
```
