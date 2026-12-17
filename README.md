<div align="center">

<h1>LIBERO-One</h1>

<p>
  <strong>All-in-One Unified Evaluation Suite for the LIBERO Benchmark Family</strong><br>
  11 LIBERO benchmarks · 1 Python environment · 1 unified protocol · 96,290 default rollouts
</p>

<p>
  <a href="https://sharinka0715.github.io/LIBERO-One/en/latest/"><img src="https://img.shields.io/badge/Docs-LIBERO--One-4F46E5?style=flat-square&logo=readthedocs&logoColor=white" alt="Docs"></a>
  <a href="https://sharinka0715.github.io/LIBERO-One/en/latest/variants.html"><img src="https://img.shields.io/badge/Benchmarks-11%20LIBERO%20Variants-2563EB?style=flat-square" alt="11 Benchmarks"></a>
  <img src="https://img.shields.io/badge/Scale-96%2C290%20Rollouts-059669?style=flat-square" alt="96,290 Rollouts">
  <img src="https://img.shields.io/badge/MuJoCo-3.3.2%20%7C%20robosuite%201.4.0-D97706?style=flat-square" alt="MuJoCo 3.3.2">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License: MIT"></a>
</p>

<p>
  📖 <a href="https://sharinka0715.github.io/LIBERO-One/en/latest/"><strong>Documentation</strong></a> &nbsp;|&nbsp;
  🚀 <a href="#quick-start"><strong>Quick Start</strong></a> &nbsp;|&nbsp;
  🇨🇳 <a href="README.zh-CN.md"><strong>中文</strong></a>
</p>

<p>
  <img src="assets/teaser.png" alt="LIBERO-One Architecture and 11 Integrated Benchmarks" width="100%">
</p>

</div>

---

## Overview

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

This repo fixes that:

| | |
|---|---|
| **Packages coexist** | 10 forks are renamed and installed into one Python environment (plus 1 overlay for LIBERO-MAX), sharing `robosuite==1.4.0` / `mujoco==3.3.2` / `numpy==1.26.4` |
| **Protocol unified** | Image orientation (`rot180` / `vflip`), instruction source, `max_steps`, per-benchmark settling, observation keys and action dimension are aligned; every deliberate difference is documented |
| **Distributed eval** | Simulation on CPU, inference on GPU; one model endpoint serves many environment workers |
| **Model-agnostic** | Ships only a zero-action reference client; a policy implements `predict(obs, task_description)` |

## The 11 integrated variants

| alias | benchmark | what it probes | episodes |
|---|---|---|---:|
| [`libero_orig`](https://sharinka0715.github.io/LIBERO-One/en/latest/benchmarks/libero_orig.html) | LIBERO | the original four suites | 2,000 |
| [`libero_plus`](https://sharinka0715.github.io/LIBERO-One/en/latest/benchmarks/libero_plus.html) | LIBERO-Plus | 7 axes of static OOD robustness | 10,030 |
| [`libero_pro`](https://sharinka0715.github.io/LIBERO-One/en/latest/benchmarks/libero_pro.html) | LIBERO-PRO | 4 official axes of static task generalization | 8,000 |
| [`libero_pro2`](https://sharinka0715.github.io/LIBERO-One/en/latest/benchmarks/libero_pro2.html) | LIBERO-Pro2.0 | static + runtime perturbations (`all` / `--split test`) | 1,688 / 339 |
| [`libero_max`](https://sharinka0715.github.io/LIBERO-One/en/latest/benchmarks/libero_max.html) | LIBERO-MAX | events **mid-execution** (paired Base/Dynamic) | 8,000 pairs<br>= 16,000 |
| [`libero_safe`](https://sharinka0715.github.io/LIBERO-One/en/latest/benchmarks/libero_safe.html) | SafeLIBERO | task completion under safety constraints (Level I & II) | 1,600 |
| [`libero_tl`](https://sharinka0715.github.io/LIBERO-One/en/latest/benchmarks/libero_tl.html) | LIBERO-OOD | task-level OOD (`goal_ood` + `spatial_ood`) | 1,000 |
| [`libero_para`](https://sharinka0715.github.io/LIBERO-One/en/latest/benchmarks/libero_para.html) | LIBERO-Para | robustness to instruction paraphrase (PRIDE) | 4,092 |
| [`libero_cf`](https://sharinka0715.github.io/LIBERO-One/en/latest/benchmarks/libero_cf.html) | VLA-CF | faithfulness to counterfactual instructions | 3,250 |
| [`libero_dyn`](https://sharinka0715.github.io/LIBERO-One/en/latest/benchmarks/libero_dyn.html) | LIBERO-Dynamic | manipulation on a moving platform (`--speeds` for 3-speed grid) | 600 / 1,800 |
| [`libero_rec`](https://sharinka0715.github.io/LIBERO-One/en/latest/benchmarks/libero_rec.html) | LIBERO-RECOVER | recovery from failure states (open + closed gripper) | 48,030 |

All 11 are evaluated **zero-shot from an original-LIBERO checkpoint** -- none
requires extra training data. See [Integrated Variants](https://sharinka0715.github.io/LIBERO-One/en/latest/variants.html) for the
scale overview and [Benchmark Profiles](https://sharinka0715.github.io/LIBERO-One/en/latest/benchmarks/index.html) for
per-benchmark details, change records, and official paper baselines.

## Quick start

```bash
# 1. Create the conda env
export LIBERO_ONE_CONDA=$HOME/miniforge3
bash scripts/setup_sim_env.sh

# 2. Clone + rename + install the 10 renamed packages + MAX overlay, then patch
bash scripts/install_all.sh

# 3. Fetch the external data (Plus ships 6.4 GB of assets; see the Installation guide)
bash scripts/download_hf_data.sh

# 4. Verify the whole loop with the bundled zero-action policy (use the sim env's python)
tools/local_e2e.sh libero_orig /tmp/e2e 6101 \
  --suites libero_spatial --task-ids 0 --num-trials 1 --workers-per-node 1 \
  -- "$LIBERO_ONE_CONDA/envs/liberofam/bin/python" -u models/client_example.py --exec-steps 10 --horizon 10
```

Full instructions: **[Installation & Running Guide](https://sharinka0715.github.io/LIBERO-One/en/latest/running.html)**.

## Plugging in your own model

A policy implements one method. Networking, dispatch, retries, resume and
aggregation are the framework's job:

```python
class MyPolicy:
    def predict(self, obs, task_description) -> np.ndarray:  # [T, 7], T >= exec_steps
        img   = obs["images"]["agentview"]             # HWC uint8, already oriented per --flip
        wrist = obs["images"]["robot0_eye_in_hand"]
        eef   = obs["state"]["robot0_eef_pos"]         # raw proprio fields, NOT flipped
        ...
        return chunk   # [dx, dy, dz, rx, ry, rz, gripper] (OSC delta axis-angle, gripper -1=open/+1=close)
```

Copy `models/client_example.py` and change two things: swap the policy class,
and set `--exec-steps` to **the replan_steps your model's official eval uses**.

## Two mistakes that cost the most

> **`--flip` must match the preprocessing your model was trained with.**
> Two modes are supported: default `rot180` (`img[::-1, ::-1]`, matching
> mainstream community LIBERO training data such as `lerobot/libero`) and
> `vflip` (`img[::-1, :]`, upright unmirrored camera view). Getting it wrong
> raises no error but drives success rates to nearly zero. Note that under
> `rot180`, left/right in the image is **mirrored** relative to left/right in
> the instruction — a policy trained on `rot180` learns that mapping, while
> any spatial reasoning *outside* the policy must account for it.

> **Do not tally `results.jsonl` yourself.** It is append-only and contains
> duplicate keys (from `--resume` reruns), crash placeholder rows, and
> half-written fragments from concurrent writers. Use `tools/summarize.py`;
> skipping the dedup step can understate success by tens of points.

## Documentation

Full bilingual documentation is hosted at **[https://sharinka0715.github.io/LIBERO-One](https://sharinka0715.github.io/LIBERO-One)** ([中文文档](https://sharinka0715.github.io/LIBERO-One/zh-cn/latest/)):

| Page | Contents |
|---|---|
| [Installation & Running](https://sharinka0715.github.io/LIBERO-One/en/latest/running.html) | Install, fetch data, run an evaluation, plug in a model, aggregate, throughput sizing |
| [Integrated Variants](https://sharinka0715.github.io/LIBERO-One/en/latest/variants.html) | **The 11 integrated variants** and their default suite / task / episode scale |
| [Cross-Benchmark Conventions](https://sharinka0715.github.io/LIBERO-One/en/latest/conventions.html) | **Cross-benchmark conventions**: image orientation (`rot180` / `vflip`), instruction source, `max_steps`, per-benchmark settling, and shared packaging patches |
| [Benchmark Profiles](https://sharinka0715.github.io/LIBERO-One/en/latest/benchmarks/index.html) | **11 self-contained guides**: what each benchmark tests, scale, training data, changes from vanilla LIBERO, capabilities highlighted, official paper baselines, and upstream-to-LIBERO-One change logs |
| [Benchmark Results](https://sharinka0715.github.io/LIBERO-One/en/latest/results.html) | **Benchmark results**: full 11-benchmark zero-shot comparison for **π₀.₅** (`pi05_libero`) and **FastWAM** (`libero_uncond_2cam224`, 97,490 rollouts each) + `libero_orig` calibration |

## Layout

```
integration/libero_one.py      cross-benchmark unification (instruction, max_steps, settle, suite filter)
simulation/
  run.py                       evaluation entrypoint
  common/                      master / worker / protocol (benchmark-agnostic)
  environments/                env plugins: libero_bench covers 8 benchmarks;
                               libero_recover / libero_dynamic / libero_max get their own
models/
  sim_client.py                model-side network loop (model-agnostic)
  client_example.py            zero-action reference client -- copy this to plug in a model
scripts/                       env setup, clone, rename, patch, data download
tools/                         run evaluations, aggregate metrics, verify and audit
cloud/                         multi-node launch scripts (reference)
```

Not shipped with the repo: the third-party repositories (`repos/`, cloned by
`scripts/install_all.sh`), model weights, downloaded datasets, and raw
evaluation output. Download sources are listed in the
[External Data guide](https://sharinka0715.github.io/LIBERO-One/en/latest/running.html#4-external-data).

## About the reported results

The [Benchmark Results](https://sharinka0715.github.io/LIBERO-One/en/latest/results.html) page publishes our full 11-benchmark
zero-shot evaluations (97,490 rollouts each, 0 infrastructure crashes) under
the finalized unified harness for both **π₀.₅** (`pi05_libero`) and **FastWAM**
(`libero_uncond_2cam224`) — including `libero_orig` (`97.15%` / `96.30%`),
`libero_plus` (`85.60%` / `70.65%`), `libero_pro` (`59.05%` / `44.62%`),
`libero_pro2` (`S 71.8% D 68.9%` / `S 58.5% D 61.5%`), `libero_max`
(`Δ −14.50 pp` / `Δ −25.80 pp`), `libero_safe` (TSR `59.75%` / `28.88%`),
`libero_tl` (`37.50%` / `15.60%`), `libero_para` (PRIDE `62.55` / `44.99`),
`libero_cf` (S F./B. `13.93/62.45` / `8.00/47.35`), `libero_dyn` (`59.89%` /
`33.50%`), and `libero_rec` (4-suite `59.50%` / `48.92%`; 5-suite `43.56%` /
`34.13%`), together with `libero_orig` calibration for `π₀` (`91.85%`) and
paper-reference discrepancy notes. **Model client code and weights are not in
this repo.**

## License and citation

Everything authored here (`integration/` `simulation/` `models/` `scripts/`
`tools/` `cloud/` and the docs) is MIT -- see [LICENSE](LICENSE).

**Each of the 11 benchmarks carries its own license and citation
requirements.** `scripts/install_all.sh` clones them from their upstream
repositories; this repo redistributes no full upstream repositories, weights,
or datasets (adapted helper snippets are credited in [NOTICE](NOTICE)).
When you use a benchmark, cite its own paper -- see [NOTICE](NOTICE) for the
upstream list and [Integrated Variants](https://sharinka0715.github.io/LIBERO-One/en/latest/variants.html) for the papers.
