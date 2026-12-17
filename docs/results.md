# Benchmark results

This page publishes verified end-to-end results under the finalized
[LIBERO-One unified protocol](conventions.md): complete **11-benchmark
zero-shot suites for both π₀.₅ (`pi05_libero`) and FastWAM
(`libero_uncond_2cam224`, 97,490 rollouts each)**, plus multi-model
calibration on **`libero_orig`**. Official paper baselines,
upstream-to-LIBERO-One change logs, and protocol details for each benchmark
live in [Benchmark Profiles](benchmarks/index.md).

> **No trained model implementations or weights live in this repo.** It
> integrates the 11 LIBERO variant environments, evaluation harness, and
> reference zero-action client; models attach through the
> [unified interface](running.md#6-plugging-in-your-own-model).

## 1. Full 11-benchmark suite (`π₀.₅` vs `FastWAM`)

Both checkpoints are evaluated zero-shot from standard 4-suite LIBERO weights
under the unified harness (`--flip rot180`, `256×256`, `seed = 0`,
`stateful = False`): **π₀.₅** (`pi05_libero`, `exec_steps = 5`, `libero_dyn`
async `60 ms`) and **FastWAM** (`libero_uncond_2cam224`, `exec_steps = 10`,
`sigma_shift = 5.0`, `libero_dyn` async `63 ms` per paper Table 2). Across
all **97,490** planned rollouts per model, **10 of 11 benchmarks finished with
0 crashes**; the 2,684 crashes in `libero_rec` (identical across both models)
were 100% verified as upstream crowded-BDDL `Cannot place all objects` errors
(0 infrastructure/timeout failures).

| # | Benchmark | Valid rollouts | **π₀.₅** (`pi05_libero`) | **FastWAM** (`uncond_2cam224`) | Official paper reference |
|---:|---|---:|---|---|---|
| 1 | [`libero_orig`](benchmarks/libero_orig.md) | 2,000 (0 crash) | **SR 97.15%** | **SR 96.30%** | π₀.₅ `96.85%`; FastWAM `97.75%` *(`optional_idm`)* |
| 2 | [`libero_plus`](benchmarks/libero_plus.md) | 10,030 (0 crash) | **SR 85.60%** | **SR 70.65%** | — *(neither in paper; suffix bug fixed)* |
| 3 | [`libero_pro`](benchmarks/libero_pro.md) | 8,000 (0 crash) | **SR 59.05%** *(16-suite)* | **SR 44.62%** *(16-suite)* | π₀.₅ `53%` *(5-axis total)* |
| 4 | [`libero_pro2`](benchmarks/libero_pro2.md) | 1,688 (0 crash) | **B 97.5 / S 71.8 / D 68.9** | **B 100.0 / S 58.5 / D 61.5** | π₀.₅ `93.3 / 66.7 / 73.8`; FastWAM `97.8 / 55.9 / 70.1` |
| 5 | [`libero_max`](benchmarks/libero_max.md) | 8,000 pairs (0 crash) | **81.34 → 66.84 (Δ −14.50)** | **62.05 → 36.25 (Δ −25.80)** | π₀.₅ `79.7→65.7 (−13.9)`; FastWAM `42.0→24.0 (−18.0, Q=16)` |
| 6 | [`libero_safe`](benchmarks/libero_safe.md) | 1,600 (0 crash) | **TSR 59.75 / CAR 15.44 / SS 14.06** | **TSR 28.88 / CAR 6.75 / SS 4.88** | π₀.₅ `TSR 57.8 / CAR 17.1 / ETS 260.8` |
| 7 | [`libero_tl`](benchmarks/libero_tl.md) | 1,000 (0 crash) | **SR 37.50%** | **SR 15.60%** | — *(not in paper; π₀ 9%, UniVLA 21%)* |
| 8 | [`libero_para`](benchmarks/libero_para.md) | 4,092 (0 crash) | **PRIDE 62.55 / SR 69.06%** | **PRIDE 44.99 / SR 54.86%** | π₀.₅ `PRIDE 65.4 / SR 71.4%` *(`eval0` bug fixed)* |
| 9 | [`libero_cf`](benchmarks/libero_cf.md) | 2,500 + 750 (0 crash) | **G 30.65/66.86 \| S 13.93/62.45** | **G 27.42/64.37 \| S 8.00/47.35** | π₀.₅ `G 30.8/65.6 \| S 13.2/60.9` |
| 10 | [`libero_dyn`](benchmarks/libero_dyn.md) | 1,800 (0 crash) | **SR 59.89%** *(60 ms, K=5)* | **SR 33.50%** *(63 ms, K=10)* | π₀.₅ `57.8%` *(60 ms, K=4)*; FastWAM `32.1%` *(63 ms, K=8)* |
| 11 | [`libero_rec`](benchmarks/libero_rec.md) | 45,346 valid (+2,684 BDDL) | **4-suite 59.50%** *(macro 61.25%)*<br>**5-suite 43.56%** *(macro 53.49%)* | **4-suite 48.92%** *(macro 45.83%)*<br>**5-suite 34.13%** *(macro 39.59%)* | — *(`libero_90` is unseen for both 4-suite ckpts)* |

## 2. Per-benchmark breakdowns (`π₀.₅` vs `FastWAM`)

### `libero_plus` (10,030 ep)

| Model | Overall | Spatial / Object / Goal / L10 | Light / Bg / Sensor / Lang / Layout / Robot / Cam | L1 → L5 |
|---|---:|---|---|---|
| **π₀.₅** | **85.60%** | 92.5 / 90.8 / 81.1 / 78.5 | 96.6 / 95.5 / 87.7 / 85.9 / 85.1 / 78.7 / 76.1 | 95.4 / 94.6 / 90.4 / 85.3 / 63.2 |
| **FastWAM** | **70.65%** | 74.7 / 76.8 / 71.6 / 59.8 | 91.3 / 68.0 / 70.6 / 70.6 / 77.4 / 75.3 / **46.8** | 87.7 / 82.1 / 75.7 / 66.0 / 43.1 |

### `libero_pro` (8,000 ep, 16-suite macro)

| Base suite | `_lan` (π₀.₅ / FWAM) | `_object` (π₀.₅ / FWAM) | `_swap` (π₀.₅ / FWAM) | `_task` (π₀.₅ / FWAM) |
|---|---:|---:|---:|---:|
| `libero_spatial` | 98.0 / 60.0 | 98.2 / 96.4 | 49.0 / 0.6 | 53.8 / 35.0 |
| `libero_object` | 99.4 / 100.0 | 92.8 / 94.0 | 16.4 / 0.0 | 10.8 / 9.2 |
| `libero_goal` | 97.2 / 93.2 | 89.0 / 73.0 | 34.4 / 1.8 | 20.8 / 9.4 |
| `libero_10` | 92.0 / 78.8 | 64.2 / 53.4 | 10.2 / 0.0 | 18.6 / 9.2 |
| **4-suite mean** | **96.65 / 83.00** | **86.05 / 79.20** | **27.50 / 0.60** | **26.00 / 15.70** |

### `libero_pro2` (1,688 ep all / 339 ep test)

| Model & scope | Base | Static (S01–S22) | Static Cond / Env / Obs / Exec / Rob / Lang | Runtime (D01–D20) | Runtime Cond / Env / Obs / Exec / Rob / Lang |
|---|---:|---:|---|---:|---|
| **π₀.₅** (`--split all`) | 97.50% | **71.84%** *(6-axis 65.89%)* | 66.0 / 91.4 / 39.2 / 5.0 / 93.8 / 100.0 | **68.92%** *(6-axis 74.29%)* | 56.7 / 53.3 / 64.8 / 90.8 / 82.6 / 97.5 |
| **π₀.₅** (`--split test`) | 100.00% | **69.77%** | 68.3 / 85.7 / 37.5 / 0.0 / 87.5 / 100.0 | **71.70%** | 61.7 / 54.2 / 71.9 / 95.8 / 79.2 / 87.5 |
| *Paper π₀.₅ (Table 1 & 2)* | *93.3%* | *66.7%* | *60.7 / 83.9 / 43.3 / 0.8 / 85.0 / 93.3* | *73.8%* | *60.5 / 58.1 / 86.6 / 88.9 / 77.5 / 94.2* |
| **FastWAM** (`--split all`) | **100.00%** | **58.52%** *(6-axis 53.56%)* | 45.9 / 89.6 / **5.8** / 2.5 / 90.0 / 87.5 | **61.53%** *(6-axis 67.34%)* | 45.9 / 49.2 / 63.5 / 81.7 / 71.3 / 92.5 |
| **FastWAM** (`--split test`) | **100.00%** | **58.14%** | 48.3 / 87.5 / **4.2** / 0.0 / 87.5 / 87.5 | **67.30%** | 53.2 / 58.3 / 78.1 / 75.0 / 75.0 / 87.5 |
| *Paper FastWAM (Table 1 & 2)* | *97.8%* | *55.9%* | *43.8 / 84.7 / 5.2 / 2.8 / 87.5 / 90.3* | *70.1%* | *43.6 / 67.1 / 90.7 / 89.9 / 71.4 / 93.2* |

### `libero_max` (8,000 paired episodes: 5,600 Plus + 2,400 Pro)

- **π₀.₅**: Base **81.34%** → Dynamic **66.84%**, **paired Δ = −14.50 pp** (`95% CI [−15.45, −13.57]`, regression **21.82%**; Plus `88.27→71.70`, Pro `65.17→55.50`). By family: Geometry `−25.30` · Observation `−21.40` · Path `−6.00` · Appearance `−5.53` (worst event: `target_relocation −36.00 pp`, `camera_shift −23.60 pp`, `sensor_noise_onset −19.20 pp`).
- **FastWAM**: Base **62.05%** → Dynamic **36.25%**, **paired Δ = −25.80 pp** (`95% CI [−26.90, −24.70]`, regression **46.33%**; Plus `69.86→40.61`, Pro `43.83→26.08`). By family: **Observation `−52.00`** · Geometry `−37.85` · Path `−8.20` · Appearance `−6.17` (worst events: **`sensor_noise_onset` `67.0→0.9%` (`−66.10 pp`)**, `target_relocation −42.00 pp`, `camera_shift −37.90 pp`, `receptacle_relocation −33.70 pp`; `LIBERO-PRO/visual_noise_glare` `0.00%`).

### `libero_safe` (1,600 ep), `libero_tl` (1,000 ep), & `libero_para` (4,092 ep)

- **`libero_safe`**:
  - **π₀.₅**: **TSR 59.75% / CAR 15.44% / SS 14.06% / ETS 258.4** (Level I `56.38%`, Level II `63.12%`; Goal `65.5` · Spatial `62.0` · Object `56.3` · Long `55.3`).
  - **FastWAM**: **TSR 28.88% / CAR 6.75% / SS 4.88% / ETS 314.0** (Level I `22.38%`, Level II `35.38%`; Spatial `49.5` · Goal `30.0` · Object `25.3` · Long `10.8`).
- **`libero_tl`** (50 trials × 20 tasks): **π₀.₅** **37.50%** (`goal_ood` `41.0%`, `spatial_ood` `34.0%`); **FastWAM** **15.60%** (`goal_ood` `20.6%`, `spatial_ood` `10.6%`).
- **`libero_para`** (`4,092/4,092` matched): **π₀.₅** **SR 69.06% / PRIDE(`α=0.5`) 62.55** (`act` `92.75` · `obj` `75.85` · `comp` `56.68`); **FastWAM** **SR 54.86% / PRIDE(`α=0.5`) 44.99** (`act` `66.92` · `obj` `60.10` · `comp` `40.56`).

### `libero_cf` (3,250 ep: 2,500 main + 750 focused)

| Suite | π₀.₅ Grounding F./B. | π₀.₅ Success F./B. | FastWAM Grounding F./B. | FastWAM Success F./B. | Paper π₀.₅ S F./B. |
|---|---:|---:|---:|---:|---:|
| `libero_cf_spatial` (`750`) | 33.87 / 67.33 | 21.20 / 65.07 | **56.27 / 50.13** | **25.60 / 29.87** | 24.4 / 56.9 |
| `libero_cf_object` (`500`) | 10.80 / 70.60 | 5.20 / 67.80 | 2.80 / 76.00 | 0.00 / 70.20 | 5.8 / 66.8 |
| `libero_cf_long` (`500`) | 53.40 / 57.11 | 18.80 / 47.33 | 45.40 / 66.67 | 5.20 / 46.00 | 15.8 / 50.4 |
| `libero_cf_ood` (`750`) | 24.53 / 72.40 | 10.53 / 69.60 | 5.20 / 64.67 | 1.20 / 43.33 | 6.9 / 69.6 |
| **4-suite macro** | **30.65 / 66.86** | **13.93 / 62.45** | **27.42 / 64.37** | **8.00 / 47.35** | **13.2 / 60.9** |
| `libero_cf_spatial_focused` (`750`) | 66.27 / 0.00 | **50.53 / 0.00** | 84.53 / 0.00 | **44.13 / 0.00** | 54.4 / — |

### `libero_dyn` (1,800 ep, 3-speed async)

| Model (protocol) | Overall SR | 0.03 / 0.06 / 0.09 m/s | L1 / L2 / L3 | Goal / Spatial / Object / L10 | Paper Table 2 |
|---|---:|---|---|---|---|
| **π₀.₅** (`async 60 ms, K=5`) | **59.89%** | 66.33 / 59.83 / 53.50% | 64.7 / 55.5 / 59.5% | 77.6 / 66.9 / 66.9 / 28.2% | `57.8%` (`64.8/57.5/51.2`) |
| **FastWAM** (`async 63 ms, K=10`) | **33.50%** | 35.83 / 32.33 / 32.33% | 35.5 / 32.8 / 32.2% | 44.2 / 34.0 / 44.0 / 11.8% | `32.1%` (`34.2/32.5/29.5`) |

### `libero_rec` (48,030 planned: 45,346 valid + 2,684 upstream BDDL crashes)

> **Important split caveat (`libero_90` is unseen)**: both `pi05_libero` and
> `libero_uncond_2cam224` are fine-tuned only on the 4 standard LIBERO suites
> (40 tasks) and have **never seen the 90 tasks in `libero_90`** (43.1% of valid
> rollouts). Below we separate the **4 in-domain suites** from `libero_90`.

| Scope / suite | Valid (crashed) | **π₀.₅** SR (L1/L2/L3/L4) | **FastWAM** SR (L1/L2/L3/L4) |
|---|---:|---|---|
| **4 in-domain suites (excl. `libero_90`)** | **25,814** (1,146) | **59.50%** *(macro 61.25%; 71.0/65.5/44.1/42.0)* | **48.92%** *(macro 45.83%; 61.8/55.4/29.8/33.9)* |
| — `libero_spatial` / `libero_object` | 1,920 (770) / 11,390 (0) | 75.73% / 66.23% | 41.77% / 58.69% |
| — `libero_goal` / `libero_10` | 5,620 (0) / 6,884 (376) | 57.83% / 45.19% | 44.68% / 38.19% |
| **Unseen `libero_90` only** | 19,532 (1,538) | **22.49%** | **14.60%** |
| **All 5 suites combined** | 45,346 (2,684) | **43.56%** *(macro 53.49%; nat 44.8 / inj 33.0)* | **34.13%** *(macro 39.59%; nat 35.0 / inj 26.5)* |

## 3. Reference comparison notes

Six of the eight benchmarks with an official π₀.₅ paper row (`libero_orig`,
`libero_safe`, `libero_max`, `libero_cf`, `libero_dyn`, and `libero_para`) match
the published figures within ±0.3–2.8 pp. The remaining gaps have verified
upstream or protocol causes:

- **`libero_pro` (`_task` +25.3 pp; `libero_10_object` −27.8 pp; `spatial_swap` +29.0 pp)**:
  (1) LIBERO-One fixes upstream issues **#14 / #27**, reading BDDL `(:language ...)`
  for `*_task` and `*_lan` instead of the unperturbed filename; our `spatial`
  four-axis scores (`98.2 / 49.0 / 98.0 / 53.8%`) closely match the third-party
  `pi05_libero` reproduction in upstream issue **#15** (`99 / 53 / 97 / 55%`).
  (2) Two `libero_10_object` tasks (`LIVING_ROOM_SCENE1` and `SCENE2`) score
  `0/50` because the published HF BDDLs randomly sampled `bigger_alphabet_soup`
  (width `0.0993 m` > Panda max gripper opening `0.0800 m`), which is physically
  ungraspable.
- **`libero_pro2` (Base/Static higher; Runtime `Observation` 64.8% vs paper 86.6%)**:
  Upstream `libero_remote/runner/pi0.py` evaluates LeRobot-converted checkpoints
  (paper Base `93.3%` for π₀.₅, `63.8%` for π₀), whereas we evaluate native
  openpi `pi05_libero` with high-frequency replanning (`exec_steps = 5`, Base
  `97.5%`). Replanning every 5 steps queries frozen/lagged frames 5–7 times
  inside the 24–36 step `D10/D11/D12` windows, whereas longer open-loop chunks
  step past part of the window. Restricting to the paper's 8 held-out tasks
  (`--split test`) narrows the Static/Runtime totals to `69.77% / 71.70%`
  (within +3.1 / −2.1 pp of paper `66.7% / 73.8%`).
- **`libero_para` (PRIDE 62.55 vs 65.4)** & **`libero_dyn` (π₀.₅ 59.89% vs 57.8%; FastWAM 33.50% vs 32.1%)** & **`libero_cf`**:
  `libero_para` fixes the upstream `eval0.pruned_init` misload bug across ~90%
  of tasks (1 seed vs 5 seeds); `libero_dyn` runs default `K = 5` / `K = 10`
  vs paper `K* = 4` / `K* = 8` (both models match paper Table 2 within +1.4–2.1 pp);
  `libero_cf` matches all four π₀.₅ suites except `cf_spatial` Biased (+8.2 pp,
  unspecified multi-Biased aggregation).
- **FastWAM cross-benchmark observations (`libero_pro2` & `libero_max`)**:
  Our runs reproduce LIBERO-Pro2.0's headline ranking reversal — FastWAM leads
  on Base (`100.0%` vs π₀.₅ `97.5%`) yet trails on Static (`58.5%` vs `71.8%`)
  and Runtime (`61.5%` / test `67.3%` vs `68.9%` / `71.7%`), with Static
  `Observation` collapsing to `5.8%` (`test` `4.2%`, matching paper `5.2%`).
  In `libero_max`, our FastWAM Base/Dynamic (`62.05% / 36.25%`) exceeds the
  paper's `Q = 16` row (`42.0% / 24.0%`) due to official `exec_steps = 10`,
  `sigma_shift = 5.0`, and fixed `libero_plus` instruction suffixes, while
  confirming extreme sensitivity to visual distortion (`sensor_noise_onset`
  `67.0 → 0.9%`, `visual_noise_glare` `0.0%`) and spatial swaps (`libero_pro`
  `_swap` `0.6%`).

## 4. `libero_orig` multi-model calibration

Evaluated under the unified LIBERO-One protocol (`--flip rot180`, `settle = 10`
with `[0]*6+[-1]`, `max_steps = 220 / 280 / 300 / 520`, 40 tasks × 50 trials =
2,000 episodes):

| checkpoint | replan (`exec_steps`) | Spatial | Object | Goal | LIBERO-10 | Average |
|---|---:|---:|---:|---:|---:|---:|
| **π₀.₅** (`pi05_libero`, LIBERO-One) | 5 | 99.20% (496/500) | 99.40% (497/500) | 97.00% (485/500) | 93.00% (465/500) | **97.15%** |
| π₀.₅ (`pi05_libero`, openpi README official) | 5 | 98.8% | 98.2% | 98.0% | 92.4% | **96.85%** |
| **FastWAM** (`libero_uncond_2cam224`, LIBERO-One) | 10 | 96.60% (483/500) | 99.00% (495/500) | 96.60% (483/500) | 93.00% (465/500) | **96.30%** |
| **π₀** (`pi0_libero`, LIBERO-One) | 5 | 97.80% (489/500) | 97.60% (488/500) | 92.20% (461/500) | 79.80% (399/500) | **91.85%** |

Notes on reference comparison:

- **π₀.₅ (`pi05_libero`)**: matches openpi's official `examples/libero/README.md`
  average (`97.15%` vs `96.85%`, +0.30 pp, 0 crashes across 2,000 episodes),
  with every suite within ±1.2 pp (expected 500-episode Monte Carlo variance).
- **FastWAM**: FastWAM's README reports `98.55%` (IDM mode) / `97.75%`
  (first-frame mode) for a *different* checkpoint (`optional_idm`) evaluated with
  longer step limits (`400/400/400/700`, `num_steps_wait=30`). The number above
  is for the released `libero_uncond_2cam224` checkpoint under the unified table.
- **π₀ (`pi0_libero`)**: openpi's README does not publish a `pi0_libero` table;
  our `91.85%` sits cleanly between third-party evaluations of the same
  checkpoint (VLA-CF Table 1: `94.2%`; LIBERO-PRO README: `90.5%`).
