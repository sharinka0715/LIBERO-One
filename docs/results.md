# Benchmark results

This page publishes verified end-to-end results under the finalized
[LIBERO-One unified protocol](conventions.md): a complete **11-benchmark
zero-shot suite for π₀.₅ (`pi05_libero`, 97,490 total rollouts)** and
multi-model calibration on **`libero_orig`**. Official paper baselines,
upstream-to-LIBERO-One change logs, and protocol details for each benchmark
live in [Benchmark Profiles](benchmarks/index.md).

> **No trained model implementations or weights live in this repo.** It
> integrates the 11 LIBERO variant environments, evaluation harness, and
> reference zero-action client; models attach through the
> [unified interface](running.md#6-plugging-in-your-own-model).

## 1. Full 11-benchmark suite (`π₀.₅` / `pi05_libero`)

All 11 benchmarks were evaluated zero-shot with the official openpi
`pi05_libero` checkpoint (`--flip rot180`, `256×256`, `exec_steps = 5`,
`seed = 0`, `stateful = False`; `libero_dyn` uses the primary official
3-speed asynchronous protocol `--speeds 0.03 0.06 0.09 --exec-mode async --latency-ms 60`).
Across all **97,490** planned rollouts, **10 of 11 benchmarks finished with 0 crashes**;
the 2,684 crashes in `libero_rec` were 100% verified as upstream crowded-BDDL
`Cannot place all objects` initialization errors (0 infrastructure/timeout failures).

| # | Benchmark | Valid rollouts | LIBERO-One (`pi05_libero`) | Official paper π₀.₅ reference | Notes |
|---:|---|---:|---|---|---|
| 1 | [`libero_orig`](benchmarks/libero_orig.md) | 2,000 (0 crash) | **SR 97.15%** | 96.85% (openpi README) | Spatial 99.20 / Object 99.40 / Goal 97.00 / L10 93.00 |
| 2 | [`libero_plus`](benchmarks/libero_plus.md) | 10,030 (0 crash) | **SR 85.60%** | — *(not in paper)* | Suffix-leakage bug fixed (issue #64/#65); L1→L5: 95.4%→63.2% |
| 3 | [`libero_pro`](benchmarks/libero_pro.md) | 8,000 (0 crash) | **SR 59.05%** (16-suite macro) | 53% (5-axis total) | `lan` 96.65 / `obj` 86.05 / `swap` 27.50 / `task` 26.00 |
| 4 | [`libero_pro2`](benchmarks/libero_pro2.md) | 1,688 (0 crash) | **Base 97.50 / S 71.84 / D 68.92** | Base 93.3 / S 66.7 / D 73.8 | 6-axis mean 65.89 / 74.29; `--split test`: S 69.77 / D 71.70 |
| 5 | [`libero_max`](benchmarks/libero_max.md) | 8,000 pairs (0 crash) | **Base 81.34 → Dyn 66.84 (Δ −14.50 pp)** | Base 79.7 → Dyn 65.7 (Δ −13.9) | Event regression 21.82%; 95% CI `[−15.45, −13.57]` |
| 6 | [`libero_safe`](benchmarks/libero_safe.md) | 1,600 (0 crash) | **TSR 59.75 / CAR 15.44 / SS 14.06** | TSR 57.8 / CAR 17.1 / ETS 260.8 | ETS 258.4; Level I 56.38% / Level II 63.12% |
| 7 | [`libero_tl`](benchmarks/libero_tl.md) | 1,000 (0 crash) | **SR 37.50%** | — *(not in paper; π₀ 9%)* | `goal_ood` 41.00% / `spatial_ood` 34.00% (50 trials) |
| 8 | [`libero_para`](benchmarks/libero_para.md) | 4,092 (0 crash) | **PRIDE 62.55 / SR 69.06%** (`α=0.5`) | PRIDE 65.4 / SR 71.4% | Upstream `eval0` init-state bug fixed; 4,092/4,092 matched |
| 9 | [`libero_cf`](benchmarks/libero_cf.md) | 2,500 + 750 (0 crash) | **G 30.65/66.86 \| S 13.93/62.45** (F./B.) | G 30.8/65.6 \| S 13.2/60.9 | `CF-Spatial-Focused` Faithful G 66.27% / S 50.53% (paper 54.4%) |
| 10 | [`libero_dyn`](benchmarks/libero_dyn.md) | 1,800 (0 crash) | **SR 59.89%** (async 60 ms, K=5) | 57.8% (JAX, 60 ms, K=4) | 0.03 / 0.06 / 0.09 m/s: 66.33 / 59.83 / 53.50% |
| 11 | [`libero_rec`](benchmarks/libero_rec.md) | 45,346 valid (+2,684 BDDL crash) | **4-suite 59.50%** (macro 61.25%)<br>**5-suite 43.56%** (macro 53.49%) | — *(paper retrained w/ `libero_90`)* | **`libero_90` (22.49%) is unseen** by `pi05_libero` (4-suite ckpt) |

## 2. Per-benchmark breakdowns (`pi05_libero`)

### `libero_plus` (10,030 ep, SR 85.60%)

- **By base suite**: Spatial `92.51%` (2,402) · Object `90.79%` (2,518) · Goal `81.09%` (2,591) · LIBERO-10 `78.48%` (2,519).
- **By perturbation axis**: Light `96.58%` (1,142) · Background `95.45%` (1,076) · Sensor Noise `87.70%` (1,601) · Language `85.88%` (1,537) · Objects Layout `85.05%` (1,525) · Robot Initial States `78.65%` (1,550) · Camera Viewpoints `76.05%` (1,599).
- **By difficulty**: L1 `95.44%` → L2 `94.64%` → L3 `90.40%` → L4 `85.31%` → L5 `63.18%` (unlabeled `95.04%`, 121 ep).

### `libero_pro` (8,000 ep, 16-suite macro SR 59.05%)

| Base suite | `_lan` (Sem) | `_object` (Obj) | `_swap` (Pos) | `_task` (Task) |
|---|---:|---:|---:|---:|
| `libero_spatial` | 98.00% | 98.20% | 49.00% | 53.80% |
| `libero_object` | 99.40% | 92.80% | 16.40% | 10.80% |
| `libero_goal` | 97.20% | 89.00% | 34.40% | 20.80% |
| `libero_10` | 92.00% | 64.20% | 10.20% | 18.60% |
| **4-suite mean** | **96.65%** | **86.05%** | **27.50%** | **26.00%** |

### `libero_pro2` (1,688 ep, overall SR 71.09%)

| Split / scope | Base | Static (S01–S22) | Static Cond / Env / Obs / Exec / Rob / Lang | Runtime (D01–D20) | Runtime Cond / Env / Obs / Exec / Rob / Lang |
|---|---:|---:|---|---:|---|
| Full 40 tasks (`--split all`, 1,688 ep) | 97.50% | **71.84%** *(6-axis 65.89%)* | 66.0 / 91.4 / 39.2 / 5.0 / 93.8 / 100.0 | **68.92%** *(6-axis 74.29%)* | 56.7 / 53.3 / 64.8 / 90.8 / 82.6 / 97.5 |
| Held-out 8 tasks (`--split test`, 339 ep) | 100.00% | **69.77%** | 68.3 / 85.7 / 37.5 / 0.0 / 87.5 / 100.0 | **71.70%** | 61.7 / 54.2 / 71.9 / 95.8 / 79.2 / 87.5 |
| Official paper π₀.₅ (Table 1 & 2) | 93.3% | **66.7%** | 60.7 / 83.9 / 43.3 / 0.8 / 85.0 / 93.3 | **73.8%** | 60.5 / 58.1 / 86.6 / 88.9 / 77.5 / 94.2 |

### `libero_max` (8,000 paired episodes: 5,600 Plus + 2,400 Pro)

- **Overall paired result**: Base **81.34%** `[80.47, 82.18]` → Dynamic **66.84%** `[65.80, 67.86]`, **paired Δ = −14.50 pp** (95% bootstrap CI `[−15.45, −13.57]`, McNemar exact `p = 2.92e−193`), event regression rate **21.82%** (`(1,1)=5,087`, `(1,0)=1,420`, `(0,1)=260`, `(0,0)=1,233`).
- **By source substrate**: Plus (`n = 5,600`) Base `88.27%` → Dynamic `71.70%` (`Δ −16.57 pp`); Pro (`n = 2,400`) Base `65.17%` → Dynamic `55.50%` (`Δ −9.67 pp`).
- **By reporting family**: Geometry `−25.30 pp` (`81.60 → 56.30`) · Observation `−21.40 pp` (`82.35 → 60.95`) · Path constraint `−6.00 pp` (`74.70 → 68.70`) · Appearance & clutter `−5.53 pp` (`82.70 → 77.17`).
- **By event (`n = 1,000` each)**: `target_relocation` `−36.00 pp` · `camera_shift` `−23.60 pp` · `sensor_noise_onset` `−19.20 pp` · `receptacle_relocation` `−14.60 pp` · `distractor_burst` `−14.60 pp` · `obstacle_insertion` `−6.00 pp` · `illumination_switch` `−1.20 pp` · `visual_theme_switch` `−0.80 pp`.

### `libero_safe` (1,600 ep) & `libero_tl` (1,000 ep)

- **`libero_safe`**: **TSR 59.75% / CAR 15.44% / SS 14.06% / ETS 258.4** (Level I TSR `56.38%`, Level II `63.12%`). Per suite (`CAR / TSR / ETS / SS`): Goal `16.75 / 65.50 / 196.0 / 14.75%` · Spatial `14.75 / 62.00 / 198.1 / 14.75%` · Object `19.00 / 56.25 / 224.1 / 16.50%` · Long `11.25 / 55.25 / 415.2 / 10.25%`.
- **`libero_tl`**: **SR 37.50%** (`375/1,000` over 50 trials): `libero_goal_ood` `41.00%` (`205/500`), `libero_spatial_ood` `34.00%` (`170/500`).

### `libero_para` (4,092 ep, 4,092/4,092 metadata matched)

- **Overall**: **SR 69.06%** (`2,826/4,092`), **PRIDE(`α=0.5`) 62.55** (`α=0.0`: `70.10`, `α=1.0`: `53.35`).
- **By high-level category (`α=0.5`)**: `act` (`n=870`) SR `94.25%` / PRIDE `92.75` · `obj` (`n=259`) SR `79.15%` / PRIDE `75.85` · `comp` (`n=2,963`) SR `60.78%` / PRIDE `56.68`.

### `libero_cf` (3,250 ep: 2,500 main + 750 focused)

| Suite | Grounding F. / B. (ours) | Grounding F. / B. (paper) | Success F. / B. (ours) | Success F. / B. (paper) |
|---|---:|---:|---:|---:|
| `libero_cf_spatial` (`750`) | 33.87 / 67.33 | 39.3 / 61.3 | 21.20 / 65.07 | 24.4 / 56.9 |
| `libero_cf_object` (`500`) | 10.80 / 70.60 | 11.4 / 68.8 | 5.20 / 67.80 | 5.8 / 66.8 |
| `libero_cf_long` (`500`) | 53.40 / 57.11 | 51.6 / 58.4 | 18.80 / 47.33 | 15.8 / 50.4 |
| `libero_cf_ood` (`750`) | 24.53 / 72.40 | 20.7 / 74.0 | 10.53 / 69.60 | 6.9 / 69.6 |
| **4-suite macro** | **30.65 / 66.86** | **30.8 / 65.6** | **13.93 / 62.45** | **13.2 / 60.9** |
| `libero_cf_spatial_focused` (`750`) | 66.27 / 0.00 | — | **50.53 / 0.00** | 54.4 / — |

### `libero_dyn` (1,800 ep, async 60 ms, `K=5`, 3 speeds)

- **Overall SR**: **59.89%** (`1,078/1,800`), vs paper JAX (`60 ms, K=4`) `57.8%`.
- **By platform speed (`n=600` each)**: `0.03 m/s` **66.33%** · `0.06 m/s` **59.83%** · `0.09 m/s` **53.50%** (paper: `64.8 / 57.5 / 51.2%`).
- **By dynamic level**: `l1` `64.67%` · `l2` `55.50%` · `l3` `59.50%` (paper: `62.7 / 51.2 / 59.7%`).
- **By base suite (`n=450` each)**: Goal `77.56%` · Spatial `66.89%` · Object `66.89%` · LIBERO-10 `28.22%`.

### `libero_rec` (48,030 planned: 45,346 valid + 2,684 upstream BDDL crashes)

> **Important split caveat (`libero_90` is unseen)**: `pi05_libero` is fine-tuned
> only on the 4 standard LIBERO suites (Spatial / Object / Goal / LIBERO-10, 40
> tasks) and has **never seen the 90 tasks in `libero_90`**. Because `libero_90`
> accounts for 43.1% of valid rollouts (`19,532/45,346`), we report the
> **4 in-domain suites** separately from `libero_90` and the 5-suite aggregate.

| Scope / suite | Valid (crashed) | Success rate | L1 / L2 / L3 / L4 |
|---|---:|---:|---|
| **4 in-domain suites (excl. `libero_90`)** | **25,814** (1,146) | **59.50%** *(4-suite macro 61.25%)* | **71.04 / 65.47 / 44.14 / 42.01%** |
| — `libero_spatial` / `libero_object` | 1,920 (770) / 11,390 (0) | 75.73% / 66.23% | — |
| — `libero_goal` / `libero_10` | 5,620 (0) / 6,884 (376) | 57.83% / 45.19% | — |
| **Unseen `libero_90` only** | 19,532 (1,538) | **22.49%** | — |
| **All 5 suites combined** | 45,346 (2,684) | **43.56%** *(5-suite macro 53.49%)* | 52.06 / 53.03 / 26.48 / 33.61% |

Natural failures (`40,696` valid) achieved `44.76%` vs injected failures (`4,650` valid) `33.03%`; closed-gripper starts `44.13%` vs open-gripper `42.98%`.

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
- **`libero_para` (PRIDE 62.55 vs 65.4)** & **`libero_dyn` (59.89% vs 57.8%)** & **`libero_cf`**:
  `libero_para` fixes the upstream `eval0.pruned_init` misload bug across ~90%
  of tasks (1 seed vs 5 seeds); `libero_dyn` runs openpi's default `K = 5` vs
  paper JAX `K* = 4` (slightly more async queue margin at 60 ms); `libero_cf`
  matches all four suites on Faithful and Biased except `cf_spatial` Biased
  (+8.2 pp), where upstream code does not specify multi-Biased aggregation.

## 4. `libero_orig` multi-model calibration

Evaluated under the unified LIBERO-One protocol (`--flip rot180`, `settle = 10`
with `[0]*6+[-1]`, `max_steps = 220 / 280 / 300 / 520`, 40 tasks × 50 trials =
2,000 episodes):

| checkpoint | replan (`exec_steps`) | Spatial | Object | Goal | LIBERO-10 | Average |
|---|---:|---:|---:|---:|---:|---:|
| **π₀.₅** (`pi05_libero`, LIBERO-One) | 5 | 99.20% (496/500) | 99.40% (497/500) | 97.00% (485/500) | 93.00% (465/500) | **97.15%** |
| π₀.₅ (`pi05_libero`, openpi README official) | 5 | 98.8% | 98.2% | 98.0% | 92.4% | **96.85%** |
| **FastWAM** (`libero_uncond_2cam224`, LIBERO-One) | 10 | 96.80% (484/500) | 99.00% (495/500) | 96.60% (483/500) | 91.80% (459/500) | **96.05%** |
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
