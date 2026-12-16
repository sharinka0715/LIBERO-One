# Verified results (`libero_orig`)

This page currently publishes only the verified end-to-end calibration results
on **`libero_orig`** (vanilla LIBERO). Official paper baselines, change records,
and protocol details for each benchmark live in
[Benchmark Profiles](benchmarks/index.md).

> **No trained model implementations or weights live in this repo.** It
> integrates the 11 LIBERO variant environments, evaluation harness, and
> example client; models attach through the
> [unified interface](running.md#6-plugging-in-your-own-model). Results for the
> remaining 10 benchmarks will be added here after full runs under the
> finalized protocol in [conventions.md](conventions.md) and each benchmark's
> profile page.

## Verified `libero_orig` calibration

Evaluated under the unified LIBERO-One protocol (`--flip rot180`, `settle = 10`
with `[0]*6+[-1]`, `max_steps = 220 / 280 / 300 / 520`, 40 tasks × 50 trials =
2,000 episodes):

| checkpoint | replan (`exec_steps`) | Spatial | Object | Goal | LIBERO-10 | Average |
|---|---:|---:|---:|---:|---:|---:|
| **π₀.₅** (`pi05_libero`, LIBERO-One) | 5 | 98.60% (493/500) | 99.00% (495/500) | 97.20% (486/500) | 92.60% (463/500) | **96.85%** |
| π₀.₅ (`pi05_libero`, openpi README official) | 5 | 98.8% | 98.2% | 98.0% | 92.4% | **96.85%** |
| **FastWAM** (`libero_uncond_2cam224`, LIBERO-One) | 10 | 96.80% (484/500) | 99.00% (495/500) | 96.60% (483/500) | 91.80% (459/500) | **96.05%** |
| **π₀** (`pi0_libero`, LIBERO-One) | 5 | 97.80% (489/500) | 97.60% (488/500) | 92.20% (461/500) | 79.80% (399/500) | **91.85%** |

Notes on reference comparison:

- **π₀.₅ (`pi05_libero`)**: matches openpi's official `examples/libero/README.md`
  average (`96.85%` vs `96.85%`, 0 crashes across 2,000 episodes), with every
  suite within ±0.8 pp (expected 500-episode Monte Carlo variance). This serves
  as a vanilla-LIBERO regression check for the core harness; it does not by
  itself certify the benchmark-specific logic of the other 10 variants.
- **FastWAM**: FastWAM's README reports `98.55%` (IDM mode) / `97.75%`
  (first-frame mode) for a *different* checkpoint (`optional_idm`) evaluated with
  longer step limits (`400/400/400/700`, `num_steps_wait=30`). The number above
  is for the released `libero_uncond_2cam224` checkpoint under the unified table.
- **π₀ (`pi0_libero`)**: openpi's README does not publish a `pi0_libero` table;
  our `91.85%` sits cleanly between third-party evaluations of the same
  checkpoint (VLA-CF Table 1: `94.2%`; LIBERO-PRO README: `90.5%`).
