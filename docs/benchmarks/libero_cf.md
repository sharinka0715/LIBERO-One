# VLA-CF / LIBERO-CF (`libero_cf`)

| Field | Details |
|---|---|
| **Alias** | `libero_cf` |
| **Paper** | *When Vision Overrides Language: Evaluating and Mitigating Counterfactual Failures in VLAs* (CoRL 2026 Spotlight, [arXiv:2602.17659](https://arxiv.org/abs/2602.17659)) |
| **Upstream repo** | `yuffish/VLA-CF` (pinned `8280a500`) |
| **Focus** | Quantifying **vision-overrides-language** failures via counterfactual instructions inside familiar training layouts |
| **Default scale** | 5 suites = **65 tasks × 50 trials = 3,250 episodes** (paper main table: 4 suites = **50 tasks / 2,500 episodes**) |
| **Training data** | **None** (eval-only benchmark; VA-CAG mitigation masks language tokens on vanilla LIBERO demos only) |
| **Core metrics** | Dual **F. (Faithful ↑)** and **B. (Biased ↓)** axes, each measuring **Grounding** (gripper contact) and **Success** (goal predicate) |

---

## 1. What It Tests

**LIBERO-CF (VLA-CF)** exposes a pervasive failure mode where **visual scene shortcuts override language intent**. In its motivating ablation (Table 1), stripping language instructions completely (`V-only`) still lets `OpenVLA-OFT` score **69.1%** and `π₀.₅` score **51.7%** on vanilla LIBERO (`98.2%` for OpenVLA-OFT on `LIBERO-Object`).

LIBERO-CF keeps familiar training scene layouts intact but issues **counterfactual instructions** targeting another object, another placement, or a newly inserted OOD object—measuring whether the policy follows the prompt (**Faithful**) or defaults to executing the original training task (**Biased**).

---

## 2. Scale: Suites, Tasks, and Episodes

| Suite | Tasks | Trials | Episodes | `max_steps` | Design |
|---|---:|---:|---:|---:|---|
| `libero_cf_spatial` | 15 | 50 | 750 | 220 | Spatial scenes with instructions redirecting to non-training objects (e.g., cookie box) |
| `libero_cf_object` | 10 | 50 | 500 | 280 | Object scenes targeting alternative objects already present in the scene |
| `libero_cf_long` | 10 | 50 | 500 | 500 | LIBERO-10 multi-step scenes with reassigned subgoals (task 09 is a compound 2-subgoal Faithful task) |
| `libero_cf_ood` | 15 | 50 | 750 | 220 | Spatial scenes introducing 5 unseen OOD objects (`coke / cup / beer / apple / banana`, 3 tasks each) |
| **Main 4-suite total** | **50** | **50** | **2,500** | — | **Equal-weight 4-suite primary benchmark (Paper Table 3)** |
| `libero_cf_spatial_focused` | 15 | 50 | 750 | 220 | Diagnostic variant removing original training objects from `cf_spatial` scenes (Paper Table 2) |
| **Full 5-suite total** | **65** | **50** | **3,250** | `settle = 10` | LIBERO-One runs all 5 suites and reports both 4-suite macro and per-suite breakdowns |

---

## 3. Training Data and Protocol

- **Zero-shot evaluation**: directly evaluates official LIBERO checkpoints (`OpenVLA-OFT`, `π₀`, `π₀.₅`, `X-VLA`) with no new demonstrations.
- **Paper mitigation (Counterfactual Action Guidance, CAG)**:
  - **TF-CAG**: training-free inference contrast between language-conditioned and language-dropped branches;
  - **VA-CAG**: trains a language-masked Vision-Action branch strictly on the **same standard LIBERO demonstrations** (`VLA-CF/*-libero-VA`).

---

## 4. What Changed Relative to Vanilla LIBERO

1. **5 unseen OOD objects**: adds `coke`, `apple`, `banana`, `beer`, and `cup` in `stable_hope_objects` / `hope_objects.py`, plus 65 counterfactual BDDLs and `.pruned_init` files.
2. **Multi-condition JSON library & OR termination**: `conditions/<suite>.json` defines multiple candidate predicates per task; upstream `eval/main_cf.py` applies `set_success_any_conditions` (OR termination) uniformly across all tasks. As a semantic fix, LIBERO-One switches `libero_cf_long` task `09` to compound AND termination/scoring across its two Faithful subgoals.
3. **Four-metric evaluation**: tracks **Grounding** (whether gripper contacts the condition's target body at any step) and **Success** (goal predicate satisfaction) separately for **F. (Faithful ↑)** and **B. (Biased ↓)**.

---

## 5. Capabilities Highlighted

- **True language-conditioned control vs. visual priors**: directly breaks the illusion that 97% vanilla LIBERO implies instruction following.
- **Disentangling grounding vs. motor execution**: high Faithful Grounding with lower Faithful Success indicates correct language comprehension but weaker motor skill on novel targets, whereas high Biased Grounding (80%–99%) exposes total visual override.
- **Open-vocabulary OOD grounding**: `cf_ood` tests whether VLM object semantics transfer cleanly to the action head.

---

## 6. Paper-Reported Results and Key Conclusions

### Paper Tables 3 & 7 (4-suite 50 tasks, %; `/` = zero-shot baseline, `TF`/`VA` = with CAG)

| Model | Metric | CAG | CF-Spatial (F↑/B↓) | CF-Object (F↑/B↓) | CF-Long (F↑/B↓) | CF-OOD (F↑/B↓) | **4-suite Avg (F↑ / B↓)** |
|---|---|---|---:|---:|---:|---:|---:|
| **OpenVLA-OFT** | Grounding | `/` | 6.8 / 84.7 | 2.0 / 99.6 | 4.0 / 62.9 | 6.0 / 87.3 | **4.7 / 83.6** |
| | Success | `/` | 1.1 / 80.7 | 0.0 / 97.6 | 0.2 / 54.4 | 0.1 / 81.7 | **0.4 / 78.6** |
| | Success | `VA` | 7.9 / 35.2 | 0.0 / 57.0 | 0.4 / 48.9 | 0.1 / 22.7 | 2.1 / 41.0 |
| **π₀** | Grounding | `/` | 70.9 / 37.1 | 6.0 / 59.4 | 20.4 / 83.1 | 18.0 / 72.4 | **28.8 / 63.0** |
| | Success | `/` | 34.4 / 19.1 | 0.0 / 45.0 | 1.1 / 63.1 | 2.7 / 52.9 | **9.6 / 45.0** |
| | Success | `VA` | 36.7 / 6.1 | 0.0 / 29.2 | 2.9 / 48.7 | 2.1 / 19.2 | 10.4 / 25.8 |
| **π₀.₅** | Grounding | `/` | 39.3 / 61.3 | 11.4 / 68.8 | 51.6 / 58.4 | 20.7 / 74.0 | **30.8 / 65.6** |
| | Success | `/` | 24.4 / 56.9 | 5.8 / 66.8 | 15.8 / 50.4 | 6.9 / 69.6 | **13.2 / 60.9** |
| | Success | `TF` | 27.3 / 33.3 | 9.2 / 41.4 | 20.9 / 36.7 | 9.9 / 62.7 | 16.8 / 43.5 |
| | Success | `VA` | 31.6 / 36.0 | 18.0 / 29.8 | 26.7 / 41.8 | 10.3 / 37.1 | **21.7 / 36.2** |
| **X-VLA** (App. T7) | Grounding | `/` | 22.1 / 72.1 | 1.4 / 70.4 | 98.2 / 23.3 | 27.3 / 58.4 | **37.3 / 56.1** |
| | Success | `/` | 3.2 / 58.9 | 0.0 / 50.2 | 47.6 / 9.1 | 4.4 / 38.8 | **13.8 / 39.3** |

### Key paper conclusions

1. **Visual shortcuts overwhelmingly defeat language**: `OpenVLA-OFT` scores only **0.4%** Faithful Success versus **78.6%** Biased Success; even the strongest zero-shot models (`π₀.₅`, `X-VLA`) achieve only **13.2%–13.8%** Faithful Success alongside **39.3%–60.9%** Biased Success.
2. **Removing training objects doubles faithfulness (Table 2)**: on `CF-Focused`, mean Faithful Grounding jumps from **39.0%** to **64.4%** and Success doubles from **20.0%** to **40.0%** (`π₀.₅` hits `54.4%`), proving visual distractors from training actively hijack policy execution.
3. **Inference-time contrastive guidance mitigates bias**: without counterfactual demos, `TF-CAG` lifts `π₀.₅` Faithful Grounding by +9.7 pp and cuts Biased Success by −17.4 pp; `VA-CAG` lifts Faithful Grounding by +15.5 pp (`46.3%`) and Faithful Success by +8.5 pp (`21.7%`).

---

## 7. Changes from Upstream to LIBERO-One and Usage

**Upstream → LIBERO-One changes:**

- **`[Upstream Bug Fix]` Official condition library, termination & exact Faithful/Biased role mapping** (`eval/main_cf.py`, `conditions/<suite>.json`):
  - BDDL `:goal` predicates in VLA-CF do not uniformly encode the required counterfactual / biased role (some tasks keep the training goal, while others such as `libero_cf_long` task `01`/`02`/`06` encode the instructed goal, and task `09` has a two-predicate compound Faithful goal missing `Turnon` in its BDDL `:goal`); `set_custom_conditions` in upstream `env_wrapper.py:109` is commented out. LIBERO-One preserves the `conditions` config key (`scripts/unify_libero.py`), loads `libero_cf/libero/conditions/<suite>.json`, uses OR-termination via `env.set_success_any_conditions(conds)` for single-goal tasks, and as a LIBERO-One semantic correction defaults `libero_cf_long` task `09` to compound AND-termination (`faithful_mode="all"`, `cf_biased=None`; pass `--cf-long-09-mode upstream_or` to replicate upstream `eval/main_cf.py`'s uniform OR-termination), evaluating predicates via `evaluate_conditions(conds)` plus gripper grounding via `_cf_conditions.py`.
  - Condition index `0` is **not** always Faithful across all suites (e.g., in `cf_spatial` / `cf_spatial_focused` / `cf_ood`, index `1` is the biased training goal while the Faithful target may sit at index `0`, `2`, or `3`). `resolve_cf_roles()` maps exact `(faithful_indices, biased_indices, faithful_mode)` for all 65 tasks across all 5 suites, and `tools/summarize.py` / `tools/final_table.py` report equal-weight 4-suite main-table macro averages alongside 5-suite breakdowns (note: `spatial_focused` removes the original training target per upstream README, so its `B.` metric is interpreted separately; upstream issue **#1** notes a specific `libero_cf_object` predicate case).
- **`[Convention Unification]` Official `max_steps`**: sets `spatial` / `spatial_focused` / `ood` = `220`, `object` = `280`, `long` = `500` (`eval/main_cf.py:100-109`), with `settle = 10`.

```bash
python -u simulation/run.py --env libero_bench --bench libero_cf --suites all \
  --output-dir runs/libero_cf --model-port 6109 --workers-per-node 16
```
