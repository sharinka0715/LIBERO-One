# LIBERO-Para (`libero_para`)

| Field | Details |
|---|---|
| **Alias** | `libero_para` |
| **Paper** | *LIBERO-Para: A Diagnostic Benchmark and Metrics for Paraphrase Robustness in VLA Models* (EMNLP 2026 Main Oral, [arXiv:2603.28301](https://arxiv.org/abs/2603.28301)) |
| **Upstream repo** | `cau-hai-lab/LIBERO-Para` (pinned `6338dd06`) |
| **Focus** | Linguistically grounded, fine-grained **instruction paraphrase robustness** benchmark for VLAs |
| **Default scale** | 10 LIBERO-Goal scenes × 43 paraphrase cells = **4,092 instructions × 1 trial = 4,092 episodes** (paper averages 5 seeds) |
| **Training data** | **None** (eval-only; authors deliberately omit paraphrase training augmentation to avoid distribution leakage) |
| **Core metrics** | **PRIDE** (Paraphrase Robustness Index weighted by paraphrase distance, default `α=0.5`) and raw **SR** (%) |

---

## 1. What It Tests

**LIBERO-Para** isolates **linguistic paraphrase robustness** by freezing scene geometry, physics, and initial states completely while varying only natural language wording. Grounded in **Extended Paraphrase Typology (EPT)** and **Directive Types**, it factors rewrites along two orthogonal axes—**Object-referring** and **Action-referring**—so every failure maps directly to lexical, syntactic, or pragmatic linguistic shifts.

---

## 2. Scale: 43 Paraphrase Cells and Episodes

Built on all **10 LIBERO-Goal scenes** (`eval0`–`eval9`), crossing 4 Object levels (`None`, `Addition/Deletion`, `Same-Polarity Contextual`, `Same-Polarity Habitual`) with 11 Action levels (`None`, 3 lexical, 2 structural: coordination/subordination, 5 pragmatic: need/embedded imperative/permission/question/hint) yields **43 non-canonical cells** and **4,092 BDDL tasks** (3,889 unique strings):

| Cell group | Cells | Tasks / ep (1 seed) | Composition |
|---|---:|---:|---|
| **Object-only** | 3 | 259 | Action wording fixed; object nouns modified |
| **Action-only** | 10 | 870 | Lexical 253 + Structural 173 + Pragmatic 444 |
| **Compositional** | 30 | 2,963 | Lex+Lex 898 / Lex+Struct 590 / Lex+Prag 1,475 |
| **Total (`libero_para`)** | **43** | **4,092** | 386–423 paraphrases per Goal task; 1 trial/task/seed (paper uses 5 seeds) |

> Appendix E also validates the same 43-cell taxonomy on **CALVIN-Para** (15 tasks × 43 cells × 3 = 1,935 instructions).

---

## 3. Training Data and Protocol

- **No extra training data**: all models are fine-tuned on vanilla LIBERO (Goal-only or 4-suite mixed) and evaluated zero-shot on LIBERO-Para (HF: [`HAI-Lab/LIBERO-Para`](https://huggingface.co/datasets/HAI-Lab/LIBERO-Para)).
- **One author-trained ablation**: `π₀.₅ (expert-only)` freezes the VLM of `pi05_base` and fine-tunes only the Action Expert; the remaining 6 evaluated models use official public checkpoints.

---

## 4. What Changed Relative to Vanilla LIBERO

1. **Paraphrase-only BDDLs**: identical scenes, physics, and goal predicates; 4,092 BDDL files with rewritten `(:language ...)` sharing 10 `eval0..9.pruned_init` files (fixed init index `0`).
2. **Upstream init-state bug (fixed in LIBERO-One)**: upstream hardcoded `eval0.pruned_init` for every task (~90% wrong initial states); LIBERO-One resolves the matching `eval{0..9}.pruned_init` from each task name.
3. **PRIDE metric**: uniform SR overestimates robustness because trivial modifier additions inflate averages. PRIDE scores each instruction's difficulty via lexical similarity `S_K` (spaCy content lemmas + Sentence-BERT max-matching cosine) and syntactic tree-edit similarity `S_T` (Zhang-Shasha TED on dependency trees): `PD_i = 1 − (α·S_{K,i} + (1−α)·S_{T,i})` (`α=0.5`), then computes `PRIDE(α) = 100 × Σ(success_i · PD_i) / Σ(PD_i)`.

---

## 5. Capabilities Highlighted

- **True semantic & pragmatic preservation after fine-tuning**: tests whether robot fine-tuning preserves the underlying VLM's synonymy, syntax, and indirect-request comprehension (e.g., *"Is the range hot yet?"*).
- **Object lexical grounding**: exposes brittle template matching when nouns shift (`stove → range`, `cream cheese → cheese spread`).
- **Planning vs. execution error attribution**: DTW trajectory analysis separates early target misidentification (`Far-GT`) from late motor slips (`Near-GT`).

---

## 6. Paper-Reported Results and Key Conclusions

### Paper Tables 2, 3, and 5 (7 VLA configs, 5-seed means)

| Model (Params) | LIBERO-Goal SR (%) | **LIBERO-Para SR (%)** | Drop (pp) | **PRIDE (`α=0.5`)** | SR Overestimation (%) | Planning failures Far-GT (%) |
|---|---:|---:|---:|---:|---:|---:|
| **Xiaomi-Robotics-0** (4.7B) | 98.8 | **76.0** | −22.8 | **69.2** | 8.9% | 92.5% |
| **π₀.₅** (3.3B) | 97.6 | 71.4 | −26.2 | 65.4 | **8.4%** | 91.6% |
| **OpenVLA-OFT (goal)** (7.5B) | 97.9 | 64.7 | −33.2 | 58.8 | 9.1% | 95.5% |
| **OpenVLA-OFT (mixed)** (7.5B) | 96.1 | 63.7 | −32.4 | 56.3 | 11.6% | 90.9% |
| **X-VLA** (0.9B) | 97.8 | 62.1 | −35.7 | 52.7 | 15.1% | 86.3% |
| **VLA-Adapter** (0.6B) | 98.2 | 46.3 | −51.9 | 36.1 | 22.0% | 92.2% |
| **π₀.₅ (expert-only)** | 78.6 | 39.1 | −39.5 | 32.0 | 18.2% | 79.5% |

- **By cell group (Table 4, 7-VLA mean)**: Original `95.0%` → Action-only `82.1%` (−12.9) → Object-only `78.6%` (−16.4) → **Compositional `52.4%` (−42.6)**.

### Key paper conclusions

1. **Universal paraphrase fragility across scales**: models achieving 96%–99% on LIBERO-Goal lose **22.8–51.9 pp**; larger parameter counts do not automatically confer linguistic robustness.
2. **Object lexical variation is the primary bottleneck**: substituting object nouns causes sharper drops than action edits and compounds severely with pragmatic rewrites (`52.4%`).
3. **79.5%–95.5% of failures are planning-level (`Far-GT`)**: phrasing shifts derail target selection right at the start of execution.
4. **PRIDE removes uniform-SR inflation**: correlates strongly with cell SR (`r = −0.802`, `ρ = −0.831`, beating METEOR/BERTScore/BLEU) and exposes **8.4%–22.0%** overestimation in unweighted SR.

---

## 7. Changes from Upstream to LIBERO-One and Usage

**Upstream → LIBERO-One changes:**

- **`[Upstream Bug Fix]` Exact `eval{0..9}.pruned_init` loading**: upstream's benchmark registry hardcodes `eval0.pruned_init` for every task, causing ~90% of the 4,092 tasks to load the wrong goal's initial state. `LF.get_task_init_states()` resolves the exact `eval{0..9}.pruned_init` file from each task filename.
- **`[Convention Unification]` Base-suite vs `libero_para` instructions** (`integration/libero_one.py`): upstream modified base suites to read BDDL `:language`; `get_language()` restores filename-derived instructions on base suites for comparability with `libero_orig` while preserving all 4,092 BDDL paraphrases on `libero_para`.
- **`[Convention Unification]` Official `max_steps` & offline PRIDE tool**: sets `max_steps = 300` (`eval_scripts/examples/eval_pi05.py:281`), `settle = 10`, and implements exact offline PRIDE computation in `tools/pride_score.py` (exact 4,092-task matching via `task_name` / `task_id` against `{high}_{mid}_{low}_eval{eval}_ver{batch_idx}` in `libero_para_metadata.csv` so duplicate instruction strings never misclassify per-category breakdowns, with instruction-text fallback and `max(0, pd)` clamping).

```bash
python -u simulation/run.py --env libero_bench --bench libero_para --suites all \
  --output-dir runs/libero_para --model-port 6108 --workers-per-node 16

python -u tools/pride_score.py runs/libero_para/results.jsonl
```
