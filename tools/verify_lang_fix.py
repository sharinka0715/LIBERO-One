"""Verify the language fix: check task by task that get_language's result matches
what the suite should produce.

Criteria, against vanilla LIBERO's filename-derived instruction as the baseline:
  - suites with no language perturbation: the fixed instruction should be
    **character-identical** to vanilla for the same task
  - suites with a language perturbation (Plus's _language_, PRO's *_lan and
    *_task): it should **differ** from vanilla -- otherwise the perturbation
    never reached the policy, which is the bug being fixed

Runs over everything, no sampling.
"""
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from integration import libero_one as LF  # noqa: E402

LOGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")

# Suites where the language is expected to be rewritten (their instructions
# should differ from vanilla by design)
EXPECT_CHANGED = re.compile(r"_(?:lan|task)$")


def build_baseline():
    """{bddl stem: vanilla filename-derived instruction}, 130 tasks."""
    import libero_orig.libero.benchmark as bm
    base = {}
    bd = bm.get_benchmark_dict()
    for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"):
        try:
            ts = bd[s]()
        except Exception:
            continue
        for tid in range(int(ts.n_tasks)):
            t = ts.get_task(tid)
            base[os.path.splitext(str(t.bddl_file))[0]] = str(t.language).strip()
    return base


def base_stem_of(alias, task):
    """The vanilla bddl stem for a task: strip suffixes and prefixes added by
    derived benchmarks."""
    stem = os.path.splitext(str(task.bddl_file))[0]
    if alias == "libero_plus":
        # Strip perturbation suffixes including _language_N so language-rewrite
        # tasks also resolve to their vanilla baseline and are genuinely audited.
        stem = re.sub(
            r"(?:_language_\d+)?(?:_view_\d+_\d+_\d+_\d+_\d+_initstate_\d+(?:_noise_\d+)?"
            r"|_light_\d+|_add_\d+|_table_\d+|_tb_\d+"
            r"|(?:_moved)?_level\d+_sample\d+|_language_\d+)$", "", stem)
    stem = re.sub(r"^\d+[-_]", "", stem)          # CF's 01- prefix
    stem = re.sub(r"^(?:BASE|[SD]\d{2})__", "", stem)  # Pro2.0's case prefix
    return stem


def check_bench(alias, baseline):
    L, bm = LF._mods(alias)[:2]
    bd = bm.get_benchmark_dict()
    out = {}
    for suite, _n in LF.list_suites(alias, only_usable=True):
        ts = bd[suite]()
        expect_changed = bool(EXPECT_CHANGED.search(suite)) and alias in LF._BDDL_LANG_BENCHES
        rec = {"n": 0, "no_baseline": 0, "match": 0, "changed": 0,
               "n_bad": 0, "expect_changed": expect_changed, "bad": []}
        for tid in range(int(ts.n_tasks)):
            t = ts.get_task(tid)
            try:
                p = ts.get_task_bddl_file_path(tid)
            except Exception:
                p = None
            got = LF.get_language(alias, t, suite=suite, bddl_path=p)
            if alias == "libero_plus" and "_language_" in str(getattr(t, "name", "")):
                expect_this = True       # language-rewrite axis: judged per task, not per suite
            else:
                expect_this = expect_changed
            ref = baseline.get(base_stem_of(alias, t))
            rec["n"] += 1
            if ref is None:
                rec["no_baseline"] += 1
                continue
            if got == ref:
                rec["match"] += 1
                if expect_this:
                    rec["n_bad"] += 1
                    if len(rec["bad"]) < 5:
                        rec["bad"].append({"task_id": tid, "why": "should have been rewritten but equals vanilla",
                                           "got": got[:90]})
            else:
                rec["changed"] += 1
                if not expect_this:
                    rec["n_bad"] += 1
                    if len(rec["bad"]) < 5:
                        rec["bad"].append({"task_id": tid, "why": "should not have been rewritten but differs from vanilla",
                                           "got": got[:90], "ref": ref[:90]})
        out[suite] = rec
    return out


def main() -> int:
    t0 = time.time()
    baseline = build_baseline()
    print(f"baseline: {len(baseline)} tasks ({time.time()-t0:.1f}s)", flush=True)
    out = {}
    total_bad = 0
    for alias in LF.PACKAGES:
        t1 = time.time()
        try:
            out[alias] = check_bench(alias, baseline)
        except Exception as e:
            out[alias] = {"__error__": f"{type(e).__name__}: {e}"}
            total_bad += 1
        nbad = sum(r.get("n_bad", 0) for r in out[alias].values() if isinstance(r, dict))
        total_bad += nbad
        ntask = sum(r.get("n", 0) for r in out[alias].values() if isinstance(r, dict))
        print(f"[{alias}] {len(out[alias])} suites / {ntask} tasks, {nbad} anomalies "
              f"({time.time()-t1:.1f}s)", flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "verify_lang.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(f"wrote logs/verify_lang.json (total {time.time()-t0:.1f}s, anomalies={total_bad})")
    return 1 if total_bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
