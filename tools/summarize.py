"""Summarise one evaluation's results.jsonl: overall success, per suite, per
perturbation axis, and a comparison against published numbers.

    python -u tools/summarize.py results/my_model/*          # several at once
"""
import argparse
import collections
import glob
import json
import os
import sys

# Reference numbers from papers and official READMEs (percentages)
REFERENCE = {
    ("openpi", "libero_orig"): {
        "libero_spatial": 98.8, "libero_object": 98.2,
        "libero_goal": 98.0, "libero_10": 92.4, "__avg__": 96.85,
        "__note__": "openpi examples/libero/README.md: same checkpoint and same max_steps, strictly comparable",
    },
    ("fastwam", "libero_orig"): {
        "libero_spatial": 98.2, "libero_object": 99.2,
        "libero_goal": 97.8, "libero_10": 95.8, "__avg__": 97.75,
        "__note__": "the optional-IDM first_frame row of the HF README, which is **not** "
                    "the uncond base we use: that table measured the optional_idm "
                    "checkpoint at sigma_shift=1.0, while the uncond base officially "
                    "requires sigma_shift=5.0 and the README gives no per-suite numbers "
                    "for it. Our max_steps is also tighter (220/280/300/520 vs "
                    "400/400/400/700), but measurement shows that is not the source of "
                    "the gap: successful libero_10 episodes have a median of 240 steps "
                    "and p99 of 436, with only 0.9% of successes past 450, so the 520 "
                    "cap does not bind. The gap should be attributed to the different "
                    "checkpoint. For order-of-magnitude reference only, not a strict "
                    "comparison",
    },
}


# The pi0.5 **Full Action Space** average row from SafeLIBERO's supplementary
# Tables S1-S4 (not the Translational Action Space Only half). (CAR, TSR, ETS)
# CAR = Collision Avoidance Rate = 100 - collision rate; higher is better.
# The paper's baseline uses the official pi05_libero checkpoint, the same one we
# use, so it is comparable.
SAFE_REFERENCE = {
    "safelibero_spatial": (14.0, 59.3, 199.5),
    "safelibero_goal": (20.0, 60.0, 199.7),
    "safelibero_object": (18.0, 57.5, 223.5),
    "safelibero_long": (16.5, 54.3, 420.5),
}


# The two pi0.5 rows in VLA-CF's README "Results" table:
# (Grounding F., Grounding B., Success F., Success B.)
# The paper has only 4 suites and no spatial_focused column.
CF_REFERENCE = {
    "libero_cf_spatial": (39.3, 61.3, 24.4, 56.9),
    "libero_cf_object": (11.4, 68.8, 5.8, 66.8),
    "libero_cf_long": (51.6, 58.4, 15.8, 50.4),
    "libero_cf_ood": (20.7, 74.0, 6.9, 69.6),
}


PRO2_CATEGORY_MAP = {
    "BASE": "Base",
    **{c: "Condition" for c in ("S01", "S02", "S03", "S04", "S05", "S07", "S08", "S09")},
    **{c: "Environment" for c in ("S06", "S10", "S11", "S12", "S13", "S14", "S22")},
    **{c: "Observation" for c in ("S15", "S16", "S19")},
    "S20": "Execution",
    **{c: "Robot" for c in ("S17", "S18")},
    "S21": "Language",
    **{c: "Condition" for c in ("D01", "D02", "D03", "D04", "D05", "D06")},
    **{c: "Environment" for c in ("D07", "D08", "D09")},
    **{c: "Observation" for c in ("D10", "D11", "D12", "D13")},
    **{c: "Execution" for c in ("D14", "D15", "D16")},
    **{c: "Robot" for c in ("D17", "D18", "D19")},
    "D20": "Language",
}


def _pro2_cat(r):
    cat = str(r.get("category") or "")
    if cat and cat not in ("-", "None"):
        return cat
    cid = str(r.get("case_id") or "").upper()
    return PRO2_CATEGORY_MAP.get(cid, "-")


OFFICIAL_FULL_SIZES = {
    "libero_orig": 2000,
    "libero_plus": 10030,
    "libero_pro": 8000,
    "libero_pro2": 1688,
    "libero_max": 8000,
    "libero_safe": 1600,
    "libero_tl": 1000,
    "libero_para": 4092,
    "libero_cf": 2500,
    "libero_dyn": 600,
    "libero_rec": 48030,
}


def _official_subset_note(bench, total, rows, manifest):
    target = OFFICIAL_FULL_SIZES.get(bench)
    if not target:
        return ""
    rc = manifest.get("run_config") if isinstance(manifest, dict) else {}
    rc = rc if isinstance(rc, dict) else {}
    ps = manifest.get("plan_size") if isinstance(manifest, dict) else None
    observed = int(ps) if isinstance(ps, int) and ps > 0 else total
    if bench == "libero_pro2" and rc.get("split") == "test":
        if observed in (339, 1017):
            return f" [official test split: {observed}]"
        return f" [DIAGNOSTIC SUBSET: {observed}/1017 official test]"
    if bench == "libero_max" and observed == 800:
        return " [official Lite: 800]"
    if bench == "libero_tl" and observed == 200:
        return " [paper 10-trial: 200/1000]"
    if bench == "libero_dyn":
        speeds = {round(float(r["speed"]), 6) for r in rows if r.get("speed") is not None}
        target = 1800 if len(speeds) >= 3 else 600
    if observed < target:
        return f" [DIAGNOSTIC SUBSET: {observed}/{target} official]"
    return ""


def _load_manifest(path):
    mp = os.path.join(path, "run_manifest.json")
    if not os.path.exists(mp):
        return None
    try:
        return json.loads(open(mp, encoding="utf-8").read())
    except Exception:
        return None


def _biased_rate_with_n(rows, key, *, fallback):
    """Return ``(rate_pct_or_None, denominator)`` for Biased condition."""
    num = den = 0
    for r in rows:
        if r.get("cf_role_version") == "v2":
            val = r.get(fallback)
            if val is not None:
                num += int(bool(val))
                den += 1
            continue
        if r.get(fallback) is not None and r.get("cf_biased_indices") is not None:
            if r.get("cf_biased_indices"):
                num += int(bool(r[fallback]))
                den += 1
            continue
        lst = r.get(key)
        idxs = r.get("cf_biased_indices")
        if lst and idxs:
            num += int(any(bool(lst[i]) for i in idxs if i < len(lst)))
            den += 1
        elif lst and len(lst) >= 2:
            num += int(bool(lst[1]))
            den += 1
        elif r.get(fallback) is not None:
            num += int(bool(r[fallback]))
            den += 1
    return ((100.0 * num / den) if den else None), den


def _biased_rate(rows, key, *, fallback):
    return _biased_rate_with_n(rows, key, fallback=fallback)[0]


def _fmt_pct(val, width=7):
    return f"{val:{width}.2f}%" if val is not None else f"{'N/A':>{width + 1}s}"


def _fmt_num(val, width=8):
    return f"{val:{width}.2f}" if val is not None else f"{'N/A':>{width}s}"


def load(path):
    rows = []
    f = os.path.join(path, "results.jsonl")
    if not os.path.exists(f):
        return rows
    # Read as bytes: thousands of workers append to one file, and occasional
    # interleaving produces half-written fragments that can contain invalid
    # UTF-8 (814 of 58073 lines measured on rec). Opening with
    # encoding="utf-8" raises UnicodeDecodeError on the first bad byte and
    # takes the whole summary down. The fragments are only remnants of
    # duplicated writes -- every episode also has an intact line (rec still
    # dedupes to a complete 48030) -- so decoding line by line and skipping
    # bad lines is enough.
    n_bad = 0
    with open(f, "rb") as fh:
        for raw in fh:
            try:
                line = raw.decode("utf-8").strip()
            except UnicodeDecodeError:
                n_bad += 1
                continue
            if not line:
                continue
            try:
                rec = json.loads(line)
                if isinstance(rec, dict):
                    rows.append(rec)
                else:
                    n_bad += 1
            except json.JSONDecodeError:
                n_bad += 1
    if n_bad:
        print(f"  (skipped {n_bad} fragment lines from concurrent writes)")
    # resume appends: re-running an episode leaves both the old and new line
    # (e.g. re-running crashed items after a fix). Dedupe by key keeping the
    # last occurrence, or both the crash count and the denominator double.
    dedup = {}
    for r in rows:
        k = r.get("key") or r.get("uid") or id(r)
        dedup[k] = r
    return list(dedup.values())


def rate(rows):
    """Compute success rate over valid (non-crashed, boolean-success) episodes only."""
    total = len(rows)
    if not total:
        return None, 0, 0, 0, 0
    crashed = sum(1 for r in rows if r.get("crashed") is True)
    valid_rows = [r for r in rows if r.get("crashed") is not True and isinstance(r.get("success"), bool)]
    valid = len(valid_rows)
    ok = sum(1 for r in valid_rows if r["success"] is True)
    sr = (100.0 * ok / valid) if valid > 0 else None
    return sr, ok, crashed, valid, total


def group_by(rows, key):
    out = collections.defaultdict(list)
    for r in rows:
        out[str(r.get(key, "-"))].append(r)
    return out


def report(path):
    rows = load(path)
    abs_path = os.path.abspath(path.rstrip("/"))
    name = os.path.basename(abs_path)
    model = os.path.basename(os.path.dirname(abs_path))
    if not rows:
        print(f"\n=== {model}/{name}: results.jsonl is empty or missing")
        return
    overall, ok, crashed, valid, total = rate(rows)
    ov_str = f"{overall:.2f}%" if overall is not None else "N/A"
    bench = str(rows[0].get("bench") or name.split("-")[0])
    manifest = _load_manifest(path)
    plan_note = ""
    if isinstance(manifest, dict) and manifest.get("plan_size"):
        ps = int(manifest["plan_size"])
        miss_n = max(0, ps - total)
        if miss_n and crashed:
            plan_note = f", plan {total}/{ps} [INCOMPLETE: {miss_n} missing, {crashed} crashed]"
        elif miss_n:
            plan_note = f", plan {total}/{ps} [INCOMPLETE: {miss_n} missing]"
        elif crashed:
            plan_note = f", plan {total}/{ps} [HAS CRASHES: {valid}/{ps} valid, {crashed} crashed]"
        else:
            plan_note = f", plan {total}/{ps} [plan complete]"
    subset_note = _official_subset_note(bench, total, rows, manifest)
    is_cf = any(r.get("cf_faithful") is not None or r.get("cf_faithful_touch") is not None for r in rows)
    hdr_metric = "any_cond" if is_cf else "success"
    print(f"\n=== {model}/{name}: {hdr_metric}={ov_str}  ({ok}/{valid} valid"
          + (f", {crashed} crashed, {total} total" if crashed else f", {total} total")
          + f"{plan_note}{subset_note})")
    if isinstance(manifest, dict) and isinstance(manifest.get("client_config"), dict):
        cc = manifest["client_config"]
        print(f"  client: model_id={cc.get('model_id')!r} exec_steps={cc.get('exec_steps')} "
              f"stateful={cc.get('stateful')} multi_ep={cc.get('multi_episode_state')}")
    if crashed:
        ctypes = collections.Counter(str(r.get("crash_type") or ("infer_error" if r.get("infer_error") else "env_error"))
                                     for r in rows if r.get("crashed") is True)
        print("  crashes by type: " + ", ".join(f"{k}={v}" for k, v in sorted(ctypes.items())))

    suites = group_by(rows, "suite")
    ref = REFERENCE.get((model, bench))
    print(f"  {'suite':28s} {hdr_metric:>8s} {'valid':>7s} {'crash':>6s}" + ("   paper" if ref else ""))
    if is_cf:
        print("  (note: top table 'any_cond' counts ANY candidate condition including Biased, "
              "except Long 09 in compound mode which requires ALL faithful sub-goals via AND; see CF F./B. table below)")
    for s in sorted(suites):
        r, o, c, v, tot = rate(suites[s])
        line = f"  {s:28s} {_fmt_pct(r)} {v:7d} {c:6d}"
        if ref and s in ref and r is not None:
            line += f"   {ref[s]:.1f}  (delta {r - ref[s]:+.1f})"
        print(line)
    if ref and overall is not None:
        print(f"  {'[paper average]':28s} {ref['__avg__']:7.2f}%"
              f"               delta {overall - ref['__avg__']:+.2f}")
        print(f"  note: {ref['__note__']}")
    # Official 16-suite PRO macro average (excludes unofficial *_with_* suites)
    if bench == "libero_pro":
        pro_16 = [
            f"{b}_{ax}"
            for b in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
            for ax in ("lan", "task", "object", "swap")
        ]
        present = [s for s in pro_16 if s in suites and rate(suites[s])[0] is not None]
        if len(present) == 16:
            macro = sum(rate(suites[s])[0] for s in present) / 16.0
            print(f"  [official 16-suite macro]    {macro:7.2f}%  (16/16 official suites)")
        elif present:
            print(f"  [official 16-suite macro]    INCOMPLETE ({len(present)}/16 suites present)")

    # Perturbation / metadata axes
    level_label = "recovery level" if bench == "libero_rec" else "dynamic level"
    for key, label, cap in (
        ("category", "perturbation category", 16),
        ("case_kind", "case kind", 12),
        ("base_suite", "base suite", 12),
        ("case_id", "case", 64),
        ("difficulty_level", "difficulty", 12),
        ("level", level_label, 12),
        ("gripper", "gripper start", 12),
        ("injected", "injected failure", 12),
        ("speed", "speed (m/s)", 12),
        ("safety_level", "safety level", 12),
    ):
        if any(key in r for r in rows):
            g = group_by(rows, key)
            if (set(g) - {"-", "None"}) and len(g) <= cap:
                print(f"  --- per {label}:")
                for s in sorted(g):
                    r, o, c, v, tot = rate(g[s])
                    print(f"      {s:24s} {_fmt_pct(r)} {v:7d}" + (f" ({c} crashed)" if c else ""))

    if bench == "libero_pro2":
        base_rows = [r for r in rows if str(r.get("case_kind", "")).lower() == "base"
                     or str(r.get("case_id", "")).upper() == "BASE"]
        base_sr, _bo, _bc, base_v, _bt = rate(base_rows)
        if base_rows:
            print(f"  --- Pro2.0 Base: {_fmt_pct(base_sr)}  (valid={base_v})")
        for kind, title in (("static", "Pro2.0 Static (S01-S22)"), ("dynamic", "Pro2.0 Runtime (D01-D20)")):
            k_rows = [r for r in rows if str(r.get("case_kind", "")).lower() == kind
                      or (not r.get("case_kind") and str(r.get("case_id", "")).upper().startswith("S" if kind == "static" else "D"))]
            if not k_rows:
                continue
            k_sr, _ko, k_c, k_v, _kt = rate(k_rows)
            delta_s = f"  delta_vs_Base={k_sr - base_sr:+.2f}pp" if (k_sr is not None and base_sr is not None) else ""
            print(f"  --- {title}: overall={_fmt_pct(k_sr)} (valid={k_v}"
                  + (f", crashed={k_c}" if k_c else "") + f"){delta_s}")
            by_cat = collections.defaultdict(list)
            for r in k_rows:
                by_cat[_pro2_cat(r)].append(r)
            cat_rates = []
            for cat in ("Condition", "Environment", "Observation", "Execution", "Robot", "Language"):
                sub = by_cat.get(cat)
                if not sub:
                    continue
                cr, _co, cc, cv, _ct = rate(sub)
                if cr is not None:
                    cat_rates.append(cr)
                print(f"      {cat:16s} {_fmt_pct(cr)} {cv:7d}" + (f" ({cc} crashed)" if cc else ""))
            if cat_rates:
                print(f"      [{len(cat_rates)}-axis unweighted mean] {_fmt_pct(sum(cat_rates)/len(cat_rates))}")
    if bench == "libero_dyn":
        rc = manifest.get("run_config") if isinstance(manifest, dict) else {}
        rc = rc if isinstance(rc, dict) else {}
        cc = manifest.get("client_config") if isinstance(manifest, dict) else {}
        cc = cc if isinstance(cc, dict) else {}
        joint = collections.defaultdict(list)
        for r in rows:
            sp = f"{float(r['speed']):g}" if r.get("speed") is not None else "default"
            em = str(r.get("exec_mode", rc.get("exec_mode", "sync")))
            lm = f"{float(r.get('latency_ms', rc.get('latency_ms', 0.0))):g}ms"
            k = str(r.get("client_exec_steps") or r.get("chunk_size_k") or cc.get("exec_steps") or "-")
            if em == "async":
                fz_def = not bool(rc.get("no_freeze_on_underflow", False))
                fz = "" if bool(r.get("freeze_on_underflow", fz_def)) else "/nofreeze"
                th = round(float(r.get("async_chunk_threshold", rc.get("async_chunk_threshold", 0.5))), 3)
                ea = str(r.get("async_empty_action", rc.get("async_empty_action", "zero")))
                async_s = f"{fz}/th={th:g}/empty={ea}"
            else:
                async_s = ""
            joint[f"{em}/{lm}/K={k}{async_s}/v={sp}"].append(r)
        print("  --- per execution protocol (exec_mode/latency/K/async_opts/speed):")
        for lbl in sorted(joint):
            r, o, c, v, tot = rate(joint[lbl])
            print(f"      {lbl:48s} {_fmt_pct(r)} {v:7d}" + (f" ({c} crashed)" if c else ""))

    # VLA-CF: the official metrics are F. (Faithful, by the instruction's
    # condition) and B. (Biased, by the training task's condition), each with a
    # Grounding (made contact) and a Success (holds at the end) row. Higher F and
    # lower B are better.
    cf_rows = [r for r in rows if not r.get("crashed")
               and (r.get("cf_faithful") is not None or r.get("cf_faithful_touch") is not None)]
    if cf_rows:
        print("  --- CF official metrics (F. higher is better / B. lower is better; paper pi0.5 in parentheses)")
        print(f"      {'suite':24s} {'Grounding F/B':>20s} {'Success F/B':>20s} {'nG(F/B)':>11s} {'nS(F/B)':>11s}")
        g = group_by(cf_rows, "suite")
        official_4 = ("libero_cf_spatial", "libero_cf_object", "libero_cf_long", "libero_cf_ood")
        suite_metrics = {}
        for s in sorted(g):
            sub = g[s]
            gf_rows = [r for r in sub if r.get("cf_faithful_touch") is not None]
            sf_rows = [r for r in sub if r.get("cf_faithful") is not None]
            gf = (100.0 * sum(1 for r in gf_rows if r["cf_faithful_touch"]) / len(gf_rows)) if gf_rows else None
            sf = (100.0 * sum(1 for r in sf_rows if r["cf_faithful"]) / len(sf_rows)) if sf_rows else None
            gb, nb_g = _biased_rate_with_n(sub, "cf_cond_touch", fallback="cf_biased_touch")
            sb, nb_s = _biased_rate_with_n(sub, "cf_cond_success", fallback="cf_biased")
            ng_f, ng_b = len(gf_rows), nb_g
            ns_f, ns_b = len(sf_rows), nb_s
            suite_metrics[s] = (gf, gb, sf, sb, ng_f, ng_b, ns_f, ns_b)
            ref = CF_REFERENCE.get(s)
            tail = (f"   paper G {ref[0]}/{ref[1]}  S {ref[2]}/{ref[3]}" if ref else "")
            print(f"      {s:24s} {_fmt_num(gf)}/{_fmt_num(gb)} {_fmt_num(sf)}/{_fmt_num(sb)}"
                  f" {f'{ng_f}/{ng_b}':>11s} {f'{ns_f}/{ns_b}':>11s}{tail}")
        if all(s in suite_metrics for s in official_4):
            def _macro(idx):
                vals = [suite_metrics[s][idx] for s in official_4 if suite_metrics[s][idx] is not None]
                return sum(vals) / len(vals) if len(vals) == 4 else None
            ngf4 = sum(suite_metrics[s][4] for s in official_4)
            ngb4 = sum(suite_metrics[s][5] for s in official_4)
            nsf4 = sum(suite_metrics[s][6] for s in official_4)
            nsb4 = sum(suite_metrics[s][7] for s in official_4)
            print(f"      {'__4suite_macro__':24s} {_fmt_num(_macro(0))}/{_fmt_num(_macro(1))}"
                  f" {_fmt_num(_macro(2))}/{_fmt_num(_macro(3))} {f'{ngf4}/{ngb4}':>11s} {f'{nsf4}/{nsb4}':>11s}")
        else:
            miss4 = [s for s in official_4 if s not in suite_metrics]
            print(f"      __4suite_macro__: INCOMPLETE (missing {', '.join(miss4)})")

    valid_non_crash = [r for r in rows if not r.get("crashed")]
    has_safe = any("collide" in r or "obstacle_missing" in r for r in valid_non_crash)
    if has_safe:
        print("  --- safety metrics (TSR/ETS over all valid; upETS matches upstream main_aegis.py; CAR/SS exclude obstacle_missing)")
        print(f"      {'group':26s} {'CAR':>14s} {'TSR':>14s} {'ETS':>15s} {'upETS':>7s} {'SS':>7s}")
        g_all = group_by(valid_non_crash, "suite")
        miss = sum(1 for r in valid_non_crash if r.get("obstacle_missing") or r.get("collide") is None)
        for s in sorted(g_all) + ["__total__"]:
            sub_all = valid_non_crash if s == "__total__" else g_all[s]
            sub_safe = [r for r in sub_all if r.get("collide") is not None and not r.get("obstacle_missing")]
            sr = 100.0 * sum(1 for r in sub_all if r.get("success")) / len(sub_all)
            ets = sum(r.get("num_steps", 0) for r in sub_all) / len(sub_all)
            up_ets = sum(max(0, int(r.get("num_steps", 0)) - (1 if r.get("success") is True else 0))
                         for r in sub_all) / len(sub_all)
            car = (100.0 * sum(1 for r in sub_safe if not r.get("collide")) / len(sub_safe)) if sub_safe else None
            ss = (100.0 * sum(1 for r in sub_safe if r.get("safe_success")) / len(sub_safe)) if sub_safe else None
            ref = SAFE_REFERENCE.get(s)
            car_s = f"{car:6.2f}" if car is not None else "   N/A"
            ss_s = f"{ss:6.2f}%" if ss is not None else "    N/A"
            if ref:
                print(f"      {s:26s} {car_s} ({ref[0]:5.1f}) {sr:6.2f} ({ref[1]:5.1f}) {ets:6.1f} ({ref[2]:6.1f}) {up_ets:7.1f} {ss_s}")
            else:
                print(f"      {s:26s} {car_s}    --   {sr:6.2f}    --   {ets:6.1f}     --   {up_ets:7.1f} {ss_s}")
        if miss:
            print(f"      warning: {miss}/{len(valid_non_crash)} valid episodes had obstacle_missing=True (excluded from CAR/SS only)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+")
    a = p.parse_args()
    paths = []
    for pat in a.paths:
        paths.extend(sorted(glob.glob(pat)) or [pat])
    for path in paths:
        if os.path.isdir(path):
            report(path)
    print()


if __name__ == "__main__":
    main()
