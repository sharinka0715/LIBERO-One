"""Summarise every model's final results across all benchmarks, annotated with
how each compares to published numbers.

Each benchmark has a different headline metric, so success rate alone will not do:

- `libero_safe`: officially CAR / TSR / SS (CAR = 100 - collision rate)
- `libero_cf`: officially F. (Faithful) / B. (Biased), each with Grounding and Success
- `libero_para`: officially PRIDE (success weighted by paraphrase distance)
- `libero_max`: officially a paired difference, not a success rate
- the rest: success rate

Usage: python -u tools/final_table.py [results root]
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BENCHES = [
    ("libero_orig", "vanilla LIBERO", "success"),
    ("libero_plus", "LIBERO-Plus", "success"),
    ("libero_pro", "LIBERO-PRO", "success"),
    ("libero_pro2", "LIBERO-Pro2.0", "success"),
    ("libero_max", "LIBERO-MAX", "paired delta"),
    ("libero_safe", "SafeLIBERO", "TSR/CAR/SS"),
    ("libero_tl", "LIBERO-OOD", "success"),
    ("libero_para", "LIBERO-Para", "PRIDE"),
    ("libero_cf", "VLA-CF", "F./B."),
    ("libero_dyn", "LIBERO-Dynamic", "success"),
    ("libero_rec", "LIBERO-RECOVER", "success"),
]
TL_OFFICIAL_SUITES = {"libero_goal_ood", "libero_spatial_ood"}
CF_MAIN_SUITES = ("libero_cf_spatial", "libero_cf_object", "libero_cf_long", "libero_cf_ood")
PRO_OFFICIAL_SUITES = {
    f"{b}_{ax}"
    for b in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
    for ax in ("lan", "task", "object", "swap")
}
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


def _read_manifest(results_jsonl_path: str) -> dict | None:
    mp = os.path.join(os.path.dirname(results_jsonl_path), "run_manifest.json")
    if not os.path.exists(mp):
        return None
    try:
        data = json.loads(open(mp, encoding="utf-8").read())
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _manifest_plan(manifest: dict | None) -> int | None:
    if not isinstance(manifest, dict):
        return None
    ps = manifest.get("plan_size")
    return int(ps) if isinstance(ps, int) and ps > 0 else None


def load(model: str, bench: str, base: str):
    if bench == "libero_max":
        merged, found, found_dirs, plans, manifests = {}, [], [], [], []
        for g in ("plus", "pro"):
            for pat in (f"libero_max_{g}_strip-max8k", f"libero_max_{g}-full", f"libero_max_{g}"):
                q = os.path.join(base, model, pat, "results.jsonl")
                if os.path.exists(q):
                    sub, _ = _read(q)
                    for r in sub:
                        merged[r.get("case_id") or r.get("key") or len(merged)] = r
                    found.append(g)
                    found_dirs.append(os.path.dirname(q))
                    mf = _read_manifest(q)
                    if mf is not None:
                        manifests.append(mf)
                    ps = _manifest_plan(mf)
                    if ps is not None:
                        plans.append(ps)
                    break
        plan_tot = sum(plans) if (plans and len(plans) == len(found)) else None
        meta = {"dirs": found_dirs, "manifests": manifests,
                "manifest": manifests[0] if manifests else None}
        return (list(merged.values()), "+".join(found), plan_tot, meta) if found else (None, None, None, None)
    for suffix in ("-full", "-dev1gpu", ""):
        p = os.path.join(base, model, f"{bench}{suffix}", "results.jsonl")
        if os.path.exists(p):
            rows, tag = _read(p)
            mf = _read_manifest(p)
            return rows, tag, _manifest_plan(mf), {"dirs": [os.path.dirname(p)], "manifest": mf}
    return None, None, None, None


def _read(p: str):
    """Read bytes, dedupe, skip bad lines. See docs/running.md for the three
    kinds of abnormal row."""
    dedup = {}
    with open(p, "rb") as fh:
        for raw in fh:
            try:
                line = raw.decode("utf-8").strip()
            except UnicodeDecodeError:
                continue
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(r, dict):
                continue
            dedup[r.get("key") or r.get("uid") or len(dedup)] = r
    return list(dedup.values()), os.path.basename(os.path.dirname(p))


def _filter_rows(bench: str, rows: list) -> list:
    if bench == "libero_tl":
        return [r for r in rows if r.get("suite") in TL_OFFICIAL_SUITES]
    if bench == "libero_pro":
        return [r for r in rows if r.get("suite") in PRO_OFFICIAL_SUITES]
    if bench == "libero_cf":
        return [r for r in rows if r.get("suite") in CF_MAIN_SUITES]
    return rows


def _row_coverage_key(bench: str, r: dict) -> str:
    if bench == "libero_max":
        return str(r.get("case_id") or r.get("key") or r.get("uid"))
    return str(r.get("key") or r.get("uid"))


def _subset_tag(bench: str, all_n: int, filtered_n: int, plan_size: int | None,
                rows: list, manifest: dict | None) -> str:
    target = OFFICIAL_FULL_SIZES.get(bench)
    if not target:
        return ""
    rc = (manifest or {}).get("run_config") if isinstance(manifest, dict) else {}
    rc = rc if isinstance(rc, dict) else {}
    observed = plan_size if plan_size is not None else (filtered_n if bench == "libero_cf" else all_n)
    if bench == "libero_pro2" and rc.get("split") == "test":
        if observed in (339, 1017):
            return f" [test {observed}]"
        return f" [SUBSET {observed}/1017]"
    if bench == "libero_max":
        if observed == 800:
            return " [Lite 800]"
        return f" [SUBSET {observed}/{target}]" if observed < target else ""
    if bench == "libero_tl" and observed == 200:
        return " [10-trial 200]"
    if bench == "libero_dyn":
        speeds = {round(float(r["speed"]), 6) for r in rows if r.get("speed") is not None}
        target = 1800 if len(speeds) >= 3 else 600
    if bench == "libero_cf":
        observed = min(observed, filtered_n) if plan_size is None else (filtered_n if plan_size >= target else plan_size)
    return f" [SUBSET {observed}/{target}]" if observed < target else ""


def headline(bench: str, rows: list, source_tag: str = "", plan_size: int | None = None,
             manifest: dict | None = None, *, check_subset: bool = True,
             max_dirs: list[str] | None = None) -> str:
    all_n = len(rows)
    rows = _filter_rows(bench, rows)
    ok = [r for r in rows if not r.get("crashed")]
    n = len(ok)
    crashed_rows = [r for r in rows if r.get("crashed") is True]
    crashed = len(crashed_rows)
    infer_err_n = sum(1 for r in crashed_rows if r.get("crash_type") == "infer_error" or r.get("infer_error"))
    partial_tag = f" [PARTIAL {all_n}/{plan_size}]" if (plan_size and all_n < plan_size) else ""
    subset_tag = _subset_tag(bench, all_n, len(rows), plan_size, rows, manifest) if check_subset else ""
    if crashed and infer_err_n and infer_err_n < crashed:
        crash_tag = f" ({crashed} crashed: {infer_err_n} infer_err)"
    elif crashed and infer_err_n:
        crash_tag = f" ({crashed} crashed: infer_err)"
    elif crashed:
        crash_tag = f" ({crashed} crashed)"
    else:
        crash_tag = ""
    status_tag = f"{crash_tag}{partial_tag}{subset_tag}"
    if not ok:
        return f"no valid results{status_tag}"
    k_vals = {int(r["client_exec_steps"]) for r in ok if r.get("client_exec_steps") is not None}
    if len(k_vals) > 1:
        return f"MIXED_EXEC_STEPS ({sorted(k_vals)}){status_tag}"
    if bench == "libero_max":
        tools_dir = os.path.join(ROOT, "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import max_summary as MS
        if max_dirs and len(max_dirs) >= 2:
            m_ok, m_issues, _ref = MS.check_manifest_consistency(max_dirs, strict=False)
            if not m_ok:
                return f"MIXED_MANIFESTS ({len(m_issues)} diffs){status_tag}"
        valid_pairs = [r for r in ok if MS._pair_validity(r)[0]]
        if not valid_pairs:
            return f"no valid paired results{status_tag}"
        m = len(valid_pairs)
        b = sum(1 for r in valid_pairs if MS._pair_validity(r)[1])
        d = sum(1 for r in valid_pairs if MS._pair_validity(r)[2])
        c = MS.cells_of(valid_pairs)
        keep, reg = c["(1,1)"], c["(1,0)"]
        cr = 100.0 * reg / (keep + reg) if keep + reg else float("nan")
        tag = f" [{source_tag} only]" if source_tag in ("plus", "pro") else ""
        inv = n - m
        inv_tag = f" ({inv} inv)" if inv else ""
        return (f"B {100.0*b/m:.2f}/D {100.0*d/m:.2f}"
                f"/delta {100.0*(d-b)/m:+.2f}/regr {cr:.1f}%{tag}{inv_tag}{status_tag}")
    sr = 100.0 * sum(1 for r in ok if r.get("success") is True) / n
    if bench == "libero_safe":
        valid_safe = [r for r in ok if r.get("collide") is not None and not r.get("obstacle_missing")]
        m = len(valid_safe)
        if not m:
            return f"TSR {sr:.2f} / CAR N/A / SS N/A{status_tag}"
        car = 100.0 * sum(1 for r in valid_safe if not r.get("collide")) / m
        ss = 100.0 * sum(1 for r in valid_safe if r.get("safe_success")) / m
        return f"TSR {sr:.2f} / CAR {car:.2f} / SS {ss:.2f}{status_tag}"
    if bench == "libero_cf":
        by_s = {s: [r for r in ok if r.get("suite") == s] for s in CF_MAIN_SUITES}
        missing = [s for s in CF_MAIN_SUITES if not by_s[s]]
        if missing:
            return f"incomplete ({4 - len(missing)}/4 suites){status_tag}"
        def _rate_non_null(sub, key):
            vals = [bool(r[key]) for r in sub if r.get(key) is not None]
            return (100.0 * sum(vals) / len(vals)) if vals else None
        gf = [v for s in CF_MAIN_SUITES if (v := _rate_non_null(by_s[s], "cf_faithful_touch")) is not None]
        gb = [v for s in CF_MAIN_SUITES if (v := _rate_non_null(by_s[s], "cf_biased_touch")) is not None]
        sf = [v for s in CF_MAIN_SUITES if (v := _rate_non_null(by_s[s], "cf_faithful")) is not None]
        sb = [v for s in CF_MAIN_SUITES if (v := _rate_non_null(by_s[s], "cf_biased")) is not None]
        fmt = lambda xs: f"{sum(xs)/len(xs):.2f}" if len(xs) == 4 else "N/A"
        return f"G {fmt(gf)}/{fmt(gb)} | S {fmt(sf)}/{fmt(sb)}{status_tag}"
    if bench == "libero_pro":
        by_s = {s: [r for r in ok if r.get("suite") == s] for s in PRO_OFFICIAL_SUITES}
        present = [s for s, sub in by_s.items() if sub]
        if len(present) == 16:
            macro = sum(100.0 * sum(1 for r in by_s[s] if r.get("success")) / len(by_s[s])
                        for s in present) / 16.0
            return f"{macro:.2f}% (16-suite macro){status_tag}"
        return f"{sr:.2f}% ({len(present)}/16 suites){status_tag}"
    if bench == "libero_pro2":
        kinds = {}
        for r in ok:
            cid = str(r.get("case_id") or "").upper()
            k = str(r.get("case_kind") or ("base" if cid == "BASE" else ("static" if cid.startswith("S") else ("dynamic" if cid.startswith("D") else "other")))).lower()
            kinds.setdefault(k, []).append(r)
        parts = []
        for k, lbl in (("base", "B"), ("static", "S"), ("dynamic", "D")):
            sub = kinds.get(k)
            if sub:
                parts.append(f"{lbl} {100.0*sum(1 for r in sub if r.get('success') is True)/len(sub):.1f}")
        base_s = " / ".join(parts) if parts else f"{sr:.2f}%"
        return f"{base_s}{status_tag}"
    if bench == "libero_dyn":
        rc = (manifest or {}).get("run_config") if isinstance(manifest, dict) else {}
        rc = rc if isinstance(rc, dict) else {}
        cc = (manifest or {}).get("client_config") if isinstance(manifest, dict) else {}
        cc = cc if isinstance(cc, dict) else {}
        k_def = cc.get("exec_steps")
        ok_ks = {int(r.get("client_exec_steps") or r.get("chunk_size_k"))
                 for r in ok if (r.get("client_exec_steps") or r.get("chunk_size_k")) is not None}
        fallback_k = next(iter(ok_ks)) if len(ok_ks) == 1 else (int(k_def) if k_def is not None else None)
        protos = set()
        for r in rows:
            em = str(r.get("exec_mode", rc.get("exec_mode", "sync")))
            lm = round(float(r.get("latency_ms", rc.get("latency_ms", 0.0))), 3)
            k_val = r.get("client_exec_steps") or r.get("chunk_size_k")
            if k_val is None:
                k_val = fallback_k if r.get("crashed") else k_def
            k_norm = int(k_val) if k_val is not None else None
            fz_def = not bool(rc.get("no_freeze_on_underflow", False))
            fz = bool(r.get("freeze_on_underflow", fz_def)) if em == "async" else None
            th = round(float(r.get("async_chunk_threshold", rc.get("async_chunk_threshold", 0.5))), 3) if em == "async" else None
            ea = str(r.get("async_empty_action", rc.get("async_empty_action", "zero"))) if em == "async" else None
            protos.add((em, lm, k_norm, fz, th, ea))
        if len(protos) > 1:
            return f"MIXED_PROTOCOLS ({len(protos)} configs){status_tag}"
        em, lm, k_norm, fz, th, ea = next(iter(protos))
        k_s = f" K={k_norm}" if k_norm is not None else ""
        fz_s = " nofreeze" if (em == "async" and fz is False) else ""
        th_s = f" th={th:g}" if (em == "async" and th is not None and abs(th - 0.5) > 1e-6) else ""
        ea_s = f" empty={ea}" if (em == "async" and ea and ea != "zero") else ""
        sp_vals = {round(float(r["speed"]), 6) for r in ok if r.get("speed") is not None}
        sp_s = f" {len(sp_vals)}-spd" if len(sp_vals) >= 2 else (f" {next(iter(sp_vals)):g}mps" if len(sp_vals) == 1 else " 1-spd/cfg")
        return f"{sr:.2f}% ({em} {lm:g}ms{k_s}{fz_s}{th_s}{ea_s}{sp_s}){status_tag}"
    if bench == "libero_para":
        tools_dir = os.path.join(ROOT, "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import pride_score as PS
        by_task, by_instr, _ = PS.load_exact_lookup(PS.DEFAULT_CSV)
        task_names = PS._load_para_task_names()
        samples = []
        for r in ok:
            hit, _mode = PS.match_row(r, by_task, by_instr, task_names)
            if hit:
                samples.append((bool(r.get("success")), hit[0], hit[1]))
        pr_str = f"{PS.pride(samples, 0.5):.2f}" if samples else "N/A"
        return f"PRIDE {pr_str} / SR {sr:.2f} ({len(samples)}/{n} matched){status_tag}"
    return f"{sr:.2f}%{status_tag}"


def _submetric_valid_maps(bench: str, ok_map: dict[str, dict]) -> list[tuple[str, dict[str, dict]]]:
    """Return ``[(label, {key: row})]`` for every distinct metric denominator."""
    if bench == "libero_safe":
        safe_map = {k: r for k, r in ok_map.items()
                    if r.get("collide") is not None and not r.get("obstacle_missing")}
        return [("TSR", ok_map), ("CAR/SS", safe_map)]
    if bench == "libero_max":
        tools_dir = os.path.join(ROOT, "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import max_summary as MS
        return [("paired", {k: r for k, r in ok_map.items() if MS._pair_validity(r)[0]})]
    if bench == "libero_cf":
        return [
            ("G_F", {k: r for k, r in ok_map.items() if r.get("cf_faithful_touch") is not None}),
            ("G_B", {k: r for k, r in ok_map.items() if r.get("cf_biased_touch") is not None}),
            ("S_F", {k: r for k, r in ok_map.items() if r.get("cf_faithful") is not None}),
            ("S_B", {k: r for k, r in ok_map.items() if r.get("cf_biased") is not None}),
        ]
    if bench == "libero_para":
        tools_dir = os.path.join(ROOT, "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import pride_score as PS
        by_task, by_instr, _ = PS.load_exact_lookup(PS.DEFAULT_CSV)
        task_names = PS._load_para_task_names()
        return [("PRIDE", {k: r for k, r in ok_map.items() if PS.match_row(r, by_task, by_instr, task_names)[0] is not None})]
    return [("all", ok_map)]


def main() -> None:
    base = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "evaluate_results")
    models = sorted(
        d for d in os.listdir(base)
        if os.path.isdir(os.path.join(base, d)) and not d.startswith(".")
    ) if os.path.isdir(base) else []
    if not models:
        print(f"no model result directories found under {base}")
        return
    hdr = f"{'bench':16s} {'metric':12s} " + " ".join(f"{m:36s}" for m in models) + " evaluable"
    print(hdr)
    print("-" * len(hdr))
    audit_notes = []
    for bench, label, metric in BENCHES:
        cells, counts = [], []
        valid_maps: dict[str, dict[str, dict]] = {}
        tags: dict[str, str] = {}
        manifests: dict[str, dict | None] = {}
        for m in models:
            rows, tag, plan_size, meta = load(m, bench, base)
            if rows is None:
                cells.append("not run")
                continue
            mf = (meta or {}).get("manifest")
            mdirs = (meta or {}).get("dirs") if bench == "libero_max" else None
            cells.append(headline(bench, rows, tag or "", plan_size=plan_size,
                                  manifest=mf, max_dirs=mdirs))
            filt = _filter_rows(bench, rows)
            ok_map = {_row_coverage_key(bench, r): r for r in filt if not r.get("crashed")}
            valid_maps[m] = ok_map
            tags[m] = tag or ""
            manifests[m] = mf
            counts.append(len(ok_map))
        n_str = "-" if not counts else (str(counts[0]) if len(set(counts)) == 1 else "/".join(str(c) for c in counts))
        print(f"{bench:16s} {metric:12s} " + " ".join(f"{c:36s}" for c in cells) + f" {n_str}")
        if len(valid_maps) >= 2:
            per_sub: dict[str, dict[str, dict[str, dict]]] = {}
            for m, ok_map in valid_maps.items():
                for sub_lbl, sub_map in _submetric_valid_maps(bench, ok_map):
                    per_sub.setdefault(sub_lbl, {})[m] = sub_map
            for sub_lbl, m_sub_maps in per_sub.items():
                key_sets = [set(v) for v in m_sub_maps.values()]
                if any(ks != key_sets[0] for ks in key_sets[1:]):
                    common = sorted(set.intersection(*key_sets))
                    c_parts = []
                    for m, vm in m_sub_maps.items():
                        c_ok = [vm[k] for k in common]
                        c_val = headline(bench, c_ok, tags.get(m, ""), plan_size=None,
                                         manifest=manifests.get(m), check_subset=False) if c_ok else "no common"
                        c_parts.append(f"{m}={c_val}")
                    sub_tag = "" if sub_lbl == "all" else f"[{sub_lbl}]"
                    audit_notes.append(
                        f"  [coverage mismatch] {bench}{sub_tag}: common valid={len(common)} "
                        f"(per-model valid: {', '.join(f'{m}={len(v)}' for m, v in m_sub_maps.items())}; "
                        f"common metric: {'; '.join(c_parts)})"
                    )
    if audit_notes:
        print("\nCross-model coverage audit:")
        for line in audit_notes:
            print(line)


if __name__ == "__main__":
    main()
