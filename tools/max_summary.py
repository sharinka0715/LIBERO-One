"""Aggregate LIBERO-MAX paired results, following the reporting requirements of
the official BENCHMARK_SPEC.

The six items the spec requires: (1) planned denominator with
complete/missing/duplicate counts, (2) Base SR / Dynamic SR / paired
difference, (3) the 2x2 cells, (4) the conditional regression rate,
(5) confidence intervals and a paired test, (6) breakdowns by event / suite /
source / substrate category.

Usage: python -u tools/max_summary.py <result dirs...> [--manifest <path>]
Pass both source groups' directories together and they are merged into one.
"""
import argparse
import json
import math
import os
from collections import defaultdict
from typing import Optional


REPORTING_FAMILY = {
    "camera_shift": "Observation",
    "sensor_noise_onset": "Observation",
    "target_relocation": "Geometry",
    "receptacle_relocation": "Geometry",
    "illumination_switch": "Appearance & clutter",
    "visual_theme_switch": "Appearance & clutter",
    "distractor_burst": "Appearance & clutter",
    "obstacle_insertion": "Path constraint",
}


def _extract_case_id(r: dict) -> str | None:
    cid = r.get("case_id")
    if cid:
        return str(cid)
    key = r.get("key")
    if isinstance(key, str) and key.startswith("libero_max/"):
        parts = key.split("/", 2)
        if len(parts) == 3 and parts[2]:
            return parts[2]
    return str(key) if key else None


def _pair_validity(
    r: dict, *, strict: bool = False,
) -> tuple[bool, Optional[bool], Optional[bool], Optional[str]]:
    """Validate paired Base/Dynamic fields and return (ok, base, dyn, reason)."""
    if r.get("crashed"):
        return False, None, None, "crashed"
    b = r.get("base_success") if isinstance(r.get("base_success"), bool) else (
        r.get("control_success") if isinstance(r.get("control_success"), bool) else None)
    d = r.get("dynamic_success") if isinstance(r.get("dynamic_success"), bool) else (
        r.get("intervention_success") if isinstance(r.get("intervention_success"), bool) else None)
    if b is None or d is None:
        return False, None, None, "missing_arm_success"
    c_init, i_init = r.get("control_init_sha256"), r.get("intervention_init_sha256")
    c_pref, i_pref = r.get("control_prefix_sha256"), r.get("intervention_prefix_sha256")
    if strict:
        if r.get("init_state_match") is not True:
            return False, b, d, "missing_or_false_init_state_match"
        if not (isinstance(c_init, str) and len(c_init) >= 16 and c_init == i_init):
            return False, b, d, "init_sha256_missing_or_mismatch"
        if r.get("action_prefix_match") is not True:
            return False, b, d, "missing_or_false_action_prefix_match"
        if not (isinstance(c_pref, str) and len(c_pref) >= 16 and c_pref == i_pref):
            return False, b, d, "prefix_sha256_missing_or_mismatch"
        if r.get("paired_outcome") != f"({int(b)},{int(d)})":
            return False, b, d, "paired_outcome_missing_or_mismatch"
    else:
        if r.get("init_state_match") is False or (c_init and i_init and c_init != i_init):
            return False, b, d, "init_state_mismatch"
        if r.get("action_prefix_match") is False or (c_pref and i_pref and c_pref != i_pref):
            return False, b, d, "action_prefix_mismatch"
        po = r.get("paired_outcome")
        if po is not None and po != f"({int(b)},{int(d)})":
            return False, b, d, "paired_outcome_mismatch"
    return True, b, d, None


def load(dirs):
    rows = {}
    bad = dup = conflict_dup = 0
    for d in dirs:
        p = os.path.join(d, "results.jsonl")
        if not os.path.exists(p):
            continue
        with open(p, "rb") as fh:
            for raw in fh:
                try:
                    line = raw.decode("utf-8").strip()
                except UnicodeDecodeError:
                    bad += 1
                    continue
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    bad += 1
                    continue
                if not isinstance(r, dict):
                    bad += 1
                    continue
                k = _extract_case_id(r)
                if not k:
                    bad += 1
                    continue
                if k in rows:
                    dup += 1
                    prev = rows[k]
                    if not prev.get("crashed") and not r.get("crashed"):
                        pb, pd = _pair_validity(prev)[1:3]
                        nb, nd = _pair_validity(r)[1:3]
                        if (pb, pd) != (nb, nd):
                            conflict_dup += 1
                rows[k] = r
    return rows, bad, dup, conflict_dup


_SHARED_RUN_CFG_KEYS = ("env", "seed", "num_steps_wait", "flip", "resolution", "instruction")
_CLIENT_CFG_KEYS = ("model_id", "exec_steps", "stateful", "multi_episode_state")


def _load_run_manifest(d: str) -> Optional[dict]:
    mp = os.path.join(d, "run_manifest.json")
    if not os.path.exists(mp):
        return None
    try:
        data = json.loads(open(mp, encoding="utf-8").read())
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def check_manifest_consistency(dirs: list[str], *, strict: bool = False) -> tuple[bool, list[str], Optional[dict]]:
    """Verify run_manifest.json protocol and client_config consistency across input dirs."""
    issues: list[str] = []
    manifests: list[tuple[str, dict]] = []
    for d in dirs:
        m = _load_run_manifest(d)
        if m is None:
            if strict:
                issues.append(f"missing or unreadable run_manifest.json in {d}")
            continue
        manifests.append((d, m))
        cc = m.get("client_config")
        if strict and (not isinstance(cc, dict) or not cc.get("model_id")):
            issues.append(f"missing client_config/model_id in {d}/run_manifest.json")
    if len(manifests) >= 2:
        d0, m0 = manifests[0]
        rc0 = m0.get("run_config") if isinstance(m0.get("run_config"), dict) else {}
        cc0 = m0.get("client_config") if isinstance(m0.get("client_config"), dict) else None
        for di, mi in manifests[1:]:
            rci = mi.get("run_config") if isinstance(mi.get("run_config"), dict) else {}
            cci = mi.get("client_config") if isinstance(mi.get("client_config"), dict) else None
            for k in _SHARED_RUN_CFG_KEYS:
                if rc0.get(k) != rci.get(k):
                    issues.append(f"run_config.{k} mismatch: {d0}={rc0.get(k)!r} vs {di}={rci.get(k)!r}")
            if (cc0 is None) != (cci is None):
                issues.append(f"client_config presence mismatch between {d0} and {di}")
            elif cc0 is not None and cci is not None:
                for k in _CLIENT_CFG_KEYS:
                    if cc0.get(k) != cci.get(k):
                        issues.append(f"client_config.{k} mismatch: {d0}={cc0.get(k)!r} vs {di}={cci.get(k)!r}")
    ref = manifests[0][1] if manifests else None
    return (len(issues) == 0), issues, ref


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    if not n:
        return float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return 100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half)


def mcnemar_exact_p(n10: int, n01: int) -> float:
    """Exact two-sided McNemar binomial p-value on discordant pairs.

    Uses ``scipy.stats.binomtest`` so large discordant counts (e.g. n10=2300,
    n01=238) never overflow float64; falls back to log-space summation if
    SciPy is unavailable.
    """
    m = int(n10) + int(n01)
    if m == 0:
        return 1.0
    k = min(int(n10), int(n01))
    try:
        from scipy.stats import binomtest
        return float(binomtest(k, m, 0.5, alternative="two-sided").pvalue)
    except Exception:
        log2 = math.log(2.0)
        log_terms = [
            math.lgamma(m + 1) - math.lgamma(i + 1) - math.lgamma(m - i + 1) - m * log2
            for i in range(k + 1)
        ]
        mx = max(log_terms)
        log_tail = mx + math.log(sum(math.exp(t - mx) for t in log_terms))
        return min(1.0, 2.0 * math.exp(log_tail))


def paired_bootstrap(pairs, n=2000, seed=0):
    """95% interval from a paired bootstrap (resampling the per-case
    Dynamic-minus-Base differences)."""
    import random
    if not pairs:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    k = len(pairs)
    est = []
    for _ in range(n):
        s = sum(pairs[rng.randrange(k)] for _ in range(k))
        est.append(100.0 * s / k)
    est.sort()
    return est[int(0.025 * (n - 1))], est[int(0.975 * (n - 1))]


def cells_of(rows):
    c = {"(1,1)": 0, "(1,0)": 0, "(0,1)": 0, "(0,0)": 0}
    for r in rows:
        ok, b, d, _ = _pair_validity(r)
        if ok:
            c[f"({int(b)},{int(d)})"] += 1
    return c


def block(rows, label, width=30):
    n = len(rows)
    if not n:
        return f"{label:<{width}} no data"
    b = sum(1 for r in rows if _pair_validity(r)[1])
    d = sum(1 for r in rows if _pair_validity(r)[2])
    bs, ds = 100.0 * b / n, 100.0 * d / n
    return f"{label:<{width}} n={n:5d}  Base {bs:6.2f}  Dynamic {ds:6.2f}  delta {ds - bs:+6.2f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--strict", action="store_true",
                    help="return exit code 1 unless manifest completeness and pair audits pass")
    args = ap.parse_args()
    if args.strict and not args.manifest:
        ap.error("--strict requires --manifest")

    row_map, bad, dup, conflict_dup = load(args.dirs)
    planned_ids = None
    manifest_dups = 0
    if args.manifest:
        raw_ids = [c["case_id"] for c in json.load(open(args.manifest))["cases"]]
        manifest_dups = len(raw_ids) - len(set(raw_ids))
        if manifest_dups:
            raise SystemExit(f"ERROR: manifest {args.manifest} contains {manifest_dups} duplicate case_id(s)")
        planned_ids = sorted(set(raw_ids))
    if planned_ids is not None:
        matched_rows = [row_map[cid] for cid in planned_ids if cid in row_map]
        planned_set = set(planned_ids)
        missing = len(planned_set - set(row_map))
        unexpected = len(set(row_map) - planned_set)
        planned = len(planned_ids)
    else:
        matched_rows = [row_map[cid] for cid in sorted(row_map)]
        missing = unexpected = planned = 0
    strict_audit = bool(args.strict)
    manifest_ok, manifest_issues, ref_manifest = check_manifest_consistency(args.dirs, strict=strict_audit)
    ok, crashed, invalid_reasons = [], 0, defaultdict(int)
    for r in matched_rows:
        valid, _b, _d, reason = _pair_validity(r, strict=strict_audit)
        if valid:
            ok.append(r)
        elif reason == "crashed":
            crashed += 1
        else:
            invalid_reasons[str(reason)] += 1
    invalid = sum(invalid_reasons.values())
    complete = bool(
        planned and missing == 0 and unexpected == 0 and crashed == 0
        and invalid == 0 and bad == 0 and conflict_dup == 0 and manifest_ok
    )

    print("=" * 76)
    print("(1) denominator and completeness")
    if isinstance(ref_manifest, dict):
        cc = ref_manifest.get("client_config") if isinstance(ref_manifest.get("client_config"), dict) else {}
        rc = ref_manifest.get("run_config") if isinstance(ref_manifest.get("run_config"), dict) else {}
        if cc:
            print(f"   checkpoint/client: model_id={cc.get('model_id')!r} exec_steps={cc.get('exec_steps')}"
                  f" stateful={cc.get('stateful')} multi_ep={cc.get('multi_episode_state')}")
        if rc:
            print(f"   run_config: flip={rc.get('flip')} resolution={rc.get('resolution')}"
                  f" seed={rc.get('seed')} wait={rc.get('num_steps_wait')} instr={rc.get('instruction')}")
    for iss in manifest_issues:
        print(f"   MANIFEST AUDIT FAILED: {iss}")
    print(f"   planned {planned or 'unknown'} / valid {len(ok)} / crashed {crashed}"
          f" / invalid {invalid} / duplicates {dup} (conflicts {conflict_dup}) / bad lines {bad}")
    if invalid_reasons:
        print(f"   invalid breakdown: {dict(invalid_reasons)}")
    if planned:
        print(f"   missing {missing} / unexpected {unexpected}"
              f"   execution_complete={'yes' if complete else 'no'}")
    if not complete:
        print("   WARNING: incomplete or failed pair/manifest audit (diagnostic summary only)")
    n_ok = len(ok)
    unreached = sum(1 for r in ok if r.get("trigger_unreached"))
    triggered = n_ok - unreached
    trig_pct = f"{100.0 * triggered / n_ok:.2f}%" if n_ok else "N/A"
    print(f"   trigger_coverage {triggered}/{n_ok} ({trig_pct}),"
          f" trigger_unreached {unreached} (kept in the denominator, per spec)")
    post_q_pos = sum(1 for r in ok if int(r.get("post_event_queries") or 0) > 0)
    post_of_valid = f"{100.0 * post_q_pos / n_ok:.2f}%" if n_ok else "N/A"
    post_of_trig = f"{100.0 * post_q_pos / triggered:.2f}%" if triggered else "N/A"
    print(f"   post_event_query_coverage {post_q_pos}/{n_ok} ({post_of_valid} of valid;"
          f" {post_q_pos}/{triggered} = {post_of_trig} of triggered)")
    pm_counts = defaultdict(int)
    for r in ok:
        if r.get("policy_pairing_mode"):
            pm_counts[str(r["policy_pairing_mode"])] += 1
    if pm_counts:
        print("   policy_pairing_mode: " + ", ".join(f"{k}={v}" for k, v in sorted(pm_counts.items())))
        if pm_counts.get("stateful_cold_reset"):
            print(f"   WARNING: {pm_counts['stateful_cold_reset']} case(s) used stateful_cold_reset"
                  " (stateful policy lacks snapshot_state/restore_state; intervention arm reset cold)")

    n = len(ok)
    if not n:
        print("no valid results")
        return 1
    b = sum(1 for r in ok if _pair_validity(r)[1])
    d = sum(1 for r in ok if _pair_validity(r)[2])
    bs, ds = 100.0 * b / n, 100.0 * d / n
    blo, bhi = wilson_ci(b, n)
    dlo, dhi = wilson_ci(d, n)
    diffs = [int(bool(_pair_validity(r)[2])) - int(bool(_pair_validity(r)[1])) for r in ok]
    lo, hi = paired_bootstrap(diffs)
    c = cells_of(ok)
    p_val = mcnemar_exact_p(c["(1,0)"], c["(0,1)"])
    print("\n(2) overall")
    print(f"   Base {bs:.2f}% [{blo:.2f}, {bhi:.2f}]   Dynamic {ds:.2f}% [{dlo:.2f}, {dhi:.2f}]")
    print(f"   paired delta {ds - bs:+.2f} pp   95% bootstrap CI [{lo:+.2f}, {hi:+.2f}]"
          f"   McNemar exact p={p_val:.3e}")

    keep, reg = c["(1,1)"], c["(1,0)"]
    cond_s = f"{100.0 * reg / (keep + reg):.2f}%" if (keep + reg) else "N/A"
    print("\n(3) paired cells (kept success / became success / event-caused regression / persistent failure)")
    print(f"   (1,1)={c['(1,1)']}  (0,1)={c['(0,1)']}"
          f"  (1,0)={c['(1,0)']}  (0,0)={c['(0,0)']}")
    print("\n(4) regression rate  count(1,0)/[(1,1)+(1,0)]"
          f" = {cond_s}   (how much of what Base solved the event destroyed)")

    print("\n(5) breakdowns")
    fam = defaultdict(list)
    for r in ok:
        fam[REPORTING_FAMILY.get(str(r.get("change_type")), "Other")].append(r)
    print("\n   -- per reporting family")
    for k in sorted(fam):
        print("     " + block(fam[k], k, width=28))
    for key, title in [("change_type", "per event"),
                       ("source_group", "per source"),
                       ("suite", "per suite"),
                       ("substrate_category", "per substrate category")]:
        g = defaultdict(list)
        for r in ok:
            g[str(r.get(key))].append(r)
        print(f"\n   -- {title}")
        for k in sorted(g, key=lambda x: -len(g[x])):
            print("     " + block(g[k], k, width=28))
    if not manifest_ok:
        return 1
    return 0 if (complete or not (args.strict or args.manifest)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
