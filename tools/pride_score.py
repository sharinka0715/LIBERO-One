"""Compute LIBERO-Para's official metric, PRIDE (Paraphrase Robustness Index).

PRIDE is not a plain success rate: it weights each success by how far the
paraphrase departs from the original instruction, so succeeding on a more
distant paraphrase scores higher.

S_K (keyword similarity) and S_T (structural similarity) are precomputed by the
repo into ``metrics/libero_para_metadata.csv``; this script only joins and
weights, and does not recompute Sentence-BERT or dependency-tree edit distance.

The join key prioritizes exact unique task matching across all 4,092 rows via
``task_name`` (or ``task_id`` mapped through ``libero_para``'s task map), keyed
as ``{high}_{mid}_{low}_eval{eval}_ver{batch_idx}`` so duplicate paraphrase
texts (4,092 rows vs 3,889 unique instructions) never collide or get
misclassified. Rewritten instruction text (strip + lower, last-wins per
upstream ``metrics/analyze_results.py:801-814``) is retained strictly as a
fallback for legacy logs lacking ``task_name``/``task_id``.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CSV = os.path.join(
    _REPO, "repos/LIBERO-Para/metrics/libero_para_metadata.csv")
ALPHAS = (0.0, 0.5, 1.0)        # the official sweep; the main text reports alpha=0.5


def load_exact_lookup(csv_path: str):
    """Return ``(by_task_name, by_instr, n_rows)``.

    ``by_task_name`` keys all 4,092 rows uniquely by
    ``{high}_{mid}_{low}_eval{eval}_ver{batch_idx}`` so per-category counts
    never collapse duplicate instructions. ``by_instr`` keeps last-wins
    instruction matching as a fallback for legacy logs lacking task_name/task_id.
    """
    by_task: dict[str, tuple] = {}
    by_instr: dict[str, tuple] = {}
    n_rows = 0
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            n_rows += 1
            val = (
                float(row["keyword_similarity"]),
                float(row["structural_similarity"]),
                row.get("high", "-"),
                row.get("mid", "-"),
                row.get("low", "-"),
            )
            tname = (
                f"{row['high']}_{row['mid']}_{row['low']}"
                f"_eval{row['eval']}_ver{row['batch_idx']}"
            )
            by_task[tname] = val
            by_instr[str(row["new_instruction"]).strip().lower()] = val
    return by_task, by_instr, n_rows


def load_lookup(csv_path: str):
    """Backward-compatible wrapper returning ``(by_instr, n_rows)``."""
    _by_task, by_instr, n_rows = load_exact_lookup(csv_path)
    return by_instr, n_rows


def _load_para_task_names() -> list[str]:
    try:
        from libero_para.libero.benchmark.libero_suite_task_map import libero_task_map
        return list(libero_task_map.get("libero_para", ()))
    except Exception:
        return []


def match_row(r: dict, by_task: dict, by_instr: dict, task_names: list[str]):
    tname = r.get("task_name")
    if not tname and str(r.get("suite") or "") == "libero_para" and r.get("task_id") is not None:
        tid = int(r["task_id"])
        if 0 <= tid < len(task_names):
            tname = task_names[tid]
    if tname and tname in by_task:
        return by_task[tname], "task_name"
    key = str(r.get("task_description", "")).strip().lower()
    hit = by_instr.get(key)
    return (hit, "instruction") if hit is not None else (None, None)


def load_rows(path: str):
    """Read results.jsonl in binary mode, skip corrupt lines, dedupe by key."""
    f = path if path.endswith(".jsonl") else os.path.join(path, "results.jsonl")
    if not os.path.exists(f):
        sys.exit(f"result file not found: {f}")
    dedup = {}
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
            except json.JSONDecodeError:
                n_bad += 1
                continue
            if not isinstance(rec, dict):
                n_bad += 1
                continue
            k = rec.get("key") or rec.get("uid") or len(dedup)
            dedup[k] = rec
    if n_bad:
        print(f"(skipped {n_bad} malformed lines)")
    return list(dedup.values())


def pride(samples, alpha: float) -> float:
    """samples: [(success, sk, st), ...]"""
    num = den = 0.0
    for ok, sk, st in samples:
        pd = max(0.0, 1.0 - (alpha * sk + (1.0 - alpha) * st))
        den += pd
        if ok:
            num += pd
    return 100.0 * num / den if den else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="results.jsonl or the directory containing it")
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--alpha", type=float, default=0.5,
                    help="alpha for the per-group breakdown; default 0.5, the official main-text setting")
    args = ap.parse_args()

    by_task, by_instr, n_rows = load_exact_lookup(args.csv)
    task_names = _load_para_task_names()
    print(f"metadata: {n_rows} rows -> {len(by_task)} exact task keys, "
          f"{len(by_instr)} unique instructions")

    all_rows = load_rows(args.path)
    crashed_n = sum(1 for r in all_rows if r.get("crashed"))
    rows = [r for r in all_rows if not r.get("crashed")]
    if not rows:
        sys.exit(f"no valid episodes in the results (total={len(all_rows)}, crashed={crashed_n})")

    samples, unmatched = [], []
    match_modes: collections.Counter = collections.Counter()
    by_dim: dict[str, dict[str, list]] = {
        "high": collections.defaultdict(list),
        "mid": collections.defaultdict(list),
        "low": collections.defaultdict(list),
    }
    for r in rows:
        hit, mode = match_row(r, by_task, by_instr, task_names)
        if hit is None:
            unmatched.append(str(r.get("task_name") or r.get("task_description", "")))
            continue
        match_modes[mode] += 1
        sk, st, high, mid, low = hit
        item = (bool(r.get("success")), sk, st)
        samples.append(item)
        by_dim["high"][high].append(item)
        by_dim["mid"][mid].append(item)
        by_dim["low"][low].append(item)

    n = len(samples)
    if n == 0:
        sys.exit(f"0/{len(rows)} episodes matched {args.csv}")
    sr = 100.0 * sum(1 for ok, _, _ in samples if ok) / n
    mode_note = ", ".join(f"{k}={v}" for k, v in sorted(match_modes.items()))
    crash_note = f", {crashed_n} crashed (total {len(all_rows)})" if crashed_n else ""
    print(f"\nmatched {n}/{len(rows)} valid episodes ({mode_note}){crash_note}"
          + (f", {len(unmatched)} unmatched" if unmatched else ""))
    print(f"success rate (SR): {sr:.2f}%")
    for a in ALPHAS:
        tag = "  <- official main-text setting" if abs(a - 0.5) < 1e-9 else ""
        print(f"PRIDE(alpha={a:.1f}): {pride(samples, a):.2f}{tag}")

    for dim in ("high", "mid", "low"):
        groups = by_dim[dim]
        if len(groups) <= 1:
            continue
        print(f"\n--- per {dim} category (alpha={args.alpha})")
        print(f"    {'category':24s} {'n':>6s} {'SR':>8s} {'PRIDE':>8s}")
        for name in sorted(groups):
            sub = groups[name]
            g_sr = 100.0 * sum(1 for ok, _, _ in sub if ok) / len(sub)
            print(f"    {name:24s} {len(sub):6d} {g_sr:7.2f}% "
                  f"{pride(sub, args.alpha):7.2f}")

    if unmatched:
        print(f"\nsample unmatched instructions: {unmatched[:3]}")


if __name__ == "__main__":
    main()
