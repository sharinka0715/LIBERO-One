"""Compute each benchmark's evaluation surface for real (suite / task / trial /
episode / max_steps distribution).

Results go to logs/bench_tables_final.json, from which the max_steps tables in
the docs are generated rather than transcribed by hand. dyn and rec use their
own plugins and are handled separately at the end of the file.

Usage: MUJOCO_GL=egl python -u -I tools/bench_tables.py
"""
import argparse
import pathlib
import sys, json, collections, os
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from simulation.environments.libero_bench import (
    _enumerate_registry, resolve_suites, _DEFAULT_TRIALS, _bench_spec,
    _enumerate_manifest, _pro2_manifest)
_AP = argparse.ArgumentParser()
_AP.add_argument("--use-cache", action="store_true", help="reuse existing logs/bench_tables_final.json entries")
_AP.add_argument("--recover-root", default=None, help="override LIBERO-RECOVER scenes root")
_AP.add_argument("--allow-partial-recover", action="store_true")
_ARGS = _AP.parse_args()
OUT = str(pathlib.Path(__file__).resolve().parents[1] / 'logs' / 'bench_tables_final.json')
os.makedirs(os.path.dirname(OUT), exist_ok=True)
VALID_BENCHES = {
    'libero_orig', 'libero_plus', 'libero_pro', 'libero_pro2', 'libero_cf',
    'libero_para', 'libero_tl', 'libero_safe', 'libero_dyn', 'libero_rec', 'libero_max',
}
raw_out = json.load(open(OUT)) if (_ARGS.use_cache and os.path.exists(OUT)) else {}
out = {k: v for k, v in raw_out.items() if k in VALID_BENCHES and 'error' not in v}
for b in ['libero_orig', 'libero_plus', 'libero_pro', 'libero_pro2', 'libero_cf',
          'libero_para', 'libero_tl', 'libero_safe']:
    if b in out:
        continue
    try:
        sp = _bench_spec(b)
        if sp.mode == 'manifest':
            specs = _enumerate_manifest(b, ['all'], _DEFAULT_TRIALS[b])
            su = sorted({s.meta.get('base_suite', s.suite) for s in specs})
            cases = sorted({s.meta.get('case_id', '') for s in specs})
            extra = dict(cases=len(cases))
        else:
            su = resolve_suites(b, ['all'])
            lv = ('I', 'II') if b == 'libero_safe' else ()
            specs = _enumerate_registry(b, su, _DEFAULT_TRIALS[b], lv)
            extra = {}
        ms = collections.Counter(s.max_steps for s in specs)
        row = dict(suites=len(su), tasks=len({(s.suite, str(s.task_id)) for s in specs}),
                   trials=_DEFAULT_TRIALS[b], eps=len(specs),
                   max_steps=dict(sorted(ms.items())), **extra)
        if b == 'libero_safe':
            row['scenarios'] = len({(s.suite, str(s.task_id), s.meta.get('safety_level')) for s in specs})
        out[b] = row
    except Exception as e:
        out[b] = dict(error=f'{type(e).__name__}: {e}')
    print(b, out[b], flush=True)
    json.dump(out, open(OUT, 'w'), ensure_ascii=False, indent=1)

# dyn, rec, and max use their own plugins
import simulation.environments.libero_dynamic as DY
import simulation.environments.libero_recover as RC
for be, name in [(DY.LiberoDynamicBackend, 'libero_dyn'),
                 (RC.LiberoRecoverBackend, 'libero_rec')]:
    if name in out:
        continue
    p = argparse.ArgumentParser()
    be.add_arguments(p)
    argv = []
    if name == 'libero_rec':
        if _ARGS.recover_root:
            argv += ['--scenes-root', _ARGS.recover_root]
        if _ARGS.allow_partial_recover:
            argv.append('--allow-partial')
    specs = be.list_episodes(p.parse_args(argv))
    ms = dict(sorted(collections.Counter(s.max_steps for s in specs).items()))
    out[name] = dict(suites=len({s.suite for s in specs}), eps=len(specs), max_steps=ms)
    print(name, out[name], flush=True)
    json.dump(out, open(OUT, 'w'), ensure_ascii=False, indent=1)

if 'libero_max' not in out:
    mpath = pathlib.Path(__file__).resolve().parents[1] / 'repos/LIBERO-MAX/benchmark/max8000/libero_max_8000.json'
    if mpath.exists():
        cases = json.loads(mpath.read_text(encoding='utf-8'))['cases']
        out['libero_max'] = dict(
            suites=len({c['task_suite_name'] for c in cases}),
            events=len({c['scenario']['change_type'] for c in cases}),
            pairs=len(cases), eps=2 * len(cases),
        )
        print('libero_max', out['libero_max'], flush=True)
        json.dump(out, open(OUT, 'w'), ensure_ascii=False, indent=1)
