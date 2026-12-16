"""Patch upstream env_wrapper.py reset() infinite retry loops (finally: continue).

Upstream LIBERO (and 9 derived forks) implement ``ControlEnv.reset()`` as::

    success = False
    while not success:
        try:
            ret = self.env.reset()
            success = True
        except RandomizationError:
            pass
        finally:
            continue

``finally: continue`` swallows EVERY exception (including non-RandomizationError
bugs and permanent placement failures) into an infinite loop. This script
replaces that block with a bounded 20-attempt ``RandomizationError`` retry so
valid retries behave identically while non-recoverable exceptions propagate.

Usage: python -u scripts/fix_env_wrapper_reset.py [--dry-run]
"""
import argparse
import glob
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAT = re.compile(
    r'^(?P<ind>[ \t]+)success = False\r?\n'
    r'(?P=ind)while not success:\r?\n'
    r'(?P=ind)[ \t]+try:\r?\n'
    r'(?P=ind)[ \t]+(?P<var>\w+)\s*=\s*self\.env\.reset\(\)\r?\n'
    r'(?P=ind)[ \t]+success = True\r?\n'
    r'(?P=ind)[ \t]+except RandomizationError:\r?\n'
    r'(?P=ind)[ \t]+pass\r?\n'
    r'(?P=ind)[ \t]+finally:\r?\n'
    r'(?P=ind)[ \t]+continue\r?\n',
    re.M,
)


def _replacement(m: re.Match) -> str:
    ind = m.group("ind")
    var = m.group("var")
    return (
        f"{ind}for _reset_attempt in range(20):\n"
        f"{ind}    try:\n"
        f"{ind}        {var} = self.env.reset()\n"
        f"{ind}        break\n"
        f"{ind}    except RandomizationError:\n"
        f"{ind}        if _reset_attempt == 19:\n"
        f"{ind}            raise\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    candidates = sorted(
        set(glob.glob(str(ROOT / "repos" / "*" / "libero_*" / "libero" / "envs" / "env_wrapper.py")))
        | set(glob.glob(str(ROOT / "repos" / "*" / "*" / "libero_*" / "libero" / "envs" / "env_wrapper.py")))
        | set(glob.glob(str(ROOT / "worktrees" / "libero-pro-max" / "libero" / "libero" / "envs" / "env_wrapper.py")))
    )
    patched = 0
    for path in candidates:
        p = Path(path)
        src = p.read_text(encoding="utf-8")
        new, n = PAT.subn(_replacement, src)
        if n > 0:
            patched += 1
            rel = os.path.relpath(p, ROOT)
            if args.dry_run:
                print(f"[dry-run] would patch {rel} ({n} site)", flush=True)
            else:
                p.write_text(new, encoding="utf-8")
                print(f"patched {rel} ({n} site)", flush=True)
    print(f"fix_env_wrapper_reset: checked {len(candidates)} files, patched {patched}", flush=True)


if __name__ == "__main__":
    main()
