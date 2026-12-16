"""Find third-party modules the libero packages import but that are not
installed in the current environment.

Static AST parsing plus importlib lookup only; none of the scanned code runs.

Usage: python -u tools/scan_missing_imports.py
"""

import ast
import importlib.util
import os
import sys
import sysconfig
from collections import defaultdict

REPOS = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/repos"
ALIASES = ["libero_orig", "libero_plus", "libero_pro", "libero_pro2", "libero_cf",
           "libero_dyn", "libero_para", "libero_tl",
           "libero_rec", "libero_safe"]
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".deps"}
STDLIB = set(sys.stdlib_module_names) | {"__future__"}


def top_imports(path):
    try:
        tree = ast.parse(open(path, encoding="utf-8", errors="ignore").read())
    except (SyntaxError, OSError, ValueError):
        return set()
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            out.add(n.module.split(".")[0])
    return out


def pkg_dir(alias):
    for dp, dns, _ in os.walk(REPOS):
        dns[:] = [d for d in dns if d not in SKIP_DIRS]
        if os.path.basename(dp) == alias:
            return dp
    return None


def main():
    missing = defaultdict(set)
    allmods = defaultdict(set)
    for alias in ALIASES:
        d = pkg_dir(alias)
        if not d:
            print(f"!! {alias} not found")
            continue
        mods = set()
        for dp, dns, fns in os.walk(d):
            dns[:] = [x for x in dns if x not in SKIP_DIRS]
            for fn in fns:
                if fn.endswith(".py"):
                    mods |= top_imports(os.path.join(dp, fn))
        mods -= STDLIB | set(ALIASES) | {"libero", "setup"}
        allmods[alias] = mods
        for m in sorted(mods):
            if importlib.util.find_spec(m) is None:
                missing[m].add(alias)
        print(f"{alias:14s} {len(mods):3d} third-party imports, "
              f"{sum(1 for m in mods if importlib.util.find_spec(m) is None)} missing", flush=True)
    print("\n=== missing modules (module -> which packages need it)")
    for m, who in sorted(missing.items(), key=lambda kv: -len(kv[1])):
        print(f"  {m:22s} {len(who)} packages: {', '.join(sorted(who))}")
    if not missing:
        print("  none")


if __name__ == "__main__":
    main()
