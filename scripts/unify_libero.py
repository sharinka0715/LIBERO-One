"""Rename each LIBERO variant's top-level ``libero`` package to a
non-conflicting name, and remove its dependencies on paths outside the repo.

Usage:
    python -u unify_libero.py --list
    python -u unify_libero.py --repo LIBERO-Plus [--dry-run]
    python -u unify_libero.py --all [--dry-run]

Four things are done per repository:
1. ``git mv <pkg_root>/libero <pkg_root>/<alias>``
2. rewrite import paths from ``libero.*`` to ``<alias>.*`` across every text
   file in the repository
3. overwrite ``<alias>/libero/__init__.py`` with libero_init_template.py, so the
   config directory lands inside the package
4. fix absolute paths outside the repo that upstream hardcoded (textures, and
   committed config.yaml files)
"""

import argparse
import os
import re
import subprocess
import sys
import time

REPOS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/repos"
TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))

# (repository directory, relative root holding the package, new top-level package name)
SPECS = [
    ("LIBERO", ".", "libero_orig"),
    ("LIBERO-Plus", ".", "libero_plus"),
    ("LIBERO-PRO", ".", "libero_pro"),
    ("LIBERO-Pro2.0", "simulator-source", "libero_pro2"),
    ("LIBERO-CF", ".", "libero_cf"),
    ("LIBERO-Dynamic", ".", "libero_dyn"),
    ("LIBERO-Para", ".", "libero_para"),
    ("LIBERO-OOD", "third_party/modified_libero", "libero_tl"),
    ("LIBERO-RECOVER", "LIBERO", "libero_rec"),
    ("SafeLIBERO", "safelibero", "libero_safe"),
]

# Direct submodules of the libero package, for matching dotted paths precisely
SUBPKGS = ["libero", "lifelong", "configs", "randomizer"]

# Code/config suffixes to rewrite (exclude prose .md/.txt and asset .xml/.bddl)
TEXT_EXT = {".py", ".yaml", ".yml", ".json", ".sh", ".cfg", ".toml", ".in", ".ini"}
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".deps"}

# Package-specific extra config keys required by upstream code
EXTRA_CONFIG_KEYS = {
    "libero_cf": {"conditions": "conditions"},
}


def build_patterns(alias):
    """Build the rewrite rules. Only module paths are touched, never data or
    suite names such as libero_spatial."""
    sub = "|".join(SUBPKGS)
    return [
        # from libero.xxx import / from libero import
        (re.compile(r"(?<![\w.])from\s+libero(?=[.\s])"), f"from {alias}"),
        # import libero.xxx / import libero
        (re.compile(r"(?<![\w.])import\s+libero(?=[.\s,)]|$)"), f"import {alias}"),
        # Remaining dotted paths, libero.<subpackage>
        (re.compile(rf"(?<![\w.])libero\.(?={sub})"), f"{alias}."),
    ]


def rewrite_file(path, patterns):
    try:
        with open(path, encoding="utf-8") as f:
            src = f.read()
    except (UnicodeDecodeError, OSError):
        return 0
    out, total = src, 0
    for pat, rep in patterns:
        out, n = pat.subn(rep, out)
        total += n
    if total:
        with open(path, "w", encoding="utf-8") as f:
            f.write(out)
    return total


def rewrite_refs(repo_dir, alias, dry_run):
    patterns = build_patterns(alias)
    files, hits = 0, 0
    for dp, dns, fns in os.walk(repo_dir):
        dns[:] = [d for d in dns if d not in SKIP_DIRS]
        for fn in fns:
            if os.path.splitext(fn)[1].lower() not in TEXT_EXT:
                continue
            p = os.path.join(dp, fn)
            if dry_run:
                try:
                    src = open(p, encoding="utf-8").read()
                except (UnicodeDecodeError, OSError):
                    continue
                n = sum(len(pat.findall(src)) for pat, _ in patterns)
            else:
                n = rewrite_file(p, patterns)
            if n:
                files += 1
                hits += n
    return files, hits


def patch_init(pkg_dir, alias, dry_run):
    """Overwrite <alias>/libero/__init__.py with the self-contained template, and
    remove the equivalent logic from utils."""
    with open(os.path.join(TOOLS_DIR, "libero_init_template.py"), encoding="utf-8") as fh:
        tpl = fh.read()
    tpl = tpl.replace("__ALIAS_UPPER__", alias.upper())
    tpl = tpl.replace("__EXTRA_KEYS__", repr(EXTRA_CONFIG_KEYS.get(alias, {})))
    target = os.path.join(pkg_dir, "libero", "__init__.py")
    done = []
    if os.path.exists(target):
        if not dry_run:
            open(target, "w").write(tpl)
        done.append("libero/__init__.py")
    # utils/__init__.py carries its own copy of the ~/.libero logic; make it
    # reuse the config above instead
    u = os.path.join(pkg_dir, "libero", "utils", "__init__.py")
    if os.path.exists(u):
        src = open(u).read()
        if "CONFIG_PATH" in src or "~/.libero" in src:
            new = ('from .. import (  # noqa: F401  use the in-package config\n'
                   '    config_file,\n'
                   '    get_default_path_dict,\n'
                   '    get_libero_path,\n'
                   '    libero_config_path,\n'
                   '    set_libero_default_path,\n'
                   ')\n')
            if not dry_run:
                open(u, "w").write(new)
            done.append("libero/utils/__init__.py")
    return done


def fix_external_paths(pkg_dir, dry_run):
    """Fix absolute paths outside the repo that upstream hardcoded."""
    fixed = []
    # Pre-index textures directories once instead of walking per XML match
    tex_dirs = [
        root for root, dns, _ in os.walk(pkg_dir)
        if not (dns.__setitem__(slice(None), [d for d in dns if d not in SKIP_DIRS]))
        and os.path.basename(root) == "textures"
    ]
    pat = re.compile(r'file="(?:/[^"]*/)+([^"/]+\.png)"')
    for dp, dns, fns in os.walk(pkg_dir):
        dns[:] = [d for d in dns if d not in SKIP_DIRS]
        for fn in fns:
            if not fn.endswith(".xml"):
                continue
            p = os.path.join(dp, fn)
            with open(p, encoding="utf-8", errors="ignore") as fh:
                src = fh.read()

            def _sub(m):
                png = m.group(1)
                cands = [dp, os.path.dirname(dp), os.path.dirname(os.path.dirname(dp)), *tex_dirs]
                for cand in cands:
                    if os.path.exists(os.path.join(cand, png)):
                        rel = os.path.relpath(os.path.join(cand, png), dp)
                        return f'file="{rel}"'
                return m.group(0)

            out, n = pat.subn(_sub, src)
            if n and out != src:
                if not dry_run:
                    with open(p, "w", encoding="utf-8") as fh:
                        fh.write(out)
                fixed.append(f"{os.path.relpath(p, pkg_dir)}({n})")
    # 2) Committed config.yaml files carry external absolute paths; delete them
    stale = os.path.join(pkg_dir, "config.yaml")
    if os.path.exists(stale):
        with open(stale, encoding="utf-8", errors="ignore") as fh:
            txt = fh.read()
        if re.search(r":\s*/", txt):
            if not dry_run:
                os.remove(stale)
            fixed.append("deleted config.yaml containing external absolute paths")
    return fixed


def patch_setup(repo_dir, pkg_root, alias, dry_run):
    """Rewrite distribution name, packages, console_scripts, and README guard."""
    s = os.path.join(repo_dir, pkg_root, "setup.py")
    if not os.path.exists(s):
        return []
    src = open(s).read()
    out = src
    out = re.sub(r'(name\s*=\s*)["\']libero[^"\']*["\']', rf'\1"{alias}"', out)
    out = re.sub(r'["\']libero["\']', f'"{alias}"', out)
    out = re.sub(r'["\']libero\.\*["\']', f'"{alias}.*"', out)
    out = re.sub(r'startswith\(\s*["\']libero["\']\s*\)', f'startswith("{alias}")', out)
    # Drop broken upstream console_scripts pointing to unpackaged `scripts.*`
    # and prefix remaining entry points so co-installed packages never collide.
    out = re.sub(
        r'^[ \t]*["\'][^"\']+=scripts\.[^"\']+["\'],?\r?\n',
        '',
        out,
        flags=re.M,
    )
    out = re.sub(
        r'(["\'])(lifelong\.main|lifelong\.eval)=',
        rf'\1{alias}.\2=',
        out,
    )
    # Guard unconditional README.md reads (e.g. LIBERO-RECOVER/LIBERO/setup.py has no local README.md)
    readme_pat = re.compile(
        r'with open\(path\.join\(this_directory,\s*["\'](?:\./)?README\.md["\']\),\s*encoding=["\']utf-8["\']\) as f:\n'
        r'\s*lines = f\.readlines\(\)\n'
        r'(?:\s*#[^\n]*\n)?'
        r'\s*lines = \[x for x in lines if "\.png" not in x\]\n'
        r'\s*long_description = ""\.join\(lines\)'
    )
    readme_guard = (
        '_readme = path.join(this_directory, "README.md")\n'
        'if not path.exists(_readme):\n'
        '    _readme = path.join(path.dirname(this_directory), "README.md")\n'
        'if path.exists(_readme):\n'
        '    with open(_readme, encoding="utf-8") as f:\n'
        '        lines = [x for x in f.readlines() if ".png" not in x]\n'
        '    long_description = "".join(lines)\n'
        'else:\n'
        f'    long_description = "{alias} (LIBERO-One renamed package)"'
    )
    out = readme_pat.sub(readme_guard, out)
    if out == src:
        return []
    if not dry_run:
        open(s, "w").write(out)
    return ["setup.py"]


def process(repo, pkg_root, alias, dry_run):
    t0 = time.time()
    repo_dir = os.path.join(REPOS_DIR, repo)
    pkg_parent = os.path.join(repo_dir, pkg_root)
    old, new = os.path.join(pkg_parent, "libero"), os.path.join(pkg_parent, alias)
    tag = "[dry-run] " if dry_run else ""
    print(f"{tag}=== {repo}: libero -> {alias}", flush=True)
    if os.path.isdir(old):
        if not dry_run:
            r = subprocess.run(["git", "-C", repo_dir, "mv",
                                os.path.relpath(old, repo_dir), os.path.relpath(new, repo_dir)],
                               capture_output=True, text=True)
            if r.returncode:
                print(f"  !! git mv failed: {r.stderr.strip()}"); return False
        print(f"  [1/4] directory renamed ({time.time()-t0:.1f}s)", flush=True)
    elif os.path.isdir(new):
        print(f"  [1/4] already renamed; verifying remaining idempotent patches ({time.time()-t0:.1f}s)", flush=True)
    else:
        print(f"  !! {old} not found"); return False
    target_pkg = new if (not dry_run or os.path.isdir(new)) else old
    files, hits = rewrite_refs(repo_dir, alias, dry_run)
    print(f"  [2/4] imports rewritten: {files} files / {hits} sites ({time.time()-t0:.1f}s)", flush=True)
    done = patch_init(target_pkg, alias, dry_run)
    print(f"  [3/4] config made self-contained: {', '.join(done) or 'none'} ({time.time()-t0:.1f}s)", flush=True)
    fx = fix_external_paths(target_pkg, dry_run)
    sp = patch_setup(repo_dir, pkg_root, alias, dry_run)
    print(f"  [4/4] external paths fixed: {len(fx)}; setup.py: {', '.join(sp) or 'unchanged'} "
          f"({time.time()-t0:.1f}s)", flush=True)
    for item in fx[:4]:
        print(f"        - {item}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true"); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.list:
        for r, p, al in SPECS:
            print(f"  {r:16s} {p:28s} -> {al}")
        return
    todo = SPECS if a.all else [s for s in SPECS if s[0] == a.repo]
    if not todo:
        sys.exit("no matching repository; use --list to see them")
    ok = sum(bool(process(*s, a.dry_run)) for s in todo)
    print(f"\ncompleted {ok}/{len(todo)} repositories")
    if ok != len(todo):
        sys.exit(1)


if __name__ == "__main__":
    main()
