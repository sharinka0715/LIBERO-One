"""Strict audit of the language source: read the actual code, then measure on
each package's own distinctive suites.

Lesson from the earlier version: static detection only looked at the call site
`language = grab_language_from_filename(...)` without reading the function body,
and so missed that a package can modify that body to consult an override table
first.

This version:
1. uses the AST to extract both the expression that supplies `language` when a
   Task is constructed and the full body of any function it calls;
2. judges those bodies semantically (does it read a file, look up a dict, or
   only parse a filename?);
3. samples at runtime on each package's own distinctive suites rather than
   testing libero_spatial everywhere.

Usage: python -u tools/audit_lang_strict.py
"""

import ast
import os
import re
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
REPOS = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/repos"

SPECS = [
    ("libero_orig", "LIBERO", "."), ("libero_plus", "LIBERO-Plus", "."),
    ("libero_pro", "LIBERO-PRO", "."), ("libero_pro2", "LIBERO-Pro2.0", "simulator-source"),
    ("libero_cf", "LIBERO-CF", "."), ("libero_dyn", "LIBERO-Dynamic", "."),
    ("libero_para", "LIBERO-Para", "."),
    ("libero_tl", "LIBERO-OOD", "third_party/modified_libero"),
    ("libero_rec", "LIBERO-RECOVER", "LIBERO"), ("libero_safe", "SafeLIBERO", "safelibero"),
]


def bench_init(alias, repo, root):
    return os.path.join(REPOS, repo, root, alias, "libero", "benchmark", "__init__.py")


def analyse(path):
    """Return {the language assignment expression, semantic features of the
    relevant function bodies}."""
    src = open(path, encoding="utf-8", errors="ignore").read()
    tree = ast.parse(src)
    funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    # Find the language= argument expression in Task(...) calls
    exprs = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "Task":
            for kw in n.keywords:
                if kw.arg == "language":
                    exprs.append(ast.unparse(kw.value))
    # Also find plain language = ... assignments
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and any(
                getattr(t, "id", None) == "language" for t in n.targets):
            exprs.append("language = " + ast.unparse(n.value))
    # For each referenced function, extract features of its body
    feats = {}
    for fname, fnode in funcs.items():
        body = ast.unparse(fnode)
        f = {
            "reads_file": bool(re.search(r"\bopen\s*\(", body)),
            "parses_language_field": ":language" in body,
            "dict_lookup": bool(re.search(r"\w+_map\b|OVERRIDES|\.get\(", body)),
            "splits_filename": ".split('_')" in body or '.split("_")' in body,
            "lines": len(body.splitlines()),
        }
        feats[fname] = f
    return {"task_language_exprs": sorted(set(exprs)), "funcs": feats, "src": src}


def verdict(info):
    """Draw conclusions from code facts alone."""
    exprs = " ; ".join(info["task_language_exprs"])
    srcs = []
    # Check each function appearing in the expression
    for fname, f in info["funcs"].items():
        if fname not in exprs:
            continue
        if f["parses_language_field"] and f["reads_file"]:
            srcs.append(f"BDDL(:language) via {fname}()")
        if f["dict_lookup"]:
            srcs.append(f"override table via {fname}()")
        if f["splits_filename"]:
            srcs.append(f"filename via {fname}()")
    # The case of reading the BDDL inline
    if re.search(r"problem_info\[.language_instruction.\]", exprs):
        srcs.append("BDDL(problem_info)")
    if not srcs:
        srcs.append(f"unrecognised, expression={exprs!r}")
    return exprs, sorted(set(srcs))


def bddl_lang(path):
    if not os.path.exists(path):
        return "<bddl file does not exist>"
    txt = open(path, encoding="utf-8", errors="ignore").read()
    m = re.search(r"\(:language\s+(.*?)\)", txt, re.S)
    return " ".join(m.group(1).split()) if m else None


def own_suites(alias, d):
    """Pick the suites this package adds itself, rather than an inherited
    libero_spatial."""
    base = {"libero_spatial", "libero_object", "libero_goal", "libero_10",
            "libero_90", "libero_100"}
    own = [n for n in sorted(d) if n not in base]
    return (own[:3] if own else []) + ["libero_spatial", "safelibero_spatial"]


def runtime_sample(alias, n=3):
    mod = __import__(f"{alias}.libero", fromlist=["libero"])
    bm = __import__(f"{alias}.libero.benchmark", fromlist=["benchmark"])
    root = mod.get_libero_path("bddl_files")
    d = bm.get_benchmark_dict()
    out = []
    for name in own_suites(alias, d):
        if name not in d:
            continue
        try:
            s = d[name]()
        except Exception as e:
            out.append({"suite": name, "err": f"{type(e).__name__}"})
            continue
        if s.n_tasks == 0:
            continue
        rows = []
        for i in range(min(n, s.n_tasks)):
            t = s.get_task(i)
            # Reimplement the LIBERO-Plus loader's _view_ truncation rule
            f = t.bddl_file
            rf = (f.split("_view_")[0] + ".bddl") if "_view_" in f else f
            rows.append({
                "bddl": f[:62], "resolved": rf[:62] if rf != f else None,
                "task_lang": t.language,
                "bddl_lang": bddl_lang(os.path.join(root, t.problem_folder, rf)),
            })
        out.append({"suite": name, "n_tasks": s.n_tasks, "rows": rows})
        if len([o for o in out if "rows" in o]) >= 3:
            break
    return out


def main():
    for alias, repo, root in SPECS:
        print(f"\n{'='*72}\n### {alias}  ({repo})", flush=True)
        info = analyse(bench_init(alias, repo, root))
        exprs, srcs = verdict(info)
        print(f"  Task(language=) expression: {exprs[:150]}")
        print(f"  inferred source: {' | '.join(srcs)}")
        # Print the key features of the relevant functions, for manual review
        for fname, f in info["funcs"].items():
            if fname in exprs:
                print(f"    {fname}(): {f['lines']} lines, reads_file={f['reads_file']}, "
                      f"parses :language={f['parses_language_field']}, "
                      f"dict_lookup={f['dict_lookup']}, splits_filename={f['splits_filename']}")
        try:
            for blk in runtime_sample(alias):
                if "err" in blk:
                    print(f"  [{blk['suite']}] instantiation failed: {blk['err']}")
                    continue
                print(f"  [{blk['suite']}] {blk['n_tasks']} tasks")
                for r in blk["rows"][:2]:
                    same = r["task_lang"] == r["bddl_lang"]
                    print(f"     bddl={r['bddl']}" + (f"  -> actually read={r['resolved']}" if r["resolved"] else ""))
                    print(f"     task={r['task_lang']!r}")
                    print(f"     {'=' if same else '≠'}bddl={r['bddl_lang']!r}")
        except Exception as e:
            print(f"  !! runtime failure: {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
