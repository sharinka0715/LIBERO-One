"""Static scan: find XML attributes and Python API usages that error out or
change behaviour under MuJoCo 3.3.2.

Reads files only; no code from the scanned repositories is executed.

Rule provenance: MuJoCo's official changelog, 2.3.0 -> 3.3.2.
"""
import os
import re
import sys
import time
from collections import defaultdict

# (rule name, version, severity, regex). Severity: ERROR = fails to load or run,
# BEHAVIOR = silently changes behaviour, INFO = worth noting
XML_RULES = [
    ("option/collision removed", "3.0.0", "ERROR", r"<option\b[^>]*\bcollision\s*="),
    ("mpr_tolerance/mpr_iterations renamed to ccd_*", "3.2.3", "ERROR", r"\bmpr_(tolerance|iterations)\s*="),
    ("compiler/coordinate=global removed", "2.3.4", "ERROR", r"\bcoordinate\s*=\s*[\"']global"),
    ("compiler/exactmeshinertia removed", "3.2.5", "ERROR", r"\bexactmeshinertia\s*="),
    ("compiler/convexhull removed", "3.2.5", "ERROR", r"<compiler\b[^>]*\bconvexhull\s*="),
    ("flag/sensornoise removed", "3.1.4", "ERROR", r"\bsensornoise\s*="),
    ("actuatorforcerange renamed to actuatorfrcrange", "3.0.0", "ERROR", r"\bactuatorforce(range|limited)\s*="),
    ("composite types removed (rope/cloth/box/cylinder/sphere/grid/particle/loop)", "3.0-3.3", "ERROR",
     r"<composite\b[^>]*\btype\s*=\s*[\"'](rope|cloth|box|cylinder|sphere|grid|particle|loop)[\"']"),
    ("geom/shellinertia no longer applies to mesh geoms (use mesh/inertia=shell)", "3.3.0", "BEHAVIOR", r"\bshellinertia\s*=\s*[\"']true"),
    ("sensor noise no longer takes effect", "3.1.4", "BEHAVIOR", r"<[a-z]+\b[^>]*\bnoise\s*=\s*[\"'][0-9.]*[1-9]"),
    ("nativeccd set explicitly", "3.3.0", "INFO", r"\bnativeccd\s*="),
    ("PBR material child elements (3.2.5 moved to layer)", "3.2.5", "INFO", r"<material\b[^>]*>\s*<(rgb|normal|occlusion|roughness|metallic|emission)\b"),
]
PY_RULES = [
    ("mujoco_py (the old binding, incompatible with the mujoco>=2.1 python package)", "-", "ERROR", r"^\s*(import|from)\s+mujoco_py\b"),
    ("mjv_makeConnector removed", "3.2.5", "ERROR", r"\bmjv_makeConnector\b"),
    ("mju_rotVecMat(T) removed from the bindings", "3.2.0", "ERROR", r"\bmju_rotVecMatT?\b"),
    ("model.eq_active renamed to eq_active0", "3.0.0", "ERROR", r"\bmodel\w*\.eq_active\b|\._model\.eq_active\b"),
    ("data.solver_iter renamed to solver_niter", "3.0.0", "ERROR", r"\.solver_iter\b"),
    ("nstack renamed to narena", "3.0.0", "ERROR", r"\.nstack\b"),
    ("opt.mpr_* renamed to ccd_*", "3.2.3", "ERROR", r"\.mpr_(tolerance|iterations)\b"),
    ("opt.collision removed", "3.0.0", "ERROR", r"\.opt\.collision\b"),
    ("model.tex_rgb renamed to tex_data", "3.2.1", "ERROR", r"\.tex_rgb\b"),
    ("qLDiagSqrtInv removed", "3.2.7", "ERROR", r"\bqLDiagSqrtInv\b"),
    ("mj_activate/mj_deactivate removed", "2.3.6", "ERROR", r"\bmj_(de)?activate\b"),
    ("mj_makeEmptyFileVFS/mj_findFileVFS removed", "3.2.0", "ERROR", r"\bmj_(makeEmptyFileVFS|findFileVFS)\b"),
    ("sensor_noise is stored but no longer takes effect", "3.1.4", "BEHAVIOR", r"\bsensor_noise\b"),
    ("mjr_readPixels depth (reversed-Z since 3.0; mind the depth conversion)", "3.0.0", "INFO", r"\bmjr_readPixels\b"),
    ("a removed attribute written into XML assembled in code", "-", "ERROR",
     r"exactmeshinertia|['\"]convexhull['\"]|mpr_tolerance|mpr_iterations|sensornoise|coordinate=['\"]global"),
]


def scan(root):
    hits = defaultdict(list)
    counts = {"xml": 0, "py": 0}
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in (".git", "node_modules", "__pycache__")]
        for fn in fns:
            p = os.path.join(dp, fn)
            ext = fn.rsplit(".", 1)[-1].lower() if "." in fn else ""
            if ext not in ("xml", "py", "mjcf"):
                continue
            try:
                txt = open(p, encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            rules = PY_RULES if ext == "py" else XML_RULES
            counts["py" if ext == "py" else "xml"] += 1
            flags = re.M | re.I if ext != "py" else re.M
            for name, ver, sev, pat in rules:
                n = len(re.findall(pat, txt, flags))
                if n:
                    hits[(sev, name, ver)].append((os.path.relpath(p, root), n))
    return hits, counts


def main():
    root = sys.argv[1]
    label = sys.argv[2] if len(sys.argv) > 2 else root
    t0 = time.time()
    hits, counts = scan(root)
    print(f"## {label}: scanned xml={counts['xml']} py={counts['py']} in {time.time() - t0:.1f}s")
    if not hits:
        print("  no known incompatible usage found")
    order = {"ERROR": 0, "BEHAVIOR": 1, "INFO": 2}
    for (sev, name, ver), lst in sorted(hits.items(), key=lambda kv: order[kv[0][0]]):
        tot = sum(n for _, n in lst)
        ex = ", ".join(f"{f}({n})" for f, n in lst[:3])
        print(f"  [{sev}] {name} (MuJoCo {ver}): {len(lst)} files / {tot} sites; e.g. {ex}")


if __name__ == "__main__":
    main()
