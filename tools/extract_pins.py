"""Extract the key simulation-side dependency constraints from each repository
(reading git objects only; no repository code is executed)."""
import re, subprocess, sys, json, time
KEYS = ["mujoco", "robosuite", "numpy", "gym", "gymnasium", "bddl", "robomimic", "torch", "opencv-python",
        "egl_probe", "egl-probe", "hydra-core", "transformers", "jax", "numba", "scipy", "pyopengl", "imageio", "dm_control", "robocasa"]
PAT = re.compile(r"(?i)(?<![\w-])(" + "|".join(re.escape(k) for k in KEYS) + r")\s*(\[[^\]]*\])?\s*((?:[<>=!~]=?|@)\s*[^\s,;\"'#\]]+(?:\s*,\s*[<>=!~]=?\s*[^\s,;\"'#\]]+)*)")
PY = re.compile(r"(?i)(python_requires\s*=\s*['\"][^'\"]+['\"]|requires-python\s*=\s*['\"][^'\"]+['\"]|python\s*[=<>]=?\s*3\.\d+(?:\.\d+)?|python3\.\d+|py3\d{1,2}|^3\.\d+(?:\.\d+)?$)")
def git(repo, *a):
    r = subprocess.run(["git", "-C", repo, *a], capture_output=True, text=True, check=True)
    return r.stdout
def main(repo, label):
    t0 = time.time()
    files = git(repo, "ls-tree", "-r", "HEAD", "--name-only").splitlines()
    dep = [f for f in files if re.search(r"(^|/)(requirements[^/]*\.txt|setup\.py|setup\.cfg|pyproject\.toml|environment[^/]*\.ya?ml|Dockerfile[^/]*|\.python-version)$", f)]
    dep += [f for f in files if f.lower() in ("readme.md",) or re.search(r"(^|/)(install|INSTALL|setup)[^/]*\.(sh|md)$", f)]
    out = {}
    for f in dep:
        txt = git(repo, "show", f"HEAD:{f}")
        hits = sorted({(m.group(1).lower(), re.sub(r"\s+", "", m.group(3))) for m in PAT.finditer(txt)})
        py = sorted({m.group(0).strip() for m in PY.finditer(txt)}) if f.endswith((".python-version", "setup.py", "pyproject.toml", ".yml", ".yaml", "Dockerfile")) or "Dockerfile" in f or f.lower()=="readme.md" else []
        if hits or py: out[f] = {"pins": hits, "python": py[:6]}
    print(f"## {label}  ({len(dep)} dependency-related files, {time.time()-t0:.1f}s)")
    for f, v in out.items():
        pins = " ".join(f"{k}{s}" for k, s in v["pins"])
        print(f"  {f}: {pins} {'| PY: ' + ', '.join(v['python']) if v['python'] else ''}")
if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
