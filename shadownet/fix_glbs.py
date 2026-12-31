"""Write repaired copies of AI2-THOR GLBs whose primitives have non-contiguous attribute sets (e.g. only
TEXCOORD_1), which SAPIEN refuses to load. Sets are renumbered from 0 and material texCoord indices
remapped. Originals stay untouched; copies go to $SHADOWNET_FIXED_GLBS (default data/assets_fixed):
objects keep their path relative to ai2thorhab-uncompressed/assets, stages go under ai2thor-hab/.
Run once after downloading the ManiSkill AI2-THOR assets, before shadownet/gen.py:

    python -m shadownet.fix_glbs
"""
import glob, json, os, struct, sys

if __package__ in (None, ""):  # also allow `python shadownet/fix_glbs.py`
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datagen.thor import AI2  # noqa: E402

FIXED = os.path.abspath(os.environ.get("SHADOWNET_FIXED_GLBS", "data/assets_fixed"))
ROOT = os.path.abspath(f"{AI2}/ai2thorhab-uncompressed/assets")          # objects (keep the original layout)
ROOTS = {ROOT: FIXED,
         os.path.abspath(f"{AI2}/ai2thor-hab/assets"): os.path.join(FIXED, "ai2thor-hab")}   # stages
OUT = ROOTS[ROOT]
SEMS = ("TEXCOORD", "COLOR", "JOINTS", "WEIGHTS")


def fixed_path(path):
    """Repaired copy of `path` if one exists, else `path`."""
    p = os.path.abspath(path)
    for root, out in ROOTS.items():
        if p.startswith(root + "/"):
            q = out + p[len(root):]
            if os.path.exists(q):
                return q
    return path


def fix(f):
    with open(f, "rb") as fh:
        data = fh.read()
    clen, ctype = struct.unpack("<II", data[12:20])
    js = json.loads(data[20:20 + clen])
    rest = data[20 + clen:]
    changed, remap_mat = False, {}
    for m in js.get("meshes", []):
        for p in m.get("primitives", []):
            at = p.get("attributes", {})
            for sem in SEMS:
                idx = sorted(int(k.split("_")[1]) for k in at if k.startswith(sem + "_"))
                if idx and idx != list(range(len(idx))):
                    old = {i: at.pop(f"{sem}_{i}") for i in idx}
                    for new_i, i in enumerate(idx):
                        at[f"{sem}_{new_i}"] = old[i]
                    if sem == "TEXCOORD" and "material" in p:
                        remap_mat.setdefault(p["material"], {}).update({i: n for n, i in enumerate(idx)})
                    changed = True
    for mi, mp in remap_mat.items():
        def walk(o):
            if isinstance(o, dict):
                if "index" in o and "texCoord" in o:
                    o["texCoord"] = mp.get(o["texCoord"], 0)
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
        walk(js["materials"][mi])
    if not changed:
        return False
    jb = json.dumps(js, separators=(",", ":")).encode()
    jb += b" " * (-len(jb) % 4)
    body = struct.pack("<II", len(jb), ctype) + jb + rest
    pf = os.path.abspath(f)
    root = next(r for r in ROOTS if pf.startswith(r + "/"))
    out = ROOTS[root] + pf[len(root):]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".tmp", "wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)
    os.replace(out + ".tmp", out)
    return True


if __name__ == "__main__":
    for root, out in ROOTS.items():
        n = sum(fix(f) for f in glob.glob(root + "/**/*.glb", recursive=True))
        print("repaired", n, "files", root, "->", out)
