"""Aggregate run metrics into the paper's table format.

Expects one run directory per (scene, method): <root>/<scene>/<method>/metrics_<step>.json, as written by
shadowgs.train (and third_party/fsgs/train_shadowgs.py). For each method and group of scenes it reports the mean over
scenes of
  PSNR   held-out PSNR (dB); `psnr_roi` for ScanNet / 3RScan, whose test views are only partly seen in training
  Dep.   median depth error in the region of interest (cm)
  Mass   free-space floater mass (Gaussians >= 10 cm from the reference surface, opacity-weighted volume) as % of the
         base method's floater mass in the same scene (the paper's primary metric; base = 3DGS by default)
  Share  floater mass as % of the model's own total Gaussian mass

  python scripts/summarize.py --root outputs --methods none ours opl1 opl1_ours \
      --group iTHOR ithor_kitchen1 ithor_living201 ithor_bedroom301 ithor_bathroom401 \
      --group DL3DV dl3dv_restaurant dl3dv_coffee dl3dv_classroom dl3dv_dental dl3dv_lobby dl3dv_reception
"""
from __future__ import annotations

import argparse
import json
import os


def load(root: str, scene: str, method: str, step: int):
    p = os.path.join(root, scene, method, f"metrics_{step}.json")
    if not os.path.exists(p):
        return None
    m = json.load(open(p))
    pk = "psnr_roi" if scene.startswith(("scannet", "3rscan")) else "psnr"
    fl = m.get("floaters", {})
    return dict(psnr=m["test"][pk], dep=100 * m["test"]["depth_median_err_roi"],
                mass=fl.get("floater_mass_free@0.1"), total=fl.get("mass_total"))


def aggregate(root, scenes, method, base, step):
    cs = [load(root, s, method, step) for s in scenes]
    bs = [load(root, s, base, step) for s in scenes]
    done = [(c, b) for c, b in zip(cs, bs) if c is not None and b is not None and c["mass"] is not None]
    if len(done) < len(scenes):
        return f"{len(done)}/{len(scenes)} scenes"
    n = len(done)
    return dict(psnr=sum(c["psnr"] for c, _ in done) / n, dep=sum(c["dep"] for c, _ in done) / n,
                mass=100 * sum(c["mass"] / b["mass"] for c, b in done) / n,
                share=100 * sum(c["mass"] / c["total"] for c, _ in done) / n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="outputs")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--base", default="none", help="method that defines Mass = 100 (3DGS)")
    ap.add_argument("--group", nargs="+", action="append", required=True, metavar=("NAME", "SCENE"),
                    help="benchmark name followed by its scenes; repeat per benchmark")
    ap.add_argument("--step", type=int, default=30000)
    a = ap.parse_args()
    for name, *scenes in a.group:
        print(f"\n{name} ({len(scenes)} scenes, step {a.step}, Mass relative to '{a.base}')")
        print(f"{'method':<24}{'PSNR':>8}{'Dep.':>8}{'Mass':>8}{'Share':>8}")
        for m in a.methods:
            r = aggregate(a.root, scenes, m, a.base, a.step)
            if isinstance(r, str):
                print(f"{m:<24}  missing: {r}")
            else:
                print(f"{m:<24}{r['psnr']:>8.2f}{r['dep']:>8.2f}{r['mass']:>8.0f}{r['share']:>8.1f}")


if __name__ == "__main__":
    main()
