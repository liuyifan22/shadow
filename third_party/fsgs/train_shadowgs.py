"""FSGS (Zhu et al., ECCV 2024) on our scene format, with our shadow-consistency term as an optional plug-in.

The training loop is FSGS's train.py (same losses, schedule, proximity-guided unpooling, monocular-depth
Pearson loss on train and pseudo views, opacity resets), with three changes needed to run on our data:
  * cameras / images come from shadowgs.data.Scene (same train views as shadowgs.train for --n-train);
  * the initial point cloud is our depth init (shadowgs.train.init_params: "sfm" or "sfmsparse"),
    used in place of a COLMAP sparse cloud; FSGS then builds its own scales/rotations/opacities from it;
  * pseudo views are interpolations between random pairs of train cameras (FSGS's LLFF/360 pose generators
    assume forward-facing or object-centric captures; our indoor loops are neither).
With --shadow one, shadowgs.train.shadow_backward is called on the same Gaussian tensors every
--shadow-every iterations after --shadow-warmup (detached surface points, own backward pass, gradients
accumulate into the FSGS optimizer; densification statistics only see the camera render, as in shadowgs).
At the end the model is exported to shadowgs format and evaluated with shadowgs.train.evaluate, so the
metrics are directly comparable with the shadowgs.train runs.

Setup: clone FSGS (https://github.com/VITA-Group/FSGS, commit a536a64) into third_party/FSGS and install it as its
README says (diff-gaussian-rasterization with depth output, simple-knn); FSGS's monocular depth (MiDaS DPT-Hybrid)
is fetched by torch.hub. Set FSGS_DIR if the clone lives elsewhere.
Run from the repository root:
  python third_party/fsgs/train_shadowgs.py --data data/ithor_kitchen1_pred --out outputs/fsgs/<name> --n-train 20 \
      --init sfm --seed 0 [--shadow one --bias-std-mult 2]
Real scenes: --init ply --depth_pseudo_weight 0.03.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FSGS_DIR = os.environ.get("FSGS_DIR", os.path.join(REPO, "third_party", "FSGS"))
sys.path.insert(0, FSGS_DIR)
sys.path.insert(1, REPO)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torchmetrics.functional.regression import pearson_corrcoef  # noqa: E402

from arguments import ModelParams, OptimizationParams, PipelineParams  # noqa: E402
from gaussian_renderer import render as fsgs_render  # noqa: E402
from scene.gaussian_model import GaussianModel  # noqa: E402
from utils.graphics_utils import BasicPointCloud, getProjectionMatrix  # noqa: E402
from utils.loss_utils import l1_loss_mask, ssim  # noqa: E402

from shadowgs.data import Scene as SScene  # noqa: E402
from shadowgs.metrics import MeshDistance  # noqa: E402
from shadowgs.train import C0, Config, LightModel, evaluate, init_params, render as gs_render, shadow_backward  # noqa: E402


class Cam:
    """Minimal FSGS camera from a c2w (OpenCV) + pinhole K with a centred principal point."""

    def __init__(self, c2w, K, w, h, image=None, depth_image=None):
        w2c = torch.linalg.inv(c2w).float()
        self.image_width, self.image_height = int(w), int(h)
        self.FoVx = 2 * math.atan(w / (2 * float(K[0, 0])))
        self.FoVy = 2 * math.atan(h / (2 * float(K[1, 1])))
        self.znear, self.zfar = 0.01, 100.0
        self.world_view_transform = w2c.T.contiguous().cuda()
        self.projection_matrix = getProjectionMatrix(self.znear, self.zfar, self.FoVx, self.FoVy).transpose(0, 1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]
        self.original_image = image
        self.depth_image = depth_image


def slerp(q0, q1, t):
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - t) * th) * q0 + math.sin(t * th) * q1) / math.sin(th)


def rot_to_quat(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat()


def quat_to_rot(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q).as_matrix()


def pseudo_poses(views, n, rng):
    """n c2w poses interpolated between random pairs of train cameras (position lerp, rotation slerp)."""
    c2ws = [v.c2w.cpu().numpy().astype(np.float64) for v in views]
    out = []
    for _ in range(n):
        i, j = rng.choice(len(c2ws), 2, replace=False)
        t = rng.uniform(0.0, 1.0)
        P = np.eye(4)
        P[:3, 3] = (1 - t) * c2ws[i][:3, 3] + t * c2ws[j][:3, 3]
        P[:3, :3] = quat_to_rot(slerp(rot_to_quat(c2ws[i][:3, :3]), rot_to_quat(c2ws[j][:3, :3]), t))
        out.append(torch.tensor(P, dtype=torch.float32, device="cuda"))
    return out


def params_view(g: GaussianModel):
    """shadowgs-format parameter dict sharing storage (and autograd) with the FSGS tensors."""
    return {"means": g._xyz, "scales": g._scaling, "quats": g._rotation, "opacities": g._opacity.squeeze(-1),
            "sh0": g._features_dc, "shN": g._features_rest}


def main():
    p = argparse.ArgumentParser()
    lp, op, pp = ModelParams(p), OptimizationParams(p), PipelineParams(p)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-train", type=int, default=None)
    p.add_argument("--init", choices=["sfm", "sfmsparse", "ply"], default="sfm")  # sfm: depth init as shadowgs --init depth; ply: <data>/init.ply (real scenes)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-pseudo", type=int, default=10000)
    # shadow plug-in (same names / defaults as shadowgs.train)
    p.add_argument("--shadow", choices=["none", "one", "two"], default="none")
    p.add_argument("--bias-std-mult", type=float, default=0.0)
    p.add_argument("--lambda-s", type=float, default=0.5)
    p.add_argument("--shadow-warmup", type=int, default=1000)
    p.add_argument("--shadow-every", type=int, default=2)
    # weight the one-sided term per surface point by the predictor confidence (conf/ in the scene dir)
    p.add_argument("--shadow-conf", action="store_true")
    # all-lit control: "zero" treats every pixel as lit (light-path carving only, no shadow information)
    p.add_argument("--shadow-gt", choices=["gt", "zero"], default="gt")
    p.add_argument("--train_bg", action="store_true")
    args = p.parse_args()
    dataset, opt, pipe = lp.extract(args), op.extract(args), pp.extract(args)

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    init_kw = dict(init="ply" if args.init == "ply" else "depth")
    if args.init == "sfmsparse":
        init_kw.update(n_init=20000, init_noise=0.05, init_outlier_frac=0.15)
    cfg = Config(data=args.data, out=args.out, n_train=args.n_train, seed=args.seed, iters=opt.iterations,
                 shadow=args.shadow, bias_std_mult=args.bias_std_mult, lambda_s=args.lambda_s,
                 shadow_warmup=args.shadow_warmup, shadow_every=args.shadow_every, shadow_conf=args.shadow_conf, shadow_gt=args.shadow_gt, **init_kw)
    meta = {"method": "fsgs", "fsgs_args": {k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool, type(None)))},
            "shadowgs_config": asdict(cfg)}
    with open(os.path.join(args.out, "config.json"), "w") as f:  # shadowgs Config (for eval_offline) + FSGS args
        json.dump(asdict(cfg) | {"fsgs": meta["fsgs_args"]}, f, indent=2)

    scene = SScene(args.data, "cuda", None)
    train_views = scene.train_views(args.n_train)

    # initial point cloud: our depth init, exactly as shadowgs.train builds it for this init / seed
    p0 = init_params(cfg, scene, train_views)
    pts = p0["means"].detach().cpu().numpy()
    cols = (p0["sh0"].detach()[:, 0] * C0 + 0.5).clamp(0, 1).cpu().numpy()
    del p0

    from utils.depth_utils import estimate_depth  # loads MiDaS DPT-Hybrid (FSGS's monocular prior)

    cams = []
    for v in train_views:
        img = v.image.permute(2, 0, 1).contiguous()
        cams.append(Cam(v.c2w, v.K, v.w, v.h, image=img, depth_image=estimate_depth(img).cpu().numpy()))
    centers = np.stack([v.c2w[:3, 3].cpu().numpy() for v in train_views])
    extent = 1.1 * float(np.max(np.linalg.norm(centers - centers.mean(0), axis=1)))
    v0 = train_views[0]
    pseudo = [Cam(P, v0.K, v0.w, v0.h) for P in pseudo_poses(train_views, args.n_pseudo, np.random.default_rng(args.seed))]

    gaussians = GaussianModel(args)
    gaussians.create_from_pcd(BasicPointCloud(points=pts, colors=cols, normals=np.zeros_like(pts)), extent)
    gaussians.training_setup(opt)
    background = torch.zeros(3, device="cuda")

    light = LightModel(cfg, scene, train_views) if args.shadow != "none" else None
    view_of = {id(c): v for c, v in zip(cams, train_views)}
    log, t0 = [], time.time()
    viewpoint_stack, pseudo_stack = None, None
    for iteration in range(1, opt.iterations + 1):
        if iteration % 500 == 0:
            gaussians.oneupSHdegree()
        if not viewpoint_stack:
            viewpoint_stack = cams.copy()
        cam = viewpoint_stack.pop(random.randint(0, len(viewpoint_stack) - 1))
        pkg = fsgs_render(cam, gaussians, pipe, background)
        image, vsp, vis, radii = pkg["render"], pkg["viewspace_points"], pkg["visibility_filter"], pkg["radii"]

        gt = cam.original_image
        Ll1 = l1_loss_mask(image, gt)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt))
        rd = pkg["depth"][0].reshape(-1, 1)
        md = torch.tensor(cam.depth_image).cuda().reshape(-1, 1)
        depth_loss = min(1 - pearson_corrcoef(-md, rd), 1 - pearson_corrcoef(1 / (md + 200.0), rd))
        loss = loss + args.depth_weight * depth_loss
        if iteration > args.end_sample_pseudo:
            args.depth_weight = 0.001

        if iteration % args.sample_pseudo_interval == 0 and args.start_sample_pseudo < iteration < args.end_sample_pseudo:
            if not pseudo_stack:
                pseudo_stack = pseudo.copy()
            pc = pseudo_stack.pop(random.randint(0, len(pseudo_stack) - 1))
            pp_ = fsgs_render(pc, gaussians, pipe, background)
            rdp = pp_["depth"][0].reshape(-1, 1)
            mdp = estimate_depth(pp_["render"], mode="train").reshape(-1, 1)
            dlp = (1 - pearson_corrcoef(rdp, -mdp)).mean()
            if torch.isnan(dlp).sum() == 0:
                loss = loss + min((iteration - args.start_sample_pseudo) / 500.0, 1) * args.depth_pseudo_weight * dlp

        ls_val = float("nan")
        if light is not None and iteration > args.shadow_warmup and iteration % args.shadow_every == 0:
            v = view_of[id(cam)]
            prm = params_view(gaussians)
            with torch.no_grad():  # surface points are detached in shadow_query anyway
                _, depth, alpha, _ = gs_render({k: t.detach() for k, t in prm.items()}, v, gaussians.active_sh_degree)
            r = shadow_backward(prm, v, depth, alpha, light, cfg, cfg.shadow_pixels, args.lambda_s)
            if r is not None:
                ls_val = r

        loss.backward()
        with torch.no_grad():
            if iteration % 500 == 0 or iteration == 1:
                rec = {"step": iteration, "loss": loss.item(), "l1": Ll1.item(), "depth": float(depth_loss),
                       "shadow": ls_val, "n": int(gaussians.get_xyz.shape[0]), "time": time.time() - t0}
                log.append(rec)
                print(json.dumps(rec), flush=True)
            if iteration < opt.densify_until_iter:
                gaussians.max_radii2D[vis] = torch.max(gaussians.max_radii2D[vis], radii[vis])
                gaussians.add_densification_stats(vsp, vis)
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    gaussians.densify_and_prune(opt.densify_grad_threshold, opt.prune_threshold, extent, None, iteration)
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
            gaussians.update_learning_rate(iteration)
            if (iteration - args.start_sample_pseudo - 1) % opt.opacity_reset_interval == 0 and iteration > args.start_sample_pseudo:
                gaussians.reset_opacity()

    # export to shadowgs format and evaluate with the shared evaluator
    with torch.no_grad():
        prm = params_view(gaussians)
        ckpt = {k: t.detach().contiguous().cpu() for k, t in prm.items()}
        ckpt["quats"] = torch.nn.functional.normalize(ckpt["quats"], dim=-1)
    torch.save(ckpt, os.path.join(args.out, f"gaussians_{opt.iterations}.pt"))
    torch.save(ckpt, os.path.join(args.out, "gaussians.pt"))
    with open(os.path.join(args.out, "log.json"), "w") as f:
        json.dump(log, f)
    del cams, pseudo
    torch.cuda.empty_cache()
    params = torch.nn.ParameterDict({k: torch.nn.Parameter(t.cuda()) for k, t in ckpt.items()})
    ev_light = light if light is not None else LightModel(cfg, scene, train_views)
    res = evaluate(params, scene, ev_light, cfg, MeshDistance(scene.mesh_path, scene.bbox.cpu().numpy()),
                   os.path.join(args.out, f"eval_{opt.iterations}"), opt.iterations)
    res["train_time_s"] = log[-1]["time"] if log else None
    print(json.dumps(res, indent=1))
    with open(os.path.join(args.out, f"metrics_{opt.iterations}.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
