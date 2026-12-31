"""Training of the shadow/light predictor on the streamed shadownet parquet dataset (DDP, resumable).

    torchrun --nproc_per_node 4 -m shadownet.predictor.train_full --out outputs/predictor --steps 80000 \
        --data-root data/shadownet --val data/shadownet_cache/val1000.npz --test data/shadownet_cache/ithor500.npz

The released model was trained with this command (80k steps, 8 images per GPU, warmup 2k, cosine schedule;
the run started on 4 GPUs and was resumed on 2). Restarting the same command resumes from OUT/ckpt.pt
(model, optimiser, step); the data stream is reseeded from the resume step so it does not replay the same
order. OUT/model_<step>.pt snapshots (model weights + config) are what shadownet.predictor.infer loads.
The DINOv3 ViT-B/16 encoder weights are downloaded by timm on first use.
"""
import argparse, datetime, json, math, os, time
import cv2
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from .data import CacheDataset, StreamDataset
from .loss import compute_loss, metrics
from .model import ShadowLightNet


def collate(items):
    out = {k: torch.stack([it[k] for it in items]) for k in ("rgb", "shadows", "lights", "K")}
    out["n_lights"] = [it["n_lights"] for it in items]; out["idx"] = [it["idx"] for it in items]
    return out


def lr_at(step, warmup, total):
    """Linear warmup, then cosine decay to 0 (a multiplier on each group's base LR)."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


@torch.no_grad()
def save_vis(model, ds, dev, path, idx):
    """One row per sample: RGB, GT combined map, predicted combined map, predicted slot maps (by brightness)."""
    model.eval()
    batch = collate([ds[i] for i in idx])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(batch["rgb"].to(dev))[-1]
    model.train()
    sz = 160
    rows = []
    for j in range(len(idx)):
        rgb = batch["rgb"][j].permute(1, 2, 0).numpy()[..., ::-1]
        S = batch["shadows"][j].float().numpy() / 255
        L = batch["lights"][j].numpy(); n = batch["n_lights"][j]
        p = L[:, 4]; Sc = (p[:, None, None] * S).sum(0) / max(p.sum(), 1e-6)
        pc = out["combined"][j].float().cpu().numpy(); b = out["brightness"][j].float().cpu().numpy()
        ps = out["shadows"][j].float().cpu().numpy()
        g = lambda a: cv2.cvtColor((np.clip(a, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        order = np.argsort(-b)
        ims = [rgb, g(Sc), g(pc)] + [g(ps[k]) for k in order]
        ims = [cv2.resize(np.ascontiguousarray(x), (sz, sz), interpolation=cv2.INTER_AREA) for x in ims]
        for k, im in zip(order, ims[3:]):
            cv2.putText(im, f"b={b[k]:.2f}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1)
        cv2.putText(ims[1], f"GT n={n}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1)
        cv2.putText(ims[2], "pred", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1)
        rows.append(np.concatenate(ims, 1))
    cv2.imwrite(path, np.concatenate(rows, 0))


@torch.no_grad()
def evaluate(model, ds, dev, rank, world, bs=8):
    """Each rank scores a disjoint slice of the fixed set; sums are all-reduced."""
    model.eval()
    agg, cnt = {}, {}
    idx = list(range(rank, len(ds), world))
    for s in range(0, len(idx), bs):
        batch = collate([ds[i] for i in idx[s:s + bs]])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs = model(batch["rgb"].to(dev))
        _, logs, m = compute_loss(outs, batch)
        met = metrics(outs[-1], batch, m)
        k = len(batch["n_lights"])
        for d in (logs, met):
            for a, v in d.items():
                if not (isinstance(v, float) and math.isnan(v)):
                    agg[a] = agg.get(a, 0.0) + v * k; cnt[a] = cnt.get(a, 0) + k
    keys = sorted(set(agg) | {"total"})
    t = torch.tensor([[agg.get(a, 0.0), cnt.get(a, 0)] for a in keys], device=dev, dtype=torch.float64)
    dist.all_reduce(t)
    model.train()
    return {a: (t[i, 0] / t[i, 1]).item() for i, a in enumerate(keys) if t[i, 1] > 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default=None, help="parquet dataset root (default: $SHADOWNET_DATA or data/shadownet)")
    ap.add_argument("--val", required=True, help="decoded .npz (shadownet.predictor.data build)")
    ap.add_argument("--test", default=None, help="optional second .npz, e.g. iTHOR test rows")
    ap.add_argument("--bs", type=int, default=8, help="per GPU")
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--lr-dec", type=float, default=3e-4); ap.add_argument("--lr-enc", type=float, default=3e-5)
    ap.add_argument("--layer-decay", type=float, default=0.8); ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--out-stride", type=int, default=2)
    ap.add_argument("--backbone", default="vit_base_patch16_dinov3.lvd1689m")
    ap.add_argument("--workers", type=int, default=5); ap.add_argument("--buffer", type=int, default=800)
    ap.add_argument("--eval-every", type=int, default=5000); ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=1000); ap.add_argument("--keep-every", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
    rank, world = dist.get_rank(), dist.get_world_size()
    lrank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(lrank); dev = f"cuda:{lrank}"
    torch.manual_seed(a.seed + rank)
    if rank == 0:
        os.makedirs(a.out, exist_ok=True)
        json.dump(dict(vars(a), world=world), open(f"{a.out}/config.json", "w"), indent=1)

    model = ShadowLightNet(a.backbone, out_stride=a.out_stride).to(dev)
    groups = model.param_groups(a.lr_dec, a.lr_enc, a.layer_decay, a.wd)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999))
    step = 0
    ck = f"{a.out}/ckpt.pt"
    if os.path.exists(ck):
        sd = torch.load(ck, map_location="cpu")
        model.load_state_dict(sd["model"]); opt.load_state_dict(sd["opt"]); step = sd["step"]
        if rank == 0:
            print(f"resumed from {ck} at step {step}", flush=True)
    for g, base in zip(opt.param_groups, groups):   # base LRs survive a resume
        g["base_lr"] = base["base_lr"]
    ddp = DDP(model, device_ids=[lrank], broadcast_buffers=False)

    ds = StreamDataset("train", rank, world, seed=a.seed + step, buffer=a.buffer, root=a.data_root)
    dl = DataLoader(ds, batch_size=a.bs, num_workers=a.workers, collate_fn=collate, pin_memory=True,
                    prefetch_factor=4, persistent_workers=True)
    vds = CacheDataset(a.val); tds = CacheDataset(a.test) if a.test else None
    if rank == 0:
        n_enc = sum(p.numel() for p in model.enc.parameters()); n_all = sum(p.numel() for p in model.parameters())
        print(f"params: encoder {n_enc/1e6:.1f}M, decoders {(n_all-n_enc)/1e6:.1f}M; {len(ds.groups)} row groups "
              f"in {len(ds.shards)} train shards; world {world} x bs {a.bs}; val {len(vds)}"
              + (f", test {len(tds)}" if tds else ""), flush=True)
    logf = open(f"{a.out}/log.jsonl", "a") if rank == 0 else None
    t0, tl, t_data, t_step = time.time(), time.time(), 0.0, 0.0
    it = iter(dl)
    while step < a.steps:
        td = time.time()
        batch = next(it)
        t_data += time.time() - td
        ts = time.time()
        s = lr_at(step, a.warmup, a.steps)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * s
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs = ddp(batch["rgb"].to(dev, non_blocking=True))
        loss, logs, m = compute_loss(outs, batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            if rank == 0:
                print(f"step {step}: non-finite grad norm, skipping update", flush=True)
            opt.zero_grad(set_to_none=True)
        else:
            opt.step()
        t_step += time.time() - ts
        step += 1
        if rank == 0 and step % a.log_every == 0:
            el = time.time() - tl; tl = time.time()
            rec = dict(step=step, time=time.time() - t0, sec_per_step=el / a.log_every,
                       data_frac=t_data / max(el, 1e-6), lr_scale=s, grad_norm=gn.item(),
                       mem_gb=torch.cuda.max_memory_allocated() / 1e9, **logs,
                       **{f"m_{k}": v for k, v in metrics(outs[-1], batch, m).items()})
            t_data = t_step = 0.0
            logf.write(json.dumps(rec) + "\n"); logf.flush()
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        if step % a.ckpt_every == 0 or step == a.steps:
            if rank == 0:
                sd = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "config": vars(a)}
                torch.save(sd, ck + ".tmp"); os.replace(ck + ".tmp", ck)
                if step % a.keep_every == 0 or step == a.steps:
                    torch.save({"model": model.state_dict(), "step": step, "config": vars(a)},
                               f"{a.out}/model_{step:06d}.pt")
            dist.barrier()
        if step % a.eval_every == 0 or step == a.steps:
            ev = {"step": step, "val": evaluate(model, vds, dev, rank, world)}
            if tds is not None:
                ev["test_ithor"] = evaluate(model, tds, dev, rank, world)
            if rank == 0:
                save_vis(model, vds, dev, f"{a.out}/vis_val_{step:06d}.png", list(range(0, len(vds), len(vds) // 6))[:6])
                with open(f"{a.out}/eval.jsonl", "a") as f:
                    f.write(json.dumps(ev) + "\n")
                print("EVAL", json.dumps(ev), flush=True)
            dist.barrier()
    if rank == 0:
        print("TRAINING DONE", step, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
