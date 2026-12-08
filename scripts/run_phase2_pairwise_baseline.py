"""
Fair From-Scratch 3D Pairwise Transcoder Baseline for UniLatent Phase-2 Comparison.

Uses the EXACT same architectural building blocks as UniLatent-3D (`VAEInterface3D` + compact
`CanonicalUNetHalf3D` core + `VAEEndpoint3D`, ~14M params) trained from scratch on paired
`(z_src, z_tgt)` video clips at budgets N in {32, 128, 1024}.
Evaluated on exact OOD-HR (480x832, 33f) and OOD-Long (256x256, 65f) with identical metrics.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import lpips
import torch
import torch.nn as nn
import torch_npu  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from unilatent.data_3d import (
    VAE_SPECS_3D,
    FastLatentLoss3D,
    compute_channel_stats_5d,
    compute_video_metrics,
    decode_video_latents_bs1,
    get_or_cache_video_oracle,
    get_temporal_align_ctx,
    get_temporal_centers,
    get_valid_t_mask,
    load_3d_vae_decoder,
    load_channel_weights_3d,
    load_video_cache,
)
from unilatent.model_3d import CanonicalUNetHalf3D, VAEEndpoint3D, VAEInterface3D


class Pairwise3DTranscoder(nn.Module):
    def __init__(self, src_vae: str, tgt_vae: str, base_dim: int = 192, mid_dim: int = 288, stem_dim: int = 128):
        super().__init__()
        self.src_if = VAEInterface3D(VAE_SPECS_3D[src_vae], out_dim=base_dim, stem_dim=stem_dim)
        self.core = CanonicalUNetHalf3D(
            in_dim=base_dim, out_dim=base_dim,
            base_dim=base_dim, mid_dim=mid_dim,
            n_high=2, n_mid=2, n_attn=2, num_heads=6, bound_scale=0.0,
        )
        self.tgt_ep = VAEEndpoint3D(VAE_SPECS_3D[tgt_vae], in_dim=base_dim, head_dim=stem_dim)

    def forward(
        self,
        z_src: torch.Tensor,
        src_centers: torch.Tensor,
        tgt_centers: torch.Tensor,
        t_phys: int,
        ctx_src=None,
        ctx_tgt=None,
    ) -> torch.Tensor:
        h = self.src_if(z_src, src_centers=src_centers, t_phys=t_phys, align_ctx=ctx_src)
        h = self.core(h)
        return self.tgt_ep(h, tgt_centers=tgt_centers, t_phys=t_phys, align_ctx=ctx_tgt)


def cosine_lr(step: int, total: int, warmup: int, base_lr: float) -> float:
    if step < warmup:
        return base_lr * float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return 1e-5 + 0.5 * (base_lr - 1e-5) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def run_one(src: str, tgt: str, n_use: int, steps: int, out_dir: Path, device: torch.device, lpips_fn) -> dict:
    random.seed(42)
    torch.manual_seed(42)
    torch.npu.manual_seed_all(42)

    tr = load_video_cache([src, tgt], split="train", load_pixels=False)
    n_tot = tr[src].shape[0]
    perm = torch.randperm(n_tot, generator=torch.Generator().manual_seed(42))[: min(n_use, n_tot)]
    zs_all = tr[src][perm].contiguous()
    zt_all = tr[tgt][perm].contiguous()
    del tr
    gc.collect()

    model = Pairwise3DTranscoder(src, tgt).to(device)
    ms, ss = compute_channel_stats_5d(zs_all)
    mt, st = compute_channel_stats_5d(zt_all)
    model.src_if.set_stats(ms.to(device), ss.to(device))
    model.tgt_ep.set_stats(mt.to(device), st.to(device))
    cw = load_channel_weights_3d(tgt, device)
    c_src = get_temporal_centers(src, 33, device)
    c_tgt = get_temporal_centers(tgt, 33, device)
    ctx_src = get_temporal_align_ctx(src, "to_canon", 33, device)
    ctx_tgt = get_temporal_align_ctx(tgt, "from_canon", 33, device)
    t_mask = get_valid_t_mask(tgt, 33, device)
    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4, betas=(0.9, 0.95), weight_decay=1e-4)
    loss_fn = FastLatentLoss3D(w_charb=1.0, w_fft=0.25, w_grad=0.15, w_tgrad=0.35)
    ema = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    print(f"[Pairwise3D {src}->{tgt} N={n_use}] params={params_m}M | steps={steps}", flush=True)
    t0 = time.time()
    for step in range(steps):
        lr = cosine_lr(step, steps, warmup=min(150, steps // 10), base_lr=2.5e-4)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        idx = torch.randint(0, zs_all.shape[0], (min(2, zs_all.shape[0]),))
        xs = zs_all[idx].to(device, dtype=torch.bfloat16)
        xt = zt_all[idx].to(device, dtype=torch.bfloat16)
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            yp = model(xs, c_src, c_tgt, t_phys=33, ctx_src=ctx_src, ctx_tgt=ctx_tgt)
        loss = loss_fn(yp, xt, model.tgt_ep.z_std, cw, t_mask=t_mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.dtype.is_floating_point:
                    ema[k].mul_(0.992).add_(v.detach().float(), alpha=0.008)
                else:
                    ema[k].copy_(v.detach())
        if (step + 1) % 500 == 0 or (step + 1) == steps:
            print(f"  [{src}->{tgt} N={n_use} {step+1}/{steps}] loss={loss.item():.4f} ({(time.time()-t0)/60:.1f}m)", flush=True)

    train_min = round((time.time() - t0) / 60.0, 2)
    del opt, zs_all, zt_all
    gc.collect()
    torch.npu.empty_cache()

    model.load_state_dict(ema)
    model.eval()
    tmp = out_dir / f"pw3d_{src}_to_{tgt}_N{n_use}.pt.partial"
    torch.save({"src": src, "tgt": tgt, "n_use": n_use, "state": {k: v.cpu() for k, v in ema.items()}}, tmp)
    tmp.rename(out_dir / f"pw3d_{src}_to_{tgt}_N{n_use}.pt")

    res = {"src": src, "tgt": tgt, "n_use": n_use, "params_m": params_m, "steps": steps, "train_min": train_min}
    ad = load_3d_vae_decoder(tgt, device=device, dtype=torch.bfloat16)
    for split, t_phys in [("ood_hr", 33), ("ood_long", 65)]:
        c_eval = load_video_cache([src, tgt], split=split, load_pixels=True)
        cs = get_temporal_centers(src, t_phys, device)
        ct = get_temporal_centers(tgt, t_phys, device)
        cxs = get_temporal_align_ctx(src, "to_canon", t_phys, device)
        cxt = get_temporal_align_ctx(tgt, "from_canon", t_phys, device)
        preds = []
        with torch.no_grad():
            for i in range(c_eval[src].shape[0]):
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    yp = model(c_eval[src][i : i + 1].to(device, dtype=torch.bfloat16), cs, ct, t_phys=t_phys, ctx_src=cxs, ctx_tgt=cxt)
                preds.append(yp.float().cpu())
        z_pred = torch.cat(preds, dim=0)
        oracle = get_or_cache_video_oracle(tgt, split, c_eval[tgt], t_phys=t_phys, device=device)
        rec = decode_video_latents_bs1(ad, z_pred, t_phys=t_phys)
        m_ora = compute_video_metrics(rec, oracle, lpips_fn)
        m_gt = compute_video_metrics(rec, c_eval["pixels"].float(), lpips_fn)
        res[split] = {"vs_oracle": m_ora, "vs_gt": m_gt}
        print(f"  [Eval:{split}] {src}->{tgt} N={n_use} | vs_Ora: PSNR={m_ora['psnr']:.2f} tPSNR={m_ora['tpsnr']:.2f} LP={m_ora['lpips']:.4f}", flush=True)
    del ad, model
    gc.collect()
    torch.npu.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True, help="comma-separated src:tgt pairs")
    ap.add_argument("--budgets", default="32,128,1024")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    device = torch.device("npu:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    summary = []
    for pair in args.pairs.split(","):
        src, tgt = pair.strip().split(":")
        for n_str in args.budgets.split(","):
            n_use = int(n_str.strip())
            st = min(args.steps, 1500 if n_use <= 32 else args.steps)
            summary.append(run_one(src, tgt, n_use, st, out_dir, device, lpips_fn))
            tmp = out_dir / "pairwise3d_summary.json.partial"
            tmp.write_text(json.dumps(summary, indent=2))
            tmp.rename(out_dir / "pairwise3d_summary.json")


if __name__ == "__main__":
    main()
