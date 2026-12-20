"""
UniLatent Phase-3 Controlled Ablations:
  1. --task micro_calib: Optional 2-min paired micro-calibration on top of zero-pair Pure-IO plug-ins
     (keeping the 63.65M backbone 100% FROZEN) on H3<->Wan2.1 and LTX-2.3<->Wan2.1.
  2. --task pool_diversity: Pretrain 2-VAE minimal pool ({wan21, sd21}, 4k steps) -> freeze -> zero-pair
     onboard Unseen MiniMax-H3 (N=128) & compare against 4-VAE (3D-Only) and 6-VAE (Unified 2D+3D) pools!
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict

import lpips
import torch
import torch.nn as nn
import torch_npu  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from unilatent.data_3d import (
    VAE_SPECS_3D,
    FastLatentLoss3D,
    compute_channel_stats_5d,
    get_temporal_align_ctx,
    get_temporal_centers,
    get_valid_t_mask,
    invariant_align_loss_3d,
    invariant_variance_reg_3d,
    load_channel_weights_3d,
    load_video_cache,
    pixel_ground_loss_3d,
)
from unilatent.model_3d import SharedInvariantBackbone3D, VAEPlugin3D
from eval_phase2_apps import load_onboarded_plugin
from eval_phase3_full_matrix import parse_plugin_specs
from run_phase2_unified import (
    EMAHelper,
    cosine_lr,
    evaluate_video_pairs,
    load_frozen_backbone_and_known,
    set_seed,
)


def run_micro_calib(args: argparse.Namespace) -> None:
    set_seed(2027)
    device = torch.device("npu:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    backbone, plugins, _ = load_frozen_backbone_and_known(Path(args.pretrain_dir), device)
    for name, ckpt in parse_plugin_specs(args.plugins).items():
        plugins[name] = load_onboarded_plugin(ckpt, backbone, device)
    backbone.eval().requires_grad_(False)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    pairs = [("minimax_h3", "wan21"), ("wan21", "minimax_h3"), ("ltx23", "wan21"), ("wan21", "ltx23")]
    pairs = [(s, t) for s, t in pairs if s in plugins and t in plugins]
    cache = load_video_cache(sorted(set([s for s, _ in pairs] + [t for _, t in pairs])), split="train", load_pixels=False)
    lat_loss_fn = FastLatentLoss3D(w_charb=1.0, w_fft=0.25, w_grad=0.15, w_tgrad=0.35)

    results = {}
    for src, tgt in pairs:
        # Clone ONLY source interface + target endpoint (~2-5M params); backbone stays 100% frozen!
        pl_src = copy.deepcopy(plugins[src]).to(device).train()
        pl_tgt = copy.deepcopy(plugins[tgt]).to(device).train()
        pl_src.requires_grad_(False)
        pl_tgt.requires_grad_(False)
        pl_src.interface.requires_grad_(True)
        pl_tgt.endpoint.requires_grad_(True)

        train_params = list(pl_src.interface.parameters()) + list(pl_tgt.endpoint.parameters())
        opt = torch.optim.AdamW(train_params, lr=1.5e-4, betas=(0.9, 0.98), weight_decay=1e-4)
        ch_w = load_channel_weights_3d(tgt, device)
        c_src, c_tgt = get_temporal_centers(src, 33, device), get_temporal_centers(tgt, 33, device)
        ctx_s = get_temporal_align_ctx(src, "to_canon", 33, device)
        ctx_t = get_temporal_align_ctx(tgt, "from_canon", 33, device)
        t_mask = get_valid_t_mask(tgt, 33, device)
        n_tr = cache[src].shape[0]

        t0 = time.time()
        steps = args.calib_steps
        for step in range(1, steps + 1):
            lr_now = cosine_lr(step - 1, steps, warmup=50, base_lr=1.5e-4, min_lr=1e-5)
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)
            idx = torch.randint(0, n_tr, (2,))
            zs = cache[src][idx].to(device, dtype=torch.bfloat16)
            zt = cache[tgt][idx].to(device, dtype=torch.bfloat16)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u = pl_src.encode(backbone, zs, src_centers=c_src, t_phys=33, align_ctx=ctx_s)
                zp = pl_tgt.decode(backbone, u, tgt_centers=c_tgt, t_phys=33, align_ctx=ctx_t)
            loss = lat_loss_fn(zp, zt, pl_tgt.endpoint.z_std, ch_w, t_mask=t_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 2.0)
            opt.step()
        cal_min = round((time.time() - t0) / 60.0, 2)

        eval_map = dict(plugins)
        eval_map[src] = pl_src.eval()
        eval_map[tgt] = pl_tgt.eval()
        m_hr = evaluate_video_pairs(backbone, eval_map, [(src, tgt)], split="ood_hr", device=device, lpips_fn=lpips_fn)[f"{src}->{tgt}"]
        m_lg = evaluate_video_pairs(backbone, eval_map, [(src, tgt)], split="ood_long", device=device, lpips_fn=lpips_fn)[f"{src}->{tgt}"]
        results[f"{src}->{tgt}"] = {
            "calib_steps": steps,
            "calib_min": cal_min,
            "tuned_params_m": round(sum(p.numel() for p in train_params) / 1e6, 3),
            "ood_hr": m_hr,
            "ood_long": m_lg,
        }
        print(f"[MicroCalib {src}->{tgt} ({cal_min}m)] HR={m_hr['vs_oracle']} Long={m_lg['vs_oracle']}", flush=True)
        del pl_src, pl_tgt
        gc.collect()
        torch.npu.empty_cache()

    out_p = out_dir / "ablation_micro_calib_summary.json"
    tmp = out_p.with_suffix(".json.partial")
    tmp.write_text(json.dumps(results, indent=2))
    tmp.rename(out_p)
    print(f"[MicroCalib] Saved {out_p}!", flush=True)


def run_pool_diversity(args: argparse.Namespace) -> None:
    """Train minimal 2-VAE pool ({wan21, sd21}) for 6k steps, then zero-pair onboard MiniMax-H3 (N=128)."""
    set_seed(2027)
    device = torch.device("npu:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pool = ["wan21", "sd21"]

    cfg = {
        "base_dim": 256, "mid_dim": 384, "invariant_ch": 64, "stem_dim": 128,
        "n_high": 3, "n_mid": 3, "n_attn": 2, "bound_scale": 6.0, "per_frame_norm": False,
    }
    backbone = SharedInvariantBackbone3D(
        base_dim=256, mid_dim=384, invariant_ch=64, n_high=3, n_mid=3, n_attn=2, bound_scale=6.0
    ).to(device)
    plugins = nn.ModuleDict({v: VAEPlugin3D(VAE_SPECS_3D[v], backbone, stem_dim=128).to(device) for v in pool})
    c3d = load_video_cache(pool, split="train", load_pixels=True)
    for v in pool:
        m, s = compute_channel_stats_5d(c3d[v])
        plugins[v].set_stats(m.to(device), s.to(device))
    ch_w = {v: load_channel_weights_3d(v, device) for v in pool}
    centers = {v: get_temporal_centers(v, 33, device) for v in pool}
    lat_loss_fn = FastLatentLoss3D(w_charb=1.0, w_fft=0.25, w_grad=0.15, w_tgrad=0.35)

    all_p = list(backbone.parameters()) + list(plugins.parameters())
    opt = torch.optim.AdamW(all_p, lr=2.5e-4, betas=(0.9, 0.98), weight_decay=1e-4)
    ema_bb, ema_pl = EMAHelper(backbone, decay=0.995), EMAHelper(plugins, decay=0.995)
    t0 = time.time()
    n_tr = c3d["pixels"].shape[0]
    for step in range(1, args.pool_steps + 1):
        lr_now = cosine_lr(step - 1, args.pool_steps, warmup=400, base_lr=2.5e-4, min_lr=1e-5)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        idx = torch.randint(0, n_tr, (2,))
        pix = c3d["pixels"][idx].to(device, dtype=torch.bfloat16)
        src, tgt = (pool[0], pool[1]) if (step % 2 == 0) else (pool[1], pool[0])
        zs, zt = c3d[src][idx].to(device, dtype=torch.bfloat16), c3d[tgt][idx].to(device, dtype=torch.bfloat16)
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            u_pix = backbone.encode_pixels_to_invariant(pix)
            pix_rec = backbone.decode_invariant_to_pixels(u_pix)
            u_src = plugins[src].encode(backbone, zs, src_centers=centers[src], t_phys=33)
            z_pred = plugins[tgt].decode(backbone, u_src, tgt_centers=centers[tgt], t_phys=33)
            z_a = plugins[tgt].decode(backbone, u_pix.detach(), tgt_centers=centers[tgt], t_phys=33)
        l_pix = pixel_ground_loss_3d(pix_rec, pix)
        l_ali, cos_v = invariant_align_loss_3d(u_src, u_pix.detach())
        l_var, _ = invariant_variance_reg_3d(u_pix)
        l_s = lat_loss_fn(z_pred, zt, plugins[tgt].endpoint.z_std, ch_w[tgt])
        l_a = lat_loss_fn(z_a, zt, plugins[tgt].endpoint.z_std, ch_w[tgt])
        loss = 1.0 * l_s + 0.55 * l_a + 0.45 * l_ali + 0.50 * l_pix + 0.10 * l_var
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_p, 2.0)
        opt.step()
        ema_bb.update(backbone)
        ema_pl.update(plugins)
        if step % 500 == 0 or step == args.pool_steps:
            print(f"[Pool2VAE {step}/{args.pool_steps}] decS={l_s.item():.3f} ali={l_ali.item():.3f}(cos={cos_v:.3f}) pix={l_pix.item():.3f}", flush=True)

    backbone.load_state_dict({k: v.to(device) for k, v in ema_bb.state_dict().items()})
    plugins.load_state_dict({k: v.to(device) for k, v in ema_pl.state_dict().items()})
    backbone.eval().requires_grad_(False)
    for p in plugins.values():
        p.eval().requires_grad_(False)

    # Zero-pair onboard Unseen MiniMax-H3 (N=128, 2000 steps) on frozen 2-VAE backbone!
    c_h3_tr = load_video_cache(["minimax_h3"], split="train", load_pixels=True)
    n_use = 128
    pl_h3 = VAEPlugin3D(VAE_SPECS_3D["minimax_h3"], backbone, stem_dim=128).to(device)
    m, s = compute_channel_stats_5d(c_h3_tr["minimax_h3"][:n_use])
    pl_h3.set_stats(m.to(device), s.to(device))
    cw_h3 = load_channel_weights_3d("minimax_h3", device)
    c_h3 = get_temporal_centers("minimax_h3", 33, device)
    ctx_to = get_temporal_align_ctx("minimax_h3", "to_canon", 33, device)
    ctx_from = get_temporal_align_ctx("minimax_h3", "from_canon", 33, device)
    t_mask = get_valid_t_mask("minimax_h3", 33, device)

    opt_h3 = torch.optim.AdamW(pl_h3.parameters(), lr=2.5e-4, betas=(0.9, 0.98), weight_decay=1e-4)
    ema_h3 = EMAHelper(pl_h3, decay=0.995)
    for step in range(1, 2001):
        lr_now = cosine_lr(step - 1, 2000, warmup=200, base_lr=2.5e-4, min_lr=1e-5)
        for pg in opt_h3.param_groups:
            pg["lr"] = lr_now
        opt_h3.zero_grad(set_to_none=True)
        idx = torch.randint(0, n_use, (2,))
        pix = c_h3_tr["pixels"][idx].to(device, dtype=torch.bfloat16)
        zh = c_h3_tr["minimax_h3"][idx].to(device, dtype=torch.bfloat16)
        with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
            u_star = backbone.encode_pixels_to_invariant(pix)
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            u_new = pl_h3.encode(backbone, zh, src_centers=c_h3, t_phys=33, align_ctx=ctx_to)
            pix_new = backbone.decode_invariant_to_pixels(u_new)
            za = pl_h3.decode(backbone, u_star, tgt_centers=c_h3, t_phys=33, align_ctx=ctx_from)
            zs = pl_h3.decode(backbone, u_new, tgt_centers=c_h3, t_phys=33, align_ctx=ctx_from)
        l_ali, _ = invariant_align_loss_3d(u_new, u_star)
        l_pix = pixel_ground_loss_3d(pix_new, pix)
        l_a = lat_loss_fn(za, zh, pl_h3.endpoint.z_std, cw_h3, t_mask=t_mask)
        l_s = lat_loss_fn(zs, zh, pl_h3.endpoint.z_std, cw_h3, t_mask=t_mask)
        (l_ali + 0.5 * l_pix + l_a + 0.5 * l_s).backward()
        torch.nn.utils.clip_grad_norm_(pl_h3.parameters(), 2.0)
        opt_h3.step()
        ema_h3.update(pl_h3)

    pl_h3.load_state_dict({k: v.to(device) for k, v in ema_h3.state_dict().items()})
    eval_map = {"wan21": plugins["wan21"], "sd21": plugins["sd21"], "minimax_h3": pl_h3.eval()}
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    pairs = [("minimax_h3", "wan21"), ("wan21", "minimax_h3"), ("minimax_h3", "sd21"), ("sd21", "minimax_h3")]
    summary = {
        "pool": pool,
        "pool_steps": args.pool_steps,
        "train_min": round((time.time() - t0) / 60.0, 2),
        "ood_hr_3d": evaluate_video_pairs(backbone, eval_map, pairs, split="ood_hr", device=device, lpips_fn=lpips_fn),
        "ood_long_3d": evaluate_video_pairs(backbone, eval_map, [("minimax_h3", "wan21"), ("wan21", "minimax_h3")], split="ood_long", device=device, lpips_fn=lpips_fn),
    }
    out_p = out_dir / "ablation_pool2vae_h3_N128_summary.json"
    tmp = out_p.with_suffix(".json.partial")
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.rename(out_p)
    print(f"[Pool2VAE] Saved {out_p}!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["micro_calib", "pool_diversity"])
    ap.add_argument("--pretrain-dir", default="runs/phase2_unified_8k")
    ap.add_argument("--plugins", nargs="*", default=[])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--calib-steps", type=int, default=500)
    ap.add_argument("--pool-steps", type=int, default=6000)
    args = ap.parse_args()
    if args.task == "micro_calib":
        run_micro_calib(args)
    else:
        run_pool_diversity(args)


if __name__ == "__main__":
    main()
