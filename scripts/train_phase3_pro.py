"""
UniLatent Phase-3 Pro: Multi-Scale High-Res (256^2 + 384x640 3D, 512^2 + 480x832 2D)
+ Differentiable 23 MB FlashDecoder Perceptual LPIPS Backbone & Multi-Scale Zero-Pair Onboarding.

100% checkpoint-compatible with Phase-2 `SharedInvariantBackbone3D` (63.65M) and `VAEPlugin3D`:
  - Strictly ZERO leakage: pretrain uses ONLY the 6 known VAEs ({wan21, wan22, cogvideox, sd21, sdxl, dcae32}).
  - All 7 unseen VAEs ({flux1, minimax_h3, ltx23, hunyuan, mochi1, ltx2, ltx_video}) remain strictly held out!
  - `onboard_pro` keeps the 63.65M backbone completely FROZEN and uses ZERO cross-VAE paired data.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import lpips
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from unilatent.data_3d import (
    CL_ROOT,
    UL_ROOT,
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
from unilatent.data_and_loss import load_aligned_cache
from unilatent.model_3d import SharedInvariantBackbone3D, VAEPlugin3D
from run_phase2_unified import (
    EMAHelper,
    KNOWN_2D_VAES,
    KNOWN_3D_VAES,
    KNOWN_ALL_VAES,
    cosine_lr,
    evaluate_2d_pairs,
    evaluate_video_pairs,
    load_frozen_backbone_and_known,
    make_smooth_spatial_mask,
    set_seed,
)


def _load_v8_384_cache(vaes: List[str], n_shards: int = 8) -> Dict[str, torch.Tensor]:
    """Load multi-scale 384x640 video shards (600 clips total) + lossless Wan2.2-decoded pixels."""
    out: Dict[str, torch.Tensor] = {}
    vdir = CL_ROOT / "data_cache_v8" / "vid"
    pdir = UL_ROOT / "data_3d"
    for v in vaes:
        parts = [torch.load(vdir / f"tr384_{v}_s{s:02d}.pt", map_location="cpu", weights_only=True) for s in range(n_shards)]
        out[v] = torch.cat(parts, dim=0).contiguous()
    pix_parts = [torch.load(pdir / f"v8_384_pixels_s{s:02d}.pt", map_location="cpu", weights_only=True) for s in range(n_shards)]
    out["pixels"] = torch.cat(pix_parts, dim=0).contiguous()
    return out


def _load_v8_2d_480_cache(vaes: List[str], n_shards: int = 4) -> Dict[str, torch.Tensor]:
    """Load multi-scale 480x832 2D shards (2000 images total) + lossless Wan2.2-decoded pixels."""
    out: Dict[str, torch.Tensor] = {}
    ddir = CL_ROOT / "data_cache_v8" / "2d"
    pdir = UL_ROOT / "data_3d"
    for v in vaes:
        parts = []
        for s in range(n_shards):
            t = torch.load(ddir / f"tr480x832_{v}_s{s:02d}.pt", map_location="cpu", weights_only=True)
            if t.ndim == 5:
                t = t[:, :, 0]
            parts.append(t)
        out[v] = torch.cat(parts, dim=0).contiguous()
    pix_parts = [torch.load(pdir / f"v8_2d_480_pixels_s{s:02d}.pt", map_location="cpu", weights_only=True) for s in range(n_shards)]
    out["pixels"] = torch.cat(pix_parts, dim=0).contiguous()
    return out


def _build_flash_proxy(device: torch.device):
    """Load frozen differentiable 23 MB Wan 2.1 FlashDecoder + normalization tensors."""
    if str(CL_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(CL_ROOT / "scripts"))
    if str(CL_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(CL_ROOT / "src"))
    from cross_latent.adapters import load_vae_adapter
    from phase1b_part1_real_sr import WEIGHTS_PIPE, FlashDecoder, WanVAE

    wan_vae = WanVAE(vae_pth=str(WEIGHTS_PIPE / "Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"), dtype=torch.bfloat16, device=device)
    wan_vae.model.eval().requires_grad_(False)
    wan_ad = load_vae_adapter("wan21", device=device, dtype=torch.bfloat16)
    wan_mean = torch.tensor(wan_ad.model.config.latents_mean, dtype=torch.float32, device=device).view(1, 16, 1, 1, 1)
    wan_std = torch.tensor(wan_ad.model.config.latents_std, dtype=torch.float32, device=device).view(1, 16, 1, 1, 1)

    flash_dec = FlashDecoder.__new__(FlashDecoder)
    FlashDecoder.__init__(flash_dec, wan_vae, segment=2, weights=WEIGHTS_PIPE / "Flash-VAED/Flash_VAED_Wan.pth")
    flash_dec = flash_dec.to(device).eval().requires_grad_(False)
    del wan_vae, wan_ad
    gc.collect()
    torch.npu.empty_cache()
    return flash_dec, wan_mean, wan_std


def _flash_perceptual_loss(
    z_wan_pred: torch.Tensor,
    gt_pix: torch.Tensor,
    flash_dec,
    wan_mean: torch.Tensor,
    wan_std: torch.Tensor,
    lpips_fn: lpips.LPIPS,
    max_chunks: int = 2,
) -> torch.Tensor:
    """
    Differentiable 23 MB FlashDecoder perceptual loss on first `2*max_chunks` latent slots
    (e.g., 2 chunks = 4 latent slots = 13 physical frames, ~3 GB HBM & fast on NPU!).
    """
    z_norm = (z_wan_pred.float() - wan_mean) / wan_std
    n_slots = min(z_norm.shape[2], max_chunks * 2)
    if n_slots % 2 == 1:
        n_slots -= 1
    z_sub = z_norm[:, :, :n_slots]

    memory = None
    chunks = []
    for off in range(0, n_slots, 2):
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            rgb, memory = flash_dec(z_sub[:, :, off : off + 2].float(), memory, first=(off == 0))
        chunks.append(rgb.float())
    pred_m11 = torch.cat(chunks, dim=2).clamp(0.0, 1.0) * 2.0 - 1.0
    t_out = min(pred_m11.shape[2], gt_pix.shape[2])
    pred_m11 = pred_m11[:, :, :t_out]
    gt_sub = gt_pix[:, :, :t_out].float()

    loss = pixel_ground_loss_3d(pred_m11, gt_sub)
    # Sample 4 evenly spaced frames for Alex-LPIPS
    b, c, t, h, w = pred_m11.shape
    f_idx = torch.linspace(0, t - 1, min(4, t), device=pred_m11.device).long()
    p2 = pred_m11[:, :, f_idx].permute(0, 2, 1, 3, 4).reshape(-1, c, h, w)
    g2 = gt_sub[:, :, f_idx].permute(0, 2, 1, 3, 4).reshape(-1, c, h, w)
    with torch.amp.autocast("npu", dtype=torch.bfloat16):
        lp = lpips_fn(p2, g2).mean().float()
    return loss + 0.20 * lp


def run_pretrain_pro(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("npu:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Warm-start from phase2_unified_8k (exact same 63.65M architecture!)
    backbone, plugins_dict, cfg = load_frozen_backbone_and_known(Path(args.init_dir), device)
    backbone.train().requires_grad_(True)
    plugins = nn.ModuleDict(plugins_dict)
    for p in plugins.values():
        p.train().requires_grad_(True)

    print(f"[UniLatent-Pro] Warm-started from {args.init_dir} | cfg={cfg}", flush=True)

    # 2. Load multi-scale datasets (STRICTLY known 6 VAEs only!)
    print("[UniLatent-Pro] Loading multi-scale 2D+3D caches (256^2 + 384x640 3D, 512^2 + 480x832 2D)...", flush=True)
    c_p1_3d = load_video_cache(KNOWN_3D_VAES, split="train", load_pixels=True)
    c_v8_384 = _load_v8_384_cache(["wan21", "wan22"], n_shards=args.v8_vid_shards)
    c_p1_2d = load_aligned_cache(KNOWN_2D_VAES, split="train", load_pixels=True)
    c_v8_480 = _load_v8_2d_480_cache(KNOWN_2D_VAES, n_shards=args.v8_2d_shards)
    print(
        f"  Loaded: p1_3d={c_p1_3d['pixels'].shape[0]}x256^2 | v8_384={c_v8_384['pixels'].shape[0]}x384x640 | "
        f"p1_2d={c_p1_2d['pixels'].shape[0]}x512^2 | v8_480={c_v8_480['pixels'].shape[0]}x480x832",
        flush=True,
    )

    ch_weights = {v: load_channel_weights_3d(v, device) for v in KNOWN_ALL_VAES}
    centers_33 = {v: get_temporal_centers(v, 33, device) for v in KNOWN_3D_VAES}
    lat_loss_fn = FastLatentLoss3D(w_charb=1.0, w_fft=0.25, w_grad=0.15, w_tgrad=0.35)

    lpips_fn = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    flash_dec, wan_mean, wan_std = _build_flash_proxy(device)

    all_params = list(backbone.parameters()) + list(plugins.parameters())
    opt = torch.optim.AdamW(all_params, lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-4)
    ema_bb = EMAHelper(backbone, decay=0.996)
    ema_pl = EMAHelper(plugins, decay=0.996)

    n_p1_3d = c_p1_3d["pixels"].shape[0]
    n_v8_384 = c_v8_384["pixels"].shape[0]
    n_p1_2d = c_p1_2d["pixels"].shape[0]
    n_v8_480 = c_v8_480["pixels"].shape[0]

    t_start = time.time()
    for step in range(1, args.steps + 1):
        lr_now = cosine_lr(step - 1, args.steps, warmup=min(300, max(10, args.steps // 12)), base_lr=args.lr, min_lr=1e-5)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)

        r = random.random()
        # 35% v8_384 HR 3D | 25% p1_256 3D | 25% v8_480 HR 2D | 15% p1_512 2D
        if r < 0.35:
            mode_tag = "3D-384"
            idx = torch.randint(0, n_v8_384, (1,))
            pix = c_v8_384["pixels"][idx].to(device, dtype=torch.bfloat16)
            src = random.choice(["wan21", "wan22"])
            tgt = "wan21" if (src == "wan22" or random.random() < 0.65) else "wan22"
            z_src = c_v8_384[src][idx].to(device, dtype=torch.bfloat16)
            z_tgt = c_v8_384[tgt][idx].to(device, dtype=torch.bfloat16)
            use_flash = (tgt == "wan21") and (step % 2 == 0)
            use_comp = (random.random() < 0.35) and (not use_flash)
            if use_comp:
                idx2 = torch.randint(0, n_v8_384, (1,))
                pix2 = c_v8_384["pixels"][idx2].to(device, dtype=torch.bfloat16)
                z_src2 = c_v8_384[tgt][idx2].to(device, dtype=torch.bfloat16)

            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u_pix = backbone.encode_pixels_to_invariant(pix)
                pix_rec = backbone.decode_invariant_to_pixels(u_pix)
                u_src = plugins[src].encode(backbone, z_src, src_centers=centers_33[src], t_phys=33)
                z_pred = plugins[tgt].decode(backbone, u_src, tgt_centers=centers_33[tgt], t_phys=33)
                z_from_pix = plugins[tgt].decode(backbone, u_pix.detach(), tgt_centers=centers_33[tgt], t_phys=33)

            l_pix = pixel_ground_loss_3d(pix_rec, pix)
            # Add Alex-LPIPS on 2 sampled frames of pix_rec
            f_i = [0, 16]
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                l_pix_lp = lpips_fn(
                    pix_rec[:, :, f_i].permute(0, 2, 1, 3, 4).reshape(-1, 3, 384, 640),
                    pix[:, :, f_i].permute(0, 2, 1, 3, 4).reshape(-1, 3, 384, 640),
                ).mean().float()
            l_pix = l_pix + 0.15 * l_pix_lp

            l_ali, cos_val = invariant_align_loss_3d(u_src, u_pix.detach())
            l_var, u_std = invariant_variance_reg_3d(u_pix)
            l_dec_s = lat_loss_fn(z_pred, z_tgt, plugins[tgt].endpoint.z_std, ch_weights[tgt])
            l_dec_a = lat_loss_fn(z_from_pix, z_tgt, plugins[tgt].endpoint.z_std, ch_weights[tgt])
            loss = 1.0 * l_dec_s + 0.55 * l_dec_a + 0.45 * l_ali + 0.65 * l_pix + 0.10 * l_var

            l_fl_val = 0.0
            if use_flash:
                l_fl = _flash_perceptual_loss(z_pred, pix, flash_dec, wan_mean, wan_std, lpips_fn, max_chunks=2)
                loss = loss + 0.45 * l_fl
                l_fl_val = float(l_fl.item())

            if use_comp:
                m_lat = make_smooth_spatial_mask(1, u_src.shape[-2], u_src.shape[-1], device)
                m_px = F.interpolate(m_lat[:, :, 0], size=(384, 640), mode="bilinear", align_corners=False).unsqueeze(2)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    u_src2 = plugins[tgt].encode(backbone, z_src2, src_centers=centers_33[tgt], t_phys=33)
                    u_mix = m_lat.to(u_src.dtype) * u_src + (1.0 - m_lat.to(u_src.dtype)) * u_src2
                    pix_mix_rec = backbone.decode_invariant_to_pixels(u_mix)
                pix_mix_gt = m_px * pix.float() + (1.0 - m_px) * pix2.float()
                loss = loss + 0.35 * pixel_ground_loss_3d(pix_mix_rec, pix_mix_gt)

        elif r < 0.60:
            mode_tag = "3D-256"
            bs = 2
            idx = torch.randint(0, n_p1_3d, (bs,))
            pix = c_p1_3d["pixels"][idx].to(device, dtype=torch.bfloat16)
            src, tgt = random.sample(KNOWN_3D_VAES, 2)
            z_src = c_p1_3d[src][idx].to(device, dtype=torch.bfloat16)
            z_tgt = c_p1_3d[tgt][idx].to(device, dtype=torch.bfloat16)

            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u_pix = backbone.encode_pixels_to_invariant(pix)
                pix_rec = backbone.decode_invariant_to_pixels(u_pix)
                u_src = plugins[src].encode(backbone, z_src, src_centers=centers_33[src], t_phys=33)
                z_pred = plugins[tgt].decode(backbone, u_src, tgt_centers=centers_33[tgt], t_phys=33)
                z_from_pix = plugins[tgt].decode(backbone, u_pix.detach(), tgt_centers=centers_33[tgt], t_phys=33)

            l_pix = pixel_ground_loss_3d(pix_rec, pix)
            l_ali, cos_val = invariant_align_loss_3d(u_src, u_pix.detach())
            l_var, u_std = invariant_variance_reg_3d(u_pix)
            l_dec_s = lat_loss_fn(z_pred, z_tgt, plugins[tgt].endpoint.z_std, ch_weights[tgt])
            l_dec_a = lat_loss_fn(z_from_pix, z_tgt, plugins[tgt].endpoint.z_std, ch_weights[tgt])
            loss = 1.0 * l_dec_s + 0.55 * l_dec_a + 0.45 * l_ali + 0.55 * l_pix + 0.10 * l_var
            l_fl_val = 0.0
            if tgt == "wan21" and (step % 2 == 0):
                l_fl = _flash_perceptual_loss(z_pred[:1], pix[:1], flash_dec, wan_mean, wan_std, lpips_fn, max_chunks=2)
                loss = loss + 0.40 * l_fl
                l_fl_val = float(l_fl.item())

        else:
            is_hr2d = (r < 0.85)
            mode_tag = "2D-480" if is_hr2d else "2D-512"
            src_cache = c_v8_480 if is_hr2d else c_p1_2d
            n_cur = n_v8_480 if is_hr2d else n_p1_2d
            bs = 2
            idx = torch.randint(0, n_cur, (bs,))
            pix = src_cache["pixels"][idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
            src, tgt = random.sample(KNOWN_2D_VAES, 2)
            z_src = src_cache[src][idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
            z_tgt = src_cache[tgt][idx].unsqueeze(2).to(device, dtype=torch.bfloat16)

            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u_pix = backbone.encode_pixels_to_invariant(pix)
                pix_rec = backbone.decode_invariant_to_pixels(u_pix)
                u_src = plugins[src].encode(backbone, z_src, t_phys=1)
                z_pred = plugins[tgt].decode(backbone, u_src, t_phys=1)
                z_from_pix = plugins[tgt].decode(backbone, u_pix.detach(), t_phys=1)

            l_pix = pixel_ground_loss_3d(pix_rec, pix)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                l_pix_lp = lpips_fn(pix_rec[:, :, 0], pix[:, :, 0]).mean().float()
            l_pix = l_pix + 0.15 * l_pix_lp

            l_ali, cos_val = invariant_align_loss_3d(u_src, u_pix.detach())
            l_var, u_std = invariant_variance_reg_3d(u_pix)
            l_dec_s = lat_loss_fn(z_pred, z_tgt, plugins[tgt].endpoint.z_std, ch_weights[tgt])
            l_dec_a = lat_loss_fn(z_from_pix, z_tgt, plugins[tgt].endpoint.z_std, ch_weights[tgt])
            loss = 1.0 * l_dec_s + 0.55 * l_dec_a + 0.45 * l_ali + 0.65 * l_pix + 0.10 * l_var
            l_fl_val = 0.0

            if random.random() < 0.35:
                m_lat = make_smooth_spatial_mask(bs, u_src.shape[-2], u_src.shape[-1], device)
                m_px = F.interpolate(m_lat[:, :, 0], size=pix.shape[-2:], mode="bilinear", align_corners=False).unsqueeze(2)
                perm = torch.roll(torch.arange(bs), 1)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    u_src2 = plugins[tgt].encode(backbone, z_tgt[perm], t_phys=1)
                    u_mix = m_lat.to(u_src.dtype) * u_src + (1.0 - m_lat.to(u_src.dtype)) * u_src2
                    pix_mix_rec = backbone.decode_invariant_to_pixels(u_mix)
                pix_mix_gt = m_px * pix.float() + (1.0 - m_px) * pix[perm].float()
                loss = loss + 0.35 * pixel_ground_loss_3d(pix_mix_rec, pix_mix_gt)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 2.0)
        opt.step()
        ema_bb.update(backbone)
        ema_pl.update(plugins)

        if step == 1 or step % 100 == 0 or step == args.steps:
            ms_it = (time.time() - t_start) * 1000.0 / step
            print(
                f"[UniLatent-Pro {step:5d}/{args.steps}] {mode_tag} {src}->{tgt} | lr={lr_now:.2e} | "
                f"decS={l_dec_s.item():.3f} decA={l_dec_a.item():.3f} ali={l_ali.item():.3f}(cos={cos_val:.3f}) "
                f"pix={l_pix.item():.3f} flash={l_fl_val:.3f} u_std={u_std:.2f} | {ms_it:.1f}ms/it",
                flush=True,
            )

        if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
            torch.save({"config": cfg, "state": ema_bb.state_dict(), "step": step}, out_dir / "backbone_ema.pt")
            torch.save({"vaes": KNOWN_ALL_VAES, "state": ema_pl.state_dict(), "step": step}, out_dir / "plugins_ema.pt")

    train_min = round((time.time() - t_start) / 60.0, 2)
    torch.save({"config": cfg, "state": ema_bb.state_dict(), "step": args.steps}, out_dir / "backbone_ema.pt")
    torch.save({"vaes": KNOWN_ALL_VAES, "state": ema_pl.state_dict(), "step": args.steps}, out_dir / "plugins_ema.pt")
    print(f"[UniLatent-Pro] Finished {args.steps} steps in {train_min:.2f} min! Saved to {out_dir}", flush=True)

    if args.skip_eval:
        return

    # Eval EMA weights on OOD-HR 480x832, OOD-Long 65f, and 2D 1024^2!
    del c_p1_3d, c_v8_384, c_p1_2d, c_v8_480, flash_dec
    gc.collect()
    torch.npu.empty_cache()

    backbone.load_state_dict({k: v.to(device) for k, v in ema_bb.state_dict().items()})
    plugins.load_state_dict({k: v.to(device) for k, v in ema_pl.state_dict().items()})
    pl_map = {k: plugins[k] for k in KNOWN_ALL_VAES}

    hr_pairs = [
        ("wan21", "wan22"), ("cogvideox", "wan22"), ("sd21", "wan22"),
        ("wan22", "wan21"), ("cogvideox", "wan21"), ("sd21", "wan21"),
        ("wan21", "cogvideox"), ("wan21", "sd21"),
    ]
    long_pairs = [("wan21", "wan22"), ("wan22", "wan21"), ("cogvideox", "wan21"), ("sd21", "wan21")]
    pairs_2d = [("sd21", "sdxl"), ("wan22", "sdxl"), ("sdxl", "sd21"), ("wan22", "sd21"), ("sd21", "wan22"), ("dcae32", "wan22")]

    summary = {
        "steps": args.steps,
        "init_dir": str(args.init_dir),
        "train_min": train_min,
        "ood_hr_3d": evaluate_video_pairs(backbone, pl_map, hr_pairs, split="ood_hr", device=device, lpips_fn=lpips_fn),
        "ood_long_3d": evaluate_video_pairs(backbone, pl_map, long_pairs, split="ood_long", device=device, lpips_fn=lpips_fn),
        "ood_1024_2d": evaluate_2d_pairs(backbone, pl_map, pairs_2d, device=device, lpips_fn=lpips_fn),
    }
    tmp = out_dir / "pretrain_eval_summary.json.partial"
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.rename(out_dir / "pretrain_eval_summary.json")
    print("[UniLatent-Pro] Eval summary saved!", flush=True)


def run_onboard_pro(args: argparse.Namespace) -> None:
    """Multi-scale zero-pair onboarding onto FROZEN UniLatent-Pro (0 cross-VAE pairs!)."""
    set_seed(args.seed)
    device = torch.device("npu:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    new_vae = args.new_vae
    spec = VAE_SPECS_3D[new_vae]

    backbone, known_plugins, cfg = load_frozen_backbone_and_known(Path(args.pretrain_dir), device)
    backbone.eval().requires_grad_(False)

    plugin = VAEPlugin3D(spec, backbone, stem_dim=cfg["stem_dim"]).to(device)
    ch_w = load_channel_weights_3d(new_vae, device)
    lat_loss_fn = FastLatentLoss3D(w_charb=1.0, w_fft=0.25, w_grad=0.15, w_tgrad=0.35)

    has_v8_384 = new_vae in ("minimax_h3", "ltx23", "hunyuan", "mochi1")
    has_v8_480 = new_vae == "flux1"

    if spec.is_video:
        c_p1 = load_video_cache([new_vae], split="train", load_pixels=True)
        n_p1 = min(args.num_samples, c_p1[new_vae].shape[0])
        c_hr = _load_v8_384_cache([new_vae], n_shards=args.v8_vid_shards) if (has_v8_384 and args.use_v8_hr) else None
        n_hr = min(args.num_hr_samples, c_hr[new_vae].shape[0]) if c_hr is not None else 0
        z_mean, z_std = compute_channel_stats_5d(c_p1[new_vae][:n_p1])
        plugin.set_stats(z_mean.to(device), z_std.to(device))
        c_new = get_temporal_centers(new_vae, 33, device)
        ctx_to = get_temporal_align_ctx(new_vae, "to_canon", 33, device)
        ctx_from = get_temporal_align_ctx(new_vae, "from_canon", 33, device)
        t_mask = get_valid_t_mask(new_vae, 33, device)
    else:
        c_p1 = load_aligned_cache([new_vae], split="train", load_pixels=True)
        n_p1 = min(args.num_samples, c_p1[new_vae].shape[0])
        c_hr = _load_v8_2d_480_cache([new_vae], n_shards=args.v8_2d_shards) if (has_v8_480 and args.use_v8_hr) else None
        n_hr = min(args.num_hr_samples, c_hr[new_vae].shape[0]) if c_hr is not None else 0
        z_mean, z_std = compute_channel_stats_5d(c_p1[new_vae][:n_p1])
        plugin.set_stats(z_mean.to(device), z_std.to(device))
        c_new, ctx_to, ctx_from, t_mask = None, None, None, None

    print(
        f"[Onboard-Pro:{new_vae}] FROZEN backbone | ZERO cross-VAE pairs | p1={n_p1} hr={n_hr} | "
        f"Pure-IO params={plugin.param_breakdown()}",
        flush=True,
    )

    opt = torch.optim.AdamW(plugin.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-4)
    ema = EMAHelper(plugin, decay=0.995)
    t0 = time.time()

    for step in range(1, args.steps + 1):
        lr_now = cosine_lr(step - 1, args.steps, warmup=min(200, max(10, args.steps // 10)), base_lr=args.lr, min_lr=1e-5)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)

        use_hr = (c_hr is not None) and (n_hr > 0) and (random.random() < 0.55)
        if spec.is_video:
            if use_hr:
                idx = torch.randint(0, n_hr, (1,))
                pix = c_hr["pixels"][idx].to(device, dtype=torch.bfloat16)
                z_in = c_hr[new_vae][idx].to(device, dtype=torch.bfloat16)
            else:
                idx = torch.randint(0, n_p1, (2,))
                pix = c_p1["pixels"][idx].to(device, dtype=torch.bfloat16)
                z_in = c_p1[new_vae][idx].to(device, dtype=torch.bfloat16)
            t_phys = 33
        else:
            if use_hr:
                idx = torch.randint(0, n_hr, (2,))
                pix = c_hr["pixels"][idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
                z_in = c_hr[new_vae][idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
            else:
                idx = torch.randint(0, n_p1, (4,))
                pix = c_p1["pixels"][idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
                z_in = c_p1[new_vae][idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
            t_phys = 1

        with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
            u_star = backbone.encode_pixels_to_invariant(pix)

        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            u_new = plugin.encode(backbone, z_in, src_centers=c_new, t_phys=t_phys, align_ctx=ctx_to)
            pix_new = backbone.decode_invariant_to_pixels(u_new)
            z_from_star = plugin.decode(backbone, u_star, tgt_centers=c_new, t_phys=t_phys, align_ctx=ctx_from)
            z_self = plugin.decode(backbone, u_new, tgt_centers=c_new, t_phys=t_phys, align_ctx=ctx_from)

        l_ali, cos_val = invariant_align_loss_3d(u_new, u_star)
        l_pix = pixel_ground_loss_3d(pix_new, pix)
        l_dec_a = lat_loss_fn(z_from_star, z_in, plugin.endpoint.z_std, ch_w, t_mask=t_mask)
        l_dec_s = lat_loss_fn(z_self, z_in, plugin.endpoint.z_std, ch_w, t_mask=t_mask)
        loss = 1.0 * l_ali + 0.50 * l_pix + 1.0 * l_dec_a + 0.50 * l_dec_s

        loss.backward()
        torch.nn.utils.clip_grad_norm_(plugin.parameters(), 2.0)
        opt.step()
        ema.update(plugin)

        if step == 1 or step % 200 == 0 or step == args.steps:
            ms_it = (time.time() - t0) * 1000.0 / step
            print(
                f"[Onboard-Pro:{new_vae} {step:4d}/{args.steps}] hr={int(use_hr)} lr={lr_now:.2e} | "
                f"ali={l_ali.item():.3f}(cos={cos_val:.3f}) pix={l_pix.item():.3f} decA={l_dec_a.item():.3f} | {ms_it:.1f}ms/it",
                flush=True,
            )

    train_min = round((time.time() - t0) / 60.0, 2)
    ckpt = {"vae": new_vae, "config": cfg, "state": ema.state_dict(), "num_samples": n_p1, "num_hr_samples": n_hr}
    torch.save(ckpt, out_dir / f"plugin_{new_vae}_ema.pt")
    print(f"[Onboard-Pro:{new_vae}] Trained in {train_min:.2f} min! Saved plugin_{new_vae}_ema.pt", flush=True)

    if args.skip_eval:
        return

    del c_p1, c_hr
    gc.collect()
    torch.npu.empty_cache()

    plugin.load_state_dict({k: v.to(device) for k, v in ema.state_dict().items()})
    plugin.eval()
    all_plugins = dict(known_plugins)
    all_plugins[new_vae] = plugin
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    summary: Dict = {
        "new_vae": new_vae,
        "num_samples": n_p1,
        "num_hr_samples": n_hr,
        "steps": args.steps,
        "train_min": train_min,
        "plugin_params": plugin.param_breakdown(),
    }
    if spec.is_video:
        hr_pairs = [(new_vae, k) for k in KNOWN_3D_VAES] + [(k, new_vae) for k in KNOWN_3D_VAES]
        long_pairs = [(new_vae, "wan21"), ("wan21", new_vae), ("cogvideox", new_vae), (new_vae, "wan22")]
        summary["ood_hr_3d"] = evaluate_video_pairs(backbone, all_plugins, hr_pairs, split="ood_hr", device=device, lpips_fn=lpips_fn)
        summary["ood_long_3d"] = evaluate_video_pairs(backbone, all_plugins, long_pairs, split="ood_long", device=device, lpips_fn=lpips_fn)
    else:
        pairs_2d = [(new_vae, k) for k in KNOWN_2D_VAES] + [(k, new_vae) for k in KNOWN_2D_VAES]
        summary["ood_1024_2d"] = evaluate_2d_pairs(backbone, all_plugins, pairs_2d, device=device, lpips_fn=lpips_fn)

    tmp = out_dir / f"onboard_{new_vae}_summary.json.partial"
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.rename(out_dir / f"onboard_{new_vae}_summary.json")
    print(f"[Onboard-Pro:{new_vae}] Saved onboard_{new_vae}_summary.json!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["pretrain_pro", "onboard_pro"])
    ap.add_argument("--init-dir", default="runs/phase2_unified_8k")
    ap.add_argument("--pretrain-dir", default="runs/phase3_pro_ms_6k")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--new-vae", default="minimax_h3")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--num-samples", type=int, default=1024)
    ap.add_argument("--num-hr-samples", type=int, default=600)
    ap.add_argument("--use-v8-hr", action="store_true")
    ap.add_argument("--v8-vid-shards", type=int, default=8)
    ap.add_argument("--v8-2d-shards", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    if args.mode == "pretrain_pro":
        run_pretrain_pro(args)
    else:
        run_onboard_pro(args)


if __name__ == "__main__":
    main()
