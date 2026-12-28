"""
UniLatent-V3 Single-Point Visual Quality Gate (Fixed Native-8x Wan 2.1 16ch Anchor + Flat Isotropic Backbone + Haar DWT):
  --mode pretrain_v3    : Pretrain Flat Native-8x SharedInvariantBackboneV3 grounded in 100% FIXED,
                          CLOSED-FORM `Wan 2.1 (16ch @ 8x)` anchor on Known 6 VAEs ONLY (0 unseen leakage!)
                          with real frozen Wan 2.1, Wan 2.2, SDXL, SD 2.1, DC-AE 32x decoders + Haar DWT + LPIPS + PatchGAN.
  --mode onboard_v3     : Freeze backbone -> strictly ZERO-PAIR Pure-IO onboarding for unseen VAEs
                          (FLUX.1, HunyuanVideo, MiniMax-H3 w/ 8x 2D optical flow) against fixed Wan 2.1 8x anchor ONLY.
  --mode eval_gate_v3   : Quantitative OOD-HR / 1024^2 + Bright Curated Torture-Test Visual Gate
                          (5-panel 1:1 320px zooms, SDXL dy/dx scanline check, 480p motion videos & MP4s).
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lpips
import numpy as np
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
    compute_video_metrics,
    decode_video_latents_bs1,
    get_or_cache_2d_oracle,
    get_or_cache_video_oracle,
    get_temporal_align_ctx,
    get_valid_t_mask,
    load_3d_vae_decoder,
    load_channel_weights_3d,
    load_video_cache,
)
from unilatent.data_and_loss import (
    compute_image_metrics,
    decode_latents_batched,
    load_aligned_cache,
    load_vae_decoder_for_eval,
)
from unilatent.model_v2_anchor import (
    PatchDiscriminator2D,
    feature_matching_loss,
    hinge_d_loss,
    hinge_g_loss,
)
from unilatent.model_v3_wan21_8x import (
    CANONICAL_CH_V3,
    SharedInvariantBackboneV3,
    VAEPluginV3,
    haar_dwt_subband_loss,
    u_to_wan21,
    wan21_to_u,
)
from run_phase2_unified import (
    EMAHelper,
    KNOWN_3D_VAES,
    KNOWN_ALL_VAES,
    cosine_lr,
    set_seed,
)
from train_v2_quality_gate import (
    _crop_lat,
    _load_v8_vid,
    _pixel_fft_hf_loss,
)

WAN21_2D_CACHE = UL_ROOT / "data_cache_wan21_2d"
KNOWN_2D_V3 = ["wan21", "wan22", "sdxl", "sd21", "dcae32"]


def _load_v8_2d_v3(vaes: List[str], n_shards: int = 8) -> Dict[str, torch.Tensor]:
    ddir = CL_ROOT / "data_cache_v8" / "2d"
    out: Dict[str, torch.Tensor] = {}
    for v in vaes:
        parts = []
        base = WAN21_2D_CACHE if v == "wan21" else ddir
        for s in range(n_shards):
            t = torch.load(base / f"tr480x832_{v}_s{s:02d}.pt", map_location="cpu", weights_only=True)
            if t.ndim == 5:
                t = t[:, :, 0]
            parts.append(t)
        out[v] = torch.cat(parts, dim=0).contiguous()
    return out


def _load_p1_2d_v3(vaes: List[str], split: str = "train", load_pixels: bool = False) -> Dict[str, torch.Tensor]:
    other = [v for v in vaes if v != "wan21"]
    out = load_aligned_cache(other, split=split, load_pixels=load_pixels) if (other or load_pixels) else {}
    if "wan21" in vaes:
        fname = "train_wan21_512.pt" if split == "train" else "ood_wan21_1024.pt"
        t = torch.load(WAN21_2D_CACHE / fname, map_location="cpu", weights_only=True)
        if t.ndim == 5:
            t = t[:, :, 0]
        out["wan21"] = t.contiguous()
    return out


def _load_v4_vid_v3(res_tag: str, vaes: List[str]) -> Dict[str, torch.Tensor]:
    dv4 = CL_ROOT / "data_cache_v4_vid"
    dw = CL_ROOT / "data_cache_v66_wan22"
    w22_p = dw / ("hr384x640_wan22_n400.pt" if res_tag == "hr384x640" else "native256_wan22_n1200.pt")
    n = 400 if res_tag == "hr384x640" else 1200
    out: Dict[str, torch.Tensor] = {}
    name_map = {"wan21": "wan21", "minimax_h3": "h3"}
    for v in vaes:
        if v == "wan22":
            out[v] = torch.load(w22_p, map_location="cpu", weights_only=True)[:n].contiguous()
        else:
            tag = name_map[v]
            parts = [torch.load(p, map_location="cpu", weights_only=True) for p in sorted(dv4.glob(f"{res_tag}_{tag}_s*.pt"))]
            out[v] = torch.cat(parts, dim=0)[:n].contiguous()
    return out


def _pixel_perceptual_gan_v3(
    pred_rgb: torch.Tensor,    # [B, 3, H, W] in [-1, 1] (with grad)
    gt_rgb: torch.Tensor,      # [B, 3, H, W] in [-1, 1] (detached)
    lpips_fn: lpips.LPIPS,
    disc: Optional[PatchDiscriminator2D],
    opt_d: Optional[torch.optim.Optimizer],
    gan_weight: float,
) -> Tuple[torch.Tensor, float, float]:
    """Sharpness-preserving perceptual loss: L1 + Sobel + 2D Haar DWT (LH/HL/HH) + 2D-FFT + Alex-LPIPS + PatchGAN."""
    p = pred_rgb.float().clamp(-1.5, 1.5)
    g = gt_rgb.detach().float().clamp(-1.0, 1.0)
    l1 = F.l1_loss(p, g)

    dx_p, dx_g = p[:, :, :, 1:] - p[:, :, :, :-1], g[:, :, :, 1:] - g[:, :, :, :-1]
    dy_p, dy_g = p[:, :, 1:, :] - p[:, :, :-1, :], g[:, :, 1:, :] - g[:, :, :-1, :]
    edge = 0.5 * (F.l1_loss(dx_p, dx_g) + F.l1_loss(dy_p, dy_g))

    dwt_l = haar_dwt_subband_loss(p.clamp(-1.0, 1.0), g)
    fft_l = _pixel_fft_hf_loss(p.clamp(-1.0, 1.0), g)

    with torch.amp.autocast("npu", dtype=torch.bfloat16):
        lp = lpips_fn(p.clamp(-1.0, 1.0), g).mean().float()

    total = l1 + 0.35 * edge + 0.45 * dwt_l + 0.10 * fft_l + 0.45 * lp
    d_val = 0.0

    if disc is not None and opt_d is not None and gan_weight > 0.0:
        disc.requires_grad_(True)
        opt_d.zero_grad(set_to_none=True)
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            r_log, _ = disc(g)
            f_log, _ = disc(p.detach().clamp(-1.0, 1.0))
        d_loss = hinge_d_loss(r_log, f_log)
        d_loss.backward()
        torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
        opt_d.step()
        d_val = float(d_loss.item())

        disc.requires_grad_(False)
        with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
            _, r_feats = disc(g)
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            f_log_g, f_feats = disc(p.clamp(-1.0, 1.0))
        g_hinge = hinge_g_loss(f_log_g)
        g_fm = feature_matching_loss(r_feats, f_feats)
        total = total + gan_weight * (0.03 * g_hinge + 0.15 * g_fm)

    return total, float(lp.item()), d_val


def load_v3_backbone_and_known(pretrain_dir: Path, device: torch.device):
    bb_ck = torch.load(pretrain_dir / "backbone_v3_ema.pt", map_location="cpu", weights_only=False)
    pl_ck = torch.load(pretrain_dir / "plugins_v3_ema.pt", map_location="cpu", weights_only=False)
    cfg = bb_ck["config"]
    backbone = SharedInvariantBackboneV3(
        base_dim=cfg["base_dim"],
        ctx_dim=cfg["ctx_dim"],
        canonical_ch=cfg["canonical_ch"],
        n_pre=cfg["n_pre"],
        n_ctx=cfg["n_ctx"],
        n_post=cfg["n_post"],
        n_attn=cfg["n_attn"],
    ).to(device)
    backbone.load_state_dict(bb_ck["state"])
    backbone.eval().requires_grad_(False)

    plugins = nn.ModuleDict({
        v: VAEPluginV3(VAE_SPECS_3D[v], backbone, stem_dim=cfg["stem_dim"]).to(device)
        for v in pl_ck["vaes"]
    })
    plugins.load_state_dict(pl_ck["state"])
    plugins.eval().requires_grad_(False)
    return backbone, {v: plugins[v] for v in pl_ck["vaes"]}, cfg


def load_v3_onboarded_plugin(ckpt_path: Path, backbone: SharedInvariantBackboneV3, device: torch.device) -> VAEPluginV3:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    pl = VAEPluginV3(VAE_SPECS_3D[ck["vae"]], backbone, stem_dim=ck["config"]["stem_dim"]).to(device)
    pl.load_state_dict(ck["state"])
    pl.eval().requires_grad_(False)
    return pl


@torch.no_grad()
def _check_v3_bounds(backbone: SharedInvariantBackboneV3, u_sample: torch.Tensor) -> Tuple[float, float]:
    with torch.amp.autocast("npu", dtype=torch.bfloat16):
        h_dec = backbone.decode_from_invariant(u_sample[:1])
        u_rt = backbone.encode_to_invariant(h_dec)
    return float(h_dec.float().abs().max().item()), float(u_rt.float().abs().max().item())


# ==============================================================================
# MODE 1: PRETRAIN UniLatent-V3 FIXED NATIVE-8x WAN2.1 ANCHOR (KNOWN 6 VAEs ONLY)
# ==============================================================================
def run_pretrain_v3(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("npu:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        "arch": "v3_fixed_wan21_8x_flat_dwt",
        "base_dim": args.base_dim,
        "ctx_dim": args.ctx_dim,
        "canonical_ch": CANONICAL_CH_V3,
        "stem_dim": args.stem_dim,
        "n_pre": 3,
        "n_ctx": 2,
        "n_post": 3,
        "n_attn": 2,
    }
    backbone = SharedInvariantBackboneV3(
        base_dim=cfg["base_dim"], ctx_dim=cfg["ctx_dim"],
        canonical_ch=cfg["canonical_ch"], n_pre=cfg["n_pre"], n_ctx=cfg["n_ctx"],
        n_post=cfg["n_post"], n_attn=cfg["n_attn"],
    ).to(device)
    plugins = nn.ModuleDict({
        v: VAEPluginV3(VAE_SPECS_3D[v], backbone, stem_dim=cfg["stem_dim"]).to(device)
        for v in KNOWN_ALL_VAES
    })

    bb_m = round(sum(p.numel() for p in backbone.parameters()) / 1e6, 2)
    print(f"[UniLatent-V3 Pretrain] Fixed-Wan2.1-8x Flat Backbone={bb_m}M | Plugins={ {v: plugins[v].param_breakdown()['total_m'] for v in KNOWN_ALL_VAES} }", flush=True)

    print("[UniLatent-V3] Loading 6,048 high-res 2D + 3,224 multi-scale 3D caches (STRICTLY KNOWN 6 VAEs)...", flush=True)
    c_2d_v8 = _load_v8_2d_v3(KNOWN_2D_V3, n_shards=args.v8_2d_shards)
    c_2d_p1 = _load_p1_2d_v3(KNOWN_2D_V3, split="train", load_pixels=False)
    c_3d_p1 = load_video_cache(KNOWN_3D_VAES, split="train", load_pixels=False)
    c_3d_v4_hr = _load_v4_vid_v3("hr384x640", ["wan21", "wan22"])
    c_3d_v4_256 = _load_v4_vid_v3("native256", ["wan21", "wan22"])
    c_3d_v8_hr = _load_v8_vid(["wan21", "wan22"], n_shards=args.v8_vid_shards)

    for v in KNOWN_ALL_VAES:
        src_t = c_3d_p1[v] if v in KNOWN_3D_VAES else c_2d_p1[v]
        m, s = compute_channel_stats_5d(src_t)
        plugins[v].set_stats(m.to(device), s.to(device))

    ch_weights = {v: load_channel_weights_3d(v, device) for v in KNOWN_ALL_VAES}
    w_u = load_channel_weights_3d("wan21", device)
    u_ones = torch.ones(1, CANONICAL_CH_V3, 1, 1, 1, device=device)
    lat_loss_fn = FastLatentLoss3D(w_charb=1.0, w_fft=0.40, w_grad=0.25, w_tgrad=0.35)

    lpips_fn = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    dec_map = {
        "wan21": load_3d_vae_decoder("wan21", device=device, dtype=torch.bfloat16),
        "wan22": load_3d_vae_decoder("wan22", device=device, dtype=torch.bfloat16),
        "sd21": load_vae_decoder_for_eval("sd21", device=device, dtype=torch.bfloat16),
        "sdxl": load_vae_decoder_for_eval("sdxl", device=device, dtype=torch.bfloat16),
        "dcae32": load_vae_decoder_for_eval("dcae32", device=device, dtype=torch.bfloat16),
    }

    disc = PatchDiscriminator2D(in_ch=3, ndf=64).to(device)
    gen_params = list(backbone.parameters()) + [p for p in plugins.parameters() if p.requires_grad]
    opt_g = torch.optim.AdamW(gen_params, lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 0.5, betas=(0.5, 0.999), weight_decay=1e-4)
    ema_bb = EMAHelper(backbone, decay=0.996)
    ema_pl = EMAHelper(plugins, decay=0.996)

    non_anchor_2d = [v for v in KNOWN_2D_V3 if v != "wan21"]
    gan_start = min(args.gan_start, max(1, args.steps // 5))
    t0 = time.time()

    for step in range(1, args.steps + 1):
        lr_now = cosine_lr(step - 1, args.steps, warmup=min(300, max(5, args.steps // 15)), base_lr=args.lr, min_lr=1.5e-5)
        for pg in opt_g.param_groups:
            pg["lr"] = lr_now
        opt_g.zero_grad(set_to_none=True)

        gan_w = min(1.0, max(0.0, (step - gan_start) / max(1, gan_start))) if step > gan_start else 0.0
        r = random.random()

        # 52% 2D high-res (strong SDXL/Wan2.2/SD2.1/DC-AE32 coverage) + 48% 3D multi-scale video
        if r < 0.52:
            is_v8 = (r < 0.34)
            cache = c_2d_v8 if is_v8 else c_2d_p1
            mode_tag = "2D-480" if is_v8 else "2D-512"
            bs = 2
            idx = torch.randint(0, cache["wan21"].shape[0], (bs,))

            if random.random() < 0.72:
                tgt = random.choices(["wan22", "sdxl", "sd21", "dcae32"], weights=[0.32, 0.36, 0.20, 0.12], k=1)[0]
                src = random.choice([v for v in KNOWN_2D_V3 if v != tgt])
            else:
                tgt = "wan21"
                src = random.choice(non_anchor_2d)

            zs = cache[src][idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
            zt = cache[tgt][idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
            zw21 = cache["wan21"][idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
            u_star = wan21_to_u(zw21)

            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u_src = plugins[src].encode(backbone, zs, t_phys=1)
                z_pred = plugins[tgt].decode(backbone, u_src, t_phys=1)
                z_from_star = plugins[tgt].decode(backbone, u_star, t_phys=1)

            l_ali = (
                lat_loss_fn(u_src, u_star, u_ones, w_u) + 0.35 * haar_dwt_subband_loss(u_src, u_star)
                if src != "wan21" else torch.zeros((), device=device)
            )
            l_dec_s = lat_loss_fn(z_pred, zt, plugins[tgt].endpoint.z_std, ch_weights[tgt]) + 0.35 * haar_dwt_subband_loss(z_pred, zt, plugins[tgt].endpoint.z_std)
            l_dec_a = (
                lat_loss_fn(z_from_star, zt, plugins[tgt].endpoint.z_std, ch_weights[tgt]) + 0.35 * haar_dwt_subband_loss(z_from_star, zt, plugins[tgt].endpoint.z_std)
                if tgt != "wan21" else torch.zeros((), device=device)
            )

            h32 = zw21.shape[-2] // 4
            w32 = zw21.shape[-1] // 4
            sz32 = 12 if (min(h32, w32) >= 12 and step % 2 == 0) else 8
            y32 = random.randint(0, max(0, h32 - sz32))
            x32 = random.randint(0, max(0, w32 - sz32))
            # Use lossless Wan 2.2 decoded GT when available (47.97 dB), else Wan 2.1 decoded GT
            zw22_c = _crop_lat(cache["wan22"][idx[:1]].unsqueeze(2).to(device, dtype=torch.bfloat16), 16, y32, x32, sz32)
            with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                gt_rgb = dec_map["wan22"].decode_raw(zw22_c)[:, :, 0].float().clamp(-1.0, 1.0)

            s_tgt = VAE_SPECS_3D[tgt].spatial_stride
            z_crop = _crop_lat(z_pred[:1], s_tgt, y32, x32, sz32)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                pred_rgb = dec_map[tgt].decode_grad(z_crop)[:, :, 0]
            l_perc, lp_val, d_val = _pixel_perceptual_gan_v3(pred_rgb, gt_rgb, lpips_fn, disc, opt_d, gan_w)

            # Direct anchor-to-target real-decoder boost for SDXL / Wan2.2 / SD2.1 (eliminates two-hop drift!)
            if src != "wan21" and tgt != "wan21" and (step % 2 == 0):
                z_st_crop = _crop_lat(z_from_star[:1], s_tgt, y32, x32, 8 if sz32 > 8 else sz32)
                gt_c8 = gt_rgb if sz32 == 8 else None
                if gt_c8 is None:
                    zw22_c8 = _crop_lat(cache["wan22"][idx[:1]].unsqueeze(2).to(device, dtype=torch.bfloat16), 16, y32, x32, 8)
                    with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                        gt_c8 = dec_map["wan22"].decode_raw(zw22_c8)[:, :, 0].float().clamp(-1.0, 1.0)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    st_rgb = dec_map[tgt].decode_grad(z_st_crop)[:, :, 0]
                l_perc_st, _, _ = _pixel_perceptual_gan_v3(st_rgb, gt_c8, lpips_fn, None, None, 0.0)
                l_perc = l_perc + 0.50 * l_perc_st

            loss = 1.0 * l_dec_s + 0.70 * l_dec_a + 0.80 * l_ali + 0.85 * l_perc

        else:
            if r < 0.67:
                cache, mode_tag, v_pool, bs = c_3d_v4_hr, "3D-384v4", ["wan21", "wan22"], 1
            elif r < 0.80:
                cache, mode_tag, v_pool, bs = c_3d_v8_hr, "3D-384v8", ["wan21", "wan22"], 1
            elif r < 0.88:
                cache, mode_tag, v_pool, bs = c_3d_v4_256, "3D-256v4", ["wan21", "wan22"], 2
            else:
                cache, mode_tag, v_pool, bs = c_3d_p1, "3D-256p1", KNOWN_3D_VAES, 2

            idx = torch.randint(0, cache["wan21"].shape[0], (bs,))
            if v_pool == ["wan21", "wan22"]:
                src, tgt = ("wan22", "wan21") if (random.random() < 0.55) else ("wan21", "wan22")
            else:
                src, tgt = random.sample(v_pool, 2)

            zs = cache[src][idx].to(device, dtype=torch.bfloat16)
            zt = cache[tgt][idx].to(device, dtype=torch.bfloat16)
            zw21 = cache["wan21"][idx].to(device, dtype=torch.bfloat16)
            zw22 = cache["wan22"][idx].to(device, dtype=torch.bfloat16)
            u_star = wan21_to_u(zw21)

            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u_src = plugins[src].encode(backbone, zs, t_phys=33)
                z_pred = plugins[tgt].decode(backbone, u_src, t_phys=33)
                z_from_star = plugins[tgt].decode(backbone, u_star, t_phys=33)

            l_ali = (
                lat_loss_fn(u_src, u_star, u_ones, w_u) + 0.35 * haar_dwt_subband_loss(u_src, u_star)
                if src != "wan21" else torch.zeros((), device=device)
            )
            l_dec_s = lat_loss_fn(z_pred, zt, plugins[tgt].endpoint.z_std, ch_weights[tgt]) + 0.35 * haar_dwt_subband_loss(z_pred, zt, plugins[tgt].endpoint.z_std)
            l_dec_a = (
                lat_loss_fn(z_from_star, zt, plugins[tgt].endpoint.z_std, ch_weights[tgt]) + 0.35 * haar_dwt_subband_loss(z_from_star, zt, plugins[tgt].endpoint.z_std)
                if tgt != "wan21" else torch.zeros((), device=device)
            )

            h32 = zw21.shape[-2] // 4
            w32 = zw21.shape[-1] // 4
            lp_val, d_val = 0.0, 0.0
            l_perc = torch.zeros((), device=device)

            if tgt == "wan21":
                if step % 3 == 2 and zw21.shape[2] >= 4:
                    t_sl, sz32 = 4, 6
                elif step % 3 == 1 and zw21.shape[2] >= 2:
                    t_sl, sz32 = 2, 8
                else:
                    t_sl, sz32 = 1, 8
                y32 = random.randint(0, max(0, h32 - sz32))
                x32 = random.randint(0, max(0, w32 - sz32))
                zw22_c = _crop_lat(zw22[:1, :, :t_sl], 16, y32, x32, sz32)
                zp_c = _crop_lat(z_pred[:1, :, :t_sl], 8, y32, x32, sz32)
                with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                    gt_vid = dec_map["wan22"].decode_raw(zw22_c).float().clamp(-1.0, 1.0)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    pred_vid = dec_map["wan21"].decode_grad(zp_c)
                t_m = min(pred_vid.shape[2], gt_vid.shape[2])
                if t_m >= 9:
                    f_idx = torch.tensor([0, t_m // 2, t_m - 1], device=device, dtype=torch.long)
                else:
                    f_idx = torch.linspace(0, t_m - 1, min(3, t_m), device=device).long()
                ph, pw = pred_vid.shape[-2], pred_vid.shape[-1]
                p2d = pred_vid[:, :, f_idx].permute(0, 2, 1, 3, 4).reshape(-1, 3, ph, pw)
                g2d = gt_vid[:, :, f_idx].permute(0, 2, 1, 3, 4).reshape(-1, 3, ph, pw)
                l_perc, lp_val, d_val = _pixel_perceptual_gan_v3(p2d, g2d, lpips_fn, disc, opt_d, gan_w)
                if t_m > 1:
                    l_perc = l_perc + 0.45 * F.l1_loss(
                        pred_vid[:, :, 1:t_m] - pred_vid[:, :, : t_m - 1],
                        gt_vid[:, :, 1:t_m] - gt_vid[:, :, : t_m - 1],
                    )
            elif tgt == "wan22":
                if step % 3 == 2 and zw21.shape[2] >= 4:
                    t_sl, sz32 = 4, 6
                elif step % 3 == 1 and zw21.shape[2] >= 2:
                    t_sl, sz32 = 2, 8
                else:
                    t_sl, sz32 = 1, 8
                y32 = random.randint(0, max(0, h32 - sz32))
                x32 = random.randint(0, max(0, w32 - sz32))
                zw22_c = _crop_lat(zw22[:1, :, :t_sl], 16, y32, x32, sz32)
                zp_c = _crop_lat(z_pred[:1, :, :t_sl], 16, y32, x32, sz32)
                with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                    gt_vid = dec_map["wan22"].decode_raw(zw22_c).float().clamp(-1.0, 1.0)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    pred_vid = dec_map["wan22"].decode_grad(zp_c)
                t_m = min(pred_vid.shape[2], gt_vid.shape[2])
                if t_m >= 9:
                    f_idx = torch.tensor([0, t_m // 2, t_m - 1], device=device, dtype=torch.long)
                else:
                    f_idx = torch.linspace(0, t_m - 1, min(3, t_m), device=device).long()
                ph, pw = pred_vid.shape[-2], pred_vid.shape[-1]
                p2d = pred_vid[:, :, f_idx].permute(0, 2, 1, 3, 4).reshape(-1, 3, ph, pw)
                g2d = gt_vid[:, :, f_idx].permute(0, 2, 1, 3, 4).reshape(-1, 3, ph, pw)
                l_perc, lp_val, d_val = _pixel_perceptual_gan_v3(p2d, g2d, lpips_fn, disc, opt_d, gan_w)
                if t_m > 1:
                    l_perc = l_perc + 0.45 * F.l1_loss(
                        pred_vid[:, :, 1:t_m] - pred_vid[:, :, : t_m - 1],
                        gt_vid[:, :, 1:t_m] - gt_vid[:, :, : t_m - 1],
                    )
            elif tgt == "sd21":
                y32 = random.randint(0, max(0, h32 - 8))
                x32 = random.randint(0, max(0, w32 - 8))
                zw22_c0 = _crop_lat(zw22[:1, :, :1], 16, y32, x32, 8)
                zp_c0 = _crop_lat(z_pred[:1, :, :1], 8, y32, x32, 8)
                with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                    gt_rgb = dec_map["wan22"].decode_raw(zw22_c0)[:, :, 0].float().clamp(-1.0, 1.0)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    pred_rgb = dec_map["sd21"].decode_grad(zp_c0)[:, :, 0]
                l_perc, lp_val, d_val = _pixel_perceptual_gan_v3(pred_rgb, gt_rgb, lpips_fn, disc, opt_d, gan_w)
            elif src != "wan21":
                y32 = random.randint(0, max(0, h32 - 8))
                x32 = random.randint(0, max(0, w32 - 8))
                zw22_c0 = _crop_lat(zw22[:1, :, :1], 16, y32, x32, 8)
                u_c0 = _crop_lat(u_to_wan21(u_src[:1, :, :1]), 8, y32, x32, 8)
                with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                    gt_rgb = dec_map["wan22"].decode_raw(zw22_c0)[:, :, 0].float().clamp(-1.0, 1.0)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    pred_rgb = dec_map["wan21"].decode_grad(u_c0)[:, :, 0]
                l_perc, lp_val, d_val = _pixel_perceptual_gan_v3(pred_rgb, gt_rgb, lpips_fn, disc, opt_d, gan_w)

            loss = 1.0 * l_dec_s + 0.70 * l_dec_a + 0.80 * l_ali + 0.85 * l_perc

        loss.backward()
        torch.nn.utils.clip_grad_norm_(gen_params, 2.0)
        opt_g.step()
        ema_bb.update(backbone)
        ema_pl.update(plugins)

        if step == 1 or step % 100 == 0 or step == args.steps:
            ms_it = (time.time() - t0) * 1000.0 / step
            bd_max, be_max = _check_v3_bounds(backbone, u_star[:, :, :1])
            print(
                f"[V3-Pretrain {step:5d}/{args.steps}] {mode_tag:8s} {src:9s}->{tgt:9s} | lr={lr_now:.2e} | "
                f"decS={l_dec_s.item():.3f} ali={l_ali.item():.3f} lp={lp_val:.3f} d={d_val:.2f} | "
                f"act(dec={bd_max:.1f},enc={be_max:.1f}) | {ms_it:.1f}ms/it",
                flush=True,
            )
            if args.assert_act_bound > 0.0:
                assert bd_max < args.assert_act_bound and be_max < args.assert_act_bound, (
                    f"Activation bound exceeded! b_dec={bd_max:.2f}, b_enc={be_max:.2f}"
                )

        if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
            torch.save({"config": cfg, "state": ema_bb.state_dict(), "step": step}, out_dir / "backbone_v3_ema.pt")
            torch.save({"vaes": KNOWN_ALL_VAES, "state": ema_pl.state_dict(), "step": step}, out_dir / "plugins_v3_ema.pt")

    train_min = round((time.time() - t0) / 60.0, 2)
    torch.save({"config": cfg, "state": ema_bb.state_dict(), "step": args.steps}, out_dir / "backbone_v3_ema.pt")
    torch.save({"vaes": KNOWN_ALL_VAES, "state": ema_pl.state_dict(), "step": args.steps}, out_dir / "plugins_v3_ema.pt")
    print(f"[V3-Pretrain] DONE in {train_min:.2f} min! Saved to {out_dir}", flush=True)


# ==============================================================================
# MODE 2: ZERO-PAIR ONBOARDING ONTO FROZEN FIXED-WAN2.1-8x UniLatent-V3
# ==============================================================================
def run_onboard_v3(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("npu:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    new_vae = args.new_vae
    spec = VAE_SPECS_3D[new_vae]

    backbone, _, cfg = load_v3_backbone_and_known(Path(args.pretrain_dir), device)
    backbone.eval().requires_grad_(False)

    plugin = VAEPluginV3(spec, backbone, stem_dim=cfg["stem_dim"]).to(device)
    ch_w = load_channel_weights_3d(new_vae, device)
    w_u = load_channel_weights_3d("wan21", device)
    u_ones = torch.ones(1, CANONICAL_CH_V3, 1, 1, 1, device=device)
    lat_loss_fn = FastLatentLoss3D(w_charb=1.0, w_fft=0.40, w_grad=0.25, w_tgrad=0.35)

    # STRICTLY ONLY (new_vae, fixed canonical anchor wan21) — ZERO OTHER VAEs!!
    pools: List[Tuple[str, Dict[str, torch.Tensor], int]] = []
    if not spec.is_video:
        c_p1 = _load_p1_2d_v3([new_vae, "wan21"], split="train", load_pixels=False)
        c_v8 = _load_v8_2d_v3([new_vae, "wan21"], n_shards=args.v8_2d_shards)
        pools = [("2D-480v8", c_v8, 2), ("2D-512p1", c_p1, 2)]
        z_mean, z_std = compute_channel_stats_5d(c_p1[new_vae])
        plugin.set_stats(z_mean.to(device), z_std.to(device))
        ctx_to, ctx_from, t_mask = None, None, None
    else:
        c_p1 = load_video_cache([new_vae, "wan21"], split="train", load_pixels=False)
        pools = [("3D-256p1", c_p1, 2)]
        if new_vae == "minimax_h3":
            pools.append(("3D-384v4", _load_v4_vid_v3("hr384x640", ["wan21", "minimax_h3"]), 1))
            pools.append(("3D-256v4", _load_v4_vid_v3("native256", ["wan21", "minimax_h3"]), 2))
            pools.append(("3D-384v8", _load_v8_vid(["wan21", "minimax_h3"], n_shards=args.v8_vid_shards), 1))
        elif new_vae == "hunyuan":
            pools.append(("3D-384v8", _load_v8_vid(["wan21", "hunyuan"], n_shards=args.v8_vid_shards), 1))
        z_mean, z_std = compute_channel_stats_5d(c_p1[new_vae])
        plugin.set_stats(z_mean.to(device), z_std.to(device))
        ctx_to = get_temporal_align_ctx(new_vae, "to_canon", 33, device)
        ctx_from = get_temporal_align_ctx(new_vae, "from_canon", 33, device)
        t_mask = get_valid_t_mask(new_vae, 33, device)

    print(
        f"[V3-Onboard:{new_vae}] FROZEN Fixed-Wan2.1-8x backbone | ZERO cross-VAE pairs | pools={[(n, c[new_vae].shape[0]) for n, c, _ in pools]} | "
        f"Pure-IO params={plugin.param_breakdown()}",
        flush=True,
    )

    lpips_fn = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    dec_anchor = load_3d_vae_decoder("wan21", device=device, dtype=torch.bfloat16)
    if not spec.is_video:
        dec_self = load_vae_decoder_for_eval(new_vae, device=device, dtype=torch.bfloat16)
    elif new_vae == "hunyuan":
        dec_self = load_3d_vae_decoder("hunyuan", device=device, dtype=torch.bfloat16)
    else:
        dec_self = None

    disc = PatchDiscriminator2D(in_ch=3, ndf=64).to(device)
    opt_g = torch.optim.AdamW(plugin.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 0.5, betas=(0.5, 0.999), weight_decay=1e-4)
    ema = EMAHelper(plugin, decay=0.995)

    gan_start = min(args.gan_start, max(1, args.steps // 5))
    t0 = time.time()

    for step in range(1, args.steps + 1):
        lr_now = cosine_lr(step - 1, args.steps, warmup=min(200, max(5, args.steps // 12)), base_lr=args.lr, min_lr=1.5e-5)
        for pg in opt_g.param_groups:
            pg["lr"] = lr_now
        opt_g.zero_grad(set_to_none=True)
        gan_w = min(1.0, max(0.0, (step - gan_start) / max(1, gan_start))) if step > gan_start else 0.0

        if len(pools) > 1 and random.random() < 0.65:
            if new_vae == "minimax_h3":
                p_name, cache, bs = random.choice(pools[1:])
            else:
                p_name, cache, bs = pools[0] if (not spec.is_video) else pools[1]
        else:
            p_name, cache, bs = pools[-1] if (not spec.is_video) else pools[0]

        idx = torch.randint(0, cache[new_vae].shape[0], (bs,))
        if not spec.is_video:
            z_in = cache[new_vae][idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
            zw21 = cache["wan21"][idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
            t_phys = 1
        else:
            z_in = cache[new_vae][idx].to(device, dtype=torch.bfloat16)
            zw21 = cache["wan21"][idx].to(device, dtype=torch.bfloat16)
            t_phys = 33
        u_star = wan21_to_u(zw21)

        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            u_new = plugin.encode(backbone, z_in, t_phys=t_phys, align_ctx=ctx_to)
            z_from_star = plugin.decode(backbone, u_star, t_phys=t_phys, align_ctx=ctx_from)
            z_self = plugin.decode(backbone, u_new, t_phys=t_phys, align_ctx=ctx_from)

        l_ali = lat_loss_fn(u_new, u_star, u_ones, w_u) + 0.35 * haar_dwt_subband_loss(u_new, u_star)
        l_dec_a = lat_loss_fn(z_from_star, z_in, plugin.endpoint.z_std, ch_w, t_mask=t_mask) + 0.35 * haar_dwt_subband_loss(z_from_star, z_in, plugin.endpoint.z_std, t_mask=t_mask)
        l_dec_s = lat_loss_fn(z_self, z_in, plugin.endpoint.z_std, ch_w, t_mask=t_mask)

        h32 = zw21.shape[-2] // 4
        w32 = zw21.shape[-1] // 4

        if not spec.is_video:
            sz32 = 12 if (min(h32, w32) >= 12 and random.random() < 0.60) else 8
            y32 = random.randint(0, max(0, h32 - sz32))
            x32 = random.randint(0, max(0, w32 - sz32))
            zw_crop = _crop_lat(zw21[:1], 8, y32, x32, sz32)
            u_crop = _crop_lat(u_to_wan21(u_new[:1]), 8, y32, x32, sz32)
            with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                gt_rgb = dec_anchor.decode_raw(zw_crop)[:, :, 0].float().clamp(-1.0, 1.0)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u_rgb = dec_anchor.decode_grad(u_crop)[:, :, 0]
            l_perc_u, lp_u, d_val = _pixel_perceptual_gan_v3(u_rgb, gt_rgb, lpips_fn, disc, opt_d, gan_w)

            z_crop = _crop_lat(z_from_star[:1], spec.spatial_stride, y32, x32, sz32)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                z_rgb = dec_self.decode_grad(z_crop)[:, :, 0]
            l_perc_z, lp_z, _ = _pixel_perceptual_gan_v3(z_rgb, gt_rgb, lpips_fn, None, None, 0.0)
            l_perc = l_perc_u + 0.85 * l_perc_z
            lp_val = 0.5 * (lp_u + lp_z)
        else:
            if step % 3 == 2 and zw21.shape[2] >= 4:
                t_sl, sz32 = 4, 6
            elif step % 3 == 1 and zw21.shape[2] >= 2:
                t_sl, sz32 = 2, 8
            else:
                t_sl, sz32 = 1, 8
            y32 = random.randint(0, max(0, h32 - sz32))
            x32 = random.randint(0, max(0, w32 - sz32))
            zw_crop = _crop_lat(zw21[:1, :, :t_sl], 8, y32, x32, sz32)
            u_crop = _crop_lat(u_to_wan21(u_new[:1, :, :t_sl]), 8, y32, x32, sz32)
            with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                gt_vid = dec_anchor.decode_raw(zw_crop).float().clamp(-1.0, 1.0)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u_vid = dec_anchor.decode_grad(u_crop)
            t_m = min(u_vid.shape[2], gt_vid.shape[2])
            if t_m >= 9:
                f_idx = torch.tensor([0, t_m // 2, t_m - 1], device=device, dtype=torch.long)
            else:
                f_idx = torch.linspace(0, t_m - 1, min(3, t_m), device=device).long()
            ph, pw = u_vid.shape[-2], u_vid.shape[-1]
            p2d = u_vid[:, :, f_idx].permute(0, 2, 1, 3, 4).reshape(-1, 3, ph, pw)
            g2d = gt_vid[:, :, f_idx].permute(0, 2, 1, 3, 4).reshape(-1, 3, ph, pw)
            l_perc, lp_val, d_val = _pixel_perceptual_gan_v3(p2d, g2d, lpips_fn, disc, opt_d, gan_w)
            if t_m > 1:
                l_perc = l_perc + 0.45 * F.l1_loss(
                    u_vid[:, :, 1:t_m] - u_vid[:, :, : t_m - 1],
                    gt_vid[:, :, 1:t_m] - gt_vid[:, :, : t_m - 1],
                )
            if dec_self is not None and (step % 2 == 0):
                z_crop_0 = _crop_lat(z_from_star[:1, :, :1], spec.spatial_stride, y32, x32, sz32)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    z_rgb_0 = dec_self.decode_grad(z_crop_0)[:, :, 0]
                l_perc_z, lp_z, _ = _pixel_perceptual_gan_v3(z_rgb_0, gt_vid[:, :, 0], lpips_fn, None, None, 0.0)
                l_perc = l_perc + 0.75 * l_perc_z
                lp_val = 0.5 * (lp_val + lp_z)

        loss = 1.0 * l_ali + 1.0 * l_dec_a + 0.45 * l_dec_s + 0.90 * l_perc
        loss.backward()
        torch.nn.utils.clip_grad_norm_(plugin.parameters(), 2.0)
        opt_g.step()
        ema.update(plugin)

        if step == 1 or step % 100 == 0 or step == args.steps:
            ms_it = (time.time() - t0) * 1000.0 / step
            z_max = float(z_from_star.float().abs().max().item())
            print(
                f"[V3-Onboard:{new_vae} {step:4d}/{args.steps}] {p_name:8s} lr={lr_now:.2e} | "
                f"ali={l_ali.item():.3f} decA={l_dec_a.item():.3f} lp={lp_val:.3f} d={d_val:.2f} zmax={z_max:.1f} | {ms_it:.1f}ms/it",
                flush=True,
            )

    train_min = round((time.time() - t0) / 60.0, 2)
    ckpt = {"vae": new_vae, "config": cfg, "state": ema.state_dict(), "steps": args.steps, "train_min": train_min}
    torch.save(ckpt, out_dir / f"plugin_v3_{new_vae}_ema.pt")
    print(f"[V3-Onboard:{new_vae}] DONE in {train_min:.2f} min! Saved plugin_v3_{new_vae}_ema.pt", flush=True)


# ==============================================================================
# MODE 3: SINGLE-POINT VISUAL QUALITY GATE (QUANTITATIVE + TORTURE-TEST GALLERY)
# ==============================================================================
@torch.no_grad()
def run_eval_gate_v3(args: argparse.Namespace) -> None:
    from eval_phase3_apps_dh import (
        CURATED_DIR,
        load_curated_image,
        load_curated_video,
        save_annotated_strip,
        save_side_by_side_mp4,
    )
    from eval_phase3_full_matrix import parse_plugin_specs

    device = torch.device("npu:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    backbone, plugins, _ = load_v3_backbone_and_known(Path(args.pretrain_dir), device)
    for name, ckpt in parse_plugin_specs(args.plugins).items():
        plugins[name] = load_v3_onboarded_plugin(ckpt, backbone, device)
    print(f"[V3-Gate] Loaded {len(plugins)} VAEs: {sorted(plugins.keys())}", flush=True)

    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    summary: Dict = {
        "ood_1024_2d": {},
        "ood_hr_3d": {},
        "curated_1024_2d": {},
        "curated_480p_3d": {},
        "act_check": {},
        "scanline_check": {},
    }

    # ---- 1. Quantitative 1024x1024 OOD 2D Benchmark ----
    v2d = [v for v in ["flux1", "wan21", "wan22", "sdxl", "sd21", "dcae32"] if v in plugins]
    c2d = _load_p1_2d_v3(v2d, split="ood", load_pixels=True)
    if args.smoke_eval:
        c2d = {k: v[:1] for k, v in c2d.items()}
    gt2d = c2d["pixels"].float()

    u0 = wan21_to_u(c2d["wan21"][:1].unsqueeze(2).to(device, dtype=torch.bfloat16))
    bd_max, be_max = _check_v3_bounds(backbone, u0)
    summary["act_check"] = {"ood1024_b_dec_max": round(bd_max, 3), "ood1024_b_enc_max": round(be_max, 3)}
    print(f"  [V3-Gate] 1024^2 OOD Activation Check: b_dec_max={bd_max:.2f}, b_enc_max={be_max:.2f}", flush=True)

    pairs_2d = [
        ("flux1", "wan21"), ("flux1", "wan22"), ("flux1", "sdxl"), ("flux1", "sd21"),
        ("wan21", "flux1"), ("wan22", "flux1"), ("sdxl", "flux1"), ("dcae32", "flux1"),
        ("dcae32", "wan21"), ("wan21", "sdxl"), ("sdxl", "sd21"),
    ]
    pairs_2d = [(s, t) for s, t in pairs_2d if s in plugins and t in plugins]
    if args.smoke_eval:
        pairs_2d = [("flux1", "wan21"), ("flux1", "sdxl"), ("dcae32", "flux1")]

    for tgt in sorted(set(t for _, t in pairs_2d)):
        ad = load_3d_vae_decoder(tgt, device=device, dtype=torch.bfloat16) if tgt in ("wan21", "wan22") else load_vae_decoder_for_eval(tgt, device=device, dtype=torch.bfloat16)
        if tgt == "wan21" or args.smoke_eval:
            ora = decode_latents_batched(ad, c2d[tgt], batch_size=1)
        else:
            ora = get_or_cache_2d_oracle(tgt, c2d[tgt], device=device)
        for src, _ in [p for p in pairs_2d if p[1] == tgt]:
            preds = []
            for i in range(c2d[src].shape[0]):
                zs = c2d[src][i : i + 1].unsqueeze(2).to(device, dtype=torch.bfloat16)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    zt = plugins[tgt].decode(backbone, plugins[src].encode(backbone, zs, t_phys=1), t_phys=1)
                preds.append(zt[:, :, 0].float().cpu())
            rec = decode_latents_batched(ad, torch.cat(preds, dim=0), batch_size=1)
            m_ora = compute_image_metrics(rec, ora, lpips_fn, device, batch_size=2)
            m_gt = compute_image_metrics(rec, gt2d, lpips_fn, device, batch_size=2)
            summary["ood_1024_2d"][f"{src}->{tgt}"] = {"vs_oracle": m_ora, "vs_gt": m_gt}
            print(f"  [V3-Gate:2D-1024] {src:7s}->{tgt:7s} | Ora: {m_ora['psnr']:.2f} / SS {m_ora['ssim']:.4f} / LP {m_ora['lpips']:.4f}", flush=True)
        del ad, ora
        gc.collect()
        torch.npu.empty_cache()

    # ---- 2. Bright Curated 1024x1024 Torture Test (+ 5-Panel 1:1 320px Zoom Crops + Scanline Audit!) ----
    img_dir = out_dir / "gate_2d_1024"
    img_dir.mkdir(parents=True, exist_ok=True)
    torture_imgs = [
        ("p08_bengal_tiger", (340, 260)),
        ("p13_shinjuku_signs", (180, 180)),
        ("p14_bakery_menu", (300, 10)),
        ("p01_meadow_woman", (420, 340)),
    ]
    if args.smoke_eval:
        torture_imgs = torture_imgs[:1]

    ad_fl = load_vae_decoder_for_eval("flux1", device=device, dtype=torch.bfloat16) if "flux1" in plugins else None
    ad_dc = load_vae_decoder_for_eval("dcae32", device=device, dtype=torch.bfloat16) if "dcae32" in plugins else None
    ad_w21 = load_3d_vae_decoder("wan21", device=device, dtype=torch.bfloat16)
    ad_w22 = load_3d_vae_decoder("wan22", device=device, dtype=torch.bfloat16)
    ad_sx = load_vae_decoder_for_eval("sdxl", device=device, dtype=torch.bfloat16)

    for k, (zy, zx) in torture_imgs:
        fp = CURATED_DIR / "images" / f"{k}.jpg"
        if not fp.exists() or ad_fl is None:
            continue
        im = load_curated_image(fp, (1024, 1024))
        zf = ad_fl.encode_raw(im.unsqueeze(2).to(device, dtype=torch.bfloat16))
        zd = ad_dc.encode_raw(im.unsqueeze(2).to(device, dtype=torch.bfloat16))
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            u_fl = plugins["flux1"].encode(backbone, zf, t_phys=1)
            zw21_from_fl = plugins["wan21"].decode(backbone, u_fl, t_phys=1)
            zw22_from_fl = plugins["wan22"].decode(backbone, u_fl, t_phys=1)
            zsx_from_fl = plugins["sdxl"].decode(backbone, u_fl, t_phys=1)
            zf_from_dc = plugins["flux1"].decode(backbone, plugins["dcae32"].encode(backbone, zd, t_phys=1), t_phys=1)
        r_fw1 = ad_w21.decode_raw(zw21_from_fl)[:, :, 0].float().clamp(-1.0, 1.0).cpu()
        r_fw2 = ad_w22.decode_raw(zw22_from_fl)[:, :, 0].float().clamp(-1.0, 1.0).cpu()
        r_fs = ad_sx.decode_raw(zsx_from_fl)[:, :, 0].float().clamp(-1.0, 1.0).cpu()
        r_df = ad_fl.decode_raw(zf_from_dc)[:, :, 0].float().clamp(-1.0, 1.0).cpu()

        dy_fs = float((r_fs[:, :, 1:, :] - r_fs[:, :, :-1, :]).abs().mean().item())
        dx_fs = float((r_fs[:, :, :, 1:] - r_fs[:, :, :, :-1]).abs().mean().item())
        summary["scanline_check"][k] = {"sdxl_rgb_dy": round(dy_fs, 4), "sdxl_rgb_dx": round(dx_fs, 4), "dy_over_dx": round(dy_fs / (dx_fs + 1e-6), 2)}

        m_fw1 = compute_image_metrics(r_fw1, im, lpips_fn, device, batch_size=1)
        m_fw2 = compute_image_metrics(r_fw2, im, lpips_fn, device, batch_size=1)
        m_fs = compute_image_metrics(r_fs, im, lpips_fn, device, batch_size=1)
        m_df = compute_image_metrics(r_df, im, lpips_fn, device, batch_size=1)
        summary["curated_1024_2d"][k] = {"flux->wan21": m_fw1, "flux->wan22": m_fw2, "flux->sdxl": m_fs, "dcae32->flux": m_df}
        print(
            f"  [V3-Torture-2D {k}] FLUX->Wan21={m_fw1} | FLUX->Wan22={m_fw2} | FLUX->SDXL={m_fs} (dy/dx={summary['scanline_check'][k]['dy_over_dx']:.2f}x) | DCAE32->FLUX={m_df}",
            flush=True,
        )

        save_annotated_strip(
            [
                ("Ground Truth 1024^2", im[0]),
                (f"V3 FLUX->Wan2.1 ({m_fw1['psnr']:.2f}dB/LP {m_fw1['lpips']:.3f})", r_fw1[0]),
                (f"V3 FLUX->Wan2.2 ({m_fw2['psnr']:.2f}dB/LP {m_fw2['lpips']:.3f})", r_fw2[0]),
                (f"V3 FLUX->SDXL ({m_fs['psnr']:.2f}dB/LP {m_fs['lpips']:.3f})", r_fs[0]),
                (f"V3 DC-AE32->FLUX ({m_df['psnr']:.2f}dB/LP {m_df['lpips']:.3f})", r_df[0]),
            ],
            img_dir / f"v2_1024_{k}_full.jpg",
            banner=f"UniLatent-V3 (Fixed Native-8x Wan2.1 Anchor + Flat Backbone + Haar DWT) 1024^2 | {k}",
            panel_w=460,
        )
        zs_sz = 320
        save_annotated_strip(
            [
                ("GT 1:1 Zoom (320px)", im[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
                (f"V3 FLUX->Wan2.1 ({m_fw1['psnr']:.1f}dB)", r_fw1[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
                (f"V3 FLUX->Wan2.2 ({m_fw2['psnr']:.1f}dB)", r_fw2[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
                (f"V3 FLUX->SDXL ({m_fs['psnr']:.1f}dB)", r_fs[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
                (f"V3 DC-AE32->FLUX ({m_df['psnr']:.1f}dB)", r_df[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
            ],
            img_dir / f"v2_1024_{k}_zoom1to1.jpg",
            banner=f"UniLatent-V3 1:1 Pixel-Zoom Inspection (Fixed Native-8x Zero Scanlines/Color-Drift) | {k}",
            panel_w=380,
        )

    del ad_fl, ad_dc, ad_w21, ad_w22, ad_sx
    gc.collect()
    torch.npu.empty_cache()

    # ---- 3. Quantitative 480x832x33f OOD-HR 3D Video Benchmark ----
    v3d = [v for v in ["wan21", "wan22", "cogvideox", "hunyuan", "minimax_h3"] if v in plugins]
    c3d = load_video_cache(v3d, split="ood_hr", load_pixels=True)
    if args.smoke_eval:
        c3d = {k: v[:1] for k, v in c3d.items()}
    gt3d = c3d["pixels"].float()
    pairs_3d = [
        ("wan22", "wan21"), ("cogvideox", "wan21"), ("hunyuan", "wan21"), ("minimax_h3", "wan21"),
        ("wan21", "wan22"), ("hunyuan", "wan22"), ("minimax_h3", "wan22"),
        ("minimax_h3", "hunyuan"), ("wan21", "hunyuan"), ("wan21", "cogvideox"),
    ]
    pairs_3d = [(s, t) for s, t in pairs_3d if s in plugins and t in plugins]
    if args.smoke_eval:
        pairs_3d = [("hunyuan", "wan21"), ("minimax_h3", "wan21")]

    for tgt in sorted(set(t for _, t in pairs_3d)):
        ora = get_or_cache_video_oracle(tgt, "ood_hr", c3d[tgt], t_phys=33, device=device) if not args.smoke_eval else None
        ad = load_3d_vae_decoder(tgt, device=device, dtype=torch.bfloat16)
        if ora is None:
            ora = decode_video_latents_bs1(ad, c3d[tgt].float(), t_phys=33)
        ctx_t = get_temporal_align_ctx(tgt, "from_canon", 33, device)
        for src, _ in [p for p in pairs_3d if p[1] == tgt]:
            ctx_s = get_temporal_align_ctx(src, "to_canon", 33, device)
            preds = []
            for i in range(c3d[src].shape[0]):
                zs = c3d[src][i : i + 1].to(device, dtype=torch.bfloat16)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    u = plugins[src].encode(backbone, zs, t_phys=33, align_ctx=ctx_s)
                    zt = plugins[tgt].decode(backbone, u, t_phys=33, align_ctx=ctx_t)
                preds.append(zt.float().cpu())
            rec = decode_video_latents_bs1(ad, torch.cat(preds, dim=0), t_phys=33)
            m_ora = compute_video_metrics(rec, ora, lpips_fn)
            m_gt = compute_video_metrics(rec, gt3d, lpips_fn)
            summary["ood_hr_3d"][f"{src}->{tgt}"] = {"vs_oracle": m_ora, "vs_gt": m_gt}
            print(f"  [V3-Gate:3D-480p] {src:10s}->{tgt:10s} | Ora: {m_ora['psnr']:.2f} / SS {m_ora['ssim']:.4f} / tP {m_ora['tpsnr']:.2f} / LP {m_ora['lpips']:.4f}", flush=True)
        del ad, ora
        gc.collect()
        torch.npu.empty_cache()

    if not args.smoke_eval:
        # ---- 4. Bright Curated 480x832x33f Video Torture Test + Side-by-Side MP4s ----
        vid_dir = out_dir / "gate_3d_480p"
        vid_dir.mkdir(parents=True, exist_ok=True)
        cur_keys = ["v01_girl_eggs", "v05_alpine_train", "v03_florence_tower"]
        vids = {k: load_curated_video(CURATED_DIR / "videos" / f"{k}.mp4", 33, (480, 832)) for k in cur_keys if (CURATED_DIR / "videos" / f"{k}.mp4").exists()}
        vid_routes = [
            ("hunyuan", "wan21", "Unseen Hunyuan -> Fixed Anchor Wan 2.1"),
            ("minimax_h3", "wan21", "Unseen 2.6B H3 (8x Flow) -> Fixed Anchor Wan 2.1"),
            ("minimax_h3", "hunyuan", "UNSEEN-to-UNSEEN: H3 -> Hunyuan"),
            ("wan22", "wan21", "Known Wan 2.2 (ICNR 16x->8x) -> Fixed Anchor Wan 2.1"),
            ("cogvideox", "wan21", "Known CogVideoX -> Fixed Anchor Wan 2.1"),
            ("minimax_h3", "wan22", "Unseen 2.6B H3 (8x Flow) -> Wan 2.2"),
        ]
        vid_routes = [(s, t, d) for s, t, d in vid_routes if s in plugins and t in plugins]
        v_need = sorted(set([s for s, _, _ in vid_routes] + [t for _, t, _ in vid_routes]))
        z_cur = {v: {} for v in v_need}
        ora_cur = {}
        for v in v_need:
            ad = load_3d_vae_decoder(v, device=device, dtype=torch.bfloat16)
            for k, clip in vids.items():
                x_in = torch.cat([clip, clip[:, :, -1:].repeat(1, 1, 16, 1, 1)], dim=2) if v == "minimax_h3" else clip
                z_cur[v][k] = ad.encode_raw(x_in.to(device, dtype=torch.bfloat16)).half().cpu()
            if v in set(t for _, t, _ in vid_routes):
                ora_cur[v] = {k: decode_video_latents_bs1(ad, z_cur[v][k].float(), 33) for k in vids}
            del ad
            gc.collect()
            torch.npu.empty_cache()

        for tgt in sorted(set(t for _, t, _ in vid_routes)):
            ad_t = load_3d_vae_decoder(tgt, device=device, dtype=torch.bfloat16)
            ctx_t = get_temporal_align_ctx(tgt, "from_canon", 33, device)
            for src, _, desc in [r for r in vid_routes if r[1] == tgt]:
                ctx_s = get_temporal_align_ctx(src, "to_canon", 33, device)
                ms = []
                for ci, k in enumerate(vids.keys()):
                    zs = z_cur[src][k].to(device, dtype=torch.bfloat16)
                    with torch.amp.autocast("npu", dtype=torch.bfloat16):
                        zt = plugins[tgt].decode(backbone, plugins[src].encode(backbone, zs, t_phys=33, align_ctx=ctx_s), t_phys=33, align_ctx=ctx_t)
                    rec = decode_video_latents_bs1(ad_t, zt.float().cpu(), 33)
                    m = compute_video_metrics(rec, ora_cur[tgt][k], lpips_fn)
                    ms.append(m)
                    save_annotated_strip(
                        [
                            ("Ground Truth 480p", vids[k][0, :, 16]),
                            (f"UniLatent-V3 ({m['psnr']:.2f}dB / SS {m['ssim']:.3f} / LP {m['lpips']:.3f})", rec[0, :, 16]),
                            (f"{tgt} Oracle", ora_cur[tgt][k][0, :, 16]),
                        ],
                        vid_dir / f"v2_{src}_to_{tgt}_{k}_f16.jpg",
                        banner=f"UniLatent-V3 Fixed-8x Gate: {desc} | {k}",
                        panel_w=560,
                    )
                    if ci < 2:
                        save_side_by_side_mp4(
                            [("Ground Truth", vids[k]), (f"UniLatent-V3 ({m['psnr']:.1f}dB)", rec), (f"{tgt} Oracle", ora_cur[tgt][k])],
                            vid_dir / f"v2_{src}_to_{tgt}_{k}.mp4",
                            banner=f"UniLatent-V3: {desc} | {k}",
                        )
                summary["curated_480p_3d"][f"{src}->{tgt}"] = {
                    "mean_psnr": round(float(np.mean([x["psnr"] for x in ms])), 2),
                    "mean_ssim": round(float(np.mean([x["ssim"] for x in ms])), 4),
                    "mean_tpsnr": round(float(np.mean([x["tpsnr"] for x in ms])), 2),
                    "mean_lpips": round(float(np.mean([x["lpips"] for x in ms])), 4),
                }
                print(f"  [V3-Curated-3D] {src}->{tgt}: {summary['curated_480p_3d'][f'{src}->{tgt}']}", flush=True)
            del ad_t
            gc.collect()
            torch.npu.empty_cache()

    out_j = out_dir / "v2_quality_gate_summary.json"
    tmp = out_j.with_suffix(".json.partial")
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.rename(out_j)
    print(f"[V3-Gate] ALL DONE! Saved {out_j}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["pretrain_v3", "onboard_v3", "eval_gate_v3"])
    ap.add_argument("--pretrain-dir", default="runs/v3_backbone_4500")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--new-vae", default="flux1")
    ap.add_argument("--plugins", nargs="*", default=[])
    ap.add_argument("--steps", type=int, default=4500)
    ap.add_argument("--lr", type=float, default=2.2e-4)
    ap.add_argument("--gan-start", type=int, default=800)
    ap.add_argument("--base-dim", type=int, default=208)
    ap.add_argument("--ctx-dim", type=int, default=320)
    ap.add_argument("--stem-dim", type=int, default=144)
    ap.add_argument("--v8-2d-shards", type=int, default=8)
    ap.add_argument("--v8-vid-shards", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=1500)
    ap.add_argument("--assert-act-bound", type=float, default=0.0)
    ap.add_argument("--smoke-eval", action="store_true")
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    if args.mode == "pretrain_v3":
        run_pretrain_v3(args)
    elif args.mode == "onboard_v3":
        run_onboard_v3(args)
    else:
        run_eval_gate_v3(args)


if __name__ == "__main__":
    main()
