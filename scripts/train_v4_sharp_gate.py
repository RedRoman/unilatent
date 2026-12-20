"""
UniLatent-V4 High-Bandwidth Sharp & Zero-Ghosting Visual Quality Gate:
  --mode pretrain_v4    : Two-stage (S1 fast latent+FFT+DWT+16ch-restorative -> S2 exact full-33f/2D
                          DISTS + MultiScaleLaplacian + VisionAidedProjectedD_V9 + LogRatioMultiGridFFT)
                          pretraining of SharedInvariantBackboneV4 on Known 6 VAEs ONLY (ZERO unseen leakage!).
  --mode onboard_v4     : Freeze SharedInvariantBackboneV4 -> strictly ZERO-PAIR Pure-IO training against
                          fixed native-8x Wan 2.1 anchor ONLY! Works for BOTH:
                            - Unseen VAEs: flux1, hunyuan, minimax_h3 (13,688 clean H3/Wan clips!)
                            - Known VAE frozen-backbone Stage-2 polish: sdxl, wan22, dcae32, sd21, cogvideox
                          Uses exact fp64 2-Phase Ridge Core (<3s) -> S1 fast latent -> S2 exact full-33f
                          DISTS + VisionAidedProjectedD_V9 + MultiScaleLaplacian + LogRatioMultiGridFFT!
  --mode eval_gate_v4   : Quantitative 1024^2 OOD + 4 curated 1024^2 torture tests (5-panel 1:1 zooms +
                          SDXL dy/dx + 4/8/16px FFT grid peak audit) + 480p OOD-HR + 6 bright curated
                          480p motion videos (proper gt49 for H3!) & 12 side-by-side MP4s.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Ensure 100% offline cached ImageNet VGG-16 weights on 30837!
os.environ.setdefault("TORCH_HOME", "/cache/zihaohe/torch_home_iqa_r4")

import lpips
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[1]
CL_ROOT = Path("/cache/zihaohe/cross_latent_icml27")
for p_ins in [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(CL_ROOT / "src")]:
    if p_ins not in sys.path:
        sys.path.insert(0, p_ins)

from cross_latent.losses_v7 import MultiScaleLaplacianLoss
from cross_latent.losses_v9 import (
    DISTSStyleLossV9,
    VisionAidedProjectedD_V9,
    compute_vision_r1_penalty,
    log_ratio_multigrid_fft_loss,
)
from unilatent.data_3d import (
    UL_ROOT,
    VAE_SPECS_3D,
    FastLatentLoss3D,
    compute_video_metrics,
    decode_video_latents_bs1,
    get_or_cache_2d_oracle,
    get_or_cache_video_oracle,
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
from unilatent.model_v3_wan21_8x import (
    CANONICAL_CH_V3,
    haar_dwt_subband_loss,
    u_to_wan21,
    wan21_to_u,
)
from unilatent.model_v4_sharp import (
    CANONICAL_CH_V4,
    SharedInvariantBackboneV4,
    VAEPluginV4,
    get_v4_temporal_align_ctx,
)
from run_phase2_unified import (
    EMAHelper,
    KNOWN_3D_VAES,
    KNOWN_ALL_VAES,
    cosine_lr,
    set_seed,
)
from train_v2_quality_gate import _crop_lat
from train_v3_quality_gate import WAN21_2D_CACHE, KNOWN_2D_V3, _load_p1_2d_v3, _load_v4_vid_v3


# ==============================================================================
# 1. FULL CLEAN MULTI-CORPUS DATA LOADERS (14K CRISP 2D + 13.7K CLEAN 3D CLIPS!)
# ==============================================================================
def _load_v8_2d_v4(vaes: List[str], prefix: str = "tr512", n_shards: int = 8) -> Dict[str, torch.Tensor]:
    ddir = CL_ROOT / "data_cache_v8" / "2d"
    out: Dict[str, torch.Tensor] = {}
    for v in vaes:
        base = WAN21_2D_CACHE if v == "wan21" else ddir
        parts = []
        for s in range(n_shards):
            t = torch.load(base / f"{prefix}_{v}_s{s:02d}.pt", map_location="cpu", weights_only=True)
            if t.ndim == 5:
                t = t[:, :, 0]
            parts.append(t)
        out[v] = torch.cat(parts, dim=0).contiguous()
    return out


def _load_v8_vid_v4(vaes: List[str], prefix: str = "tr384", n_shards: int = 8) -> Dict[str, torch.Tensor]:
    ddir = CL_ROOT / "data_cache_v8" / "vid"
    out: Dict[str, torch.Tensor] = {}
    for v in vaes:
        parts = []
        for s in range(n_shards):
            t = torch.load(ddir / f"{prefix}_{v}_s{s:02d}.pt", map_location="cpu", weights_only=True)
            parts.append(t)
        out[v] = torch.cat(parts, dim=0).contiguous()
    return out


def _load_v5_h3_vid_v4(res_tag: str = "v5_384", n_shards: int = 8) -> Dict[str, torch.Tensor]:
    """Load the 10,464 clean multi-scale H3 <-> Wan 2.1 clips from data_cache_v5_vid (7,848 256^2 + 2,616 384x640)!"""
    ddir = CL_ROOT / "data_cache_v5_vid"
    h3_parts, w_parts = [], []
    for s in range(n_shards):
        h3_parts.append(torch.load(ddir / f"{res_tag}_h3_s{s}.pt", map_location="cpu", weights_only=True))
        w_parts.append(torch.load(ddir / f"{res_tag}_wan21_rt_s{s}.pt", map_location="cpu", weights_only=True))
    return {
        "minimax_h3": torch.cat(h3_parts, dim=0).contiguous(),
        "wan21": torch.cat(w_parts, dim=0).contiguous(),
    }


def _compute_2phase_stats(
    t2d: Optional[torch.Tensor],
    t3d: Optional[torch.Tensor],
    max_n: int = 1024,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute separate (mean_t0, std_t0) and (mean_mov, std_mov) per channel across arbitrary spatial sizes."""
    t0_flat = []
    if t2d is not None:
        x = t2d[:max_n].float()
        if x.ndim == 5:
            x = x[:, :, 0]
        t0_flat.append(x.permute(0, 2, 3, 1).reshape(-1, x.shape[1]))
    if t3d is not None:
        x3 = t3d[: min(max_n, t3d.shape[0]), :, 0].float()
        t0_flat.append(x3.permute(0, 2, 3, 1).reshape(-1, x3.shape[1]))
    x0 = torch.cat(t0_flat, dim=0)
    m0 = x0.mean(dim=0)
    s0 = x0.std(dim=0).clamp_min(1e-4)

    if t3d is not None and t3d.shape[2] > 1:
        xm = t3d[: min(max_n, t3d.shape[0]), :, 1:].float()
        mm = xm.mean(dim=(0, 2, 3, 4))
        sm = xm.std(dim=(0, 2, 3, 4)).clamp_min(1e-4)
    else:
        mm, sm = m0.clone(), s0.clone()
    return m0, s0, mm, sm


def _lat_dwt_loss_v4(
    lat_loss_fn: FastLatentLoss3D,
    pred: torch.Tensor,
    target: torch.Tensor,
    std_t: torch.Tensor,
    ch_weight: Optional[torch.Tensor] = None,
    t_mask: Optional[torch.Tensor] = None,
    w_dwt: float = 0.35,
) -> torch.Tensor:
    """2-Phase std-aware Latent (Charb+FFT+Grad+tGrad) + 2D Haar DWT subband loss (supports [1,C,T,1,1] std!)."""
    s = std_t.to(device=pred.device, dtype=torch.float32)
    if pred.ndim == 4:
        pred = pred.unsqueeze(2)
    if target.ndim == 4:
        target = target.unsqueeze(2)
    pn = pred.float() / s
    tn = target.float() / s
    ones = torch.ones(1, pn.shape[1], 1, 1, 1, device=pn.device, dtype=torch.float32)
    l_main = lat_loss_fn(pn, tn, ones, ch_weight, t_mask=t_mask)
    if w_dwt > 0.0:
        l_main = l_main + w_dwt * haar_dwt_subband_loss(pn, tn, z_std=None, t_mask=t_mask)
    return l_main


# ==============================================================================
# 2. V9-GRADE PERCEPTUAL + ANTI-GRID + VISION-AIDED VGG-16 DISCRIMINATOR ENGINE
# ==============================================================================
def _v4_perceptual_vision_gan_loss(
    pred_rgb: torch.Tensor,        # [N, 3, H, W] in [-1, 1] (with grad)
    gt_rgb: torch.Tensor,          # [N, 3, H, W] in [-1, 1] (detached)
    lpips_fn: lpips.LPIPS,
    dists_fn: DISTSStyleLossV9,
    lap_fn: MultiScaleLaplacianLoss,
    disc: Optional[VisionAidedProjectedD_V9],
    opt_d: Optional[torch.optim.Optimizer],
    step: int,
    gan_weight: float,
    w_grid: float = 0.85,
) -> Tuple[torch.Tensor, float, float, float]:
    """
    Sharpness-maximizing, anti-grid, anti-blur perceptual objective:
      Charbonnier + MultiScaleLaplacian + DISTS (8x8 micro-texture variance!) +
      Alex-LPIPS + LogRatioMultiGridFFT(2,4,8,16) + VisionAidedProjectedD_V9 (VGG-16 + RGB-Micro + Lazy R1)!
    """
    p = pred_rgb.float().clamp(-1.3, 1.3)
    g = gt_rgb.detach().float().clamp(-1.0, 1.0)
    p11 = p.clamp(-1.0, 1.0)

    l_ch = torch.sqrt((p - g) ** 2 + 1e-4).mean()
    l_lap = lap_fn(p.clamp(-1.2, 1.2), g)
    l_dists = dists_fn(p.clamp(-1.2, 1.2), g)
    l_grid = log_ratio_multigrid_fft_loss(p.clamp(-1.2, 1.2), g, strides=(2, 4, 8, 16))
    with torch.amp.autocast("npu", dtype=torch.bfloat16):
        l_lp = lpips_fn(p11, g).mean().float()

    total = 0.90 * l_ch + 0.65 * l_lap + 1.25 * l_dists + 0.55 * l_lp + w_grid * l_grid
    d_val = 0.0

    if disc is not None and opt_d is not None:
        disc.train()
        disc.set_heads_trainable(True)
        opt_d.zero_grad(set_to_none=True)
        ro, _ = disc(g, apply_jitter=True)
        fo, _ = disc(p11.detach(), apply_jitter=True)
        d_loss = sum(F.softplus(-r).mean() + F.softplus(f).mean() for r, f in zip(ro, fo)) / float(len(ro))
        if step % 16 == 0:
            d_loss = d_loss + 1.5 * compute_vision_r1_penalty(disc, g[: min(3, g.shape[0])])
        d_loss.backward()
        torch.nn.utils.clip_grad_norm_(disc.trainable_parameters(), 2.0)
        opt_d.step()
        d_val = float(d_loss.item())

        if gan_weight > 0.0:
            disc.eval()
            disc.set_heads_trainable(False)
            fo_g, ff_g = disc(p11, apply_jitter=False)
            with torch.no_grad():
                _, rf_g = disc(g, apply_jitter=False)
            l_adv = sum(F.softplus(-f).mean() for f in fo_g) / float(len(fo_g))
            l_fm = sum(F.l1_loss(a, b) for a, b in zip(ff_g, rf_g)) / float(len(ff_g))
            total = total + gan_weight * (0.06 * l_adv + 0.25 * l_fm)
            disc.set_heads_trainable(True)

    return total, float(l_lp.item()), float(l_dists.item()), d_val


def _fft_grid_peaks_2d(rgb_chw: torch.Tensor, periods=(4, 8, 16)) -> Dict[str, float]:
    """Measure exact periodic FFT grid peak ratios (4px, 8px, 16px) on a [-1, 1] [3, H, W] image."""
    arr = rgb_chw.float().mean(dim=0).cpu().numpy()
    h, w = arr.shape
    mag = np.abs(np.fft.fft2(arr))
    med = float(np.median(mag)) + 1e-8
    out = {}
    for p in periods:
        ky, kx = h // p, w // p
        pk = max(float(mag[ky, 0]), float(mag[0, kx]), float(mag[ky, kx]))
        out[f"grid_{p}px_x"] = round(pk / med, 2)
    return out


# ==============================================================================
# 3. CHECKPOINT HELPERS & ACTIVATION STABILITY AUDIT
# ==============================================================================
def load_v4_backbone_and_known(pretrain_dir: Path, device: torch.device):
    bb_ck = torch.load(pretrain_dir / "backbone_v4_ema.pt", map_location="cpu", weights_only=False)
    pl_ck = torch.load(pretrain_dir / "plugins_v4_ema.pt", map_location="cpu", weights_only=False)
    cfg = bb_ck["config"]
    backbone = SharedInvariantBackboneV4(
        base_dim=cfg["base_dim"], ctx_dim=cfg["ctx_dim"], sub_dim=cfg["sub_dim"],
        canonical_ch=cfg["canonical_ch"], n_pre=cfg["n_pre"], n_ctx=cfg["n_ctx"],
        n_post=cfg["n_post"], n_attn=cfg["n_attn"],
    ).to(device)
    backbone.load_state_dict(bb_ck["state"])
    backbone.eval().requires_grad_(False)

    plugins = nn.ModuleDict({
        v: VAEPluginV4(VAE_SPECS_3D[v], backbone, stem_dim=cfg["stem_dim"], k_t=cfg["k_t"]).to(device)
        for v in pl_ck["vaes"]
    })
    plugins.load_state_dict(pl_ck["state"])
    plugins.eval().requires_grad_(False)
    return backbone, {v: plugins[v] for v in pl_ck["vaes"]}, cfg


def load_v4_plugin(ckpt_path: Path, backbone: SharedInvariantBackboneV4, device: torch.device) -> VAEPluginV4:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    pl = VAEPluginV4(VAE_SPECS_3D[ck["vae"]], backbone, stem_dim=ck["config"]["stem_dim"], k_t=ck["config"]["k_t"]).to(device)
    pl.load_state_dict(ck["state"])
    pl.eval().requires_grad_(False)
    return pl


@torch.no_grad()
def _check_v4_bounds(backbone: SharedInvariantBackboneV4, u_sample: torch.Tensor) -> Tuple[float, float]:
    with torch.amp.autocast("npu", dtype=torch.bfloat16):
        h_dec = backbone.decode_from_invariant(u_sample[:1])
        u_rt = backbone.encode_to_invariant(h_dec)
    return float(h_dec.float().abs().max().item()), float(u_rt.float().abs().max().item())


def _split_ridge_params(module: nn.Module, base_lr: float, ridge_mult: float = 0.12) -> List[dict]:
    ridge_p, other_p = [], []
    for n, p in module.named_parameters():
        if not p.requires_grad:
            continue
        if "ridge_" in n:
            ridge_p.append(p)
        else:
            other_p.append(p)
    groups = [{"params": other_p, "lr": base_lr, "weight_decay": 1e-4}]
    if ridge_p:
        groups.append({"params": ridge_p, "lr": base_lr * ridge_mult, "weight_decay": 0.0})
    return groups


# ==============================================================================
# 4. MODE 1: PRETRAIN UniLatent-V4 (2-STAGE: S1 FAST LATENT -> S2 FULL-CLIP VISION-D)
# ==============================================================================
def run_pretrain_v4(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("npu:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        "arch": "v4_fixed_wan21_8x_ridge_deform_dists_visiond",
        "base_dim": args.base_dim,
        "ctx_dim": args.ctx_dim,
        "sub_dim": args.sub_dim,
        "canonical_ch": CANONICAL_CH_V4,
        "stem_dim": args.stem_dim,
        "k_t": 5,
        "n_pre": 3,
        "n_ctx": 2,
        "n_post": 3,
        "n_attn": 2,
    }
    backbone = SharedInvariantBackboneV4(
        base_dim=cfg["base_dim"], ctx_dim=cfg["ctx_dim"], sub_dim=cfg["sub_dim"],
        canonical_ch=cfg["canonical_ch"], n_pre=cfg["n_pre"], n_ctx=cfg["n_ctx"],
        n_post=cfg["n_post"], n_attn=cfg["n_attn"],
    ).to(device)
    plugins = nn.ModuleDict({
        v: VAEPluginV4(VAE_SPECS_3D[v], backbone, stem_dim=cfg["stem_dim"], k_t=cfg["k_t"]).to(device)
        for v in KNOWN_ALL_VAES
    })

    bb_m = round(sum(p.numel() for p in backbone.parameters()) / 1e6, 2)
    print(f"[UniLatent-V4 Pretrain] Backbone={bb_m}M | Plugins={ {v: plugins[v].param_breakdown()['total_m'] for v in KNOWN_ALL_VAES} }", flush=True)

    print("[UniLatent-V4] Loading 14,048 crisp 2D photos + 4,224 Known-6 3D clips (ZERO unseen leakage!)...", flush=True)
    c_2d_512 = _load_v8_2d_v4(KNOWN_2D_V3, prefix="tr512", n_shards=args.v8_2d_shards)
    c_2d_480 = _load_v8_2d_v4(KNOWN_2D_V3, prefix="tr480x832", n_shards=args.v8_2d_shards)
    c_2d_p1 = _load_p1_2d_v3(KNOWN_2D_V3, split="train", load_pixels=False)

    c_3d_p1 = load_video_cache(KNOWN_3D_VAES, split="train", load_pixels=False)
    c_3d_v4_hr = _load_v4_vid_v3("hr384x640", ["wan21", "wan22"])
    c_3d_v4_256 = _load_v4_vid_v3("native256", ["wan21", "wan22"])
    c_3d_v8_hr = _load_v8_vid_v4(["wan21", "wan22"], prefix="tr384", n_shards=args.v8_vid_shards)
    c_3d_v8_256 = _load_v8_vid_v4(["wan21", "wan22"], prefix="tr256", n_shards=args.v8_vid_shards)

    # Precompute exact empirical-support temporal contexts for EVERY 3D VAE!
    ctx_to_map = {v: get_v4_temporal_align_ctx(v, "to_canon", 33, device, k_t=cfg["k_t"]) for v in KNOWN_ALL_VAES}
    ctx_fr_map = {v: get_v4_temporal_align_ctx(v, "from_canon", 33, device, k_t=cfg["k_t"]) for v in KNOWN_ALL_VAES}

    # Calibrate 2-Phase stats AND fit exact closed-form fp64 2-Phase Analytic Ridge Cores (<3s each!)
    print("[UniLatent-V4] Fitting 2-Phase closed-form fp64 Analytic Ridge Cores for all Known VAEs...", flush=True)
    for v in KNOWN_ALL_VAES:
        t2d = c_2d_512[v] if v in KNOWN_2D_V3 else None
        t3d = c_3d_p1[v] if v in KNOWN_3D_VAES else None
        m0, s0, mm, sm = _compute_2phase_stats(t2d, t3d)
        plugins[v].set_stats(m0.to(device), s0.to(device), mm.to(device), sm.to(device))
        r2 = plugins[v].fit_analytic_ridge_cores(
            z_vae_2d=t2d, z_wan21_2d=(c_2d_512["wan21"] if t2d is not None else None),
            z_vae_3d=t3d, z_wan21_3d=(c_3d_p1["wan21"] if t3d is not None else None),
            ctx_to=ctx_to_map[v], ctx_from=ctx_fr_map[v],
            max_2d=16 if args.smoke else 320, max_3d=8 if args.smoke else 96,
        )
        print(f"  [Ridge Init {v:10s}] {r2}", flush=True)

    ch_weights = {v: load_channel_weights_3d(v, device) for v in KNOWN_ALL_VAES}
    w_u = load_channel_weights_3d("wan21", device)
    u_ones = torch.ones(1, CANONICAL_CH_V4, 1, 1, 1, device=device)
    lat_loss_fn = FastLatentLoss3D(w_charb=1.0, w_fft=0.45, w_grad=0.30, w_tgrad=0.45)

    # Deferred loading of S2 perceptual/decoder models so S1 runs fast & light!
    s1_steps = args.s1_steps
    s2_steps = args.s2_steps
    tot_steps = s1_steps + s2_steps

    all_mod = nn.ModuleList([backbone, plugins])
    opt_g = torch.optim.AdamW(_split_ridge_params(all_mod, args.lr, ridge_mult=0.12), betas=(0.9, 0.98))
    ema_bb = EMAHelper(backbone, decay=0.996)
    ema_pl = EMAHelper(plugins, decay=0.996)

    dec_map = None
    lpips_fn = dists_fn = lap_fn = disc = opt_d = None
    non_anchor_2d = ["wan22", "sdxl", "sd21", "dcae32"]
    t0 = time.time()
    idx_f_full = torch.tensor([0, 4, 8, 12, 16, 20, 24, 28, 32], device=device, dtype=torch.long)

    for step in range(1, tot_steps + 1):
        in_s2 = step > s1_steps
        if step == s1_steps + 1 and s2_steps > 0:
            # Save S1 checkpoint before starting S2 perceptual sharpening!
            torch.save({"config": cfg, "state": ema_bb.state_dict(), "step": s1_steps}, out_dir / "backbone_v4_s1_ema.pt")
            torch.save({"vaes": KNOWN_ALL_VAES, "state": ema_pl.state_dict(), "step": s1_steps}, out_dir / "plugins_v4_s1_ema.pt")
            print(f"\n[V4-Pretrain] Entering Stage 2 ({s2_steps} steps): loading real decoders + DISTS + VisionAidedProjectedD_V9...", flush=True)
            lpips_fn = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
            dists_fn = DISTSStyleLossV9(w_tex=1.0, w_struct=1.0, w_feat=0.35).to(device)
            lap_fn = MultiScaleLaplacianLoss(w_energy=0.45).to(device)
            disc = VisionAidedProjectedD_V9().to(device)
            opt_d = torch.optim.Adam(disc.trainable_parameters(), lr=6.0e-5, betas=(0.0, 0.99))
            dec_map = {
                "wan21": load_3d_vae_decoder("wan21", device=device, dtype=torch.bfloat16),
                "wan22": load_3d_vae_decoder("wan22", device=device, dtype=torch.bfloat16),
                "sd21": load_vae_decoder_for_eval("sd21", device=device, dtype=torch.bfloat16),
                "sdxl": load_vae_decoder_for_eval("sdxl", device=device, dtype=torch.bfloat16),
                "dcae32": load_vae_decoder_for_eval("dcae32", device=device, dtype=torch.bfloat16),
            }
            for ad in dec_map.values():
                if getattr(ad.model, "_supports_gradient_checkpointing", False):
                    ad.model.enable_gradient_checkpointing()

        # Separate cosine schedules for S1 & S2
        if not in_s2:
            lr_now = cosine_lr(step - 1, max(1, s1_steps), warmup=min(250, max(2, s1_steps // 15)), base_lr=args.lr, min_lr=args.lr * 0.15)
        else:
            st2 = step - s1_steps - 1
            lr_now = cosine_lr(st2, max(1, s2_steps), warmup=min(100, max(2, s2_steps // 12)), base_lr=args.lr * 0.45, min_lr=1.5e-5)
        opt_g.param_groups[0]["lr"] = lr_now
        if len(opt_g.param_groups) > 1:
            opt_g.param_groups[1]["lr"] = lr_now * 0.12
        opt_g.zero_grad(set_to_none=True)

        gan_w = 0.0
        if in_s2:
            d_wu = 2 if args.smoke else min(150, max(10, s2_steps // 8))
            if (step - s1_steps) > d_wu:
                gan_w = min(1.0, (step - s1_steps - d_wu) / float(max(1, d_wu)))

        r = random.random()
        lp_val = ds_val = d_val = 0.0

        # 52% crisp 2D studio photos (tr512 8K + tr480x832 4K + p1 2K) + 48% 3D video
        if r < 0.52:
            if r < 0.30:
                cache, mode_tag = c_2d_512, "2D-512v8"
            elif r < 0.44:
                cache, mode_tag = c_2d_480, "2D-480v8"
            else:
                cache, mode_tag = c_2d_p1, "2D-512p1"
            bs = 4 if (not in_s2 and not args.smoke) else 2
            idx = torch.randint(0, cache["wan21"].shape[0], (bs,))

            if random.random() < 0.72:
                tgt = random.choices(non_anchor_2d, weights=[0.30, 0.35, 0.20, 0.15], k=1)[0]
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

            std_t = plugins[tgt].endpoint.get_std_for_t(1)
            l_ali = (
                _lat_dwt_loss_v4(lat_loss_fn, u_src, u_star, u_ones, w_u)
                if src != "wan21" else torch.zeros((), device=device)
            )
            l_dec_s = _lat_dwt_loss_v4(lat_loss_fn, z_pred, zt, std_t, ch_weights[tgt])
            l_dec_a = (
                _lat_dwt_loss_v4(lat_loss_fn, z_from_star, zt, std_t, ch_weights[tgt])
                if tgt != "wan21" else torch.zeros((), device=device)
            )

            # High-Bandwidth 16ch @ 8x Restorative Identity Pass (teaches b_enc/b_dec razor-sharp 16ch preservation!)
            l_id = torch.zeros((), device=device)
            if step % 3 == 0:
                noise_sig = 0.08 * random.random()
                u_in = u_star[:1] + noise_sig * torch.randn_like(u_star[:1])
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    u_ie, u_id = backbone.restorative_identity_pass(u_in)
                l_id = 0.5 * (
                    lat_loss_fn(u_ie, u_star[:1], u_ones, w_u) + lat_loss_fn(u_id, u_star[:1], u_ones, w_u)
                )

            l_perc = torch.zeros((), device=device)
            if in_s2:
                h32 = zw21.shape[-2] // 4
                w32 = zw21.shape[-1] // 4
                sz32 = 8
                y32 = random.randint(0, max(0, h32 - sz32))
                x32 = random.randint(0, max(0, w32 - sz32))
                zw22_c = _crop_lat(cache["wan22"][idx[:1]].unsqueeze(2).to(device, dtype=torch.bfloat16), 16, y32, x32, sz32)
                with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                    gt_rgb = dec_map["wan22"].decode_raw(zw22_c)[:, :, 0].float().clamp(-1.0, 1.0)
                s_tgt = VAE_SPECS_3D[tgt].spatial_stride
                z_crop = _crop_lat(z_pred[:1], s_tgt, y32, x32, sz32)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    pred_rgb = dec_map[tgt].decode_grad(z_crop)[:, :, 0]
                l_perc, lp_val, ds_val, d_val = _v4_perceptual_vision_gan_loss(
                    pred_rgb, gt_rgb, lpips_fn, dists_fn, lap_fn, disc, opt_d, step, gan_w, w_grid=1.0
                )

            loss = (0.75 if in_s2 else 1.0) * (1.0 * l_dec_s + 0.70 * l_dec_a + 0.80 * l_ali) + 0.40 * l_id + 0.90 * l_perc

        else:
            if r < 0.65:
                cache, mode_tag, v_pool, bs = c_3d_v8_hr, "3D-384v8", ["wan21", "wan22"], 1
            elif r < 0.76:
                cache, mode_tag, v_pool, bs = c_3d_v4_hr, "3D-384v4", ["wan21", "wan22"], 1
            elif r < 0.85:
                cache, mode_tag, v_pool, bs = c_3d_v8_256, "3D-256v8", ["wan21", "wan22"], (2 if not in_s2 else 1)
            elif r < 0.92:
                cache, mode_tag, v_pool, bs = c_3d_v4_256, "3D-256v4", ["wan21", "wan22"], (2 if not in_s2 else 1)
            else:
                cache, mode_tag, v_pool, bs = c_3d_p1, "3D-256p1", KNOWN_3D_VAES, (2 if not in_s2 else 1)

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
                u_src = plugins[src].encode(backbone, zs, t_phys=33, align_ctx=ctx_to_map[src])
                z_pred = plugins[tgt].decode(backbone, u_src, t_phys=33, align_ctx=ctx_fr_map[tgt])
                z_from_star = plugins[tgt].decode(backbone, u_star, t_phys=33, align_ctx=ctx_fr_map[tgt])

            std_t = plugins[tgt].endpoint.get_std_for_t(zt.shape[2])
            l_ali = (
                _lat_dwt_loss_v4(lat_loss_fn, u_src, u_star, u_ones, w_u)
                if src != "wan21" else torch.zeros((), device=device)
            )
            l_dec_s = _lat_dwt_loss_v4(lat_loss_fn, z_pred, zt, std_t, ch_weights[tgt])
            l_dec_a = (
                _lat_dwt_loss_v4(lat_loss_fn, z_from_star, zt, std_t, ch_weights[tgt])
                if tgt != "wan21" else torch.zeros((), device=device)
            )

            l_perc = torch.zeros((), device=device)
            if in_s2:
                # EXACT FULL-33-FRAME 192x192x33f (sz32=6 -> 24x24x9 Wan2.1 / 12x12x9 Wan2.2) supervising ALL 9 tokens!!
                h32 = zw21.shape[-2] // 4
                w32 = zw21.shape[-1] // 4
                sz32 = 6
                y32 = random.randint(0, max(0, h32 - sz32))
                x32 = random.randint(0, max(0, w32 - sz32))
                if tgt in ("wan21", "wan22"):
                    s_t = 8 if tgt == "wan21" else 16
                    zw22_c = _crop_lat(zw22[:1], 16, y32, x32, sz32)
                    zp_c = _crop_lat(z_pred[:1], s_t, y32, x32, sz32)
                    with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                        gt_vid = dec_map["wan22"].decode_raw(zw22_c).float()[:, :, :33].clamp(-1.0, 1.0)
                    with torch.amp.autocast("npu", dtype=torch.bfloat16):
                        pred_vid = dec_map[tgt].decode_grad(zp_c).float()[:, :, :33]
                    t_m = min(pred_vid.shape[2], gt_vid.shape[2])
                    f_sel = idx_f_full[idx_f_full < t_m]
                    ph, pw = pred_vid.shape[-2], pred_vid.shape[-1]
                    p2d = pred_vid[:, :, f_sel].permute(0, 2, 1, 3, 4).reshape(-1, 3, ph, pw)
                    g2d = gt_vid[:, :, f_sel].permute(0, 2, 1, 3, 4).reshape(-1, 3, ph, pw)
                    l_perc, lp_val, ds_val, d_val = _v4_perceptual_vision_gan_loss(
                        p2d, g2d, lpips_fn, dists_fn, lap_fn, disc, opt_d, step, gan_w, w_grid=0.5
                    )
                    l_perc = l_perc + 0.55 * F.l1_loss(
                        pred_vid[:, :, 1:t_m] - pred_vid[:, :, : t_m - 1],
                        gt_vid[:, :, 1:t_m] - gt_vid[:, :, : t_m - 1],
                    )
                elif src != "wan21":
                    # Decode FULL-33-FRAME u_src through fixed Wan 2.1 decoder!
                    zw22_c = _crop_lat(zw22[:1], 16, y32, x32, sz32)
                    u_c = _crop_lat(u_to_wan21(u_src[:1]), 8, y32, x32, sz32)
                    with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                        gt_vid = dec_map["wan22"].decode_raw(zw22_c).float()[:, :, :33].clamp(-1.0, 1.0)
                    with torch.amp.autocast("npu", dtype=torch.bfloat16):
                        pred_vid = dec_map["wan21"].decode_grad(u_c).float()[:, :, :33]
                    t_m = min(pred_vid.shape[2], gt_vid.shape[2])
                    f_sel = idx_f_full[idx_f_full < t_m]
                    ph, pw = pred_vid.shape[-2], pred_vid.shape[-1]
                    p2d = pred_vid[:, :, f_sel].permute(0, 2, 1, 3, 4).reshape(-1, 3, ph, pw)
                    g2d = gt_vid[:, :, f_sel].permute(0, 2, 1, 3, 4).reshape(-1, 3, ph, pw)
                    l_perc, lp_val, ds_val, d_val = _v4_perceptual_vision_gan_loss(
                        p2d, g2d, lpips_fn, dists_fn, lap_fn, disc, opt_d, step, gan_w, w_grid=0.5
                    )
                    l_perc = l_perc + 0.55 * F.l1_loss(
                        pred_vid[:, :, 1:t_m] - pred_vid[:, :, : t_m - 1],
                        gt_vid[:, :, 1:t_m] - gt_vid[:, :, : t_m - 1],
                    )

            loss = (0.75 if in_s2 else 1.0) * (1.0 * l_dec_s + 0.70 * l_dec_a + 0.80 * l_ali) + 0.90 * l_perc

        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_mod.parameters(), 1.5)
        opt_g.step()
        ema_bb.update(backbone)
        ema_pl.update(plugins)

        if step == 1 or step % 100 == 0 or step == s1_steps or step == tot_steps:
            ms_it = (time.time() - t0) * 1000.0 / step
            bd_max, be_max = _check_v4_bounds(backbone, u_star[:, :, :1])
            st_tag = "S2" if in_s2 else "S1"
            print(
                f"[V4-Pretrain-{st_tag} {step:5d}/{tot_steps}] {mode_tag:8s} {src:9s}->{tgt:9s} | lr={lr_now:.2e} | "
                f"decS={l_dec_s.item():.3f} ali={l_ali.item():.3f} lp={lp_val:.3f} ds={ds_val:.3f} d={d_val:.2f} | "
                f"act(dec={bd_max:.1f},enc={be_max:.1f}) | {ms_it:.1f}ms/it",
                flush=True,
            )
            if args.assert_act_bound > 0.0:
                assert bd_max < args.assert_act_bound and be_max < args.assert_act_bound, (
                    f"Activation bound exceeded! b_dec={bd_max:.2f}, b_enc={be_max:.2f}"
                )

        if args.save_every > 0 and step % args.save_every == 0 and step < tot_steps:
            torch.save({"config": cfg, "state": ema_bb.state_dict(), "step": step}, out_dir / "backbone_v4_ema.pt")
            torch.save({"vaes": KNOWN_ALL_VAES, "state": ema_pl.state_dict(), "step": step}, out_dir / "plugins_v4_ema.pt")

    train_min = round((time.time() - t0) / 60.0, 2)
    torch.save({"config": cfg, "state": ema_bb.state_dict(), "step": tot_steps}, out_dir / "backbone_v4_ema.pt")
    torch.save({"vaes": KNOWN_ALL_VAES, "state": ema_pl.state_dict(), "step": tot_steps}, out_dir / "plugins_v4_ema.pt")
    print(f"[V4-Pretrain] DONE in {train_min:.2f} min! Saved to {out_dir}", flush=True)


# ==============================================================================
# 5. MODE 2: ZERO-PAIR PURE-IO ONBOARDING / KNOWN-VAE STAGE-2 POLISH ON FROZEN V4
# ==============================================================================
def run_onboard_v4(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("npu:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    new_vae = args.new_vae
    spec = VAE_SPECS_3D[new_vae]

    backbone, known_plugins, cfg = load_v4_backbone_and_known(Path(args.pretrain_dir), device)
    backbone.eval().requires_grad_(False)

    # For Known VAEs doing frozen-backbone Pure-IO polish, warm-start from pretrained plugin weights!
    # For Unseen VAEs (flux1, hunyuan, minimax_h3, ...), fresh init + exact fp64 Ridge Core (ZERO cross-VAE pairs!).
    plugin = VAEPluginV4(spec, backbone, stem_dim=cfg["stem_dim"], k_t=cfg["k_t"]).to(device)
    warm_from_known = (new_vae in known_plugins) and (not args.fresh_init)
    if warm_from_known:
        plugin.load_state_dict(known_plugins[new_vae].state_dict())
        print(f"[V4-Onboard:{new_vae}] Warm-starting Pure-IO plugin from pretrain_v4 for frozen-backbone Stage-1/2 polish!", flush=True)

    ch_w = load_channel_weights_3d(new_vae, device)
    w_u = load_channel_weights_3d("wan21", device)
    u_ones = torch.ones(1, CANONICAL_CH_V4, 1, 1, 1, device=device)
    lat_loss_fn = FastLatentLoss3D(w_charb=1.0, w_fft=0.45, w_grad=0.30, w_tgrad=0.45)

    # STRICTLY ONLY (new_vae, fixed canonical anchor wan21) — ZERO OTHER VAEs!!
    pools_2d: List[Tuple[str, Dict[str, torch.Tensor], int]] = []
    pools_3d: List[Tuple[str, Dict[str, torch.Tensor], int]] = []

    if new_vae in ("flux1", "sdxl", "sd21", "dcae32", "wan22"):
        c_512 = _load_v8_2d_v4([new_vae, "wan21"], prefix="tr512", n_shards=args.v8_2d_shards)
        c_480 = _load_v8_2d_v4([new_vae, "wan21"], prefix="tr480x832", n_shards=args.v8_2d_shards)
        c_p1 = _load_p1_2d_v3([new_vae, "wan21"], split="train", load_pixels=False)
        pools_2d = [("2D-512v8", c_512, 4), ("2D-480v8", c_480, 4), ("2D-512p1", c_p1, 4)]

    if spec.is_video and new_vae != "sd21":
        if new_vae == "minimax_h3":
            pools_3d.append(("3D-384v5", _load_v5_h3_vid_v4("v5_384", n_shards=args.v5_vid_shards), 1))
            pools_3d.append(("3D-256v5", _load_v5_h3_vid_v4("v5_256", n_shards=args.v5_vid_shards), 2))
            pools_3d.append(("3D-384v8", _load_v8_vid_v4(["minimax_h3", "wan21"], prefix="tr384", n_shards=args.v8_vid_shards), 1))
            pools_3d.append(("3D-256v8", _load_v8_vid_v4(["minimax_h3", "wan21"], prefix="tr256", n_shards=args.v8_vid_shards), 2))
            pools_3d.append(("3D-384v4", _load_v4_vid_v3("hr384x640", ["minimax_h3", "wan21"]), 1))
            pools_3d.append(("3D-256p1", load_video_cache(["minimax_h3", "wan21"], split="train", load_pixels=False), 2))
        elif new_vae == "hunyuan":
            pools_3d.append(("3D-384v8", _load_v8_vid_v4(["hunyuan", "wan21"], prefix="tr384", n_shards=args.v8_vid_shards), 1))
            pools_3d.append(("3D-256v8", _load_v8_vid_v4(["hunyuan", "wan21"], prefix="tr256", n_shards=args.v8_vid_shards), 2))
            pools_3d.append(("3D-256p1", load_video_cache(["hunyuan", "wan21"], split="train", load_pixels=False), 2))
        elif new_vae == "wan22":
            pools_3d.append(("3D-384v8", _load_v8_vid_v4(["wan22", "wan21"], prefix="tr384", n_shards=args.v8_vid_shards), 1))
            pools_3d.append(("3D-256v8", _load_v8_vid_v4(["wan22", "wan21"], prefix="tr256", n_shards=args.v8_vid_shards), 2))
            pools_3d.append(("3D-384v4", _load_v4_vid_v3("hr384x640", ["wan22", "wan21"]), 1))
            pools_3d.append(("3D-256v4", _load_v4_vid_v3("native256", ["wan22", "wan21"]), 2))
            pools_3d.append(("3D-256p1", load_video_cache(["wan22", "wan21"], split="train", load_pixels=False), 2))
        else:
            pools_3d.append(("3D-256p1", load_video_cache([new_vae, "wan21"], split="train", load_pixels=False), 2))

    ctx_to = get_v4_temporal_align_ctx(new_vae, "to_canon", 33, device, k_t=cfg["k_t"])
    ctx_from = get_v4_temporal_align_ctx(new_vae, "from_canon", 33, device, k_t=cfg["k_t"])
    t_mask = get_valid_t_mask(new_vae, 33, device)

    if not warm_from_known:
        t2d_ref = pools_2d[0][1][new_vae] if pools_2d else None
        w2d_ref = pools_2d[0][1]["wan21"] if pools_2d else None
        t3d_ref = pools_3d[-1][1][new_vae] if pools_3d else None
        w3d_ref = pools_3d[-1][1]["wan21"] if pools_3d else None
        m0, s0, mm, sm = _compute_2phase_stats(t2d_ref, t3d_ref)
        plugin.set_stats(m0.to(device), s0.to(device), mm.to(device), sm.to(device))
        r2 = plugin.fit_analytic_ridge_cores(
            z_vae_2d=t2d_ref, z_wan21_2d=w2d_ref,
            z_vae_3d=t3d_ref, z_wan21_3d=w3d_ref,
            ctx_to=ctx_to, ctx_from=ctx_from, t_mask=t_mask,
            max_2d=16 if args.smoke else 384, max_3d=8 if args.smoke else 128,
        )
        print(f"[V4-Onboard:{new_vae}] Analytic 2-Phase Ridge Init (ZERO cross-VAE pairs!): {r2}", flush=True)

    print(
        f"[V4-Onboard:{new_vae}] FROZEN Backbone | 2D={[(n, c[new_vae].shape[0]) for n, c, _ in pools_2d]} | "
        f"3D={[(n, c[new_vae].shape[0]) for n, c, _ in pools_3d]} | params={plugin.param_breakdown()}",
        flush=True,
    )

    s1_steps = args.s1_steps
    s2_steps = args.s2_steps
    tot_steps = s1_steps + s2_steps

    opt_g = torch.optim.AdamW(_split_ridge_params(plugin, args.lr, ridge_mult=0.12), betas=(0.9, 0.98))
    ema = EMAHelper(plugin, decay=0.996)

    dec_anchor = dec_self = lpips_fn = dists_fn = lap_fn = disc = opt_d = None
    idx_f_full = torch.tensor([0, 4, 8, 12, 16, 20, 24, 28, 32], device=device, dtype=torch.long)
    t0 = time.time()

    for step in range(1, tot_steps + 1):
        in_s2 = step > s1_steps
        if step == s1_steps + 1 and s2_steps > 0:
            print(f"\n[V4-Onboard:{new_vae}] Entering Stage 2 ({s2_steps} steps): loading real decoders + DISTS + VisionAidedProjectedD_V9...", flush=True)
            lpips_fn = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
            dists_fn = DISTSStyleLossV9(w_tex=1.0, w_struct=1.0, w_feat=0.35).to(device)
            lap_fn = MultiScaleLaplacianLoss(w_energy=0.45).to(device)
            disc = VisionAidedProjectedD_V9().to(device)
            opt_d = torch.optim.Adam(disc.trainable_parameters(), lr=6.0e-5, betas=(0.0, 0.99))
            dec_anchor = load_3d_vae_decoder("wan21", device=device, dtype=torch.bfloat16)
            if getattr(dec_anchor.model, "_supports_gradient_checkpointing", False):
                dec_anchor.model.enable_gradient_checkpointing()
            if new_vae in ("flux1", "sdxl", "sd21", "dcae32"):
                dec_self = load_vae_decoder_for_eval(new_vae, device=device, dtype=torch.bfloat16)
            elif new_vae in ("hunyuan", "wan22"):
                dec_self = load_3d_vae_decoder(new_vae, device=device, dtype=torch.bfloat16)
            else:
                dec_self = None
            if dec_self is not None and getattr(dec_self.model, "_supports_gradient_checkpointing", False):
                dec_self.model.enable_gradient_checkpointing()

        if not in_s2:
            lr_now = cosine_lr(step - 1, max(1, s1_steps), warmup=min(200, max(2, s1_steps // 15)), base_lr=args.lr, min_lr=args.lr * 0.15)
        else:
            st2 = step - s1_steps - 1
            lr_now = cosine_lr(st2, max(1, s2_steps), warmup=min(100, max(2, s2_steps // 12)), base_lr=args.lr * 0.40, min_lr=1.5e-5)
        opt_g.param_groups[0]["lr"] = lr_now
        if len(opt_g.param_groups) > 1:
            opt_g.param_groups[1]["lr"] = lr_now * 0.12
        opt_g.zero_grad(set_to_none=True)

        gan_w = 0.0
        if in_s2:
            d_wu = 2 if args.smoke else min(120, max(10, s2_steps // 8))
            if (step - s1_steps) > d_wu:
                gan_w = min(1.0, (step - s1_steps - d_wu) / float(max(1, d_wu)))

        # Choose 2D or 3D batch cleanly (wan22 trains on BOTH 2D crisp photos + 3D videos!)
        use_3d = bool(pools_3d) and ((not pools_2d) or random.random() < 0.55)
        lp_val = ds_val = d_val = 0.0

        if not use_3d:
            # Weight tr512 crisp Unsplash photos 55%, tr480x832 30%, p1 15%
            r2 = random.random()
            if r2 < 0.55:
                p_name, cache, bs_s1 = pools_2d[0]
            elif r2 < 0.85 and len(pools_2d) > 1:
                p_name, cache, bs_s1 = pools_2d[1]
            else:
                p_name, cache, bs_s1 = pools_2d[-1]
            bs = 2 if (in_s2 or args.smoke) else bs_s1
            idx = torch.randint(0, cache[new_vae].shape[0], (bs,))
            z_in = cache[new_vae][idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
            zw21 = cache["wan21"][idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
            u_star = wan21_to_u(zw21)

            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u_new = plugin.encode(backbone, z_in, t_phys=1)
                z_from_star = plugin.decode(backbone, u_star, t_phys=1)
                z_self = plugin.decode(backbone, u_new, t_phys=1)

            std_t = plugin.endpoint.get_std_for_t(1)
            l_ali = _lat_dwt_loss_v4(lat_loss_fn, u_new, u_star, u_ones, w_u)
            l_dec_a = _lat_dwt_loss_v4(lat_loss_fn, z_from_star, z_in, std_t, ch_w)
            l_dec_s = _lat_dwt_loss_v4(lat_loss_fn, z_self, z_in, std_t, ch_w, w_dwt=0.0)

            l_perc = torch.zeros((), device=device)
            if in_s2:
                h32 = zw21.shape[-2] // 4
                w32 = zw21.shape[-1] // 4
                sz32 = 8
                y32 = random.randint(0, max(0, h32 - sz32))
                x32 = random.randint(0, max(0, w32 - sz32))
                zw_c = _crop_lat(zw21[:1], 8, y32, x32, sz32)
                u_c = _crop_lat(u_to_wan21(u_new[:1]), 8, y32, x32, sz32)
                with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                    gt_rgb = dec_anchor.decode_raw(zw_c)[:, :, 0].float().clamp(-1.0, 1.0)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    u_rgb = dec_anchor.decode_grad(u_c)[:, :, 0]
                wg = 2.0 if new_vae in ("dcae32", "sdxl", "wan22") else 1.0
                # Alternate Vision-D between u_rgb and z_rgb (1 opt_d.step() per iter -> zero inplace conflict!)
                d_on_self = (dec_self is not None) and (new_vae in ("sdxl", "sd21", "wan22", "flux1")) and (step % 2 == 0)
                l_pu, lpu, dsu, d_val_u = _v4_perceptual_vision_gan_loss(
                    u_rgb, gt_rgb, lpips_fn, dists_fn, lap_fn,
                    (None if d_on_self else disc), (None if d_on_self else opt_d),
                    step, (0.0 if d_on_self else gan_w), w_grid=wg,
                )
                l_perc = l_pu
                lp_val, ds_val, d_val = lpu, dsu, d_val_u
                if dec_self is not None:
                    z_c = _crop_lat(z_from_star[:1], spec.spatial_stride, y32, x32, sz32)
                    with torch.amp.autocast("npu", dtype=torch.bfloat16):
                        z_rgb = dec_self.decode_grad(z_c)[:, :, 0]
                    l_pz, lpz, dsz, d_val_z = _v4_perceptual_vision_gan_loss(
                        z_rgb, gt_rgb, lpips_fn, dists_fn, lap_fn,
                        (disc if d_on_self else None), (opt_d if d_on_self else None),
                        step, (gan_w if d_on_self else 0.0), w_grid=wg,
                    )
                    l_perc = l_perc + 1.0 * l_pz
                    lp_val = 0.5 * (lp_val + lpz)
                    ds_val = 0.5 * (ds_val + dsz)
                    if d_on_self:
                        d_val = d_val_z

            loss = (0.70 if in_s2 else 1.0) * (1.0 * l_ali + 1.0 * l_dec_a + 0.40 * l_dec_s) + 0.95 * l_perc
        else:
            # Sample weighted toward high-res 384x640 clips (55% 384p, 45% 256p)
            hr_pools = [p for p in pools_3d if "384" in p[0]]
            lo_pools = [p for p in pools_3d if "384" not in p[0]]
            if hr_pools and (not lo_pools or random.random() < 0.55):
                p_name, cache, bs_s1 = random.choice(hr_pools)
            else:
                p_name, cache, bs_s1 = random.choice(lo_pools)
            bs = 1 if (in_s2 or args.smoke) else bs_s1
            idx = torch.randint(0, cache[new_vae].shape[0], (bs,))
            z_in = cache[new_vae][idx].to(device, dtype=torch.bfloat16)
            zw21 = cache["wan21"][idx].to(device, dtype=torch.bfloat16)
            u_star = wan21_to_u(zw21)

            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u_new = plugin.encode(backbone, z_in, t_phys=33, align_ctx=ctx_to)
                z_from_star = plugin.decode(backbone, u_star, t_phys=33, align_ctx=ctx_from)
                z_self = plugin.decode(backbone, u_new, t_phys=33, align_ctx=ctx_from)

            std_t = plugin.endpoint.get_std_for_t(z_in.shape[2])
            l_ali = _lat_dwt_loss_v4(lat_loss_fn, u_new, u_star, u_ones, w_u)
            l_dec_a = _lat_dwt_loss_v4(lat_loss_fn, z_from_star, z_in, std_t, ch_w, t_mask=t_mask)
            l_dec_s = _lat_dwt_loss_v4(lat_loss_fn, z_self, z_in, std_t, ch_w, t_mask=t_mask, w_dwt=0.0)

            l_perc = torch.zeros((), device=device)
            if in_s2:
                # EXACT FULL-33-FRAME 192x192x33f (24x24x9 Wan2.1) supervising ALL 9 latent tokens!!
                h32 = zw21.shape[-2] // 4
                w32 = zw21.shape[-1] // 4
                sz32 = 6
                y32 = random.randint(0, max(0, h32 - sz32))
                x32 = random.randint(0, max(0, w32 - sz32))
                zw_c = _crop_lat(zw21[:1], 8, y32, x32, sz32)
                u_c = _crop_lat(u_to_wan21(u_new[:1]), 8, y32, x32, sz32)
                with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                    gt_vid = dec_anchor.decode_raw(zw_c).float()[:, :, :33].clamp(-1.0, 1.0)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    u_vid = dec_anchor.decode_grad(u_c).float()[:, :, :33]
                t_m = min(u_vid.shape[2], gt_vid.shape[2])
                f_sel = idx_f_full[idx_f_full < t_m]
                ph, pw = u_vid.shape[-2], u_vid.shape[-1]
                p2d = u_vid[:, :, f_sel].permute(0, 2, 1, 3, 4).reshape(-1, 3, ph, pw)
                g2d = gt_vid[:, :, f_sel].permute(0, 2, 1, 3, 4).reshape(-1, 3, ph, pw)
                l_perc, lp_val, ds_val, d_val = _v4_perceptual_vision_gan_loss(
                    p2d, g2d, lpips_fn, dists_fn, lap_fn, disc, opt_d, step, gan_w, w_grid=0.6
                )
                l_perc = l_perc + 0.55 * F.l1_loss(
                    u_vid[:, :, 1:t_m] - u_vid[:, :, : t_m - 1],
                    gt_vid[:, :, 1:t_m] - gt_vid[:, :, : t_m - 1],
                )
                # Also supervise dec_self (hunyuan / wan22) on multi-frame crop every 2nd step!
                if dec_self is not None and (step % 2 == 0):
                    t_self = 9 if new_vae == "wan22" else 3  # full 33f for wan22, 9f for heavy hunyuan
                    z_c = _crop_lat(z_from_star[:1, :, :t_self], spec.spatial_stride, y32, x32, sz32)
                    with torch.amp.autocast("npu", dtype=torch.bfloat16):
                        z_vid = dec_self.decode_grad(z_c).float()
                    tm2 = min(z_vid.shape[2], gt_vid.shape[2])
                    fs2 = idx_f_full[idx_f_full < tm2]
                    p2s = z_vid[:, :, fs2].permute(0, 2, 1, 3, 4).reshape(-1, 3, z_vid.shape[-2], z_vid.shape[-1])
                    g2s = gt_vid[:, :, fs2].permute(0, 2, 1, 3, 4).reshape(-1, 3, gt_vid.shape[-2], gt_vid.shape[-1])
                    l_pz, lpz, dsz, _ = _v4_perceptual_vision_gan_loss(
                        p2s, g2s, lpips_fn, dists_fn, lap_fn, None, None, step, 0.0, w_grid=0.6
                    )
                    l_perc = l_perc + 0.85 * l_pz
                    lp_val = 0.5 * (lp_val + lpz)
                    ds_val = 0.5 * (ds_val + dsz)

            loss = (0.70 if in_s2 else 1.0) * (1.0 * l_ali + 1.0 * l_dec_a + 0.40 * l_dec_s) + 0.95 * l_perc

        loss.backward()
        torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.5)
        opt_g.step()
        ema.update(plugin)

        if step == 1 or step % 100 == 0 or step == s1_steps or step == tot_steps:
            ms_it = (time.time() - t0) * 1000.0 / step
            z_max = float(z_from_star.float().abs().max().item())
            st_tag = "S2" if in_s2 else "S1"
            print(
                f"[V4-Onboard:{new_vae}-{st_tag} {step:4d}/{tot_steps}] {p_name:8s} lr={lr_now:.2e} | "
                f"ali={l_ali.item():.3f} decA={l_dec_a.item():.3f} lp={lp_val:.3f} ds={ds_val:.3f} d={d_val:.2f} zmax={z_max:.1f} | {ms_it:.1f}ms/it",
                flush=True,
            )

    train_min = round((time.time() - t0) / 60.0, 2)
    ckpt = {"vae": new_vae, "config": cfg, "state": ema.state_dict(), "steps": tot_steps, "train_min": train_min}
    torch.save(ckpt, out_dir / f"plugin_v4_{new_vae}_ema.pt")
    print(f"[V4-Onboard:{new_vae}] DONE in {train_min:.2f} min! Saved plugin_v4_{new_vae}_ema.pt", flush=True)


# ==============================================================================
# 6. MODE 3: VISUAL QUALITY GATE (1024^2 + GRID/SCANLINE AUDIT + 480p GT49 VIDEOS!)
# ==============================================================================
@torch.no_grad()
def run_eval_gate_v4(args: argparse.Namespace) -> None:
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

    backbone, plugins, cfg = load_v4_backbone_and_known(Path(args.pretrain_dir), device)
    for name, ckpt in parse_plugin_specs(args.plugins).items():
        plugins[name] = load_v4_plugin(ckpt, backbone, device)
    print(f"[V4-Gate] Loaded {len(plugins)} VAEs: {sorted(plugins.keys())}", flush=True)

    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    summary: Dict = {
        "ood_1024_2d": {},
        "ood_hr_3d": {},
        "curated_1024_2d": {},
        "curated_480p_3d": {},
        "act_check": {},
        "scanline_grid_check": {},
    }

    # ---- 1. Quantitative 1024x1024 OOD 2D Benchmark ----
    v2d = [v for v in ["flux1", "wan21", "wan22", "sdxl", "sd21", "dcae32"] if v in plugins]
    c2d = _load_p1_2d_v3(v2d, split="ood", load_pixels=True)
    if args.smoke_eval:
        c2d = {k: v[:1] for k, v in c2d.items()}
    gt2d = c2d["pixels"].float()

    u0 = wan21_to_u(c2d["wan21"][:1].unsqueeze(2).to(device, dtype=torch.bfloat16))
    bd_max, be_max = _check_v4_bounds(backbone, u0)
    summary["act_check"] = {"ood1024_b_dec_max": round(bd_max, 3), "ood1024_b_enc_max": round(be_max, 3)}
    print(f"  [V4-Gate] 1024^2 OOD Activation Check: b_dec_max={bd_max:.2f}, b_enc_max={be_max:.2f}", flush=True)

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
        ora = decode_latents_batched(ad, c2d[tgt], batch_size=1) if (tgt == "wan21" or args.smoke_eval) else get_or_cache_2d_oracle(tgt, c2d[tgt], device=device)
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
            print(f"  [V4-Gate:2D-1024] {src:7s}->{tgt:7s} | Ora: {m_ora['psnr']:.2f} / SS {m_ora['ssim']:.4f} / LP {m_ora['lpips']:.4f}", flush=True)
        del ad, ora
        gc.collect()
        torch.npu.empty_cache()

    # ---- 2. Bright Curated 1024^2 Torture Test (+ 5-Panel 1:1 320px Zooms + Scanline & FFT Grid Audit!) ----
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
        g_df = _fft_grid_peaks_2d(r_df[0])
        summary["scanline_grid_check"][k] = {
            "sdxl_dy_over_dx": round(dy_fs / (dx_fs + 1e-6), 2),
            "dcae_to_flux_grid": g_df,
        }

        m_fw1 = compute_image_metrics(r_fw1, im, lpips_fn, device, batch_size=1)
        m_fw2 = compute_image_metrics(r_fw2, im, lpips_fn, device, batch_size=1)
        m_fs = compute_image_metrics(r_fs, im, lpips_fn, device, batch_size=1)
        m_df = compute_image_metrics(r_df, im, lpips_fn, device, batch_size=1)
        summary["curated_1024_2d"][k] = {"flux->wan21": m_fw1, "flux->wan22": m_fw2, "flux->sdxl": m_fs, "dcae32->flux": m_df}
        print(
            f"  [V4-Torture-2D {k}] FLUX->Wan21={m_fw1} | FLUX->Wan22={m_fw2} | FLUX->SDXL={m_fs} (dy/dx={summary['scanline_grid_check'][k]['sdxl_dy_over_dx']:.2f}x) | DCAE32->FLUX={m_df} (grid={g_df})",
            flush=True,
        )

        save_annotated_strip(
            [
                ("Ground Truth 1024^2", im[0]),
                (f"V4 FLUX->Wan2.1 ({m_fw1['psnr']:.2f}dB/LP {m_fw1['lpips']:.3f})", r_fw1[0]),
                (f"V4 FLUX->Wan2.2 ({m_fw2['psnr']:.2f}dB/LP {m_fw2['lpips']:.3f})", r_fw2[0]),
                (f"V4 FLUX->SDXL ({m_fs['psnr']:.2f}dB/LP {m_fs['lpips']:.3f})", r_fs[0]),
                (f"V4 DC-AE32->FLUX ({m_df['psnr']:.2f}dB/LP {m_df['lpips']:.3f})", r_df[0]),
            ],
            img_dir / f"v2_1024_{k}_full.jpg",
            banner=f"UniLatent-V4 (2-Phase Ridge + DeformAlign + DISTS + Vision-D) 1024^2 | {k}",
            panel_w=460,
        )
        zs_sz = 320
        save_annotated_strip(
            [
                ("GT 1:1 Zoom (320px)", im[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
                (f"V4 FLUX->Wan2.1 ({m_fw1['psnr']:.1f}dB/LP {m_fw1['lpips']:.3f})", r_fw1[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
                (f"V4 FLUX->Wan2.2 ({m_fw2['psnr']:.1f}dB/LP {m_fw2['lpips']:.3f})", r_fw2[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
                (f"V4 FLUX->SDXL ({m_fs['psnr']:.1f}dB/LP {m_fs['lpips']:.3f})", r_fs[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
                (f"V4 DC-AE32->FLUX ({m_df['psnr']:.1f}dB/LP {m_df['lpips']:.3f})", r_df[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
            ],
            img_dir / f"v2_1024_{k}_zoom1to1.jpg",
            banner=f"UniLatent-V4 1:1 Pixel-Zoom Inspection | {k}",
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
        ctx_t = get_v4_temporal_align_ctx(tgt, "from_canon", 33, device, k_t=cfg["k_t"])
        for src, _ in [p for p in pairs_3d if p[1] == tgt]:
            ctx_s = get_v4_temporal_align_ctx(src, "to_canon", 33, device, k_t=cfg["k_t"])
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
            print(f"  [V4-Gate:3D-480p] {src:10s}->{tgt:10s} | Ora: {m_ora['psnr']:.2f} / SS {m_ora['ssim']:.4f} / tP {m_ora['tpsnr']:.2f} / LP {m_ora['lpips']:.4f}", flush=True)
        del ad, ora
        gc.collect()
        torch.npu.empty_cache()

    if not args.smoke_eval:
        # ---- 4. Bright Curated 480x832x33f Video Torture Test (Proper 49f for H3!) + Side-by-Side MP4s ----
        vid_dir = out_dir / "gate_3d_480p"
        vid_dir.mkdir(parents=True, exist_ok=True)
        cur_keys = ["v01_girl_eggs", "v05_alpine_train", "v03_florence_tower"]
        vids49 = {k: load_curated_video(CURATED_DIR / "videos" / f"{k}.mp4", 49, (480, 832)) for k in cur_keys if (CURATED_DIR / "videos" / f"{k}.mp4").exists()}
        vids = {k: v[:, :, :33] for k, v in vids49.items()}
        vid_routes = [
            ("hunyuan", "wan21", "Unseen Hunyuan (DeformAlign) -> Anchor Wan 2.1"),
            ("minimax_h3", "wan21", "Unseen 2.6B H3 (DeformAlign) -> Anchor Wan 2.1"),
            ("minimax_h3", "hunyuan", "UNSEEN-to-UNSEEN: H3 -> Hunyuan"),
            ("wan22", "wan21", "Known Wan 2.2 (Ridge+DeformAlign) -> Anchor Wan 2.1"),
            ("cogvideox", "wan21", "Known CogVideoX (DeformAlign) -> Anchor Wan 2.1"),
            ("minimax_h3", "wan22", "Unseen 2.6B H3 -> Wan 2.2"),
        ]
        vid_routes = [(s, t, d) for s, t, d in vid_routes if s in plugins and t in plugins]
        v_need = sorted(set([s for s, _, _ in vid_routes] + [t for _, t, _ in vid_routes]))
        z_cur = {v: {} for v in v_need}
        ora_cur = {}
        for v in v_need:
            ad = load_3d_vae_decoder(v, device=device, dtype=torch.bfloat16)
            for k in vids:
                x_in = vids49[k] if v == "minimax_h3" else vids[k]
                z_cur[v][k] = ad.encode_raw(x_in.to(device, dtype=torch.bfloat16)).half().cpu()
            if v in set(t for _, t, _ in vid_routes):
                ora_cur[v] = {k: decode_video_latents_bs1(ad, z_cur[v][k].float(), 33) for k in vids}
            del ad
            gc.collect()
            torch.npu.empty_cache()

        for tgt in sorted(set(t for _, t, _ in vid_routes)):
            ad_t = load_3d_vae_decoder(tgt, device=device, dtype=torch.bfloat16)
            ctx_t = get_v4_temporal_align_ctx(tgt, "from_canon", 33, device, k_t=cfg["k_t"])
            for src, _, desc in [r for r in vid_routes if r[1] == tgt]:
                ctx_s = get_v4_temporal_align_ctx(src, "to_canon", 33, device, k_t=cfg["k_t"])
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
                            (f"UniLatent-V4 ({m['psnr']:.2f}dB / SS {m['ssim']:.3f} / LP {m['lpips']:.3f})", rec[0, :, 16]),
                            (f"{tgt} Oracle", ora_cur[tgt][k][0, :, 16]),
                        ],
                        vid_dir / f"v2_{src}_to_{tgt}_{k}_f16.jpg",
                        banner=f"UniLatent-V4 Sharp Zero-Ghosting Gate: {desc} | {k}",
                        panel_w=560,
                    )
                    if ci < 2:
                        save_side_by_side_mp4(
                            [("Ground Truth", vids[k]), (f"UniLatent-V4 ({m['psnr']:.1f}dB)", rec), (f"{tgt} Oracle", ora_cur[tgt][k])],
                            vid_dir / f"v2_{src}_to_{tgt}_{k}.mp4",
                            banner=f"UniLatent-V4: {desc} | {k}",
                        )
                summary["curated_480p_3d"][f"{src}->{tgt}"] = {
                    "mean_psnr": round(float(np.mean([x["psnr"] for x in ms])), 2),
                    "mean_ssim": round(float(np.mean([x["ssim"] for x in ms])), 4),
                    "mean_tpsnr": round(float(np.mean([x["tpsnr"] for x in ms])), 2),
                    "mean_lpips": round(float(np.mean([x["lpips"] for x in ms])), 4),
                }
                print(f"  [V4-Curated-3D] {src}->{tgt}: {summary['curated_480p_3d'][f'{src}->{tgt}']}", flush=True)
            del ad_t
            gc.collect()
            torch.npu.empty_cache()

    out_j = out_dir / "v2_quality_gate_summary.json"
    tmp = out_j.with_suffix(".json.partial")
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.rename(out_j)
    print(f"[V4-Gate] ALL DONE! Saved {out_j}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["pretrain_v4", "onboard_v4", "eval_gate_v4"])
    ap.add_argument("--pretrain-dir", default="runs/v4_backbone")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--new-vae", default="flux1")
    ap.add_argument("--plugins", nargs="*", default=[])
    ap.add_argument("--s1-steps", type=int, default=6500)
    ap.add_argument("--s2-steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=2.4e-4)
    ap.add_argument("--base-dim", type=int, default=256)
    ap.add_argument("--ctx-dim", type=int, default=384)
    ap.add_argument("--sub-dim", type=int, default=64)
    ap.add_argument("--stem-dim", type=int, default=160)
    ap.add_argument("--v8-2d-shards", type=int, default=8)
    ap.add_argument("--v8-vid-shards", type=int, default=8)
    ap.add_argument("--v5-vid-shards", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=2500)
    ap.add_argument("--assert-act-bound", type=float, default=40.0)
    ap.add_argument("--fresh-init", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-eval", action="store_true")
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    if args.mode == "pretrain_v4":
        run_pretrain_v4(args)
    elif args.mode == "onboard_v4":
        run_onboard_v4(args)
    else:
        run_eval_gate_v4(args)


if __name__ == "__main__":
    main()
