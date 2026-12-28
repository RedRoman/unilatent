"""
UniLatent-V5 Alive FiLM Backbone & Visual Proof Gate:
  --mode pretrain_v5    : 2-Stage (S1 fast latent+FFT+DWT+Aux4xRGB+MultiDegradation -> S2 exact
                          full-phase 33f/2D DISTS+Laplacian+VisionAidedProjectedD_V9+Aux4xRGB)
                          pretraining of 100%-ALIVE SharedInvariantBackboneV5 on Known 6 VAEs ONLY!
  --mode onboard_v5     : Freeze SharedInvariantBackboneV5 -> strictly ZERO-PAIR plugin + <0.6M
                          Phase-Aware FiLM training against fixed native-8x Wan 2.1 anchor ONLY!
                          Uses smooth center-only Ridge init (ZERO PixelShuffle(4) grid, ZERO
                          20-frame linear ghosting!), 2.5x un-throttled optical flow LR, Aux-4x-RGB,
                          and full-phase 33f Vision-D + DISTS + temporal-diff supervision!
  --mode eval_gate_v5   : Full quantitative + visual proof gate WITH mandatory 5-frame motion
                          filmstrips (f01, f05, f08, f16, f24), per-frame flicker ratios, 1:1
                          1024^2 zooms, SDXL dy/dx, DC-AE32 4/8/16px FFT grid, and backbone liveness!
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

os.environ.setdefault("TORCH_HOME", "/cache/zihaohe/torch_home_iqa_r4")

import lpips
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu  # noqa: F401
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
CL_ROOT = Path("/cache/zihaohe/cross_latent_icml27")
for p_ins in [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(CL_ROOT / "src")]:
    if p_ins not in sys.path:
        sys.path.insert(0, p_ins)

from cross_latent.losses_v7 import MultiScaleLaplacianLoss
from cross_latent.losses_v9 import (
    DISTSStyleLossV9,
    VisionAidedProjectedD_V9,
)
from unilatent.data_3d import (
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
    load_vae_decoder_for_eval,
)
from unilatent.model_v3_wan21_8x import u_to_wan21, wan21_to_u
from unilatent.model_v4_sharp import get_v4_temporal_align_ctx
from unilatent.model_v5_alive import (
    CANONICAL_CH_V5,
    SharedInvariantBackboneV5,
    VAEPluginV5,
    aux_4x_rgb_sobel_loss,
    degrade_canonical_u_v5,
)
from run_phase2_unified import (
    EMAHelper,
    KNOWN_3D_VAES,
    KNOWN_ALL_VAES,
    cosine_lr,
    set_seed,
)
from train_v2_quality_gate import _crop_lat
from train_v3_quality_gate import KNOWN_2D_V3, _load_p1_2d_v3, _load_v4_vid_v3
from train_v4_sharp_gate import (
    _compute_2phase_stats,
    _fft_grid_peaks_2d,
    _lat_dwt_loss_v4,
    _load_v8_2d_v4,
    _load_v8_vid_v4,
    _v4_perceptual_vision_gan_loss,
)


# ==============================================================================
# 1. CLEAN DATA LOADERS (INCLUDING AUX-4x-RGB & FULL 4,624 HUNYUAN CLIPS!)
# ==============================================================================
def _load_v5_h3_with_d4(res_tag: str = "v5_384", n_shards: int = 8) -> Dict[str, torch.Tensor]:
    """Load 10,464 clean H3 <-> Wan 2.1 clips WITH pre-cached exact 4x-RGB targets!"""
    ddir = CL_ROOT / "data_cache_v5_vid"
    h3_p, w_p, d4_p = [], [], []
    for s in range(n_shards):
        h3_p.append(torch.load(ddir / f"{res_tag}_h3_s{s}.pt", map_location="cpu", weights_only=True))
        w_p.append(torch.load(ddir / f"{res_tag}_wan21_rt_s{s}.pt", map_location="cpu", weights_only=True))
        d4_p.append(torch.load(ddir / f"{res_tag}_x_d4_s{s}.pt", map_location="cpu", weights_only=True))
    return {
        "minimax_h3": torch.cat(h3_p, dim=0).contiguous(),
        "wan21": torch.cat(w_p, dim=0).contiguous(),
        "x_d4_u8": torch.cat(d4_p, dim=0).contiguous(),  # [N, 3, 9, H4, W4] uint8 [0..255]
    }


def _load_v66_hunyuan_vid(res_tag: str) -> Dict[str, torch.Tensor]:
    """Load the extra 1,600 clean Hunyuan <-> Wan 2.1 clips (400 @ 384x640 + 1,200 @ 256^2)!"""
    dv4 = CL_ROOT / "data_cache_v4_vid"
    dh = CL_ROOT / "data_cache_v66_newvaes"
    n = 400 if res_tag == "hr384x640" else 1200
    hy_p = dh / (f"{res_tag}_hunyuan_n{n}.pt")
    w_parts = [torch.load(p, map_location="cpu", weights_only=True) for p in sorted(dv4.glob(f"{res_tag}_wan21_s*.pt"))]
    return {
        "hunyuan": torch.load(hy_p, map_location="cpu", weights_only=True)[:n].contiguous(),
        "wan21": torch.cat(w_parts, dim=0)[:n].contiguous(),
    }


def _make_d4_from_rgb_vid(gt_vid: torch.Tensor) -> torch.Tensor:
    """Convert [B, 3, T_rgb, H, W] in [-1, 1] -> [B, 3, T_u, H/4, W/4] matching Wan 2.1 causal 1+4k chunks."""
    b, c, t, h, w = gt_vid.shape
    chunks = [gt_vid[:, :, :1]]
    for k in range(1, t, 4):
        chunks.append(gt_vid[:, :, k : min(t, k + 4)].mean(dim=2, keepdim=True))
    v = torch.cat(chunks, dim=2)  # [B, 3, T_u, H, W]
    tu = v.shape[2]
    v2 = F.interpolate(
        v.float().permute(0, 2, 1, 3, 4).reshape(b * tu, c, h, w),
        size=(h // 4, w // 4), mode="area",
    )
    return v2.reshape(b, tu, c, h // 4, w // 4).permute(0, 2, 1, 3, 4).contiguous()


def _sample_full_phase_frames(t_m: int, device: torch.device) -> torch.Tensor:
    """
    Sample frames covering ALL 4 Wan 2.1 sub-frame phases (t%4 in {0,1,2,3}) EVERY single S2 step!
    Fixes V4's huge blind spot where only multiples of 4 [0,4,8,...,32] got perceptual supervision!
    """
    picks = [0]
    for s in range(1, t_m, 4):
        e = min(t_m - 1, s + 3)
        picks.append(random.randint(s, e))
    # Also include an adjacent frame to sharpen inter-frame motion consistency
    if t_m > 3:
        a = random.randint(1, t_m - 2)
        picks.append(a)
        picks.append(a + 1)
    picks = sorted(set(p for p in picks if 0 <= p < t_m))
    return torch.tensor(picks, device=device, dtype=torch.long)


# ==============================================================================
# 2. OPTIMIZER GROUPS, CHECKPOINT I/O & LIVENESS HEALTH AUDIT
# ==============================================================================
def _split_v5_params(module: nn.Module, base_lr: float) -> List[dict]:
    """
    Un-throttled parameter groups:
      - motion_align.* : 2.5x base_lr (ensures optical flow actively tracks real motion!)
      - film_enc/dec.* : 1.5x base_lr (responsive <0.6M FiLM steering!)
      - coarse_*       : 0.45x base_lr, wd=0 (refines cleanly around smooth center Ridge init!)
      - everything else: 1.0x base_lr, wd=1e-4
    """
    flow_p, film_p, coarse_p, other_p = [], [], [], []
    for n, p in module.named_parameters():
        if not p.requires_grad:
            continue
        if "motion_align" in n:
            flow_p.append(p)
        elif "film_enc" in n or "film_dec" in n:
            film_p.append(p)
        elif "coarse_" in n:
            coarse_p.append(p)
        else:
            other_p.append(p)
    groups = [{"params": other_p, "lr": base_lr, "weight_decay": 1e-4, "mult": 1.0}]
    if flow_p:
        groups.append({"params": flow_p, "lr": base_lr * 2.5, "weight_decay": 1e-4, "mult": 2.5})
    if film_p:
        groups.append({"params": film_p, "lr": base_lr * 1.5, "weight_decay": 1e-4, "mult": 1.5})
    if coarse_p:
        groups.append({"params": coarse_p, "lr": base_lr * 0.45, "weight_decay": 0.0, "mult": 0.45})
    return groups


def _set_group_lrs(opt: torch.optim.Optimizer, lr_now: float) -> None:
    for g in opt.param_groups:
        g["lr"] = lr_now * float(g.get("mult", 1.0))


@torch.no_grad()
def _check_v5_health(backbone: SharedInvariantBackboneV5, u_sample: torch.Tensor) -> Dict[str, float]:
    """Verify BOTH O(1) bounded activations AND 100% ALIVE output std (kills V4's 0.09 dead-backbone bug!)."""
    with torch.amp.autocast("npu", dtype=torch.bfloat16):
        h8, h4, _ = backbone.decode_from_invariant(u_sample[:1], films=None, return_aux=False)
        u_enc, _ = backbone.encode_to_invariant(h8, u_sample[:1], films=None, return_aux=False, drop_coarse=True)
    return {
        "b_dec_h8_max": round(float(h8.float().abs().max().item()), 3),
        "b_dec_h8_std": round(float(h8.float().std().item()), 3),
        "b_dec_h4_std": round(float(h4.float().std().item()), 3),
        "b_enc_u_max": round(float(u_enc.float().abs().max().item()), 3),
        "b_enc_u_std": round(float(u_enc.float().std().item()), 3),
    }


def load_v5_backbone_and_known(pretrain_dir: Path, device: torch.device):
    bb_ck = torch.load(pretrain_dir / "backbone_v5_ema.pt", map_location="cpu", weights_only=False)
    pl_ck = torch.load(pretrain_dir / "plugins_v5_ema.pt", map_location="cpu", weights_only=False)
    cfg = bb_ck["config"]
    backbone = SharedInvariantBackboneV5(
        base_dim=cfg["base_dim"], ctx_dim=cfg["ctx_dim"], sub_dim=cfg["sub_dim"],
        canonical_ch=cfg["canonical_ch"], n_pre=cfg["n_pre"], n_mid16=cfg["n_mid16"],
        n_bot32=cfg["n_bot32"], n_sub4x=cfg["n_sub4x"], n_post=cfg["n_post"],
    ).to(device)
    backbone.load_state_dict(bb_ck["state"])
    backbone.eval().requires_grad_(False)

    plugins = nn.ModuleDict({
        v: VAEPluginV5(VAE_SPECS_3D[v], backbone, k_t=cfg["k_t"], film_code_dim=cfg["film_code_dim"]).to(device)
        for v in pl_ck["vaes"]
    })
    plugins.load_state_dict(pl_ck["state"])
    plugins.eval().requires_grad_(False)
    return backbone, {v: plugins[v] for v in pl_ck["vaes"]}, cfg


def load_v5_plugin(ckpt_path: Path, backbone: SharedInvariantBackboneV5, device: torch.device) -> VAEPluginV5:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    pl = VAEPluginV5(
        VAE_SPECS_3D[ck["vae"]], backbone, k_t=ck["config"]["k_t"], film_code_dim=ck["config"]["film_code_dim"]
    ).to(device)
    pl.load_state_dict(ck["state"])
    pl.eval().requires_grad_(False)
    return pl


# ==============================================================================
# 3. MODE 1: PRETRAIN 100%-ALIVE SharedInvariantBackboneV5 (KNOWN 6 VAEs ONLY!)
# ==============================================================================
def run_pretrain_v5(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("npu:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        "arch": "v5_alive_3scale_v4x_film_center_align",
        "base_dim": args.base_dim,
        "ctx_dim": args.ctx_dim,
        "sub_dim": args.sub_dim,
        "canonical_ch": CANONICAL_CH_V5,
        "k_t": 5,
        "film_code_dim": args.film_code_dim,
        "n_pre": 2,
        "n_mid16": 3,
        "n_bot32": 2,
        "n_sub4x": 3,
        "n_post": 3,
    }
    backbone = SharedInvariantBackboneV5(
        base_dim=cfg["base_dim"], ctx_dim=cfg["ctx_dim"], sub_dim=cfg["sub_dim"],
        canonical_ch=cfg["canonical_ch"], n_pre=cfg["n_pre"], n_mid16=cfg["n_mid16"],
        n_bot32=cfg["n_bot32"], n_sub4x=cfg["n_sub4x"], n_post=cfg["n_post"],
    ).to(device)
    plugins = nn.ModuleDict({
        v: VAEPluginV5(VAE_SPECS_3D[v], backbone, k_t=cfg["k_t"], film_code_dim=cfg["film_code_dim"]).to(device)
        for v in KNOWN_ALL_VAES
    })

    bb_m = round(sum(p.numel() for p in backbone.parameters()) / 1e6, 2)
    print(f"[UniLatent-V5 Pretrain] Backbone={bb_m}M | Plugins={ {v: plugins[v].param_breakdown() for v in KNOWN_ALL_VAES} }", flush=True)

    print("[UniLatent-V5] Loading 14,048 crisp 2D photos (with 512px GT RGB for Aux-4x!) + 4,224 Known-6 3D clips...", flush=True)
    c_2d_512 = _load_v8_2d_v4(KNOWN_2D_V3, prefix="tr512", n_shards=args.v8_2d_shards)
    c_2d_480 = _load_v8_2d_v4(KNOWN_2D_V3, prefix="tr480x832", n_shards=args.v8_2d_shards)
    c_2d_p1 = _load_p1_2d_v3(KNOWN_2D_V3, split="train", load_pixels=True)
    # Pre-downsample p1 512^2 pixels -> 128^2 (4x) on CPU once (~120 MB RAM!) for instant S1 Aux-4x-RGB supervision!
    p1_pix = c_2d_p1["pixels"]
    if p1_pix.ndim == 5:
        p1_pix = p1_pix[:, :, 0]
    p1_rgb4 = F.interpolate(
        p1_pix.float(), size=(128, 128), mode="area"
    ).unsqueeze(2).to(torch.float16).contiguous()
    del c_2d_p1["pixels"]
    c_2d_p1["x_d4"] = p1_rgb4

    c_3d_p1 = load_video_cache(KNOWN_3D_VAES, split="train", load_pixels=False)
    c_3d_v4_hr = _load_v4_vid_v3("hr384x640", ["wan21", "wan22"])
    c_3d_v4_256 = _load_v4_vid_v3("native256", ["wan21", "wan22"])
    c_3d_v8_hr = _load_v8_vid_v4(["wan21", "wan22"], prefix="tr384", n_shards=args.v8_vid_shards)
    c_3d_v8_256 = _load_v8_vid_v4(["wan21", "wan22"], prefix="tr256", n_shards=args.v8_vid_shards)

    ctx_to_map = {v: get_v4_temporal_align_ctx(v, "to_canon", 33, device, k_t=cfg["k_t"]) for v in KNOWN_ALL_VAES}
    ctx_fr_map = {v: get_v4_temporal_align_ctx(v, "from_canon", 33, device, k_t=cfg["k_t"]) for v in KNOWN_ALL_VAES}

    print("[UniLatent-V5] Fitting smooth center-only fp64 linear anchors (ZERO grid, ZERO 20-frame average!)...", flush=True)
    for v in KNOWN_ALL_VAES:
        t2d = c_2d_512[v] if v in KNOWN_2D_V3 else None
        t3d = c_3d_p1[v] if v in KNOWN_3D_VAES else None
        m0, s0, mm, sm = _compute_2phase_stats(t2d, t3d)
        plugins[v].set_stats(m0.to(device), s0.to(device), mm.to(device), sm.to(device))
        r2 = plugins[v].fit_smooth_center_anchors(
            z_vae_2d=t2d, z_wan21_2d=(c_2d_512["wan21"] if t2d is not None else None),
            z_vae_3d=t3d, z_wan21_3d=(c_3d_p1["wan21"] if t3d is not None else None),
            ctx_to=ctx_to_map[v], ctx_from=ctx_fr_map[v],
            max_2d=16 if args.smoke else 320, max_3d=8 if args.smoke else 96,
        )
        print(f"  [SmoothAnchorInit] {v:10s}: {r2}", flush=True)

    ch_weights = {v: load_channel_weights_3d(v, device) for v in KNOWN_ALL_VAES}
    u_ones = torch.ones(1, CANONICAL_CH_V5, 1, 1, 1, device=device)
    lat_loss_fn = FastLatentLoss3D(w_charb=1.0, w_fft=0.45, w_grad=0.30, w_tgrad=0.45)

    all_mod = nn.ModuleList([backbone, plugins])
    opt_g = torch.optim.AdamW(_split_v5_params(all_mod, args.lr), betas=(0.9, 0.98))
    ema_bb = EMAHelper(backbone, decay=0.996)
    ema_pl = EMAHelper(plugins, decay=0.996)

    s1_steps = args.s1_steps
    s2_steps = args.s2_steps
    tot_steps = s1_steps + s2_steps

    dec_map: Dict[str, object] = {}
    lpips_fn = dists_fn = lap_fn = disc = opt_d = None
    t0 = time.time()

    for step in range(1, tot_steps + 1):
        in_s2 = step > s1_steps
        if step == s1_steps + 1 and s2_steps > 0:
            print(f"\n[V5-Pretrain] Entering Stage 2 ({s2_steps} steps): loading decoders + DISTS + VisionAidedProjectedD_V9...", flush=True)
            torch.save({"config": cfg, "state": ema_bb.state_dict(), "step": s1_steps}, out_dir / "backbone_v5_s1_ema.pt")
            torch.save({"vaes": KNOWN_ALL_VAES, "state": ema_pl.state_dict(), "step": s1_steps}, out_dir / "plugins_v5_s1_ema.pt")
            lpips_fn = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
            dists_fn = DISTSStyleLossV9(w_tex=1.0, w_struct=1.0, w_feat=0.35).to(device)
            lap_fn = MultiScaleLaplacianLoss(w_energy=0.45).to(device)
            disc = VisionAidedProjectedD_V9().to(device)
            opt_d = torch.optim.Adam(disc.trainable_parameters(), lr=6.0e-5, betas=(0.0, 0.99))
            for dv in ["wan21", "wan22"]:
                ad = load_3d_vae_decoder(dv, device=device, dtype=torch.bfloat16)
                if getattr(ad.model, "_supports_gradient_checkpointing", False):
                    ad.model.enable_gradient_checkpointing()
                dec_map[dv] = ad
            for dv in ["sdxl", "sd21"]:
                ad = load_vae_decoder_for_eval(dv, device=device, dtype=torch.bfloat16)
                if getattr(ad.model, "_supports_gradient_checkpointing", False):
                    ad.model.enable_gradient_checkpointing()
                dec_map[dv] = ad

        if not in_s2:
            lr_now = cosine_lr(step - 1, max(1, s1_steps), warmup=min(300, max(2, s1_steps // 15)), base_lr=args.lr, min_lr=args.lr * 0.15)
        else:
            st2 = step - s1_steps - 1
            lr_now = cosine_lr(st2, max(1, s2_steps), warmup=min(120, max(2, s2_steps // 12)), base_lr=args.lr * 0.35, min_lr=1.5e-5)
        _set_group_lrs(opt_g, lr_now)
        opt_g.zero_grad(set_to_none=True)

        gan_w = 0.0
        if in_s2:
            d_wu = 2 if args.smoke else min(150, max(10, s2_steps // 8))
            if (step - s1_steps) > d_wu:
                gan_w = min(1.0, (step - s1_steps - d_wu) / float(max(1, d_wu)))

        r_mode = random.random()
        lp_val = ds_val = d_val = aux_val = fl_val = 0.0
        drop_c = (random.random() < 0.28)  # 28% coarse-dropout -> guarantees B_enc is 100% ALIVE!

        if r_mode < 0.28:
            # --- Task A (28%): Multi-Degradation Self-Supervised Canonical Restoration (2D & 3D!) ---
            use_3d_deg = random.random() < 0.45
            if not use_3d_deg:
                r2 = random.random()
                if r2 < 0.40:
                    cache, mode_tag, has_d4 = c_2d_p1, "DEG-2Dp1", True
                elif r2 < 0.75:
                    cache, mode_tag, has_d4 = c_2d_512, "DEG-2D512", False
                else:
                    cache, mode_tag, has_d4 = c_2d_480, "DEG-2D480", False
                bs = 2
                idx = torch.randint(0, cache["wan21"].shape[0], (bs,))
                zw = cache["wan21"][idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
                d4_gt = cache["x_d4"][idx].to(device, dtype=torch.float32) if has_d4 else None
            else:
                pool3 = random.choice([("DEG-3D384", c_3d_v8_hr), ("DEG-3D256", c_3d_v8_256), ("DEG-3Dv4", c_3d_v4_hr)])
                mode_tag, cache, has_d4 = pool3[0], pool3[1], False
                bs = 1
                idx = torch.randint(0, cache["wan21"].shape[0], (bs,))
                zw = cache["wan21"][idx].to(device, dtype=torch.bfloat16)
                d4_gt = None

            u_star = wan21_to_u(zw)
            u_deg = degrade_canonical_u_v5(u_star)
            need_aux = has_d4 or in_s2
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u_rest, aux_enc = backbone.restore_degraded_canonical(u_deg, return_aux=need_aux, drop_coarse=drop_c)
                if need_aux:
                    _, _, aux_dec = backbone.decode_from_invariant(u_star, films=None, return_aux=True)
                else:
                    aux_dec = None

            l_ali = _lat_dwt_loss_v4(lat_loss_fn, u_rest, u_star, u_ones, ch_weights["wan21"])
            l_dec_s = l_ali
            l_aux = torch.zeros((), device=device)
            if d4_gt is not None and aux_enc is not None:
                l_aux = aux_4x_rgb_sobel_loss(aux_enc, d4_gt) + aux_4x_rgb_sobel_loss(aux_dec, d4_gt)
                aux_val = float(l_aux.item())

            l_perc = torch.zeros((), device=device)
            if in_s2:
                h32, w32 = zw.shape[-2] // 4, zw.shape[-1] // 4
                sz32 = 6 if use_3d_deg else 8
                y32 = random.randint(0, max(0, h32 - sz32))
                x32 = random.randint(0, max(0, w32 - sz32))
                zw_c = _crop_lat(zw[:1], 8, y32, x32, sz32)
                ur_c = _crop_lat(u_to_wan21(u_rest[:1]), 8, y32, x32, sz32)
                with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                    gt_v = dec_map["wan21"].decode_raw(zw_c).float().clamp(-1.0, 1.0)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    pr_v = dec_map["wan21"].decode_grad(ur_c).float()
                if use_3d_deg:
                    tm = min(pr_v.shape[2], gt_v.shape[2], 33)
                    fs = _sample_full_phase_frames(tm, device)
                    p2 = pr_v[:, :, fs].permute(0, 2, 1, 3, 4).reshape(-1, 3, pr_v.shape[-2], pr_v.shape[-1])
                    g2 = gt_v[:, :, fs].permute(0, 2, 1, 3, 4).reshape(-1, 3, gt_v.shape[-2], gt_v.shape[-1])
                    l_perc, lp_val, ds_val, d_val = _v4_perceptual_vision_gan_loss(p2, g2, lpips_fn, dists_fn, lap_fn, disc, opt_d, step, gan_w, w_grid=0.8)
                    l_perc = l_perc + 1.0 * F.l1_loss(pr_v[:, :, 1:tm] - pr_v[:, :, : tm - 1], gt_v[:, :, 1:tm] - gt_v[:, :, : tm - 1])
                    if aux_enc is not None:
                        d4_c = _make_d4_from_rgb_vid(gt_v[:, :, :tm])
                        ae_c = _crop_lat(aux_enc[:1], 4, y32, x32, sz32)
                        ad_c = _crop_lat(aux_dec[:1], 4, y32, x32, sz32)
                        l_aux = l_aux + 0.5 * (aux_4x_rgb_sobel_loss(ae_c, d4_c) + aux_4x_rgb_sobel_loss(ad_c, d4_c))
                        aux_val = float(l_aux.item())
                else:
                    l_perc, lp_val, ds_val, d_val = _v4_perceptual_vision_gan_loss(pr_v[:, :, 0], gt_v[:, :, 0], lpips_fn, dists_fn, lap_fn, disc, opt_d, step, gan_w, w_grid=1.0)
                    if aux_enc is not None and not has_d4:
                        d4_c = _make_d4_from_rgb_vid(gt_v[:, :, :1])
                        ae_c = _crop_lat(aux_enc[:1], 4, y32, x32, sz32)
                        ad_c = _crop_lat(aux_dec[:1], 4, y32, x32, sz32)
                        l_aux = l_aux + 0.5 * (aux_4x_rgb_sobel_loss(ae_c, d4_c) + aux_4x_rgb_sobel_loss(ad_c, d4_c))
                        aux_val = float(l_aux.item())
            src, tgt = "wan21_deg", "wan21"
            loss = 1.2 * l_ali + 0.60 * l_aux + 0.90 * l_perc

        elif r_mode < 0.66:
            # --- Task B (38%): Known-5 2D Cross-VAE Translation ---
            r2 = random.random()
            if r2 < 0.35:
                cache, mode_tag, has_d4 = c_2d_p1, "2D-512p1", True
            elif r2 < 0.72:
                cache, mode_tag, has_d4 = c_2d_512, "2D-512v8", False
            else:
                cache, mode_tag, has_d4 = c_2d_480, "2D-480v8", False
            bs = 2
            src = random.choice(KNOWN_2D_V3)
            tgt = random.choice(KNOWN_2D_V3)
            if src == "wan21" and tgt == "wan21":
                tgt = random.choice(["sdxl", "wan22", "dcae32", "sd21"])
            idx = torch.randint(0, cache[src].shape[0], (bs,))
            zs = cache[src][idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
            zt = cache[tgt][idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
            zw21 = cache["wan21"][idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
            u_star = wan21_to_u(zw21)
            d4_gt = cache["x_d4"][idx].to(device, dtype=torch.float32) if has_d4 else None

            want_aux = has_d4 or in_s2
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                if want_aux:
                    u_src, aux_enc = plugins[src].encode(backbone, zs, t_phys=1, return_aux=True, drop_coarse=drop_c)
                    z_from_src, aux_dec = plugins[tgt].decode(backbone, u_src, t_phys=1, return_aux=True)
                else:
                    u_src = plugins[src].encode(backbone, zs, t_phys=1, return_aux=False, drop_coarse=drop_c)
                    z_from_src = plugins[tgt].decode(backbone, u_src, t_phys=1, return_aux=False)
                    aux_enc = aux_dec = None
                z_from_star = plugins[tgt].decode(backbone, u_star, t_phys=1)

            std_t = plugins[tgt].endpoint.get_std_for_t(1) if tgt != "wan21" else u_ones
            l_dec_s = _lat_dwt_loss_v4(lat_loss_fn, z_from_src, zt, std_t, ch_weights[tgt])
            l_dec_a = _lat_dwt_loss_v4(lat_loss_fn, z_from_star, zt, std_t, ch_weights[tgt])
            l_ali = _lat_dwt_loss_v4(lat_loss_fn, u_src, u_star, u_ones, ch_weights["wan21"]) if src != "wan21" else torch.zeros((), device=device)

            l_aux = torch.zeros((), device=device)
            if d4_gt is not None:
                if aux_enc is not None:
                    l_aux = l_aux + aux_4x_rgb_sobel_loss(aux_enc, d4_gt)
                if aux_dec is not None:
                    l_aux = l_aux + aux_4x_rgb_sobel_loss(aux_dec, d4_gt)
                aux_val = float(l_aux.item())

            l_perc = torch.zeros((), device=device)
            if in_s2:
                h32, w32 = zw21.shape[-2] // 4, zw21.shape[-1] // 4
                sz32 = 8
                y32 = random.randint(0, max(0, h32 - sz32))
                x32 = random.randint(0, max(0, w32 - sz32))
                zw_c = _crop_lat(zw21[:1], 8, y32, x32, sz32)
                with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                    gt_rgb = dec_map["wan21"].decode_raw(zw_c)[:, :, 0].float().clamp(-1.0, 1.0)
                if tgt in dec_map:
                    zt_c = _crop_lat(z_from_src[:1], VAE_SPECS_3D[tgt].spatial_stride, y32, x32, sz32)
                    with torch.amp.autocast("npu", dtype=torch.bfloat16):
                        pr_rgb = dec_map[tgt].decode_grad(zt_c)[:, :, 0]
                else:
                    u_c = _crop_lat(u_to_wan21(u_src[:1]), 8, y32, x32, sz32)
                    with torch.amp.autocast("npu", dtype=torch.bfloat16):
                        pr_rgb = dec_map["wan21"].decode_grad(u_c)[:, :, 0]
                wg = 2.0 if ("dcae32" in (src, tgt) or "sdxl" in (src, tgt)) else 1.0
                l_perc, lp_val, ds_val, d_val = _v4_perceptual_vision_gan_loss(pr_rgb, gt_rgb, lpips_fn, dists_fn, lap_fn, disc, opt_d, step, gan_w, w_grid=wg)
                if not has_d4:
                    d4_c = _make_d4_from_rgb_vid(gt_rgb.unsqueeze(2))
                    if aux_enc is not None:
                        l_aux = l_aux + 0.5 * aux_4x_rgb_sobel_loss(_crop_lat(aux_enc[:1], 4, y32, x32, sz32), d4_c)
                    if aux_dec is not None:
                        l_aux = l_aux + 0.5 * aux_4x_rgb_sobel_loss(_crop_lat(aux_dec[:1], 4, y32, x32, sz32), d4_c)
                    aux_val = float(l_aux.item())

            loss = (0.75 if in_s2 else 1.0) * (1.0 * l_dec_s + 0.75 * l_dec_a + 0.85 * l_ali) + 0.45 * l_aux + 0.90 * l_perc

        else:
            # --- Task C (34%): Known-4 3D Video Cross-VAE Translation (Full-Phase 33f!) ---
            r3 = random.random()
            if r3 < 0.30:
                cache, pool_vaes, mode_tag = c_3d_v8_hr, ["wan21", "wan22"], "3D-384v8"
            elif r3 < 0.52:
                cache, pool_vaes, mode_tag = c_3d_v4_hr, ["wan21", "wan22"], "3D-384v4"
            elif r3 < 0.72:
                cache, pool_vaes, mode_tag = c_3d_v8_256, ["wan21", "wan22"], "3D-256v8"
            elif r3 < 0.84:
                cache, pool_vaes, mode_tag = c_3d_v4_256, ["wan21", "wan22"], "3D-256v4"
            else:
                cache, pool_vaes, mode_tag = c_3d_p1, KNOWN_3D_VAES, "3D-256p1"
            bs = 1
            src = random.choice(pool_vaes)
            tgt = random.choice(pool_vaes)
            if src == tgt:
                tgt = random.choice([v for v in pool_vaes if v != src])
            idx = torch.randint(0, cache[src].shape[0], (bs,))
            zs = cache[src][idx].to(device, dtype=torch.bfloat16)
            zt = cache[tgt][idx].to(device, dtype=torch.bfloat16)
            zw21 = cache["wan21"][idx].to(device, dtype=torch.bfloat16)
            u_star = wan21_to_u(zw21)

            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                if in_s2:
                    u_src, aux_enc, fm = plugins[src].encode(backbone, zs, t_phys=33, align_ctx=ctx_to_map[src], return_aux=True, return_flow=True, drop_coarse=drop_c)
                    z_from_src, aux_dec = plugins[tgt].decode(backbone, u_src, t_phys=33, align_ctx=ctx_fr_map[tgt], return_aux=True)
                else:
                    u_src, fm = plugins[src].encode(backbone, zs, t_phys=33, align_ctx=ctx_to_map[src], return_aux=False, return_flow=True, drop_coarse=drop_c)
                    z_from_src = plugins[tgt].decode(backbone, u_src, t_phys=33, align_ctx=ctx_fr_map[tgt], return_aux=False)
                    aux_enc = aux_dec = None
                z_from_star = plugins[tgt].decode(backbone, u_star, t_phys=33, align_ctx=ctx_fr_map[tgt])
            fl_val = float(fm.item())

            std_t = plugins[tgt].endpoint.get_std_for_t(zt.shape[2]) if tgt != "wan21" else u_ones
            l_dec_s = _lat_dwt_loss_v4(lat_loss_fn, z_from_src, zt, std_t, ch_weights[tgt])
            l_dec_a = _lat_dwt_loss_v4(lat_loss_fn, z_from_star, zt, std_t, ch_weights[tgt])
            l_ali = _lat_dwt_loss_v4(lat_loss_fn, u_src, u_star, u_ones, ch_weights["wan21"]) if src != "wan21" else torch.zeros((), device=device)

            l_aux = torch.zeros((), device=device)
            l_perc = torch.zeros((), device=device)
            if in_s2:
                h32, w32 = zw21.shape[-2] // 4, zw21.shape[-1] // 4
                sz32 = 6
                y32 = random.randint(0, max(0, h32 - sz32))
                x32 = random.randint(0, max(0, w32 - sz32))
                zw_c = _crop_lat(zw21[:1], 8, y32, x32, sz32)
                with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                    gt_vid = dec_map["wan21"].decode_raw(zw_c).float()[:, :, :33].clamp(-1.0, 1.0)
                if tgt in ("wan21", "wan22"):
                    zt_c = _crop_lat(z_from_src[:1], VAE_SPECS_3D[tgt].spatial_stride, y32, x32, sz32)
                    with torch.amp.autocast("npu", dtype=torch.bfloat16):
                        pr_vid = dec_map[tgt].decode_grad(zt_c).float()[:, :, :33]
                else:
                    u_c = _crop_lat(u_to_wan21(u_src[:1]), 8, y32, x32, sz32)
                    with torch.amp.autocast("npu", dtype=torch.bfloat16):
                        pr_vid = dec_map["wan21"].decode_grad(u_c).float()[:, :, :33]
                tm = min(pr_vid.shape[2], gt_vid.shape[2])
                fs = _sample_full_phase_frames(tm, device)
                p2 = pr_vid[:, :, fs].permute(0, 2, 1, 3, 4).reshape(-1, 3, pr_vid.shape[-2], pr_vid.shape[-1])
                g2 = gt_vid[:, :, fs].permute(0, 2, 1, 3, 4).reshape(-1, 3, gt_vid.shape[-2], gt_vid.shape[-1])
                l_perc, lp_val, ds_val, d_val = _v4_perceptual_vision_gan_loss(p2, g2, lpips_fn, dists_fn, lap_fn, disc, opt_d, step, gan_w, w_grid=0.6)
                dt_p = pr_vid[:, :, 1:tm] - pr_vid[:, :, : tm - 1]
                dt_g = gt_vid[:, :, 1:tm] - gt_vid[:, :, : tm - 1]
                l_perc = l_perc + 1.15 * F.l1_loss(dt_p, dt_g) + 0.35 * F.l1_loss(dt_p[:, :, 1:] - dt_p[:, :, :-1], dt_g[:, :, 1:] - dt_g[:, :, :-1])
                d4_c = _make_d4_from_rgb_vid(gt_vid[:, :, :tm])
                if aux_enc is not None:
                    l_aux = l_aux + 0.5 * aux_4x_rgb_sobel_loss(_crop_lat(aux_enc[:1], 4, y32, x32, sz32), d4_c)
                if aux_dec is not None:
                    l_aux = l_aux + 0.5 * aux_4x_rgb_sobel_loss(_crop_lat(aux_dec[:1], 4, y32, x32, sz32), d4_c)
                aux_val = float(l_aux.item())

            loss = (0.75 if in_s2 else 1.0) * (1.0 * l_dec_s + 0.75 * l_dec_a + 0.85 * l_ali) + 0.45 * l_aux + 0.90 * l_perc

        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_mod.parameters(), 1.5)
        opt_g.step()
        ema_bb.update(backbone)
        ema_pl.update(plugins)

        if step == 1 or step % 100 == 0 or step == s1_steps or step == tot_steps:
            ms_it = (time.time() - t0) * 1000.0 / step
            hlth = _check_v5_health(backbone, u_star[:, :, :1])
            st_tag = "S2" if in_s2 else "S1"
            print(
                f"[V5-Pretrain-{st_tag} {step:5d}/{tot_steps}] {mode_tag:9s} {src:9s}->{tgt:9s} | lr={lr_now:.2e} | "
                f"decS={l_dec_s.item():.3f} ali={l_ali.item():.3f} aux={aux_val:.3f} lp={lp_val:.3f} ds={ds_val:.3f} fl={fl_val:.2f} | "
                f"ALIVE(enc_std={hlth['b_enc_u_std']:.2f}/max={hlth['b_enc_u_max']:.1f}, dec_std={hlth['b_dec_h8_std']:.2f}/h4={hlth['b_dec_h4_std']:.2f}) | {ms_it:.1f}ms/it",
                flush=True,
            )
            assert hlth["b_enc_u_max"] < args.assert_act_bound and hlth["b_dec_h8_max"] < args.assert_act_bound, f"OOD explosion: {hlth}"

        if args.save_every > 0 and step % args.save_every == 0 and step < tot_steps:
            torch.save({"config": cfg, "state": ema_bb.state_dict(), "step": step}, out_dir / "backbone_v5_ema.pt")
            torch.save({"vaes": KNOWN_ALL_VAES, "state": ema_pl.state_dict(), "step": step}, out_dir / "plugins_v5_ema.pt")

    train_min = round((time.time() - t0) / 60.0, 2)
    torch.save({"config": cfg, "state": ema_bb.state_dict(), "step": tot_steps}, out_dir / "backbone_v5_ema.pt")
    torch.save({"vaes": KNOWN_ALL_VAES, "state": ema_pl.state_dict(), "step": tot_steps}, out_dir / "plugins_v5_ema.pt")
    print(f"[V5-Pretrain] DONE in {train_min:.2f} min! Final health={_check_v5_health(backbone, u_star[:, :, :1])}", flush=True)


# ==============================================================================
# 4. MODE 2: ZERO-PAIR FROZEN-BACKBONE + <0.6M FiLM ONBOARDING / POLISH
# ==============================================================================
def run_onboard_v5(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("npu:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    new_vae = args.new_vae
    spec = VAE_SPECS_3D[new_vae]

    backbone, known_plugins, cfg = load_v5_backbone_and_known(Path(args.pretrain_dir), device)
    backbone.eval().requires_grad_(False)

    plugin = VAEPluginV5(spec, backbone, k_t=cfg["k_t"], film_code_dim=cfg["film_code_dim"]).to(device)
    warm_from_known = (new_vae in known_plugins) and (not args.fresh_init)
    if warm_from_known:
        plugin.load_state_dict(known_plugins[new_vae].state_dict())
        print(f"[V5-Onboard:{new_vae}] Warm-starting plugin + FiLM from pretrain_v5 on FROZEN alive backbone!", flush=True)

    ch_w = load_channel_weights_3d(new_vae, device)
    w_u = load_channel_weights_3d("wan21", device)
    u_ones = torch.ones(1, CANONICAL_CH_V5, 1, 1, 1, device=device)
    lat_loss_fn = FastLatentLoss3D(w_charb=1.0, w_fft=0.45, w_grad=0.30, w_tgrad=0.45)

    # STRICTLY ONLY (new_vae, fixed native-8x anchor wan21) — ZERO OTHER VAEs!!
    pools_2d: List[Tuple[str, Dict[str, torch.Tensor], int]] = []
    pools_3d: List[Tuple[str, Dict[str, torch.Tensor], int]] = []

    if new_vae in ("flux1", "sdxl", "sd21", "dcae32", "wan22"):
        c_512 = _load_v8_2d_v4([new_vae, "wan21"], prefix="tr512", n_shards=args.v8_2d_shards)
        c_480 = _load_v8_2d_v4([new_vae, "wan21"], prefix="tr480x832", n_shards=args.v8_2d_shards)
        c_p1 = _load_p1_2d_v3([new_vae, "wan21"], split="train", load_pixels=True)
        p1_px = c_p1["pixels"][:, :, 0] if c_p1["pixels"].ndim == 5 else c_p1["pixels"]
        c_p1["x_d4"] = F.interpolate(p1_px.float(), size=(128, 128), mode="area").unsqueeze(2).to(torch.float16).contiguous()
        del c_p1["pixels"]
        pools_2d = [("2D-512v8", c_512, 2), ("2D-480v8", c_480, 2), ("2D-512p1", c_p1, 2)]

    if spec.is_video and new_vae != "sd21":
        if new_vae == "minimax_h3":
            pools_3d.append(("3D-384v5", _load_v5_h3_with_d4("v5_384", n_shards=args.v5_vid_shards), 1))
            pools_3d.append(("3D-256v5", _load_v5_h3_with_d4("v5_256", n_shards=args.v5_vid_shards), 1))
            pools_3d.append(("3D-384v8", _load_v8_vid_v4(["minimax_h3", "wan21"], prefix="tr384", n_shards=args.v8_vid_shards), 1))
            pools_3d.append(("3D-256v8", _load_v8_vid_v4(["minimax_h3", "wan21"], prefix="tr256", n_shards=args.v8_vid_shards), 1))
            pools_3d.append(("3D-384v4", _load_v4_vid_v3("hr384x640", ["minimax_h3", "wan21"]), 1))
            pools_3d.append(("3D-256p1", load_video_cache(["minimax_h3", "wan21"], split="train", load_pixels=False), 1))
        elif new_vae == "hunyuan":
            pools_3d.append(("3D-384v66", _load_v66_hunyuan_vid("hr384x640"), 1))
            pools_3d.append(("3D-256v66", _load_v66_hunyuan_vid("native256"), 1))
            pools_3d.append(("3D-384v8", _load_v8_vid_v4(["hunyuan", "wan21"], prefix="tr384", n_shards=args.v8_vid_shards), 1))
            pools_3d.append(("3D-256v8", _load_v8_vid_v4(["hunyuan", "wan21"], prefix="tr256", n_shards=args.v8_vid_shards), 1))
            pools_3d.append(("3D-256p1", load_video_cache(["hunyuan", "wan21"], split="train", load_pixels=False), 1))
        elif new_vae == "wan22":
            pools_3d.append(("3D-384v8", _load_v8_vid_v4(["wan22", "wan21"], prefix="tr384", n_shards=args.v8_vid_shards), 1))
            pools_3d.append(("3D-256v8", _load_v8_vid_v4(["wan22", "wan21"], prefix="tr256", n_shards=args.v8_vid_shards), 1))
            pools_3d.append(("3D-384v4", _load_v4_vid_v3("hr384x640", ["wan22", "wan21"]), 1))
            pools_3d.append(("3D-256v4", _load_v4_vid_v3("native256", ["wan22", "wan21"]), 1))
            pools_3d.append(("3D-256p1", load_video_cache(["wan22", "wan21"], split="train", load_pixels=False), 1))
        else:
            pools_3d.append(("3D-256p1", load_video_cache([new_vae, "wan21"], split="train", load_pixels=False), 1))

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
        r2 = plugin.fit_smooth_center_anchors(
            z_vae_2d=t2d_ref, z_wan21_2d=w2d_ref,
            z_vae_3d=t3d_ref, z_wan21_3d=w3d_ref,
            ctx_to=ctx_to, ctx_from=ctx_from, t_mask=t_mask,
            max_2d=16 if args.smoke else 384, max_3d=8 if args.smoke else 128,
        )
        print(f"[V5-Onboard:{new_vae}] Smooth Center-Only Ridge Init (ZERO grid, ZERO 20f average!): {r2}", flush=True)

    print(
        f"[V5-Onboard:{new_vae}] FROZEN Alive Backbone | 2D={[(n, c[new_vae].shape[0]) for n, c, _ in pools_2d]} | "
        f"3D={[(n, c[new_vae].shape[0]) for n, c, _ in pools_3d]} | params={plugin.param_breakdown()}",
        flush=True,
    )

    s1_steps, s2_steps = args.s1_steps, args.s2_steps
    tot_steps = s1_steps + s2_steps
    opt_g = torch.optim.AdamW(_split_v5_params(plugin, args.lr), betas=(0.9, 0.98))
    ema = EMAHelper(plugin, decay=0.996)

    dec_anchor = dec_self = lpips_fn = dists_fn = lap_fn = disc = opt_d = None
    t0 = time.time()

    for step in range(1, tot_steps + 1):
        in_s2 = step > s1_steps
        if step == s1_steps + 1 and s2_steps > 0:
            print(f"\n[V5-Onboard:{new_vae}] Entering Stage 2 ({s2_steps} steps): full-phase real decoders + DISTS + Vision-D + Aux-4x...", flush=True)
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
        _set_group_lrs(opt_g, lr_now)
        opt_g.zero_grad(set_to_none=True)

        gan_w = 0.0
        if in_s2:
            d_wu = 2 if args.smoke else min(120, max(10, s2_steps // 8))
            if (step - s1_steps) > d_wu:
                gan_w = min(1.0, (step - s1_steps - d_wu) / float(max(1, d_wu)))

        use_3d = bool(pools_3d) and ((not pools_2d) or random.random() < 0.58)
        lp_val = ds_val = d_val = aux_val = fl_val = 0.0

        if not use_3d:
            r2 = random.random()
            if r2 < 0.45:
                p_name, cache, bs_s1 = pools_2d[0]
            elif r2 < 0.72 and len(pools_2d) > 1:
                p_name, cache, bs_s1 = pools_2d[1]
            else:
                p_name, cache, bs_s1 = pools_2d[-1]
            has_d4 = "x_d4" in cache
            bs = 2 if (in_s2 or args.smoke) else bs_s1
            idx = torch.randint(0, cache[new_vae].shape[0], (bs,))
            z_in = cache[new_vae][idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
            zw21 = cache["wan21"][idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
            u_star = wan21_to_u(zw21)
            d4_gt = cache["x_d4"][idx].to(device, dtype=torch.float32) if has_d4 else None

            want_aux = has_d4 or in_s2
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                if want_aux:
                    u_new, aux_enc = plugin.encode(backbone, z_in, t_phys=1, return_aux=True)
                    z_from_star, aux_dec = plugin.decode(backbone, u_star, t_phys=1, return_aux=True)
                else:
                    u_new = plugin.encode(backbone, z_in, t_phys=1, return_aux=False)
                    z_from_star = plugin.decode(backbone, u_star, t_phys=1, return_aux=False)
                    aux_enc = aux_dec = None
                z_self = plugin.decode(backbone, u_new, t_phys=1)

            std_t = plugin.endpoint.get_std_for_t(1)
            l_ali = _lat_dwt_loss_v4(lat_loss_fn, u_new, u_star, u_ones, w_u)
            l_dec_a = _lat_dwt_loss_v4(lat_loss_fn, z_from_star, z_in, std_t, ch_w)
            l_dec_s = _lat_dwt_loss_v4(lat_loss_fn, z_self, z_in, std_t, ch_w, w_dwt=0.0)

            l_aux = torch.zeros((), device=device)
            if d4_gt is not None:
                if aux_enc is not None:
                    l_aux = l_aux + aux_4x_rgb_sobel_loss(aux_enc, d4_gt)
                if aux_dec is not None:
                    l_aux = l_aux + aux_4x_rgb_sobel_loss(aux_dec, d4_gt)
                aux_val = float(l_aux.item())

            l_perc = torch.zeros((), device=device)
            if in_s2:
                h32, w32 = zw21.shape[-2] // 4, zw21.shape[-1] // 4
                sz32 = 8
                y32 = random.randint(0, max(0, h32 - sz32))
                x32 = random.randint(0, max(0, w32 - sz32))
                zw_c = _crop_lat(zw21[:1], 8, y32, x32, sz32)
                u_c = _crop_lat(u_to_wan21(u_new[:1]), 8, y32, x32, sz32)
                with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                    gt_rgb = dec_anchor.decode_raw(zw_c)[:, :, 0].float().clamp(-1.0, 1.0)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    u_rgb = dec_anchor.decode_grad(u_c)[:, :, 0]
                wg = 2.5 if new_vae == "dcae32" else (1.8 if new_vae in ("sdxl", "wan22") else 1.0)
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
                    lp_val, ds_val = 0.5 * (lp_val + lpz), 0.5 * (ds_val + dsz)
                    if d_on_self:
                        d_val = d_val_z
                if not has_d4:
                    d4_c = _make_d4_from_rgb_vid(gt_rgb.unsqueeze(2))
                    if aux_enc is not None:
                        l_aux = l_aux + 0.5 * aux_4x_rgb_sobel_loss(_crop_lat(aux_enc[:1], 4, y32, x32, sz32), d4_c)
                    aux_val = float(l_aux.item())

            loss = (0.70 if in_s2 else 1.0) * (1.0 * l_ali + 1.0 * l_dec_a + 0.40 * l_dec_s) + 0.45 * l_aux + 0.95 * l_perc

        else:
            hr_pools = [p for p in pools_3d if "384" in p[0]]
            lo_pools = [p for p in pools_3d if "384" not in p[0]]
            if hr_pools and (not lo_pools or random.random() < 0.55):
                p_name, cache, bs_s1 = random.choice(hr_pools)
            else:
                p_name, cache, bs_s1 = random.choice(lo_pools)
            has_d4 = "x_d4_u8" in cache
            bs = 1 if (in_s2 or args.smoke) else bs_s1
            idx = torch.randint(0, cache[new_vae].shape[0], (bs,))
            z_in = cache[new_vae][idx].to(device, dtype=torch.bfloat16)
            zw21 = cache["wan21"][idx].to(device, dtype=torch.bfloat16)
            u_star = wan21_to_u(zw21)
            d4_gt = (cache["x_d4_u8"][idx].to(device, dtype=torch.float32) / 127.5 - 1.0) if has_d4 else None

            want_aux = has_d4 or in_s2
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                if want_aux:
                    u_new, aux_enc, fm = plugin.encode(backbone, z_in, t_phys=33, align_ctx=ctx_to, return_aux=True, return_flow=True)
                    z_from_star, aux_dec = plugin.decode(backbone, u_star, t_phys=33, align_ctx=ctx_from, return_aux=True)
                else:
                    u_new, fm = plugin.encode(backbone, z_in, t_phys=33, align_ctx=ctx_to, return_aux=False, return_flow=True)
                    z_from_star = plugin.decode(backbone, u_star, t_phys=33, align_ctx=ctx_from, return_aux=False)
                    aux_enc = aux_dec = None
                z_self = None if (in_s2 and "384" in p_name) else plugin.decode(backbone, u_new, t_phys=33, align_ctx=ctx_from)
            fl_val = float(fm.item())

            std_t = plugin.endpoint.get_std_for_t(z_in.shape[2])
            l_ali = _lat_dwt_loss_v4(lat_loss_fn, u_new, u_star, u_ones, w_u)
            l_dec_a = _lat_dwt_loss_v4(lat_loss_fn, z_from_star, z_in, std_t, ch_w, t_mask=t_mask)
            l_dec_s = _lat_dwt_loss_v4(lat_loss_fn, z_self, z_in, std_t, ch_w, t_mask=t_mask, w_dwt=0.0) if z_self is not None else torch.zeros((), device=device)

            l_aux = torch.zeros((), device=device)
            if d4_gt is not None:
                if aux_enc is not None:
                    l_aux = l_aux + aux_4x_rgb_sobel_loss(aux_enc, d4_gt)
                if aux_dec is not None:
                    l_aux = l_aux + aux_4x_rgb_sobel_loss(aux_dec, d4_gt)
                aux_val = float(l_aux.item())

            l_perc = torch.zeros((), device=device)
            if in_s2:
                h32, w32 = zw21.shape[-2] // 4, zw21.shape[-1] // 4
                sz32 = 6
                y32 = random.randint(0, max(0, h32 - sz32))
                x32 = random.randint(0, max(0, w32 - sz32))
                zw_c = _crop_lat(zw21[:1], 8, y32, x32, sz32)
                u_c = _crop_lat(u_to_wan21(u_new[:1]), 8, y32, x32, sz32)
                with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                    gt_vid = dec_anchor.decode_raw(zw_c).float()[:, :, :33].clamp(-1.0, 1.0)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    u_vid = dec_anchor.decode_grad(u_c).float()[:, :, :33]
                tm = min(u_vid.shape[2], gt_vid.shape[2])
                # FULL-PHASE sampling across ALL 4 sub-frame phases (kills f01/f05 ghosting blind spot!)
                fs = _sample_full_phase_frames(tm, device)
                p2 = u_vid[:, :, fs].permute(0, 2, 1, 3, 4).reshape(-1, 3, u_vid.shape[-2], u_vid.shape[-1])
                g2 = gt_vid[:, :, fs].permute(0, 2, 1, 3, 4).reshape(-1, 3, gt_vid.shape[-2], gt_vid.shape[-1])
                l_perc, lp_val, ds_val, d_val = _v4_perceptual_vision_gan_loss(p2, g2, lpips_fn, dists_fn, lap_fn, disc, opt_d, step, gan_w, w_grid=0.6)
                dt_p = u_vid[:, :, 1:tm] - u_vid[:, :, : tm - 1]
                dt_g = gt_vid[:, :, 1:tm] - gt_vid[:, :, : tm - 1]
                l_perc = l_perc + 1.15 * F.l1_loss(dt_p, dt_g) + 0.35 * F.l1_loss(dt_p[:, :, 1:] - dt_p[:, :, :-1], dt_g[:, :, 1:] - dt_g[:, :, :-1])

                if not has_d4 and aux_enc is not None:
                    d4_c = _make_d4_from_rgb_vid(gt_vid[:, :, :tm])
                    l_aux = l_aux + 0.5 * aux_4x_rgb_sobel_loss(_crop_lat(aux_enc[:1], 4, y32, x32, sz32), d4_c)
                    aux_val = float(l_aux.item())

                if dec_self is not None and (step % 2 == 0):
                    t_self = 9 if new_vae == "wan22" else 3
                    z_c = _crop_lat(z_from_star[:1, :, :t_self], spec.spatial_stride, y32, x32, sz32)
                    with torch.amp.autocast("npu", dtype=torch.bfloat16):
                        z_vid = dec_self.decode_grad(z_c).float()
                    tm2 = min(z_vid.shape[2], gt_vid.shape[2])
                    fs2 = _sample_full_phase_frames(tm2, device)
                    p2s = z_vid[:, :, fs2].permute(0, 2, 1, 3, 4).reshape(-1, 3, z_vid.shape[-2], z_vid.shape[-1])
                    g2s = gt_vid[:, :, fs2].permute(0, 2, 1, 3, 4).reshape(-1, 3, gt_vid.shape[-2], gt_vid.shape[-1])
                    l_pz, lpz, dsz, _ = _v4_perceptual_vision_gan_loss(p2s, g2s, lpips_fn, dists_fn, lap_fn, None, None, step, 0.0, w_grid=0.6)
                    l_perc = l_perc + 0.85 * l_pz
                    lp_val, ds_val = 0.5 * (lp_val + lpz), 0.5 * (ds_val + dsz)

            loss = (0.70 if in_s2 else 1.0) * (1.0 * l_ali + 1.0 * l_dec_a + 0.40 * l_dec_s) + 0.50 * l_aux + 0.95 * l_perc

        loss.backward()
        torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.5)
        opt_g.step()
        ema.update(plugin)

        if step == 1 or step % 100 == 0 or step == s1_steps or step == tot_steps:
            ms_it = (time.time() - t0) * 1000.0 / step
            z_max = float(z_from_star.float().abs().max().item())
            st_tag = "S2" if in_s2 else "S1"
            print(
                f"[V5-Onboard:{new_vae}-{st_tag} {step:4d}/{tot_steps}] {p_name:9s} lr={lr_now:.2e} | "
                f"ali={l_ali.item():.3f} decA={l_dec_a.item():.3f} aux={aux_val:.3f} lp={lp_val:.3f} ds={ds_val:.3f} fl={fl_val:.2f} zmax={z_max:.1f} | {ms_it:.1f}ms/it",
                flush=True,
            )

    train_min = round((time.time() - t0) / 60.0, 2)
    ckpt = {"vae": new_vae, "config": cfg, "state": ema.state_dict(), "steps": tot_steps, "train_min": train_min}
    torch.save(ckpt, out_dir / f"plugin_v5_{new_vae}_ema.pt")
    print(f"[V5-Onboard:{new_vae}] DONE in {train_min:.2f} min! Saved plugin_v5_{new_vae}_ema.pt", flush=True)


# ==============================================================================
# 5. MODE 3: FULL-MOTION VISUAL PROOF GATE (WITH 5-FRAME DYNAMIC FILMSTRIPS!)
# ==============================================================================
def _save_5frame_motion_filmstrip(
    gt_vid: torch.Tensor,    # [1, 3, T, H, W] in [-1, 1]
    pred_vid: torch.Tensor,  # [1, 3, T, H, W] in [-1, 1]
    ora_vid: torch.Tensor,   # [1, 3, T, H, W] in [-1, 1]
    out_path: Path,
    title: str,
    frames=(1, 5, 8, 16, 24),
    panel_w: int = 440,
) -> None:
    """Save a 5-row vertical filmstrip (GT | UniLatent-V5 | Oracle) across f01/f05/f08/f16/f24!"""
    from eval_phase3_apps_dh import save_annotated_strip

    tmp_rows = []
    for f in frames:
        if f >= gt_vid.shape[2]:
            continue
        tp = out_path.with_suffix(f".f{f:02d}.tmp.jpg")
        p_f = float(-10.0 * torch.log10(((pred_vid[0, :, f] - ora_vid[0, :, f]) ** 2).mean().clamp_min(1e-10) / 4.0).item())
        save_annotated_strip(
            [
                (f"GT f{f:02d}", gt_vid[0, :, f]),
                (f"UniLatent-V5 f{f:02d} ({p_f:.1f}dB vs Ora)", pred_vid[0, :, f]),
                (f"Oracle f{f:02d}", ora_vid[0, :, f]),
            ],
            tp,
            banner=f"{title} | Frame {f:02d}/32",
            panel_w=panel_w,
        )
        tmp_rows.append(np.asarray(Image.open(tp).convert("RGB")))
        tp.unlink(missing_ok=True)
    if tmp_rows:
        grid = np.concatenate(tmp_rows, axis=0)
        tmp_out = out_path.with_suffix(".jpg.partial")
        Image.fromarray(grid).save(tmp_out, format="JPEG", quality=92)
        tmp_out.rename(out_path)


def _compute_per_frame_flicker_audit(pred: torch.Tensor, ora: torch.Tensor, gt: torch.Tensor) -> Dict[str, float]:
    """Compute exact per-frame PSNR (f0, f01, f05, f16, min, mean) AND temporal flicker ratio vs Oracle."""
    p = (pred[0].float().clamp(-1.0, 1.0) + 1.0) * 0.5  # [3, T, H, W] in [0, 1]
    o = (ora[0].float().clamp(-1.0, 1.0) + 1.0) * 0.5
    g = (gt[0].float().clamp(-1.0, 1.0) + 1.0) * 0.5
    T = min(p.shape[1], o.shape[1], g.shape[1])
    ps = [float(-10.0 * torch.log10(((p[:, t] - o[:, t]) ** 2).mean().clamp_min(1e-10)).item()) for t in range(T)]
    dt_p = (p[:, 1:T] - p[:, : T - 1]) - (g[:, 1:T] - g[:, : T - 1])
    dt_o = (o[:, 1:T] - o[:, : T - 1]) - (g[:, 1:T] - g[:, : T - 1])
    ratio = float(dt_p.abs().mean().item() / max(dt_o.abs().mean().item(), 1e-6))
    return {
        "psnr_mean": round(float(np.mean(ps)), 2),
        "psnr_min": round(float(np.min(ps)), 2),
        "psnr_min_f": int(np.argmin(ps)),
        "psnr_f00": round(ps[0], 2),
        "psnr_f01": round(ps[min(1, T - 1)], 2),
        "psnr_f05": round(ps[min(5, T - 1)], 2),
        "psnr_f16": round(ps[min(16, T - 1)], 2),
        "dt_err_vs_ora": round(ratio, 2),
    }


@torch.no_grad()
def run_eval_gate_v5(args: argparse.Namespace) -> None:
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

    backbone, plugins, cfg = load_v5_backbone_and_known(Path(args.pretrain_dir), device)
    for name, ckpt in parse_plugin_specs(args.plugins).items():
        plugins[name] = load_v5_plugin(ckpt, backbone, device)
    print(f"[V5-Gate] Loaded {len(plugins)} VAEs: {sorted(plugins.keys())}", flush=True)

    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    summary: Dict = {
        "ood_1024_2d": {},
        "ood_hr_3d": {},
        "curated_1024_2d": {},
        "curated_480p_3d": {},
        "curated_480p_motion_audit": {},
        "backbone_health": {},
        "scanline_grid_check": {},
    }

    # ---- 1. Quantitative 1024^2 OOD 2D Benchmark + Alive Backbone Audit ----
    v2d = [v for v in ["flux1", "wan21", "wan22", "sdxl", "sd21", "dcae32"] if v in plugins]
    c2d = _load_p1_2d_v3(v2d, split="ood", load_pixels=True)
    if args.smoke_eval:
        c2d = {k: v[:1] for k, v in c2d.items()}
    gt2d = c2d["pixels"].float()

    u0 = wan21_to_u(c2d["wan21"][:1].unsqueeze(2).to(device, dtype=torch.bfloat16))
    summary["backbone_health"] = _check_v5_health(backbone, u0)
    print(f"  [V5-Gate] 1024^2 OOD Alive Backbone Health: {summary['backbone_health']}", flush=True)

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
            print(f"  [V5-Gate:2D-1024] {src:7s}->{tgt:7s} | Ora: {m_ora['psnr']:.2f} / SS {m_ora['ssim']:.4f} / LP {m_ora['lpips']:.4f}", flush=True)
        del ad, ora
        gc.collect()
        torch.npu.empty_cache()

    # ---- 2. Bright Curated 1024^2 Torture Test (5-Panel 1:1 Zooms + Scanline & FFT Grid Audit) ----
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
        summary["scanline_grid_check"][k] = {"sdxl_dy_over_dx": round(dy_fs / (dx_fs + 1e-6), 2), "dcae_to_flux_grid": g_df}

        m_fw1 = compute_image_metrics(r_fw1, im, lpips_fn, device, batch_size=1)
        m_fw2 = compute_image_metrics(r_fw2, im, lpips_fn, device, batch_size=1)
        m_fs = compute_image_metrics(r_fs, im, lpips_fn, device, batch_size=1)
        m_df = compute_image_metrics(r_df, im, lpips_fn, device, batch_size=1)
        summary["curated_1024_2d"][k] = {"flux->wan21": m_fw1, "flux->wan22": m_fw2, "flux->sdxl": m_fs, "dcae32->flux": m_df}
        print(f"  [V5-Torture-2D {k}] FLUX->W21={m_fw1['psnr']:.2f}/{m_fw1['lpips']:.3f} | W22={m_fw2['psnr']:.2f}/{m_fw2['lpips']:.3f} | SDXL={m_fs['psnr']:.2f}/{m_fs['lpips']:.3f} (dy/dx={summary['scanline_grid_check'][k]['sdxl_dy_over_dx']:.2f}) | DCAE->FL={m_df['psnr']:.2f}/{m_df['lpips']:.3f} (grid={g_df})", flush=True)

        save_annotated_strip(
            [
                ("Ground Truth 1024^2", im[0]),
                (f"V5 FLUX->Wan2.1 ({m_fw1['psnr']:.2f}dB/LP {m_fw1['lpips']:.3f})", r_fw1[0]),
                (f"V5 FLUX->Wan2.2 ({m_fw2['psnr']:.2f}dB/LP {m_fw2['lpips']:.3f})", r_fw2[0]),
                (f"V5 FLUX->SDXL ({m_fs['psnr']:.2f}dB/LP {m_fs['lpips']:.3f})", r_fs[0]),
                (f"V5 DC-AE32->FLUX ({m_df['psnr']:.2f}dB/LP {m_df['lpips']:.3f})", r_df[0]),
            ],
            img_dir / f"v5_1024_{k}_full.jpg",
            banner=f"UniLatent-V5 (Alive 3-Scale+V4x+FiLM) 1024^2 | {k}",
            panel_w=460,
        )
        zs_sz = 320
        save_annotated_strip(
            [
                ("GT 1:1 Zoom (320px)", im[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
                (f"V5 FLUX->Wan2.1 ({m_fw1['psnr']:.1f}dB/LP {m_fw1['lpips']:.3f})", r_fw1[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
                (f"V5 FLUX->Wan2.2 ({m_fw2['psnr']:.1f}dB/LP {m_fw2['lpips']:.3f})", r_fw2[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
                (f"V5 FLUX->SDXL ({m_fs['psnr']:.1f}dB/LP {m_fs['lpips']:.3f})", r_fs[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
                (f"V5 DC-AE32->FLUX ({m_df['psnr']:.1f}dB/LP {m_df['lpips']:.3f})", r_df[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
            ],
            img_dir / f"v5_1024_{k}_zoom1to1.jpg",
            banner=f"UniLatent-V5 1:1 Pixel-Zoom Inspection | {k}",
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
            preds, flows = [], []
            for i in range(c3d[src].shape[0]):
                zs = c3d[src][i : i + 1].to(device, dtype=torch.bfloat16)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    u, fm = plugins[src].encode(backbone, zs, t_phys=33, align_ctx=ctx_s, return_flow=True)
                    zt = plugins[tgt].decode(backbone, u, t_phys=33, align_ctx=ctx_t)
                preds.append(zt.float().cpu())
                flows.append(float(fm.item()))
            rec = decode_video_latents_bs1(ad, torch.cat(preds, dim=0), t_phys=33)
            m_ora = compute_video_metrics(rec, ora, lpips_fn)
            m_gt = compute_video_metrics(rec, gt3d, lpips_fn)
            summary["ood_hr_3d"][f"{src}->{tgt}"] = {"vs_oracle": m_ora, "vs_gt": m_gt, "flow_lat_px": round(float(np.mean(flows)), 3)}
            print(f"  [V5-Gate:3D-480p] {src:10s}->{tgt:10s} | Ora: {m_ora['psnr']:.2f} / SS {m_ora['ssim']:.4f} / tP {m_ora['tpsnr']:.2f} / LP {m_ora['lpips']:.4f} | flow={np.mean(flows):.2f}px", flush=True)
        del ad, ora
        gc.collect()
        torch.npu.empty_cache()

    if not args.smoke_eval:
        # ---- 4. Bright Curated 480x832x33f Video Proof + Mandatory 5-Frame Dynamic Filmstrips! ----
        vid_dir = out_dir / "gate_3d_480p"
        vid_dir.mkdir(parents=True, exist_ok=True)
        cur_keys = ["v01_girl_eggs", "v05_alpine_train", "v03_florence_tower"]
        vids49 = {k: load_curated_video(CURATED_DIR / "videos" / f"{k}.mp4", 49, (480, 832)) for k in cur_keys if (CURATED_DIR / "videos" / f"{k}.mp4").exists()}
        vids = {k: v[:, :, :33] for k, v in vids49.items()}
        vid_routes = [
            ("hunyuan", "wan21", "Unseen Hunyuan -> Anchor Wan 2.1"),
            ("cogvideox", "wan21", "Known CogVideoX -> Anchor Wan 2.1"),
            ("wan22", "wan21", "Known Wan 2.2 (16x) -> Anchor Wan 2.1 (8x)"),
            ("minimax_h3", "wan21", "Unseen 2.6B H3 -> Anchor Wan 2.1"),
            ("minimax_h3", "hunyuan", "UNSEEN-to-UNSEEN: H3 -> Hunyuan"),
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
                summary["curated_480p_motion_audit"][f"{src}->{tgt}"] = {}
                for ci, k in enumerate(vids.keys()):
                    zs = z_cur[src][k].to(device, dtype=torch.bfloat16)
                    with torch.amp.autocast("npu", dtype=torch.bfloat16):
                        zt = plugins[tgt].decode(backbone, plugins[src].encode(backbone, zs, t_phys=33, align_ctx=ctx_s), t_phys=33, align_ctx=ctx_t)
                    rec = decode_video_latents_bs1(ad_t, zt.float().cpu(), 33)
                    m = compute_video_metrics(rec, ora_cur[tgt][k], lpips_fn)
                    ms.append(m)
                    ma = _compute_per_frame_flicker_audit(rec, ora_cur[tgt][k], vids[k])
                    summary["curated_480p_motion_audit"][f"{src}->{tgt}"][k] = ma
                    save_annotated_strip(
                        [
                            ("Ground Truth 480p", vids[k][0, :, 16]),
                            (f"UniLatent-V5 ({m['psnr']:.2f}dB / SS {m['ssim']:.3f} / LP {m['lpips']:.3f})", rec[0, :, 16]),
                            (f"{tgt} Oracle", ora_cur[tgt][k][0, :, 16]),
                        ],
                        vid_dir / f"v5_{src}_to_{tgt}_{k}_f16.jpg",
                        banner=f"UniLatent-V5 Alive FiLM Gate: {desc} | {k}",
                        panel_w=560,
                    )
                    if ci < 2:
                        _save_5frame_motion_filmstrip(
                            vids[k], rec, ora_cur[tgt][k],
                            vid_dir / f"v5_{src}_to_{tgt}_{k}_motion5f.jpg",
                            title=f"UniLatent-V5 Motion Audit: {desc} | {k}",
                        )
                        save_side_by_side_mp4(
                            [("Ground Truth", vids[k]), (f"UniLatent-V5 ({m['psnr']:.1f}dB)", rec), (f"{tgt} Oracle", ora_cur[tgt][k])],
                            vid_dir / f"v5_{src}_to_{tgt}_{k}.mp4",
                            banner=f"UniLatent-V5: {desc} | {k}",
                        )
                summary["curated_480p_3d"][f"{src}->{tgt}"] = {
                    "mean_psnr": round(float(np.mean([x["psnr"] for x in ms])), 2),
                    "mean_ssim": round(float(np.mean([x["ssim"] for x in ms])), 4),
                    "mean_tpsnr": round(float(np.mean([x["tpsnr"] for x in ms])), 2),
                    "mean_lpips": round(float(np.mean([x["lpips"] for x in ms])), 4),
                }
                print(f"  [V5-Curated-3D] {src}->{tgt}: {summary['curated_480p_3d'][f'{src}->{tgt}']} | v01_motion={summary['curated_480p_motion_audit'][f'{src}->{tgt}'].get('v01_girl_eggs')}", flush=True)
            del ad_t
            gc.collect()
            torch.npu.empty_cache()

    out_j = out_dir / "v5_quality_gate_summary.json"
    tmp = out_j.with_suffix(".json.partial")
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.rename(out_j)
    print(f"[V5-Gate] ALL DONE! Saved {out_j}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["pretrain_v5", "onboard_v5", "eval_gate_v5"])
    ap.add_argument("--pretrain-dir", default="runs/v5_backbone")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--new-vae", default="flux1")
    ap.add_argument("--plugins", nargs="*", default=[])
    ap.add_argument("--s1-steps", type=int, default=6000)
    ap.add_argument("--s2-steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=2.4e-4)
    ap.add_argument("--base-dim", type=int, default=256)
    ap.add_argument("--ctx-dim", type=int, default=384)
    ap.add_argument("--sub-dim", type=int, default=112)
    ap.add_argument("--film-code-dim", type=int, default=48)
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

    if args.mode == "pretrain_v5":
        run_pretrain_v5(args)
    elif args.mode == "onboard_v5":
        run_onboard_v5(args)
    else:
        run_eval_gate_v5(args)


if __name__ == "__main__":
    main()
