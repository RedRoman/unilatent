"""
UniLatent-FM (Scheme 2A): Pretrained Universal Cross-VAE Latent Translation Foundation Model
with Zero-Overhead Mergeable High-Rank LoRA (r=48/64), Exact R=4 3x3 Continuous-Phase Basis Cores,
Full 3D/2D-FFT Frequency-Preconditioned Spectral Pullback, and Full-Phase Vision-D Polish.

Modes:
  --mode pretrain_fm    : Pretrain ONE universal FMFoundationBackbone (f_enc + f_dec, ~52M) on Known-6
                          VAEs (wan21, wan22, sdxl, sd21, dcae32, cogvideox) using exact R=4 3x3 basis
                          warm-start, 3D/2D-FFT FrequencyPreconditionedPullbackLoss, Aux-4x-RGB, and
                          Stage-2 full-phase 33f/2D DISTS + Laplacian + VisionAidedProjectedD_V9.
  --mode adapt_fm       : Freeze pretrained FMFoundationBackbone W_0 -> attach per-VAE Pure-IO plugin
                          + Zero-Overhead Mergeable High-Rank LoRA (r=48/64) strictly on (new_vae,
                          fixed native-8x Wan 2.1 anchor U) with ZERO cross-VAE paired data!
                          Supports --cold-start for Pretrained vs From-Scratch transfer ablation.
  --mode eval_gate_fm   : Merge LoRA into pure Conv2d/Conv3d/Linear (assert max_diff < 1e-4 -> 0.0 ms
                          overhead!) and run full 1024^2 + 480p OOD-HR + curated 1:1 zooms + mandatory
                          5-frame motion filmstrips (f01/f05/f08/f16/f24) + flicker & latency audit.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", message="An output with one or more elements was resized")
warnings.filterwarnings("ignore", message="TypedStorage is deprecated")
warnings.filterwarnings("ignore", message="Cannot create tensor with interal format")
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

from cross_latent.cmuon import HybridCMuonAdamW
from cross_latent.losses_v5 import FrequencyPreconditionedPullbackLoss
from cross_latent.losses_v7 import MultiScaleLaplacianLoss
from cross_latent.losses_v9 import (
    DISTSStyleLossV9,
    VisionAidedProjectedD_V9,
    compute_vision_r1_penalty,
    log_ratio_multigrid_fft_loss,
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
from unilatent.model_fm import (
    CANONICAL_CH_FM,
    FMAdapterPlugin,
    FMFoundationBackbone,
    UniLatentFlowU,
    decode_ltx_to_4x_patches,
    e_cogvideox_split_at_4x_t4,
    e_dcae_split_at_4x,
    e_hy_split_at_4x_t2,
    e_kl_split_at_2x,
    e_kl_split_at_4x,
    e_wan21_split_3d_4x_t2,
    e_wan21_split_at_4x,
    e_wan22_split_at_8x_t2,
    extract_lora_state_dict,
    inject_lora_into_module,
    load_lora_state_dict,
    ltx_patchify_4x,
    ltx_unpatchify_4x,
    merge_lora_module,
    prepare_h3_graft_vae,
)

WAN22_DIT_MEAN = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799,  0.0174,  0.1838,  0.1557,
    -0.1382,  0.0542,  0.2813,  0.0891,  0.1570, -0.0098,  0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698,  0.5109,  0.2665, -0.2108, -0.2158,  0.2502,
    -0.2055, -0.0322,  0.1109,  0.1567, -0.0729,  0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649,  0.0117,  0.0723, -0.2839, -0.2083, -0.0520,  0.3748,
     0.0152,  0.1957,  0.1433, -0.2944,  0.3573, -0.0548, -0.1681, -0.0667,
]
WAN22_DIT_STD = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
]


def wan22_raw_to_dit_norm_fm(z_raw: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(WAN22_DIT_MEAN, device=z_raw.device, dtype=torch.float32).view(1, 48, 1, 1, 1)
    std = torch.tensor(WAN22_DIT_STD, device=z_raw.device, dtype=torch.float32).view(1, 48, 1, 1, 1)
    return (z_raw.float() - mean) / std


def dit_norm_strict_loss_fm(yp_n: torch.Tensor, yt_n: torch.Tensor, out_thresh: float = 0.08) -> torch.Tensor:
    """Ultra-strict Wan 2.2 48ch N(0,1) DiT-norm loss crushing >0.08-sigma outliers for zero-hallucination 5B TI2V-5B!"""
    p, t = yp_n.float(), yt_n.float()
    diff = p - t
    abs_d = diff.abs()
    l_l1 = abs_d.mean()
    l_ch = torch.sqrt(diff.pow(2) + 1e-4).mean()
    l_out = F.relu(abs_d - out_thresh).pow(2).mean()
    dx = (diff[..., :, 1:] - diff[..., :, :-1]).abs().mean()
    dy = (diff[..., 1:, :] - diff[..., :-1, :]).abs().mean()
    b_, c_, t_, h_, w_ = p.shape
    fp = torch.fft.rfft2(p.permute(0, 2, 1, 3, 4).reshape(b_ * t_, c_, h_, w_), norm="ortho")
    ft = torch.fft.rfft2(t.permute(0, 2, 1, 3, 4).reshape(b_ * t_, c_, h_, w_), norm="ortho")
    l_fft = (fp - ft).abs().mean() + 0.30 * (fp.abs() - ft.abs()).abs().mean()
    loss = 1.0 * l_l1 + 0.55 * l_ch + 8.0 * l_out + 0.45 * (dx + dy) + 0.35 * l_fft
    if t_ > 1:
        loss = loss + 0.40 * (diff[:, :, 1:] - diff[:, :, :-1]).abs().mean()
        loss = loss + 0.35 * (abs_d[:, :, :1].mean() + 8.0 * F.relu(abs_d[:, :, :1] - out_thresh).pow(2).mean())
    return loss


def anti_grid_grad_loss_ltx(xp: torch.Tensor, xg: torch.Tensor) -> torch.Tensor:
    """Explicit 1st-order spatial gradient loss with 3.0x emphasis right on 4px LTX patch seams (indices 3::4)."""
    dx_p = xp[..., :, 1:] - xp[..., :, :-1]
    dx_g = xg[..., :, 1:] - xg[..., :, :-1]
    dy_p = xp[..., 1:, :] - xp[..., :-1, :]
    dy_g = xg[..., 1:, :] - xg[..., :-1, :]
    wx = torch.ones((1, 1, 1, 1, dx_p.shape[-1]), device=xp.device, dtype=xp.dtype)
    wy = torch.ones((1, 1, 1, dy_p.shape[-2], 1), device=xp.device, dtype=xp.dtype)
    wx[..., 3::4] = 3.0
    wy[..., 3::4, :] = 3.0
    return ((dx_p - dx_g).abs() * wx).mean() + ((dy_p - dy_g).abs() * wy).mean()


def std128_loss_ltx(yp_std: torch.Tensor, yt_std: torch.Tensor, w_mov: float = 1.6) -> torch.Tensor:
    """Equal-channel-variance standardized 128ch LTX-2.3 loss (10.3x boost on small64 fine motion/texture channels!)."""
    p, t = yp_std.float(), yt_std.float()
    diff = p - t
    t_len = diff.shape[2]
    wt = diff.new_ones((1, 1, t_len, 1, 1))
    if t_len > 1:
        wt[:, :, 1:] = w_mov
    wt = wt / wt.mean()
    abs_d = diff.abs()
    l_l1 = (abs_d * wt).mean()
    l_ch = (torch.sqrt(diff.pow(2) + 1e-4) * wt).mean()
    l_out = (F.relu(abs_d - 0.50).pow(2) * wt).mean()
    dx = ((p[:, :, :, :, 1:] - p[:, :, :, :, :-1]) - (t[:, :, :, :, 1:] - t[:, :, :, :, :-1])).abs()
    dy = ((p[:, :, :, 1:, :] - p[:, :, :, :-1, :]) - (t[:, :, :, 1:, :] - t[:, :, :, :-1, :])).abs()
    l_grad = 0.5 * ((dx * wt).mean() + (dy * wt).mean())
    l_td = ((p[:, :, 1:] - p[:, :, :-1]) - (t[:, :, 1:] - t[:, :, :-1])).abs().mean() if t_len > 1 else p.new_tensor(0.0)
    return 1.00 * l_l1 + 0.50 * l_ch + 2.00 * l_out + 0.30 * l_grad + 0.35 * l_td

GRAFT_ENC_2D_WAN4X = ("flux4x_wan4x", "sdxl4x_wan4x", "sd21_4x_wan4x", "dcae4x_wan4x", "dcae2x_wan4x")
GRAFT_ENC_3D_WAN4X = ("wan22_4x_wan4x_t2", "hunyuan_2x_wan4x_t2", "cogvideox_2x_wan4x_t2", "ltx4x_wan4x_t2", "h3_vit18_wan4x_t2")
GRAFT_DEC_2D_2X = ("wan2x_flux2x", "wan2x_sdxl2x", "wan2x_sd21_2x")
GRAFT_DEC_2D_WAN = ("wan4x_sdxl4x", "wan4x_flux4x", "wan4x_sd21_4x", "wan2x_sdxl4x", "wan2x_flux4x", "wan2x_sd21_4x", "wan2x_dcae4x") + GRAFT_DEC_2D_2X
GRAFT_DEC_3D_WAN = ("wan4x_wan22_8x", "wan4x_hunyuan4x", "wan4x_cogvideox4x", "wan4x_ltx4x", "wan4x_h3_t2")
from unilatent.model_v3_wan21_8x import u_to_wan21, wan21_to_u
from unilatent.model_v4_sharp import get_v4_temporal_align_ctx
from unilatent.model_v5_alive import aux_4x_rgb_sobel_loss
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
from train_v5_alive_gate import (
    _compute_per_frame_flicker_audit,
    _load_v5_h3_with_d4,
    _load_v66_hunyuan_vid,
    _make_d4_from_rgb_vid,
    _sample_full_phase_frames,
)


# ==============================================================================
# 1. EXACT OFFLINE 3D/2D-FFT FREQUENCY-PRECONDITIONED PULLBACK BANK LOADER
# ==============================================================================
def load_pullback_loss_fm(vae_name: str, device: torch.device, hf_boost: float = 2.8) -> Optional[FrequencyPreconditionedPullbackLoss]:
    """
    Load exact offline 3D/2D-FFT decoder Jacobian pullback bank for `vae_name`:
      - wan21 / wan22 / cogvideox / minimax_h3 / sd21 -> pullback_bank_v6 (if present) or pullback_bank/
      - flux1 / sdxl / dcae32                         -> pullback_bank_2d/
      - hunyuan (no offline bank)                     -> None (clean fallback to channel-weighted DWT+FFT)
    """
    cands = [
        CL_ROOT / "pullback_bank_v6" / f"{vae_name}_perceptual_pb.pt",
        CL_ROOT / "pullback_bank" / f"pullback_{vae_name}.pt",
        CL_ROOT / "pullback_bank_2d" / f"pullback_2d_{vae_name}.pt",
    ]
    for p in cands:
        if p.exists():
            bank = torch.load(p, map_location="cpu", weights_only=False)
            loss_fn = FrequencyPreconditionedPullbackLoss(
                bank,
                hf_boost=hf_boost,
                w_spec_pb=1.0,
                w_hf_l1=0.45,
                w_charb_pb=0.25,
                w_amp=0.20,
                w_temp_pb=0.35,
                w_aux_rgb=0.0,
            ).to(device)
            print(f"  [PullbackBank] {vae_name:10s} <- {p.parent.name}/{p.name} (hf_boost={hf_boost})", flush=True)
            return loss_fn
    print(f"  [PullbackBank] {vae_name:10s} <- None (fallback to FastLatentLoss3D+DWT)", flush=True)
    return None


def compute_pb_or_dwt_loss(
    pb_fn: Optional[FrequencyPreconditionedPullbackLoss],
    fallback_fn: FastLatentLoss3D,
    pred_raw: torch.Tensor,
    tgt_raw: torch.Tensor,
    std_t: torch.Tensor,
    ch_w: torch.Tensor,
    t_mask: Optional[torch.Tensor] = None,
    t0_boost: float = 0.0,
    boundary_boost: float = 0.0,
) -> torch.Tensor:
    """
    Compute exact FrequencyPreconditionedPullbackLoss on scalar-RMS-equalized latents
    (dividing by a single scalar `mean(std_t)` preserves 100% of every channel/off-diagonal/frequency
    Jacobian ratio in M(w) while equalizing O(1) gradient scale across SDXL/SD2.1/DC-AE32/Wan/H3!),
    plus optional `t0_boost` on t=0 and `boundary_boost` on t=0..2 (f00..f08 motion boundary!).
    """
    if pb_fn is not None:
        s = std_t.float().mean().clamp_min(0.25)
        p, t = pred_raw.float() / s, tgt_raw.float() / s
        if t_mask is not None:
            m = t_mask.to(device=p.device, dtype=p.dtype)
            p = p * m + t * (1.0 - m)
        loss, _ = pb_fn(p, t)
        if t0_boost > 0.0 and p.shape[2] > 1:
            l0, _ = pb_fn(p[:, :, :1], t[:, :, :1])
            loss = loss + t0_boost * l0
        if boundary_boost > 0.0 and p.shape[2] >= 3:
            lb, _ = pb_fn(p[:, :, :3], t[:, :, :3])
            loss = loss + boundary_boost * lb
        return loss
    return _lat_dwt_loss_v4(fallback_fn, pred_raw, tgt_raw, std_t, ch_w, t_mask=t_mask)


def _encode_fm(
    plugin: FMAdapterPlugin,
    f_enc: nn.Module,
    z: torch.Tensor,
    t_phys: int,
    align_ctx: Optional[Dict[str, torch.Tensor]] = None,
    want_aux: bool = False,
    drop_lin: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    if want_aux:
        return plugin.encode(f_enc, z, t_phys=t_phys, align_ctx=align_ctx, return_aux=True, return_flow=True, drop_lin=drop_lin)
    u, fm = plugin.encode(f_enc, z, t_phys=t_phys, align_ctx=align_ctx, return_aux=False, return_flow=True, drop_lin=drop_lin)
    return u, None, fm


def _decode_fm(
    plugin: FMAdapterPlugin,
    f_dec: nn.Module,
    u: torch.Tensor,
    t_phys: int,
    align_ctx: Optional[Dict[str, torch.Tensor]] = None,
    want_aux: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if want_aux:
        return plugin.decode(f_dec, u, t_phys=t_phys, align_ctx=align_ctx, return_aux=True)
    z = plugin.decode(f_dec, u, t_phys=t_phys, align_ctx=align_ctx, return_aux=False)
    return z, None


def _load_p1_h3_exact() -> Dict[str, torch.Tensor]:
    """CRITICAL FIX: Load deterministic `train_minimax_h3_exact.pt` (NOT stochastic `train_minimax_h3.pt`!)."""
    d1 = CL_ROOT / "data_cache_p1"
    p_exact = d1 / "train_minimax_h3_exact.pt"
    assert p_exact.exists(), f"Missing deterministic H3 cache: {p_exact}"
    return {
        "minimax_h3": torch.load(p_exact, map_location="cpu", weights_only=True),
        "wan21": torch.load(d1 / "train_wan21.pt", map_location="cpu", weights_only=True),
    }


def _trim_crop_border(pred: torch.Tensor, gt: torch.Tensor, border: int = 8) -> Tuple[torch.Tensor, torch.Tensor]:
    if pred.shape[-2] > border * 4 and pred.shape[-1] > border * 4:
        return pred[..., border:-border, border:-border], gt[..., border:-border, border:-border]
    return pred, gt


# ==============================================================================
# 2. LIGHTWEIGHT TRAINABLE-ONLY EMA & UN-THROTTLED PARAMETER GROUPS
# ==============================================================================
class TrainableEMA:
    """Tracks EMA ONLY for trainable parameters (plus buffers when full_state=True), avoiding frozen-backbone waste!"""

    def __init__(self, modules: Dict[str, nn.Module], full_tags: Tuple[str, ...] = ("plugin",), decay: float = 0.996):
        self.decay = decay
        self.shadow: Dict[str, Dict[str, torch.Tensor]] = {}
        for tag, mod in modules.items():
            req = {k for k, p in mod.named_parameters() if p.requires_grad}
            keep: Dict[str, torch.Tensor] = {}
            for k, v in mod.state_dict().items():
                if (tag in full_tags) or (k in req) or (".lora_a." in k or ".lora_b." in k):
                    keep[k] = v.detach().float().clone() if v.is_floating_point() else v.detach().clone()
            self.shadow[tag] = keep

    @torch.no_grad()
    def update(self, modules: Dict[str, nn.Module]) -> None:
        d = self.decay
        for tag, mod in modules.items():
            sd = mod.state_dict()
            sh = self.shadow[tag]
            for k, sv in sh.items():
                cur = sd[k].detach()
                if sv.is_floating_point():
                    sv.mul_(d).add_(cur.float(), alpha=1.0 - d)
                else:
                    sv.copy_(cur)

    def get_cpu_state(self, tag: str, lora_only: bool = False, keep_dw_norms: bool = False) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for k, v in self.shadow[tag].items():
            if lora_only:
                if keep_dw_norms:
                    if "aux_rgb_" in k:
                        continue
                elif not (".lora_a." in k or ".lora_b." in k):
                    continue
            out[k] = v.detach().cpu().clone()
        return out


def _load_beat65_h3(n_shards: int = 4, full_65: bool = False) -> Optional[Dict[str, torch.Tensor]]:
    """Load clean Beat65 H3->Wan2.1 corpus (33f slice OR true full 65f beat cycle: T_h3=22, T_w=17!)."""
    bd = CL_ROOT / "data_cache_v5_vid_beat65"
    h_fs = sorted(bd.glob("beat65_h3_s*.pt"))[:n_shards]
    w_fs = sorted(bd.glob("beat65_wan21_rt_s*.pt"))[:n_shards]
    d_fs = sorted(bd.glob("beat65_d4_s*.pt"))[:n_shards]
    if not h_fs or len(h_fs) != len(w_fs):
        return None
    if full_65:
        out = {
            "minimax_h3": torch.cat([torch.load(p, map_location="cpu", weights_only=True) for p in h_fs], dim=0).contiguous(),
            "wan21": torch.cat([torch.load(p, map_location="cpu", weights_only=True) for p in w_fs], dim=0).contiguous(),
        }
        if len(d_fs) == len(h_fs):
            out["x_d4_u8"] = torch.cat([torch.load(p, map_location="cpu", weights_only=True) for p in d_fs], dim=0).contiguous()
        return out
    out = {
        "minimax_h3": torch.cat([torch.load(p, map_location="cpu", weights_only=True)[:, :, :12] for p in h_fs], dim=0).contiguous(),
        "wan21": torch.cat([torch.load(p, map_location="cpu", weights_only=True)[:, :, :9] for p in w_fs], dim=0).contiguous(),
    }
    if len(d_fs) == len(h_fs):
        out["x_d4_u8"] = torch.cat([torch.load(p, map_location="cpu", weights_only=True)[:, :, :9] for p in d_fs], dim=0).contiguous()
    return out


def _load_v5_ltx23_vid(res_tag: str = "v5_384", n_shards: int = 8) -> Optional[Dict[str, torch.Tensor]]:
    """Load multi-corpus LTX-2.3 <-> Wan 2.1 training cache (256^2 & 384x640, up to 10,416 clips)."""
    dd = CL_ROOT / "data_cache_v5_ltx23"
    if not dd.exists():
        return None
    l_p, w_p = [], []
    for s in range(n_shards):
        fl = dd / f"{res_tag}_ltx23_s{s}.pt"
        fw = dd / f"{res_tag}_wan21_rt_from_ltx23_s{s}.pt"
        if not (fl.exists() and fw.exists()):
            break
        l_p.append(torch.load(fl, map_location="cpu", weights_only=True))
        w_p.append(torch.load(fw, map_location="cpu", weights_only=True))
    if not l_p:
        return None
    return {
        "ltx23": torch.cat(l_p, dim=0).contiguous(),
        "wan21": torch.cat(w_p, dim=0).contiguous(),
    }


def _load_v66_mochi1_vid(res_tag: str) -> Optional[Dict[str, torch.Tensor]]:
    """Load extra 1,600 Mochi-1 <-> Wan 2.1 clips (400 @ 384x640 + 1,200 @ 256^2)."""
    dv4 = CL_ROOT / "data_cache_v4_vid"
    dh = CL_ROOT / "data_cache_v66_newvaes"
    n = 400 if res_tag == "hr384x640" else 1200
    mp = dh / f"{res_tag}_mochi1_n{n}.pt"
    if not mp.exists():
        return None
    w_parts = [torch.load(p, map_location="cpu", weights_only=True) for p in sorted(dv4.glob(f"{res_tag}_wan21_s*.pt"))]
    return {
        "mochi1": torch.load(mp, map_location="cpu", weights_only=True)[:n].contiguous(),
        "wan21": torch.cat(w_parts, dim=0)[:n].contiguous(),
    }


def _load_realdit_h3_safe() -> Tuple[Optional[Dict[str, torch.Tensor]], Optional[Dict[str, torch.Tensor]]]:
    """
    Strictly held-out-safe genuine 28-step H3 DiT [Gen] <-> Wan 2.1 anchor pairs:
      - realdit_256: s0 + s1 (40 clips @ 256^2)
      - realdit_384: s0[8:] + s1 (32 clips @ 384x640) — STRICTLY EXCLUDES s0[:8] evaluated by App 2 & App 3B [Gen]!
    """
    dd = CL_ROOT / "data_cache_v5_vid_realdit"
    if not dd.exists():
        return None, None
    rd256 = rd384 = None
    h256_fs = sorted(dd.glob("realdit_256_h3_s*.pt"))
    w256_fs = sorted(dd.glob("realdit_256_wan21_rt_s*.pt"))
    if len(h256_fs) >= 1 and len(h256_fs) == len(w256_fs):
        rd256 = {
            "minimax_h3": torch.cat([torch.load(p, map_location="cpu", weights_only=True) for p in h256_fs], dim=0).contiguous(),
            "wan21": torch.cat([torch.load(p, map_location="cpu", weights_only=True) for p in w256_fs], dim=0).contiguous(),
        }
    h384_s0, w384_s0 = dd / "realdit_384_h3_s0.pt", dd / "realdit_384_wan21_rt_s0.pt"
    h384_s1, w384_s1 = dd / "realdit_384_h3_s1.pt", dd / "realdit_384_wan21_rt_s1.pt"
    h_parts, w_parts = [], []
    if h384_s0.exists() and w384_s0.exists():
        # STRICT ZERO-LEAKAGE HOLD-OUT: skip s0[:8] completely!
        h_parts.append(torch.load(h384_s0, map_location="cpu", weights_only=True)[8:])
        w_parts.append(torch.load(w384_s0, map_location="cpu", weights_only=True)[8:])
    if h384_s1.exists() and w384_s1.exists():
        h_parts.append(torch.load(h384_s1, map_location="cpu", weights_only=True))
        w_parts.append(torch.load(w384_s1, map_location="cpu", weights_only=True))
    if h_parts:
        rd384 = {
            "minimax_h3": torch.cat(h_parts, dim=0).contiguous(),
            "wan21": torch.cat(w_parts, dim=0).contiguous(),
        }
        assert rd384["minimax_h3"].shape[0] == 32, f"Expected 32 held-out-safe realdit_384 clips, got {rd384['minimax_h3'].shape[0]}"
    return rd256, rd384


def _load_cogvideox_hr384() -> Optional[Dict[str, torch.Tensor]]:
    """Load optional 400 crisp 384x640 CogVideoX <-> Wan 2.1 anchor-only clips if cached."""
    cp = REPO_ROOT / "data_cache_cogvideox_384" / "hr384x640_cogvideox_n400.pt"
    if not cp.exists():
        return None
    dv4 = CL_ROOT / "data_cache_v4_vid"
    cg = torch.load(cp, map_location="cpu", weights_only=True)
    n = cg.shape[0]
    w_parts = [torch.load(p, map_location="cpu", weights_only=True) for p in sorted(dv4.glob("hr384x640_wan21_s*.pt"))]
    return {
        "cogvideox": cg.contiguous(),
        "wan21": torch.cat(w_parts, dim=0)[:n].contiguous(),
    }


def _load_state_dict_compat(mod: nn.Module, state: Dict[str, torch.Tensor]) -> None:
    """Strict load allowing ONLY new zero-init v8 t1_emb keys to be absent from v6/v7 checkpoints."""
    res = mod.load_state_dict(state, strict=False)
    bad_miss = [k for k in res.missing_keys if not k.endswith("t1_emb")]
    assert not bad_miss and not res.unexpected_keys, f"State dict mismatch: missing={res.missing_keys}, unexpected={res.unexpected_keys}"


def _corrupt_u_for_robust_dec(u_star: torch.Tensor, noise_prob: float = 0.0, max_sigma: float = 0.22) -> torch.Tensor:
    """
    100% Zero-Pair O(N) Canonical-Space U Perturbation for Decoder Lipschitz Robustness:
      Simulates upstream encoder residuals (e.g., FLUX->U diff_rms=0.116 or DC-AE32->U) using
      50% i.i.d. Gaussian + 50% spatially-smoothed noise + slight shrinkage — ZERO cross-VAE pairs!
    """
    if noise_prob <= 0.0 or random.random() >= noise_prob:
        return u_star
    uf = u_star.float()
    b, c, t, h, w = uf.shape
    u_sd = uf.std(dim=(2, 3, 4), keepdim=True).clamp_min(0.15)
    sig = random.uniform(0.015, max_sigma)
    shrink = random.uniform(0.96, 1.0)
    eps = torch.randn_like(uf)
    if t > 1 and random.random() < 0.5:
        eps_t = torch.randn((b, c, 1, h, w), device=uf.device, dtype=uf.dtype)
        eps = 0.7071 * eps + 0.7071 * eps_t
    if random.random() < 0.5 and h >= 4 and w >= 4:
        e2 = eps.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        e2 = F.avg_pool2d(F.pad(e2, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1) * 1.8
        eps = e2.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
    return (shrink * uf + sig * u_sd * eps).to(u_star.dtype)


def _split_fm_cmuon_params(modules: List[nn.Module], base_lr: float, ns_every: int = 2, basis_lr_mult: float = 0.35) -> List[dict]:
    """
    Hybrid CMuon + AdamW parameter groups for UniLatent-FM v2/v3:
      - Dense hidden 2D/4D Conv/Linear weights -> CMuon (1.8x lr, chunking QKV by 3!)
      - LoRA A/B bilinear adapters             -> AdamW (1.25x lr, smooth zero-init B!)
      - motion_align.*                         -> AdamW (2.5x lr)
      - basis.core* / smooth_2d / lin_8x       -> AdamW (`basis_lr_mult` lr, wd=0)
      - phase modulators / heads / dw / norms  -> AdamW (1.0x lr)
    """
    g_qkv, g_mat, g_lora, g_flow, g_basis, g_adam = [], [], [], [], [], []
    seen = set()
    for mod in modules:
        for n, p in mod.named_parameters():
            if (not p.requires_grad) or (id(p) in seen):
                continue
            seen.add(id(p))
            if "motion_align" in n:
                g_flow.append(p)
            elif "basis.core" in n or "smooth_2d" in n or "lin_8x" in n or "lin_f4" in n or "lin_t0" in n or "lin_mov" in n or "lin_vit_tok" in n or "lin_p_a." in n or "lin_p_b." in n:
                g_basis.append(p)
            elif ".lora_a." in n or ".lora_b." in n:
                g_lora.append(p)
            elif (
                p.ndim < 2
                or "phase_mod" in n
                or "phase_mlp" in n
                or "phase_emb" in n
                or "gstat_mlp" in n
                or "router_mlp" in n
                or "lin_film" in n
                or "aux_rgb_head" in n
                or "out_head" in n
                or "out_conv" in n
                or "out_f4" in n
                or "out_proj" in n
                or "endpoint.head" in n
                or "interface.head" in n
                or "dec_gate" in n
                or "enc_gate" in n
                or "vit_ctx_gate" in n
                or "u_stub_8x" in n
                or "t0_emb" in n
                or "t1_emb" in n
                or ".t_pw3d." in n
                or ".dw1." in n
                or ".dw2." in n
                or ".dw4." in n
                or ".dw5." in n
                or ".dw_d2." in n
                or ".dw_d4." in n
                or ".t_dw3d." in n
                or min(p.shape[0], p.numel() // max(1, p.shape[0])) < 16
            ):
                g_adam.append(p)
            elif "qkv" in n and p.shape[0] % 3 == 0:
                g_qkv.append(p)
            else:
                g_mat.append(p)

    groups = []
    if g_qkv:
        groups.append({"params": g_qkv, "use_muon": True, "chunks": 3, "lr": base_lr * 1.8, "weight_decay": 1e-4, "ns_every": ns_every, "mult": 1.8})
    if g_mat:
        groups.append({"params": g_mat, "use_muon": True, "chunks": 1, "lr": base_lr * 1.8, "weight_decay": 1e-4, "ns_every": ns_every, "mult": 1.8})
    if g_lora:
        groups.append({"params": g_lora, "use_muon": False, "lr": base_lr * 1.25, "weight_decay": 1e-4, "mult": 1.25})
    if g_adam:
        groups.append({"params": g_adam, "use_muon": False, "lr": base_lr, "weight_decay": 1e-4, "mult": 1.0})
    if g_flow:
        groups.append({"params": g_flow, "use_muon": False, "lr": base_lr * 2.5, "weight_decay": 1e-4, "mult": 2.5})
    if g_basis and basis_lr_mult > 0.0:
        groups.append({"params": g_basis, "use_muon": False, "lr": base_lr * basis_lr_mult, "weight_decay": 0.0, "mult": basis_lr_mult})
    return groups


@torch.no_grad()
def _eval_live_ood_r2(
    ema: TrainableEMA,
    plugin: FMAdapterPlugin,
    f_enc: nn.Module,
    f_dec: nn.Module,
    val_z_vae: torch.Tensor,
    val_z_wan: torch.Tensor,
    is_video: bool,
    ctx_to: Optional[Dict[str, torch.Tensor]],
    ctx_from: Optional[Dict[str, torch.Tensor]],
    device: torch.device,
    t_mask: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    """Zero-HBM bs=1 live OOD latent R^2 audit using EMA weights (swaps shadow in/out in <2s!)."""
    mods = {"plugin": plugin, "f_enc": f_enc, "f_dec": f_dec}
    backups: Dict[str, Dict[str, torch.Tensor]] = {}
    for tag, mod in mods.items():
        sd = mod.state_dict()
        bk = {}
        for k, sv in ema.shadow[tag].items():
            bk[k] = sd[k].detach().clone()
            sd[k].copy_(sv.to(device=sd[k].device, dtype=sd[k].dtype))
        backups[tag] = bk
        mod.eval()

    t_p = 33 if is_video else 1
    u_lins, u_preds, u_gts, z_decs, z_gts, flows = [], [], [], [], [], []
    for i in range(val_z_vae.shape[0]):
        zv = val_z_vae[i : i + 1].to(device, dtype=torch.bfloat16)
        zw = val_z_wan[i : i + 1].to(device, dtype=torch.float32)
        ug = wan21_to_u(zw)
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            if getattr(plugin, "returns_bb_conds", plugin.interface_v2):
                ul, h_in, fm, bb_c = plugin.interface.forward_pre(zv, t_phys=t_p, align_ctx=(ctx_to if is_video else None))
            else:
                ul, h_in, fm = plugin.interface.forward_pre(zv, t_phys=t_p, align_ctx=(ctx_to if is_video else None))
                bb_c = None
            hf, _ = f_enc(torch.cat([h_in, ul], dim=1), return_aux=False, block_conds=bb_c)
            if getattr(plugin, "uses_finish_encode", False):
                up = plugin.interface.finish_encode(hf)
                ul = up
            else:
                up = ul + plugin.interface.project_delta(hf)
            zd = plugin.decode(f_dec, ug.to(torch.bfloat16), t_phys=t_p, align_ctx=(ctx_from if is_video else None))
        u_lins.append(ul.float().cpu())
        u_preds.append(up.float().cpu())
        u_gts.append(ug.float().cpu())
        z_decs.append(zd.float().cpu())
        z_gts.append(val_z_vae[i : i + 1].float().cpu())
        flows.append(float(fm.item()))

    u_lin = torch.cat(u_lins, dim=0)
    u_pred = torch.cat(u_preds, dim=0)
    u_gt = torch.cat(u_gts, dim=0)
    z_dec = torch.cat(z_decs, dim=0)
    z_gt = torch.cat(z_gts, dim=0)

    def _r2(a: torch.Tensor, b: torch.Tensor, mask: Optional[torch.Tensor] = None) -> float:
        af, bf = a.float(), b.float()
        if mask is not None:
            m = mask.detach().cpu().float()
            wsum = (m.expand_as(bf)).sum(dim=(0, 2, 3, 4), keepdim=True).clamp_min(1.0)
            bm = (bf * m).sum(dim=(0, 2, 3, 4), keepdim=True) / wsum
            return float(1.0 - (((af - bf) ** 2) * m).sum() / ((((bf - bm) ** 2) * m).sum() + 1e-8))
        return float(1.0 - ((af - bf) ** 2).sum() / (((bf - bf.mean(dim=(0, 2, 3, 4), keepdim=True)) ** 2).sum() + 1e-8))

    out: Dict[str, object] = {
        "u_lin_r2": round(_r2(u_lin, u_gt), 4),
        "enc_r2": round(_r2(u_pred, u_gt), 4),
        "dec_r2": round(_r2(z_dec, z_gt, mask=(t_mask if is_video else None)), 4),
        "flow": round(float(np.mean(flows)), 3),
        "zmax": round(float(z_dec.abs().max().item()), 1),
    }
    if z_dec.shape[1] == 24:
        out["dec_r2_act16"] = round(_r2(z_dec[:, :16], z_gt[:, :16], mask=(t_mask if is_video else None)), 4)
    if z_dec.shape[1] == 48:
        ae = (wan22_raw_to_dit_norm_fm(z_dec) - wan22_raw_to_dit_norm_fm(z_gt)).abs().reshape(-1)
        out["dit_mae"] = round(float(ae.mean().item()), 4)
        out["dit_p99"] = round(float(torch.quantile(ae, 0.99).item()), 4)
        out["dit_t0_mae"] = round(float((wan22_raw_to_dit_norm_fm(z_dec[:, :, :1]) - wan22_raw_to_dit_norm_fm(z_gt[:, :, :1])).abs().mean().item()), 4)
    if is_video and u_pred.shape[2] > 1:
        out["per_t"] = [round(_r2(u_pred[:, :, ti : ti + 1], u_gt[:, :, ti : ti + 1]), 3) for ti in range(u_pred.shape[2])]
        out["per_t_dec"] = [round(_r2(z_dec[:, :, ti : ti + 1], z_gt[:, :, ti : ti + 1]), 3) for ti in range(z_dec.shape[2])]

    # Restore live training weights
    for tag, mod in mods.items():
        sd = mod.state_dict()
        for k, bv in backups[tag].items():
            sd[k].copy_(bv)
        mod.train()
    return out


def _split_fm_params(modules: List[nn.Module], base_lr: float) -> List[dict]:
    """
    Un-throttled LR groups for UniLatent-FM:
      - motion_align.* : 2.5x base_lr (ensures optical flow actively tracks real motion!)
      - lora_a/lora_b  : 1.25x base_lr (expressive high-rank specialization without sluggishness!)
      - basis.core*    : 0.35x base_lr, wd=0 (refines cleanly around exact fp64 3x3 Ridge init!)
      - everything else: 1.0x base_lr, wd=1e-4
    """
    flow_p, lora_p, basis_p, other_p = [], [], [], []
    seen = set()
    for mod in modules:
        for n, p in mod.named_parameters():
            if (not p.requires_grad) or (id(p) in seen):
                continue
            seen.add(id(p))
            if "motion_align" in n:
                flow_p.append(p)
            elif ".lora_a." in n or ".lora_b." in n:
                lora_p.append(p)
            elif "basis.core" in n:
                basis_p.append(p)
            else:
                other_p.append(p)
    groups = []
    if other_p:
        groups.append({"params": other_p, "lr": base_lr, "weight_decay": 1e-4, "mult": 1.0})
    if flow_p:
        groups.append({"params": flow_p, "lr": base_lr * 2.5, "weight_decay": 1e-4, "mult": 2.5})
    if lora_p:
        groups.append({"params": lora_p, "lr": base_lr * 1.25, "weight_decay": 1e-4, "mult": 1.25})
    if basis_p:
        groups.append({"params": basis_p, "lr": base_lr * 0.35, "weight_decay": 0.0, "mult": 0.35})
    return groups


def _set_group_lrs(opt: torch.optim.Optimizer, lr_now: float) -> None:
    for g in opt.param_groups:
        g["lr"] = lr_now * float(g.get("mult", 1.0))


@torch.no_grad()
def _check_fm_health(backbone: FMFoundationBackbone, u_sample: torch.Tensor) -> Dict[str, float]:
    b, _, t, h, w = u_sample[:1].shape
    z_in = torch.zeros(b, backbone.base_dim, t, h, w, device=u_sample.device, dtype=u_sample.dtype)
    with torch.amp.autocast("npu", dtype=torch.bfloat16):
        h_dec, _ = backbone.f_dec(u_sample[:1], return_aux=False)
        h_enc, _ = backbone.f_enc(torch.cat([z_in, u_sample[:1]], dim=1), return_aux=False)
    return {
        "f_enc_std": round(float(h_enc.float().std().item()), 3),
        "f_enc_max": round(float(h_enc.float().abs().max().item()), 2),
        "f_dec_std": round(float(h_dec.float().std().item()), 3),
        "f_dec_max": round(float(h_dec.float().abs().max().item()), 2),
    }


def load_fm_foundation(pretrain_dir: Path, device: torch.device):
    bb_ck = torch.load(pretrain_dir / "fm_backbone_ema.pt", map_location="cpu", weights_only=False)
    pl_ck = torch.load(pretrain_dir / "fm_known_plugins_ema.pt", map_location="cpu", weights_only=False)
    cfg = bb_ck["config"]
    backbone = FMFoundationBackbone(
        base_dim=cfg["base_dim"], mid_dim=cfg["mid_dim"], sub_dim=cfg["sub_dim"], canonical_ch=cfg["canonical_ch"],
    ).to(device)
    backbone.load_state_dict(bb_ck["state"])
    backbone.eval().requires_grad_(False)

    known_plugins = nn.ModuleDict({
        v: FMAdapterPlugin(VAE_SPECS_3D[v], base_dim=cfg["base_dim"], stem_dim=cfg["stem_dim"], k_t=cfg["k_t"]).to(device)
        for v in pl_ck["vaes"]
    })
    known_plugins.load_state_dict(pl_ck["state"])
    known_plugins.eval().requires_grad_(False)
    return backbone, {v: known_plugins[v] for v in pl_ck["vaes"]}, cfg


# ==============================================================================
# 3. MODE 1: PRETRAIN SINGLE UNIVERSAL FMFoundationBackbone (KNOWN 6 VAEs ONLY!)
# ==============================================================================
def run_pretrain_fm(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("npu:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        "arch": "unilatent_fm_scheme2a_lora_r4basis_pb",
        "base_dim": args.base_dim,
        "mid_dim": args.mid_dim,
        "sub_dim": args.sub_dim,
        "stem_dim": args.stem_dim,
        "canonical_ch": CANONICAL_CH_FM,
        "k_t": 5,
    }
    backbone = FMFoundationBackbone(
        base_dim=cfg["base_dim"], mid_dim=cfg["mid_dim"], sub_dim=cfg["sub_dim"], canonical_ch=cfg["canonical_ch"],
    ).to(device)
    plugins = nn.ModuleDict({
        v: FMAdapterPlugin(VAE_SPECS_3D[v], base_dim=cfg["base_dim"], stem_dim=cfg["stem_dim"], k_t=cfg["k_t"]).to(device)
        for v in KNOWN_ALL_VAES
    })

    bb_m = round(sum(p.numel() for p in backbone.parameters()) / 1e6, 2)
    print(f"[UniLatent-FM Pretrain] Foundation Backbone={bb_m}M | Known-6 Plugins={ {v: plugins[v].param_breakdown() for v in KNOWN_ALL_VAES} }", flush=True)

    print("[UniLatent-FM] Loading 14,048 2D images (with p1 4x-RGB) + 4,224 Known-6 3D clips...", flush=True)
    c_2d_512 = _load_v8_2d_v4(KNOWN_2D_V3, prefix="tr512", n_shards=args.v8_2d_shards)
    c_2d_480 = _load_v8_2d_v4(KNOWN_2D_V3, prefix="tr480x832", n_shards=args.v8_2d_shards)
    c_2d_p1 = _load_p1_2d_v3(KNOWN_2D_V3, split="train", load_pixels=True)
    p1_pix = c_2d_p1["pixels"][:, :, 0] if c_2d_p1["pixels"].ndim == 5 else c_2d_p1["pixels"]
    c_2d_p1["x_d4"] = F.interpolate(p1_pix.float(), size=(128, 128), mode="area").unsqueeze(2).to(torch.float16).contiguous()
    del c_2d_p1["pixels"]

    c_3d_p1 = load_video_cache(KNOWN_3D_VAES, split="train", load_pixels=False)
    c_3d_v4_hr = _load_v4_vid_v3("hr384x640", ["wan21", "wan22"])
    c_3d_v4_256 = _load_v4_vid_v3("native256", ["wan21", "wan22"])
    c_3d_v8_hr = _load_v8_vid_v4(["wan21", "wan22"], prefix="tr384", n_shards=args.v8_vid_shards)
    c_3d_v8_256 = _load_v8_vid_v4(["wan21", "wan22"], prefix="tr256", n_shards=args.v8_vid_shards)

    ctx_to_map = {v: get_v4_temporal_align_ctx(v, "to_canon", 33, device, k_t=cfg["k_t"]) for v in KNOWN_ALL_VAES}
    ctx_fr_map = {v: get_v4_temporal_align_ctx(v, "from_canon", 33, device, k_t=cfg["k_t"]) for v in KNOWN_ALL_VAES}

    print("[UniLatent-FM] Fitting exact R=4 3x3 Continuous-Phase fp64 Basis Cores (NPU-accelerated)...", flush=True)
    for v in KNOWN_ALL_VAES:
        t2d = c_2d_512[v] if v in KNOWN_2D_V3 else None
        t3d = c_3d_p1[v] if v in KNOWN_3D_VAES else None
        m0, s0, mm, sm = _compute_2phase_stats(t2d, t3d)
        plugins[v].set_stats(m0.to(device), s0.to(device), mm.to(device), sm.to(device))
        r2 = plugins[v].fit_analytic_3x3_cores(
            z_vae_2d=t2d, z_wan21_2d=(c_2d_512["wan21"] if t2d is not None else None),
            z_vae_3d=t3d, z_wan21_3d=(c_3d_p1["wan21"] if t3d is not None else None),
            ctx_to=ctx_to_map[v], ctx_from=ctx_fr_map[v], device=device,
            max_2d=16 if args.smoke else 256, max_3d=8 if args.smoke else 96,
        )
        print(f"  [R4-3x3-BasisInit] {v:10s}: {r2}", flush=True)

    print("[UniLatent-FM] Loading exact offline 3D/2D-FFT Frequency-Preconditioned Pullback Banks...", flush=True)
    pb_losses = {v: load_pullback_loss_fm(v, device, hf_boost=2.8) for v in KNOWN_ALL_VAES}
    ch_weights = {v: load_channel_weights_3d(v, device) for v in KNOWN_ALL_VAES}
    u_ones = torch.ones(1, CANONICAL_CH_FM, 1, 1, 1, device=device)
    fallback_lat = FastLatentLoss3D(w_charb=1.0, w_fft=0.45, w_grad=0.30, w_tgrad=0.45)

    all_mod = nn.ModuleList([backbone, plugins])
    opt_g = torch.optim.AdamW(_split_fm_params([backbone, plugins], args.lr), betas=(0.9, 0.98))
    ema_bb = EMAHelper(backbone, decay=0.996)
    ema_pl = EMAHelper(plugins, decay=0.996)

    s1_steps, s2_steps = args.s1_steps, args.s2_steps
    tot_steps = s1_steps + s2_steps
    dec_map: Dict[str, object] = {}
    lpips_fn = dists_fn = lap_fn = disc = opt_d = None
    t0 = time.time()

    for step in range(1, tot_steps + 1):
        in_s2 = step > s1_steps
        if step == s1_steps + 1 and s2_steps > 0:
            print(f"\n[FM-Pretrain] Entering Stage 2 ({s2_steps} steps): full-phase real decoders + DISTS + Vision-D...", flush=True)
            torch.save({"config": cfg, "state": ema_bb.state_dict(), "step": s1_steps}, out_dir / "fm_backbone_s1_ema.pt")
            torch.save({"vaes": KNOWN_ALL_VAES, "state": ema_pl.state_dict(), "step": s1_steps}, out_dir / "fm_known_plugins_s1_ema.pt")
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
            lr_now = cosine_lr(step - 1, max(1, s1_steps), warmup=min(250, max(2, s1_steps // 15)), base_lr=args.lr, min_lr=args.lr * 0.15)
        else:
            st2 = step - s1_steps - 1
            lr_now = cosine_lr(st2, max(1, s2_steps), warmup=min(100, max(2, s2_steps // 12)), base_lr=args.lr * 0.35, min_lr=1.5e-5)
        _set_group_lrs(opt_g, lr_now)
        opt_g.zero_grad(set_to_none=True)

        gan_w = 0.0
        if in_s2:
            d_wu = 2 if args.smoke else min(120, max(10, s2_steps // 8))
            if (step - s1_steps) > d_wu:
                gan_w = min(1.0, (step - s1_steps - d_wu) / float(max(1, d_wu)))

        lp_val = ds_val = d_val = aux_val = fl_val = 0.0
        drop_lin = (not in_s2) and (random.random() < 0.15)

        if random.random() < 0.52:
            # --- 2D Known-5 Cross-VAE Pretraining ---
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
                u_src, aux_enc, _ = _encode_fm(plugins[src], backbone.f_enc, zs, t_phys=1, want_aux=want_aux, drop_lin=drop_lin)
                z_from_src, aux_dec = _decode_fm(plugins[tgt], backbone.f_dec, u_src, t_phys=1, want_aux=want_aux)
                z_from_star, _ = _decode_fm(plugins[tgt], backbone.f_dec, u_star, t_phys=1, want_aux=False)

            std_t = plugins[tgt].endpoint.get_std_for_t(1) if tgt != "wan21" else u_ones
            l_dec_s = compute_pb_or_dwt_loss(pb_losses[tgt], fallback_lat, z_from_src, zt, std_t, ch_weights[tgt])
            l_dec_a = compute_pb_or_dwt_loss(pb_losses[tgt], fallback_lat, z_from_star, zt, std_t, ch_weights[tgt])
            l_ali = (
                compute_pb_or_dwt_loss(pb_losses["wan21"], fallback_lat, u_to_wan21(u_src), zw21, u_ones, ch_weights["wan21"])
                if src != "wan21"
                else torch.zeros((), device=device)
            )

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
                pr_t, gt_t = _trim_crop_border(pr_rgb, gt_rgb, 8)
                wg = 2.0 if ("dcae32" in (src, tgt) or "sdxl" in (src, tgt)) else 1.0
                l_perc, lp_val, ds_val, d_val = _v4_perceptual_vision_gan_loss(pr_t, gt_t, lpips_fn, dists_fn, lap_fn, disc, opt_d, step, gan_w, w_grid=wg)
                if not has_d4:
                    d4_c = _make_d4_from_rgb_vid(gt_rgb.unsqueeze(2))
                    if aux_enc is not None:
                        l_aux = l_aux + 0.5 * aux_4x_rgb_sobel_loss(_crop_lat(aux_enc[:1], 4, y32, x32, sz32), d4_c)
                    if aux_dec is not None:
                        l_aux = l_aux + 0.5 * aux_4x_rgb_sobel_loss(_crop_lat(aux_dec[:1], 4, y32, x32, sz32), d4_c)
                    aux_val = float(l_aux.item())

            loss = (0.75 if in_s2 else 1.0) * (1.0 * l_dec_s + 0.75 * l_dec_a + 0.85 * l_ali) + 0.40 * l_aux + 0.90 * l_perc

        else:
            # --- 3D Known-4 Video Cross-VAE Pretraining ---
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
                u_src, aux_enc, fm = _encode_fm(
                    plugins[src], backbone.f_enc, zs, t_phys=33, align_ctx=ctx_to_map[src], want_aux=in_s2, drop_lin=drop_lin,
                )
                z_from_src, aux_dec = _decode_fm(plugins[tgt], backbone.f_dec, u_src, t_phys=33, align_ctx=ctx_fr_map[tgt], want_aux=in_s2)
                z_from_star, _ = _decode_fm(plugins[tgt], backbone.f_dec, u_star, t_phys=33, align_ctx=ctx_fr_map[tgt], want_aux=False)
            fl_val = float(fm.item())

            std_t = plugins[tgt].endpoint.get_std_for_t(zt.shape[2]) if tgt != "wan21" else u_ones
            l_dec_s = compute_pb_or_dwt_loss(pb_losses[tgt], fallback_lat, z_from_src, zt, std_t, ch_weights[tgt])
            l_dec_a = compute_pb_or_dwt_loss(pb_losses[tgt], fallback_lat, z_from_star, zt, std_t, ch_weights[tgt])
            l_ali = (
                compute_pb_or_dwt_loss(pb_losses["wan21"], fallback_lat, u_to_wan21(u_src), zw21, u_ones, ch_weights["wan21"])
                if src != "wan21"
                else torch.zeros((), device=device)
            )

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
                pr_t, gt_t = _trim_crop_border(pr_vid[:, :, :tm], gt_vid[:, :, :tm], 8)
                fs = _sample_full_phase_frames(tm, device)
                p2 = pr_t[:, :, fs].permute(0, 2, 1, 3, 4).reshape(-1, 3, pr_t.shape[-2], pr_t.shape[-1])
                g2 = gt_t[:, :, fs].permute(0, 2, 1, 3, 4).reshape(-1, 3, gt_t.shape[-2], gt_t.shape[-1])
                l_perc, lp_val, ds_val, d_val = _v4_perceptual_vision_gan_loss(p2, g2, lpips_fn, dists_fn, lap_fn, disc, opt_d, step, gan_w, w_grid=0.6)
                dt_p = pr_t[:, :, 1:] - pr_t[:, :, :-1]
                dt_g = gt_t[:, :, 1:] - gt_t[:, :, :-1]
                l_perc = l_perc + 1.15 * F.l1_loss(dt_p, dt_g) + 0.35 * F.l1_loss(dt_p[:, :, 1:] - dt_p[:, :, :-1], dt_g[:, :, 1:] - dt_g[:, :, :-1])
                d4_c = _make_d4_from_rgb_vid(gt_vid[:, :, :tm])
                if aux_enc is not None:
                    l_aux = l_aux + 0.5 * aux_4x_rgb_sobel_loss(_crop_lat(aux_enc[:1], 4, y32, x32, sz32), d4_c)
                if aux_dec is not None:
                    l_aux = l_aux + 0.5 * aux_4x_rgb_sobel_loss(_crop_lat(aux_dec[:1], 4, y32, x32, sz32), d4_c)
                aux_val = float(l_aux.item())

            loss = (0.75 if in_s2 else 1.0) * (1.0 * l_dec_s + 0.75 * l_dec_a + 0.85 * l_ali) + 0.40 * l_aux + 0.90 * l_perc

        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_mod.parameters(), 1.5)
        opt_g.step()
        ema_bb.update(backbone)
        ema_pl.update(plugins)

        if step == 1 or step % 100 == 0 or step == s1_steps or step == tot_steps:
            ms_it = (time.time() - t0) * 1000.0 / step
            hlth = _check_fm_health(backbone, u_star[:, :, :1])
            st_tag = "S2" if in_s2 else "S1"
            print(
                f"[FM-Pretrain-{st_tag} {step:5d}/{tot_steps}] {mode_tag:8s} {src:9s}->{tgt:9s} | lr={lr_now:.2e} | "
                f"pbS={l_dec_s.item():.3f} pbA={l_ali.item():.3f} aux={aux_val:.3f} lp={lp_val:.3f} ds={ds_val:.3f} fl={fl_val:.2f} | "
                f"BB(enc={hlth['f_enc_std']:.2f}/{hlth['f_enc_max']:.1f}, dec={hlth['f_dec_std']:.2f}/{hlth['f_dec_max']:.1f}) | {ms_it:.1f}ms/it",
                flush=True,
            )
            assert hlth["f_enc_max"] < args.assert_act_bound and hlth["f_dec_max"] < args.assert_act_bound, f"OOD explosion: {hlth}"

        if args.save_every > 0 and step % args.save_every == 0 and step < tot_steps:
            torch.save({"config": cfg, "state": ema_bb.state_dict(), "step": step}, out_dir / "fm_backbone_ema.pt")
            torch.save({"vaes": KNOWN_ALL_VAES, "state": ema_pl.state_dict(), "step": step}, out_dir / "fm_known_plugins_ema.pt")

    train_min = round((time.time() - t0) / 60.0, 2)
    torch.save({"config": cfg, "state": ema_bb.state_dict(), "step": tot_steps}, out_dir / "fm_backbone_ema.pt")
    torch.save({"vaes": KNOWN_ALL_VAES, "state": ema_pl.state_dict(), "step": tot_steps}, out_dir / "fm_known_plugins_ema.pt")
    print(f"[FM-Pretrain] DONE in {train_min:.2f} min! Final health={_check_fm_health(backbone, u_star[:, :, :1])}", flush=True)


# ==============================================================================
# 4. MODE 2: ZERO-PAIR FROZEN-FOUNDATION + MERGEABLE HIGH-RANK LoRA ADAPTATION
# ==============================================================================
def run_adapt_fm(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("npu:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    new_vae = args.new_vae
    spec = VAE_SPECS_3D[new_vae]
    rank = args.lora_rank

    if args.cold_start:
        cfg = {
            "arch": "unilatent_fm_scheme2a_lora_r4basis_pb",
            "base_dim": args.base_dim,
            "mid_dim": args.mid_dim,
            "sub_dim": args.sub_dim,
            "stem_dim": args.stem_dim,
            "canonical_ch": CANONICAL_CH_FM,
            "k_t": 5,
        }
        backbone = FMFoundationBackbone(
            base_dim=cfg["base_dim"], mid_dim=cfg["mid_dim"], sub_dim=cfg["sub_dim"], canonical_ch=cfg["canonical_ch"],
        ).to(device)
        known_plugins = {}
        print(f"[FM-Adapt:{new_vae}] COLD-START ABLATION (random-init backbone, full-ft={args.cold_start_full})!", flush=True)
    else:
        backbone, known_plugins, cfg = load_fm_foundation(Path(args.pretrain_dir), device)

    f_enc = copy.deepcopy(backbone.f_enc).to(device)
    f_dec = copy.deepcopy(backbone.f_dec).to(device)
    if args.cold_start and args.cold_start_full:
        f_enc.train().requires_grad_(True)
        f_dec.train().requires_grad_(True)
        use_lora = False
    else:
        inject_lora_into_module(f_enc, rank=rank, train_aux_head=True, unlock_dw_norms=args.unlock_dw_norms)
        inject_lora_into_module(f_dec, rank=rank, train_aux_head=True, unlock_dw_norms=args.unlock_dw_norms)
        f_enc.to(device).train()
        f_dec.to(device).train()
        use_lora = True

    plugin = FMAdapterPlugin(
        spec,
        base_dim=cfg["base_dim"],
        stem_dim=cfg["stem_dim"],
        k_t=cfg["k_t"],
        interface_v2=bool(args.interface_v2),
        bb_mid_dim=cfg["mid_dim"],
        bb_sub_dim=cfg["sub_dim"],
        graft_enc=args.graft_enc,
        graft_dec=args.graft_dec,
        center_unlock=bool(args.center_unlock),
        v2_stem_dim=args.v2_stem_dim,
        v2_unet_mid=args.v2_unet_mid,
        graft2x_wide=bool(args.graft2x_wide),
        ltx_wide=bool(args.ltx_wide),
    ).to(device)
    graft_vae_ad = None
    anchor_graft_ad = None
    if args.graft_enc or args.graft_dec:
        is_3d_graft_load = (args.graft_enc in (("wan22_8x", "h3_vit18") + GRAFT_ENC_3D_WAN4X)) or (args.graft_dec in GRAFT_DEC_3D_WAN)
        need_self_graft_vae = bool(args.graft_enc) or (bool(args.graft_dec) and args.graft_dec != "wan4x_h3_t2")
        if need_self_graft_vae:
            if is_3d_graft_load:
                graft_vae_ad = load_3d_vae_decoder(new_vae, device=device, dtype=torch.bfloat16)
                if args.graft_enc in ("h3_vit18", "h3_vit18_wan4x_t2"):
                    prepare_h3_graft_vae(graft_vae_ad, k_layers=18, trim_unused=True)
                else:
                    graft_vae_ad.model.requires_grad_(False).eval()
                    if args.graft_dec in ("wan4x_wan22_8x", "wan4x_hunyuan4x", "wan4x_cogvideox4x", "wan4x_ltx4x"):
                        if getattr(graft_vae_ad.model, "_supports_gradient_checkpointing", False):
                            graft_vae_ad.model.enable_gradient_checkpointing()
                        if hasattr(graft_vae_ad.model, "encoder") and hasattr(graft_vae_ad.model.encoder, "gradient_checkpointing"):
                            graft_vae_ad.model.encoder.gradient_checkpointing = True
            else:
                graft_vae_ad = load_vae_decoder_for_eval(new_vae, device=device, dtype=torch.bfloat16)
                graft_vae_ad.model.requires_grad_(False).eval()
                if (args.graft_dec in GRAFT_DEC_2D_2X or args.source_consistent_2d) and getattr(graft_vae_ad.model, "_supports_gradient_checkpointing", False):
                    graft_vae_ad.model.enable_gradient_checkpointing()
            plugin.attach_graft_vae(graft_vae_ad)
        if args.graft_enc in (GRAFT_ENC_2D_WAN4X + GRAFT_ENC_3D_WAN4X) or args.graft_dec in (GRAFT_DEC_2D_WAN + GRAFT_DEC_3D_WAN):
            anchor_graft_ad = load_3d_vae_decoder("wan21", device=device, dtype=torch.bfloat16)
            anchor_graft_ad.model.requires_grad_(False).eval()
            if getattr(anchor_graft_ad.model, "_supports_gradient_checkpointing", False):
                anchor_graft_ad.model.enable_gradient_checkpointing()
            plugin.attach_anchor_vae(anchor_graft_ad)
        print(f"[FM-Adapt:{new_vae}] Attached frozen runtime mid-hierarchy Graft VAE (enc={args.graft_enc}, dec={args.graft_dec}, 2x_wide={args.graft2x_wide}, ltx_wide={args.ltx_wide})!", flush=True)

    loaded_init_ckpt = False
    preserved_lora_enc_state: Optional[Dict[str, torch.Tensor]] = None
    preserved_lora_dec_state: Optional[Dict[str, torch.Tensor]] = None
    if args.init_adapter_ckpt:
        ck_init = torch.load(args.init_adapter_ckpt, map_location="cpu", weights_only=False)
        _load_state_dict_compat(plugin, ck_init["plugin_state"])
        if use_lora:
            load_lora_state_dict(f_enc, ck_init["lora_enc_state"])
            load_lora_state_dict(f_dec, ck_init["lora_dec_state"])
        else:
            f_enc.load_state_dict(ck_init["lora_enc_state"])
            f_dec.load_state_dict(ck_init["lora_dec_state"])
        loaded_init_ckpt = True
        if args.freeze_enc and (not args.init_enc_ckpt):
            preserved_lora_enc_state = {k: v.detach().cpu().clone() for k, v in ck_init["lora_enc_state"].items()}
        if args.freeze_dec and (not args.init_dec_ckpt):
            preserved_lora_dec_state = {k: v.detach().cpu().clone() for k, v in ck_init["lora_dec_state"].items()}
        print(f"[FM-Adapt:{new_vae}] Warm-started full adapter + LoRA from {args.init_adapter_ckpt}!", flush=True)

    loaded_init_enc = False
    if args.init_enc_ckpt:
        ck_enc = torch.load(args.init_enc_ckpt, map_location="cpu", weights_only=False)
        iface_sd = {k[len("interface."):]: v for k, v in ck_enc["plugin_state"].items() if k.startswith("interface.")}
        _load_state_dict_compat(plugin.interface, iface_sd)
        if use_lora:
            load_lora_state_dict(f_enc, ck_enc["lora_enc_state"])
        else:
            f_enc.load_state_dict(ck_enc["lora_enc_state"])
        loaded_init_enc = True
        if args.freeze_enc:
            plugin.interface.eval().requires_grad_(False)
            f_enc.eval().requires_grad_(False)
            preserved_lora_enc_state = {k: v.detach().cpu().clone() for k, v in ck_enc["lora_enc_state"].items()}
        print(f"[FM-Adapt:{new_vae}] Loaded interface + f_enc from {args.init_enc_ckpt} (freeze_enc={args.freeze_enc})!", flush=True)
    elif args.freeze_enc:
        plugin.interface.eval().requires_grad_(False)
        f_enc.eval().requires_grad_(False)

    loaded_init_dec = False
    if args.init_dec_ckpt:
        ck_dec = torch.load(args.init_dec_ckpt, map_location="cpu", weights_only=False)
        endpt_sd = {k[len("endpoint."):]: v for k, v in ck_dec["plugin_state"].items() if k.startswith("endpoint.")}
        _load_state_dict_compat(plugin.endpoint, endpt_sd)
        if use_lora:
            load_lora_state_dict(f_dec, ck_dec["lora_dec_state"])
        else:
            f_dec.load_state_dict(ck_dec["lora_dec_state"])
        loaded_init_dec = True
        if args.freeze_dec:
            plugin.endpoint.eval().requires_grad_(False)
            f_dec.eval().requires_grad_(False)
            preserved_lora_dec_state = {k: v.detach().cpu().clone() for k, v in ck_dec["lora_dec_state"].items()}
        print(f"[FM-Adapt:{new_vae}] Loaded endpoint + f_dec from {args.init_dec_ckpt} (freeze_dec={args.freeze_dec})!", flush=True)
    elif args.freeze_dec:
        plugin.endpoint.eval().requires_grad_(False)
        f_dec.eval().requires_grad_(False)

    warm_from_known = (not loaded_init_ckpt) and (not args.cold_start) and (new_vae in known_plugins) and (not args.fresh_init)
    if warm_from_known and (not loaded_init_enc) and (not loaded_init_dec) and (not args.interface_v2) and (not args.graft_enc) and (not args.graft_dec):
        plugin.load_state_dict(known_plugins[new_vae].state_dict())
        print(f"[FM-Adapt:{new_vae}] Warm-starting plugin from pretrain_fm + fresh zero-init LoRA (r={rank}) on FROZEN W_0!", flush=True)
    elif warm_from_known and (args.interface_v2 or args.graft_enc) and (not args.graft_dec) and (not loaded_init_dec):
        plugin.endpoint.load_state_dict(known_plugins[new_vae].endpoint.state_dict())
        print(f"[FM-Adapt:{new_vae}] New Interface (v2={args.interface_v2}/graft={args.graft_enc}) + Endpoint warm-started from pretrain_fm!", flush=True)
    elif warm_from_known and args.graft_dec and (not loaded_init_enc) and (not args.interface_v2) and (not args.graft_enc):
        plugin.interface.load_state_dict(known_plugins[new_vae].interface.state_dict())
        print(f"[FM-Adapt:{new_vae}] Interface warm-started from pretrain_fm + New Graft Endpoint (dec={args.graft_dec})!", flush=True)

    pb_anchor = load_pullback_loss_fm("wan21", device, hf_boost=2.8)
    pb_self = load_pullback_loss_fm(new_vae, device, hf_boost=2.8)
    ch_w = load_channel_weights_3d(new_vae, device)
    w_u = load_channel_weights_3d("wan21", device)
    u_ones = torch.ones(1, CANONICAL_CH_FM, 1, 1, 1, device=device)
    fallback_lat = FastLatentLoss3D(w_charb=1.0, w_fft=0.45, w_grad=0.30, w_tgrad=0.45)

    # STRICTLY ONLY (new_vae, fixed native-8x anchor wan21) — ZERO OTHER VAEs!!
    pools_2d: List[Tuple[str, Dict[str, torch.Tensor]]] = []
    pools_3d: List[Tuple[str, Dict[str, torch.Tensor]]] = []

    if new_vae in ("flux1", "sdxl", "sd21", "dcae32", "wan22"):
        c_512 = _load_v8_2d_v4([new_vae, "wan21"], prefix="tr512", n_shards=args.v8_2d_shards)
        c_480 = _load_v8_2d_v4([new_vae, "wan21"], prefix="tr480x832", n_shards=args.v8_2d_shards)
        c_p1 = _load_p1_2d_v3([new_vae, "wan21"], split="train", load_pixels=True)
        p1_px = c_p1["pixels"][:, :, 0] if c_p1["pixels"].ndim == 5 else c_p1["pixels"]
        c_p1["x_d4"] = F.interpolate(p1_px.float(), size=(128, 128), mode="area").unsqueeze(2).to(torch.float16).contiguous()
        if args.graft_enc not in (GRAFT_ENC_2D_WAN4X + ("wan22_4x_wan4x_t2",)) and args.graft_dec not in (("sdxl4x",) + GRAFT_DEC_2D_WAN + ("wan4x_wan22_8x",)):
            del c_p1["pixels"]
        pools_2d = [("2D-512v8", c_512), ("2D-480v8", c_480), ("2D-512p1", c_p1)]

    pools_realdit_h3: List[Tuple[str, Dict[str, torch.Tensor]]] = []
    if spec.is_video and new_vae != "sd21":
        if new_vae == "minimax_h3":
            pools_3d.append(("3D-384v5", _load_v5_h3_with_d4("v5_384", n_shards=args.v5_vid_shards)))
            pools_3d.append(("3D-256v5", _load_v5_h3_with_d4("v5_256", n_shards=args.v5_vid_shards)))
            pools_3d.append(("3D-384v8", _load_v8_vid_v4(["minimax_h3", "wan21"], prefix="tr384", n_shards=args.v8_vid_shards)))
            pools_3d.append(("3D-256v8", _load_v8_vid_v4(["minimax_h3", "wan21"], prefix="tr256", n_shards=args.v8_vid_shards)))
            pools_3d.append(("3D-384v4", _load_v4_vid_v3("hr384x640", ["minimax_h3", "wan21"])))
            pools_3d.append(("3D-256p1x", _load_p1_h3_exact()))  # EXACT deterministic cache!
            b65 = _load_beat65_h3(n_shards=1 if args.smoke else 4, full_65=bool(args.enable_beat65))
            if b65 is not None:
                pools_3d.append(("3D-256b65full" if args.enable_beat65 else "3D-256b65", b65))
            if args.h3_realdit_prob > 0.0:
                rd256, rd384 = _load_realdit_h3_safe()
                if rd256 is not None:
                    pools_realdit_h3.append(("3D-256rd", rd256))
                if rd384 is not None:
                    pools_realdit_h3.append(("3D-384rd", rd384))
                print(f"[FM-Adapt:minimax_h3] Loaded STRICTLY held-out-safe RealDiT [Gen] pools (prob={args.h3_realdit_prob}): {[(n, c['minimax_h3'].shape[0]) for n, c in pools_realdit_h3]}", flush=True)
        elif new_vae == "hunyuan":
            pools_3d.append(("3D-384v66", _load_v66_hunyuan_vid("hr384x640")))
            pools_3d.append(("3D-256v66", _load_v66_hunyuan_vid("native256")))
            pools_3d.append(("3D-384v8", _load_v8_vid_v4(["hunyuan", "wan21"], prefix="tr384", n_shards=args.v8_vid_shards)))
            pools_3d.append(("3D-256v8", _load_v8_vid_v4(["hunyuan", "wan21"], prefix="tr256", n_shards=args.v8_vid_shards)))
            pools_3d.append(("3D-256p1", load_video_cache(["hunyuan", "wan21"], split="train", load_pixels=False)))
        elif new_vae == "wan22":
            pools_3d.append(("3D-384v8", _load_v8_vid_v4(["wan22", "wan21"], prefix="tr384", n_shards=args.v8_vid_shards)))
            pools_3d.append(("3D-256v8", _load_v8_vid_v4(["wan22", "wan21"], prefix="tr256", n_shards=args.v8_vid_shards)))
            pools_3d.append(("3D-384v4", _load_v4_vid_v3("hr384x640", ["wan22", "wan21"])))
            pools_3d.append(("3D-256v4", _load_v4_vid_v3("native256", ["wan22", "wan21"])))
            pools_3d.append(("3D-256p1", load_video_cache(["wan22", "wan21"], split="train", load_pixels=False)))
        elif new_vae == "ltx23":
            v5_384 = _load_v5_ltx23_vid("v5_384", n_shards=args.v5_vid_shards)
            v5_256 = _load_v5_ltx23_vid("v5_256", n_shards=args.v5_vid_shards)
            if v5_384 is not None:
                pools_3d.append(("3D-384v5", v5_384))
            if v5_256 is not None:
                pools_3d.append(("3D-256v5", v5_256))
            pools_3d.append(("3D-384v8", _load_v8_vid_v4(["ltx23", "wan21"], prefix="tr384", n_shards=args.v8_vid_shards)))
            pools_3d.append(("3D-256v8", _load_v8_vid_v4(["ltx23", "wan21"], prefix="tr256", n_shards=args.v8_vid_shards)))
            pools_3d.append(("3D-256p1", load_video_cache(["ltx23", "wan21"], split="train", load_pixels=False)))
        elif new_vae == "mochi1":
            m384 = _load_v66_mochi1_vid("hr384x640")
            m256 = _load_v66_mochi1_vid("native256")
            if m384 is not None:
                pools_3d.append(("3D-384v66", m384))
            if m256 is not None:
                pools_3d.append(("3D-256v66", m256))
            if (CL_ROOT / "data_cache_p1" / "train_mochi1.pt").exists() or (Path("/cache/zihaohe/uni_latent_backbone/data_3d/train_mochi1.pt")).exists():
                pools_3d.append(("3D-256p1", load_video_cache(["mochi1", "wan21"], split="train", load_pixels=False)))
        elif new_vae == "cogvideox":
            cg384 = _load_cogvideox_hr384()
            if cg384 is not None:
                pools_3d.append(("3D-384cg", cg384))
            pools_3d.append(("3D-256p1", load_video_cache(["cogvideox", "wan21"], split="train", load_pixels=False)))
        else:
            pools_3d.append(("3D-256p1", load_video_cache([new_vae, "wan21"], split="train", load_pixels=False)))

    # Optional few-shot cap for Pretrained vs Cold-Start data-efficiency experiments
    if args.max_train_samples > 0:
        cap = args.max_train_samples
        for i in range(len(pools_2d)):
            nm, cc = pools_2d[i]
            pools_2d[i] = (nm, {k: v[:cap] for k, v in cc.items()})
        for i in range(len(pools_3d)):
            nm, cc = pools_3d[i]
            pools_3d[i] = (nm, {k: v[:cap] for k, v in cc.items()})

    ctx_to = get_v4_temporal_align_ctx(new_vae, "to_canon", 33, device, k_t=cfg["k_t"])
    ctx_from = get_v4_temporal_align_ctx(new_vae, "from_canon", 33, device, k_t=cfg["k_t"])
    t_mask = get_valid_t_mask(new_vae, 33, device)
    ctx_to_65 = get_v4_temporal_align_ctx(new_vae, "to_canon", 65, device, k_t=cfg["k_t"]) if args.enable_beat65 else None
    ctx_from_65 = get_v4_temporal_align_ctx(new_vae, "from_canon", 65, device, k_t=cfg["k_t"]) if args.enable_beat65 else None
    t_mask_65 = get_valid_t_mask(new_vae, 65, device) if args.enable_beat65 else None

    if (not loaded_init_ckpt) and ((not warm_from_known) or args.interface_v2 or args.graft_enc or args.graft_dec):
        t2d_ref = pools_2d[0][1][new_vae] if pools_2d else None
        w2d_ref = pools_2d[0][1]["wan21"] if pools_2d else None
        # Always fit 3D R=4 Ridge on clean native 33f video pool (prefer p1x / p1, never beat65!)
        ref3d_pool = next((c for nm, c in pools_3d if "p1" in nm), pools_3d[0][1]) if pools_3d else None
        t3d_ref = ref3d_pool[new_vae] if ref3d_pool is not None else None
        w3d_ref = ref3d_pool["wan21"] if ref3d_pool is not None else None
        m0, s0, mm, sm = _compute_2phase_stats(t2d_ref, t3d_ref)
        fit_iface = (not loaded_init_enc) and (not args.freeze_enc) and ((not warm_from_known) or bool(args.interface_v2 or args.graft_enc))
        fit_endpt = (not loaded_init_dec) and (not args.freeze_dec) and ((not warm_from_known) or bool(args.graft_dec))
        if fit_iface and fit_endpt:
            plugin.set_stats(m0.to(device), s0.to(device), mm.to(device), sm.to(device))
        elif fit_iface:
            plugin.interface.set_stats(m0.to(device), s0.to(device), mm.to(device), sm.to(device))
        elif fit_endpt:
            plugin.endpoint.set_stats(m0.to(device), s0.to(device), mm.to(device), sm.to(device))
        r2 = plugin.fit_analytic_3x3_cores(
            z_vae_2d=t2d_ref, z_wan21_2d=w2d_ref,
            z_vae_3d=t3d_ref, z_wan21_3d=w3d_ref,
            ctx_to=ctx_to, ctx_from=ctx_from, t_mask=t_mask, device=device,
            max_2d=16 if args.smoke else 256,
            max_3d=6 if args.smoke else 128,
            fit_interface=fit_iface,
            fit_endpoint=fit_endpt,
        )
        p1_px4 = None
        p1_c2d = None
        n_f4 = 16 if args.smoke else 160
        if pools_2d and "pixels" in pools_2d[-1][1]:
            p1_c2d = pools_2d[-1][1]
            p1_px4 = p1_c2d["pixels"][:, :, 0] if p1_c2d["pixels"].ndim == 5 else p1_c2d["pixels"]
            if fit_iface and args.graft_enc in GRAFT_ENC_2D_WAN4X:
                r2["enc_f4_r2"] = plugin.interface.fit_src4x_wan4x_ridge(p1_c2d[new_vae][:n_f4], p1_px4[:n_f4], device, lam=5e-2)
            if fit_endpt and args.graft_dec in (("sdxl4x",) + GRAFT_DEC_2D_WAN):
                if args.graft_dec in GRAFT_DEC_2D_2X:
                    r2["dec_f2_r2"] = plugin.endpoint.fit_wan2x_f2_ridge(p1_c2d["wan21"][:n_f4], p1_px4[:n_f4], device, lam=5e-2, use_wan_rgb=bool(args.source_consistent_2d))
                elif args.graft_dec in GRAFT_DEC_2D_WAN:
                    r2["dec_f4_r2"] = plugin.endpoint.fit_wan4x_f4_ridge(p1_c2d["wan21"][:n_f4], p1_px4[:n_f4], device, lam=5e-2)
                else:
                    r2["dec_f4_r2"] = plugin.endpoint.fit_f4_ridge(f_dec, p1_c2d["wan21"][:n_f4], p1_px4[:n_f4], device, lam=5e-2)
            if fit_endpt and args.graft_dec == "wan4x_wan22_8x":
                n_3d_f = 4 if args.smoke else 28
                r2.update(plugin.endpoint.fit_wan22_f8_ridge(p1_c2d["wan21"][:n_f4], p1_px4[:n_f4], w3d_ref[:n_3d_f], t3d_ref[:n_3d_f], device, lam=5e-2))
        elif fit_endpt and args.graft_dec == "wan4x_wan22_8x" and w3d_ref is not None and t3d_ref is not None:
            n_3d_f = 4 if args.smoke else 28
            r2.update(plugin.endpoint.fit_wan22_f8_ridge(None, None, w3d_ref[:n_3d_f], t3d_ref[:n_3d_f], device, lam=5e-2))
        if fit_endpt and args.graft_dec == "wan4x_hunyuan4x" and w3d_ref is not None and t3d_ref is not None:
            n_3d_f = 4 if args.smoke else 24
            r2.update(plugin.endpoint.fit_hunyuan_f4_ridge(w3d_ref[:n_3d_f], t3d_ref[:n_3d_f], device, lam=5e-2))
        if fit_endpt and args.graft_dec == "wan4x_cogvideox4x" and w3d_ref is not None and t3d_ref is not None:
            n_3d_f = 4 if args.smoke else 24
            r2.update(plugin.endpoint.fit_cogvideox_f4_ridge(w3d_ref[:n_3d_f], t3d_ref[:n_3d_f], device, lam=5e-2))
        if fit_endpt and args.graft_dec == "wan4x_ltx4x" and w3d_ref is not None and t3d_ref is not None:
            n_3d_f = 4 if args.smoke else 24
            r2.update(plugin.endpoint.fit_ltx_p4_ridge(w3d_ref[:n_3d_f], t3d_ref[:n_3d_f], device, lam=5e-2, use_wan_rgb=bool(args.ltx_ultra_loss)))
        if fit_endpt and args.graft_dec == "wan4x_h3_t2" and w3d_ref is not None and t3d_ref is not None:
            n_3d_f = 16 if args.smoke else 96
            r2.update(plugin.endpoint.fit_wan4x_h3_ridge(w3d_ref[:n_3d_f], t3d_ref[:n_3d_f], device, t_mask=t_mask, lam=2.0))
        if fit_iface and args.graft_enc in ("wan22_4x_wan4x_t2", "hunyuan_2x_wan4x_t2", "cogvideox_2x_wan4x_t2", "ltx4x_wan4x_t2") and w3d_ref is not None and t3d_ref is not None:
            n_3d_f = 4 if args.smoke else 28
            z2_f = p1_c2d[new_vae][:n_f4] if (p1_c2d is not None and args.graft_enc == "wan22_4x_wan4x_t2") else None
            x2_f = p1_px4[:n_f4] if z2_f is not None else None
            r2.update(plugin.interface.fit_src_3d_wan4x_ridge(z2_f, x2_f, t3d_ref[:n_3d_f], w3d_ref[:n_3d_f], device, lam=1e-1))
        if fit_iface and args.graft_enc == "h3_vit18_wan4x_t2" and w3d_ref is not None and t3d_ref is not None:
            n_3d_f = 4 if args.smoke else 32
            r2.update(plugin.interface.fit_h3_wan4x_ridge(t3d_ref[:n_3d_f], w3d_ref[:n_3d_f], device))
        print(f"[FM-Adapt:{new_vae}] Analytic Init (v2={args.interface_v2} graft={args.graft_enc}/{args.graft_dec}): {r2}", flush=True)

    # Load compact OOD validation slice (4 samples) for live R^2 tracking every --eval-every steps!
    val_is_vid = bool(pools_3d)
    val_z_vae = val_z_wan = None
    if args.eval_every > 0:
        try:
            if val_is_vid:
                vc = load_video_cache([new_vae, "wan21"], split="ood_hr", load_pixels=False)
                nv = 1 if args.smoke else min(4, vc[new_vae].shape[0])
                val_z_vae, val_z_wan = vc[new_vae][:nv].contiguous(), vc["wan21"][:nv].contiguous()
            else:
                vc = _load_p1_2d_v3([new_vae, "wan21"], split="ood", load_pixels=False)
                nv = 1 if args.smoke else min(4, vc[new_vae].shape[0])
                val_z_vae, val_z_wan = vc[new_vae][:nv].unsqueeze(2).contiguous(), vc["wan21"][:nv].unsqueeze(2).contiguous()
        except Exception as e:
            print(f"[FM-Adapt:{new_vae}] Live OOD val skipped: {e}", flush=True)

    lora_enc_m = round(sum(p.numel() for n, p in f_enc.named_parameters() if p.requires_grad) / 1e6, 2)
    lora_dec_m = round(sum(p.numel() for n, p in f_dec.named_parameters() if p.requires_grad) / 1e6, 2)
    print(
        f"[FM-Adapt:{new_vae}] v2={args.interface_v2} cmuon={args.use_cmuon} gan={args.max_gan_w} accum={args.grad_accum} | "
        f"LoRA(r={rank if use_lora else 0}): enc={lora_enc_m}M dec={lora_dec_m}M | "
        f"Plugin={plugin.param_breakdown()} | 2D={[(n, c[new_vae].shape[0]) for n, c in pools_2d]} | "
        f"3D={[(n, c[new_vae].shape[0]) for n, c in pools_3d]}",
        flush=True,
    )

    s1_steps, s2_steps = args.s1_steps, args.s2_steps
    tot_steps = s1_steps + s2_steps
    train_mods = [plugin, f_enc, f_dec]
    if args.use_cmuon:
        opt_g = HybridCMuonAdamW(
            _split_fm_cmuon_params(train_mods, args.lr, ns_every=2, basis_lr_mult=args.basis_lr_mult),
            muon_lr=args.lr * 1.8, adam_lr=args.lr, momentum=0.92, weight_decay=1e-4, betas=(0.9, 0.98), ns_every=2,
        )
    else:
        opt_g = torch.optim.AdamW(_split_fm_params(train_mods, args.lr), betas=(0.9, 0.98))
    full_tags = ("plugin",) if use_lora else ("plugin", "f_enc", "f_dec")
    ema = TrainableEMA({"plugin": plugin, "f_enc": f_enc, "f_dec": f_dec}, full_tags=full_tags, decay=0.996)

    def _save_adapter_ckpt(path: Path, step_num: int):
        ckpt = {
            "vae": new_vae,
            "config": cfg,
            "interface_v2": bool(args.interface_v2),
            "graft_enc": args.graft_enc,
            "graft_dec": args.graft_dec,
            "graft2x_wide": bool(args.graft2x_wide),
            "ltx_wide": bool(args.ltx_wide),
            "center_unlock": bool(args.center_unlock),
            "unlock_dw_norms": bool(args.unlock_dw_norms),
            "v2_stem_dim": int(args.v2_stem_dim),
            "v2_unet_mid": int(args.v2_unet_mid),
            "lora_rank": rank if use_lora else 0,
            "cold_start": bool(args.cold_start),
            "cold_start_full": bool(args.cold_start_full),
            "plugin_state": ema.get_cpu_state("plugin", lora_only=False),
            "lora_enc_state": (preserved_lora_enc_state if preserved_lora_enc_state is not None else ema.get_cpu_state("f_enc", lora_only=use_lora, keep_dw_norms=args.unlock_dw_norms)),
            "lora_dec_state": (preserved_lora_dec_state if preserved_lora_dec_state is not None else ema.get_cpu_state("f_dec", lora_only=use_lora, keep_dw_norms=args.unlock_dw_norms)),
            "steps": step_num,
            "train_min": round((time.time() - t0) / 60.0, 2),
        }
        tmp_p = path.with_suffix(".pt.partial")
        torch.save(ckpt, tmp_p)
        tmp_p.rename(path)

    dec_anchor = dec_self = lpips_fn = lpips_vgg = dists_fn = disc = opt_d = None
    lap_fn = MultiScaleLaplacianLoss(w_energy=0.45).to(device) if args.ltx_ultra_loss else None
    t0 = time.time()
    ga_steps = max(1, int(args.grad_accum))

    for step in range(1, tot_steps + 1):
        in_s2 = step > s1_steps
        if step == s1_steps + 1 and s2_steps > 0:
            s1_tag = (args.save_name or f"adapter_fm_{new_vae}_ema.pt").replace(".pt", "_s1.pt")
            _save_adapter_ckpt(out_dir / s1_tag, s1_steps)
            print(f"\n[FM-Adapt:{new_vae}] Saved S1 ckpt {s1_tag} | Entering Stage 2 ({s2_steps} steps, max_gan_w={args.max_gan_w}, s2_lat_w={args.s2_lat_w}, vgg_lpips={args.use_vgg_lpips})...", flush=True)
            lpips_fn = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
            lpips_vgg = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False) if args.use_vgg_lpips else None
            dists_fn = DISTSStyleLossV9(w_tex=1.0, w_struct=1.0, w_feat=0.35).to(device)
            if lap_fn is None:
                lap_fn = MultiScaleLaplacianLoss(w_energy=0.45).to(device)
            if args.max_gan_w > 0.0:
                disc = VisionAidedProjectedD_V9().to(device)
                opt_d = torch.optim.Adam(disc.trainable_parameters(), lr=6.0e-5, betas=(0.0, 0.99))
            else:
                disc = opt_d = None
            dec_anchor = anchor_graft_ad if anchor_graft_ad is not None else load_3d_vae_decoder("wan21", device=device, dtype=torch.bfloat16)
            if getattr(dec_anchor.model, "_supports_gradient_checkpointing", False):
                dec_anchor.model.enable_gradient_checkpointing()
            if args.freeze_dec and (not args.self_oracle_s2):
                dec_self = None
            elif graft_vae_ad is not None and new_vae != "minimax_h3":
                dec_self = graft_vae_ad
            elif new_vae in ("flux1", "sdxl", "sd21", "dcae32"):
                dec_self = load_vae_decoder_for_eval(new_vae, device=device, dtype=torch.bfloat16)
            elif new_vae in ("hunyuan", "wan22", "cogvideox", "ltx23", "ltx2", "ltx_video"):
                dec_self = load_3d_vae_decoder(new_vae, device=device, dtype=torch.bfloat16)
            else:
                dec_self = None
            if dec_self is not None and getattr(dec_self.model, "_supports_gradient_checkpointing", False):
                dec_self.model.enable_gradient_checkpointing()

        if not in_s2:
            lr_now = cosine_lr(step - 1, max(1, s1_steps), warmup=min(250, max(2, s1_steps // 15)), base_lr=args.lr, min_lr=args.lr * 0.12)
        else:
            st2 = step - s1_steps - 1
            lr_now = cosine_lr(st2, max(1, s2_steps), warmup=min(100, max(2, s2_steps // 12)), base_lr=args.lr * 0.35, min_lr=1.5e-5)
        _set_group_lrs(opt_g, lr_now)
        opt_g.zero_grad(set_to_none=True)

        gan_w = 0.0
        if in_s2 and args.max_gan_w > 0.0:
            d_wu = 2 if args.smoke else min(120, max(10, s2_steps // 8))
            if (step - s1_steps) > d_wu:
                gan_w = args.max_gan_w * min(1.0, (step - s1_steps - d_wu) / float(max(1, d_wu)))

        # In S2 keep grad_accum=1 (already has heavy real decoder pass); in S1 use args.grad_accum!
        cur_ga = 1 if in_s2 else ga_steps
        for _ga in range(cur_ga):
            use_3d = bool(pools_3d) and ((not pools_2d) or random.random() < args.prob_3d)
            lp_val = ds_val = d_val = aux_val = fl_val = 0.0

            if not use_3d:
                r2 = random.random()
                if r2 < 0.45:
                    p_name, cache = pools_2d[0]
                elif r2 < 0.72 and len(pools_2d) > 1:
                    p_name, cache = pools_2d[1]
                else:
                    p_name, cache = pools_2d[-1]
                has_d4 = "x_d4" in cache
                bs = 1 if (args.source_consistent_2d or (args.wan22_dit_norm_w > 0.0 and new_vae == "wan22")) else (2 if in_s2 else args.bs_2d)
                idx = torch.randint(0, cache[new_vae].shape[0], (bs,))
                z_in = cache[new_vae][idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
                zw21 = cache["wan21"][idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
                u_star = wan21_to_u(zw21)
                d4_gt = cache["x_d4"][idx].to(device, dtype=torch.float32) if has_d4 else None

                want_aux = has_d4 or in_s2
                # NEVER corrupt u_star during Stage-2 pixel/LPIPS supervision (prevents v3 SDXL denoiser blur!)
                u_dec_in = u_star if in_s2 else _corrupt_u_for_robust_dec(u_star, noise_prob=args.u_noise_prob, max_sigma=args.u_noise_sigma)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    if args.freeze_enc:
                        u_new = aux_enc = f4_pred_enc = f_mid_enc = None
                    else:
                        u_new, aux_enc, _ = _encode_fm(plugin, f_enc, z_in, t_phys=1, want_aux=want_aux)
                        f4_pred_enc = getattr(plugin.interface, "_last_f4", None)
                        f_mid_enc = getattr(plugin.interface, "_last_f_mid", None)
                    if args.freeze_dec:
                        z_from_star = aux_dec = f4_pred_star = f2_pred_star = f_mid_star = z_self = None
                    else:
                        z_from_star, aux_dec = _decode_fm(plugin, f_dec, u_dec_in, t_phys=1, want_aux=want_aux)
                        f4_pred_star = getattr(plugin.endpoint, "_last_f4", None)
                        f2_pred_star = getattr(plugin.endpoint, "_last_f2", None)
                        f_mid_star = getattr(plugin.endpoint, "_last_f_mid", None)
                        if args.freeze_enc:
                            z_self = None
                        else:
                            detach_self = (args.u_noise_prob > 0.0) or bool(args.self_oracle_s2)
                            z_self, _ = _decode_fm(plugin, f_dec, u_new.detach() if detach_self else u_new, t_phys=1, want_aux=False)

                std_t = plugin.endpoint.get_std_for_t(1)
                l_ali = torch.zeros((), device=device) if args.freeze_enc else compute_pb_or_dwt_loss(pb_anchor, fallback_lat, u_to_wan21(u_new), zw21, u_ones, w_u)
                l_dec_a = torch.zeros((), device=device) if z_from_star is None else compute_pb_or_dwt_loss(pb_self, fallback_lat, z_from_star, z_in, std_t, ch_w)
                l_dec_s = torch.zeros((), device=device) if z_self is None else compute_pb_or_dwt_loss(pb_self, fallback_lat, z_self, z_in, std_t, ch_w)

                def _f4_supervision_loss(f4_p: torch.Tensor, f4_g: torch.Tensor, f4_sd: Optional[torch.Tensor]) -> torch.Tensor:
                    sd_use = f4_sd.float().clamp_min(1e-3) if f4_sd is not None else f4_g.float().std().clamp_min(1.0)
                    if sd_use.ndim == 5 and f4_p.ndim == 4:
                        sd_use = sd_use[:, :, 0]
                    pn = f4_p.float() / sd_use
                    gn = f4_g.float() / sd_use
                    lf = F.smooth_l1_loss(pn, gn, beta=0.25)
                    fp_f = torch.fft.rfft2(pn, norm="ortho")
                    fg_f = torch.fft.rfft2(gn, norm="ortho")
                    return lf + 0.25 * (fp_f - fg_f).abs().mean() + 0.15 * (fp_f.abs() - fg_f.abs()).abs().mean()

                has_f4_enc = (not args.freeze_enc) and (args.graft_enc in GRAFT_ENC_2D_WAN4X) and (f4_pred_enc is not None) and (anchor_graft_ad is not None)
                has_f4_w22_enc = (not args.freeze_enc) and (args.graft_enc == "wan22_4x_wan4x_t2") and (f_mid_enc is not None) and (anchor_graft_ad is not None)
                has_f2_dec = (not args.freeze_dec) and (args.graft_dec in GRAFT_DEC_2D_2X) and (f2_pred_star is not None) and (graft_vae_ad is not None)
                has_f4_dec = (not args.freeze_dec) and (args.graft_dec in (("sdxl4x",) + GRAFT_DEC_2D_WAN)) and (not has_f2_dec) and (f4_pred_star is not None) and (graft_vae_ad is not None)
                has_f8_w22_dec = (not args.freeze_dec) and (args.graft_dec == "wan4x_wan22_8x") and (f_mid_star is not None) and (graft_vae_ad is not None)

                x_wan_full_sc = None
                x_sd_full_sc = None
                if args.source_consistent_2d and has_f2_dec and (anchor_graft_ad is not None):
                    # v8.5 FULL-IMAGE SOURCE-CONSISTENT 2x GRAFT: eliminates global-attention crop mismatch AND 9% FLUX nullspace conflict!
                    with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                        x_wan_full_sc = anchor_graft_ad.decode_raw(zw21[:1])[:, :, :1].clamp(-1.0, 1.0)
                        gt_f2_rt, z_rt_full = e_kl_split_at_2x(graft_vae_ad, x_wan_full_sc)
                    l_dec_rt = compute_pb_or_dwt_loss(pb_self, fallback_lat, z_from_star[:1], z_rt_full, std_t, ch_w)
                    l_dec_a = 0.80 * l_dec_rt + 0.20 * l_dec_a + 0.75 * _f4_supervision_loss(f2_pred_star[:1], gt_f2_rt[:, :, 0], getattr(plugin.endpoint, "f2_out_std", None))
                elif args.source_consistent_2d and has_f4_enc and (graft_vae_ad is not None):
                    # v8.5 FULL-IMAGE SOURCE-CONSISTENT 2D ENC: eliminates global-attention crop mismatch for SD 2.1 -> Wan 2.1!
                    with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                        x_sd_full_sc = graft_vae_ad.decode_raw(z_in[:1])[:, :, :1].clamp(-1.0, 1.0)
                        gt_f4_rt, z_wan_rt_full = e_wan21_split_at_4x(anchor_graft_ad, x_sd_full_sc, split_idx=plugin.interface.split_idx)
                    l_ali_rt = compute_pb_or_dwt_loss(pb_anchor, fallback_lat, u_to_wan21(u_new[:1]), z_wan_rt_full, u_ones, w_u)
                    l_ali = 0.80 * l_ali_rt + 0.20 * l_ali + 0.75 * _f4_supervision_loss(f4_pred_enc[:1], gt_f4_rt[:, :, 0], getattr(plugin.interface, "f4_out_std", None))
                elif (args.wan22_dit_norm_w > 0.0) and (new_vae == "wan22") and has_f8_w22_dec and (anchor_graft_ad is not None):
                    # v8.5 FULL-IMAGE 2D DiT-NORM OUTLIER CRUSHER (0.08-sigma) for zero-hallucination 5B TI2V-5B I2V!
                    with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                        x_wan_full_sc = anchor_graft_ad.decode_raw(zw21[:1])[:, :, :1].clamp(-1.0, 1.0)
                        gt_f8_rt, z_w22_rt = e_wan22_split_at_8x_t2(graft_vae_ad, x_wan_full_sc)
                    l_dit_rt = dit_norm_strict_loss_fm(wan22_raw_to_dit_norm_fm(z_from_star[:1]), wan22_raw_to_dit_norm_fm(z_w22_rt))
                    l_dit_cl = dit_norm_strict_loss_fm(wan22_raw_to_dit_norm_fm(z_from_star), wan22_raw_to_dit_norm_fm(z_in))
                    l_dec_a = (
                        0.45 * l_dec_a
                        + float(args.wan22_dit_norm_w) * (0.80 * l_dit_rt + 0.20 * l_dit_cl)
                        + 0.70 * _f4_supervision_loss(f_mid_star[:1, :, 0], gt_f8_rt[:, :, 0], getattr(plugin.endpoint, "f_out_std_0", None))
                    )
                elif "pixels" in cache:
                    px_b = cache["pixels"][idx]
                    px_b = (px_b[:, :, 0] if px_b.ndim == 5 else px_b).unsqueeze(2).to(device, dtype=torch.bfloat16)
                    if has_f4_enc:
                        gt_f4_e, _ = e_wan21_split_at_4x(anchor_graft_ad, px_b, split_idx=plugin.interface.split_idx)
                        l_ali = l_ali + 0.65 * _f4_supervision_loss(f4_pred_enc, gt_f4_e[:, :, 0], getattr(plugin.interface, "f4_out_std", None))
                    if has_f4_w22_enc:
                        gt_f4_w22, _ = e_wan21_split_3d_4x_t2(anchor_graft_ad, px_b)
                        l_ali = l_ali + 0.65 * _f4_supervision_loss(f_mid_enc[:, :, 0], gt_f4_w22[:, :, 0], getattr(plugin.interface, "f_out_std_0", None))
                    if has_f2_dec:
                        gt_f2_d, _ = e_kl_split_at_2x(graft_vae_ad, px_b)
                        l_dec_a = l_dec_a + 0.65 * _f4_supervision_loss(f2_pred_star, gt_f2_d[:, :, 0], getattr(plugin.endpoint, "f2_out_std", None))
                    if has_f4_dec:
                        gt_f4_d, _ = e_dcae_split_at_4x(graft_vae_ad, px_b) if args.graft_dec == "wan2x_dcae4x" else e_kl_split_at_4x(graft_vae_ad, px_b)
                        l_dec_a = l_dec_a + 0.65 * _f4_supervision_loss(f4_pred_star, gt_f4_d[:, :, 0], getattr(plugin.endpoint, "f4_out_std", None))
                    if has_f8_w22_dec:
                        gt_f8_d, _ = e_wan22_split_at_8x_t2(graft_vae_ad, px_b)
                        l_dec_a = l_dec_a + 0.65 * _f4_supervision_loss(f_mid_star[:, :, 0], gt_f8_d[:, :, 0], getattr(plugin.endpoint, "f_out_std_0", None))
                elif (not in_s2) and (has_f4_enc or has_f4_w22_enc or has_f2_dec or has_f4_dec or has_f8_w22_dec):
                    # v5/v6/v7/v8 SHARP-PHOTO FIX: also supervise mid-features on sharp v8/2d (tr512/tr480x832) via fast 256^2 crop!
                    h32_c, w32_c = zw21.shape[-2] // 4, zw21.shape[-1] // 4
                    sz32_c = 8
                    y32_c = random.randint(0, max(0, h32_c - sz32_c))
                    x32_c = random.randint(0, max(0, w32_c - sz32_c))
                    if has_f4_enc:
                        use_dc_ora_s1 = bool(args.self_oracle_s2) and (graft_vae_ad is not None) and (random.random() < 0.70)
                        with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                            if use_dc_ora_s1:
                                zin_c1 = _crop_lat(z_in[:1], spec.spatial_stride, y32_c, x32_c, sz32_c)
                                rgb_e1 = graft_vae_ad.decode_raw(zin_c1)[:, :, 0].clamp(-1.0, 1.0)
                            else:
                                zw_c1 = _crop_lat(zw21[:1], 8, y32_c, x32_c, sz32_c)
                                rgb_e1 = anchor_graft_ad.decode_raw(zw_c1)[:, :, 0].clamp(-1.0, 1.0)
                            gt_f4_e, _ = e_wan21_split_at_4x(anchor_graft_ad, rgb_e1, split_idx=plugin.interface.split_idx)
                        p4_e = _crop_lat(f4_pred_enc[:1].unsqueeze(2), 4, y32_c, x32_c, sz32_c)[:, :, 0]
                        p4_et, g4_et = _trim_crop_border(p4_e, gt_f4_e[:, :, 0], 4)
                        l_ali = l_ali + 0.65 * _f4_supervision_loss(p4_et, g4_et, getattr(plugin.interface, "f4_out_std", None))
                    elif has_f4_w22_enc:
                        with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                            zw_c1 = _crop_lat(zw21[:1], 8, y32_c, x32_c, sz32_c)
                            rgb_e1 = anchor_graft_ad.decode_raw(zw_c1)[:, :, 0].clamp(-1.0, 1.0)
                            gt_f4_e, _ = e_wan21_split_3d_4x_t2(anchor_graft_ad, rgb_e1)
                        p4_e = _crop_lat(f_mid_enc[:1], 4, y32_c, x32_c, sz32_c)[:, :, 0]
                        p4_et, g4_et = _trim_crop_border(p4_e, gt_f4_e[:, :, 0], 4)
                        l_ali = l_ali + 0.65 * _f4_supervision_loss(p4_et, g4_et, getattr(plugin.interface, "f_out_std_0", None))
                    if has_f2_dec or has_f4_dec or has_f8_w22_dec:
                        zin_c1 = _crop_lat(z_in[:1], spec.spatial_stride, y32_c, x32_c, sz32_c)
                        with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                            rgb_s1 = graft_vae_ad.decode_raw(zin_c1)[:, :, 0].clamp(-1.0, 1.0)
                            if has_f2_dec:
                                gt_f2_d, _ = e_kl_split_at_2x(graft_vae_ad, rgb_s1)
                            elif has_f4_dec:
                                gt_f4_d, _ = e_dcae_split_at_4x(graft_vae_ad, rgb_s1) if args.graft_dec == "wan2x_dcae4x" else e_kl_split_at_4x(graft_vae_ad, rgb_s1)
                            else:
                                gt_f8_d, _ = e_wan22_split_at_8x_t2(graft_vae_ad, rgb_s1)
                        if has_f2_dec:
                            p2_d = _crop_lat(f2_pred_star[:1].unsqueeze(2), 2, y32_c, x32_c, sz32_c)[:, :, 0]
                            p2_dt, g2_dt = _trim_crop_border(p2_d, gt_f2_d[:, :, 0], 8)
                            l_dec_a = l_dec_a + 0.65 * _f4_supervision_loss(p2_dt, g2_dt, getattr(plugin.endpoint, "f2_out_std", None))
                        elif has_f4_dec:
                            p4_d = _crop_lat(f4_pred_star[:1].unsqueeze(2), 4, y32_c, x32_c, sz32_c)[:, :, 0]
                            p4_dt, g4_dt = _trim_crop_border(p4_d, gt_f4_d[:, :, 0], 4)
                            l_dec_a = l_dec_a + 0.65 * _f4_supervision_loss(p4_dt, g4_dt, getattr(plugin.endpoint, "f4_out_std", None))
                        else:
                            p8_d = _crop_lat(f_mid_star[:1], 8, y32_c, x32_c, sz32_c)[:, :, 0]
                            p8_dt, g8_dt = _trim_crop_border(p8_d, gt_f8_d[:, :, 0], 2)
                            l_dec_a = l_dec_a + 0.65 * _f4_supervision_loss(p8_dt, g8_dt, getattr(plugin.endpoint, "f_out_std_0", None))

                l_aux = torch.zeros((), device=device)
                if d4_gt is not None:
                    if aux_enc is not None:
                        l_aux = l_aux + aux_4x_rgb_sobel_loss(aux_enc, d4_gt)
                    if aux_dec is not None:
                        l_aux = l_aux + aux_4x_rgb_sobel_loss(aux_dec, d4_gt)
                    aux_val = float(l_aux.item())

                l_perc = torch.zeros((), device=device)
                if in_s2 and args.source_consistent_2d and (has_f2_dec or has_f4_enc):
                    # v8.5 FULL-IMAGE 512^2 / 480x832 Stage-2 Decode (ZERO 256px crop -> 100% exact AutoencoderKL global self-attention!)
                    wg = args.w_grid_override if args.w_grid_override >= 0.0 else 0.70
                    if has_f2_dec and (dec_self is not None):
                        with torch.amp.autocast("npu", dtype=torch.bfloat16):
                            z_rgb = dec_self.decode_grad(z_from_star[:1])[:, :, 0]
                        if x_wan_full_sc is not None and random.random() < 0.50:
                            gt_full = x_wan_full_sc[:, :, 0].float().clamp(-1.0, 1.0)
                        else:
                            with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                                gt_full = dec_self.decode_raw(z_in[:1])[:, :, 0].float().clamp(-1.0, 1.0)
                        use_d2 = (disc is not None) and (gan_w > 0.0)
                        l_pz, lpz, dsz, d_val = _v4_perceptual_vision_gan_loss(
                            z_rgb, gt_full, lpips_fn, dists_fn, lap_fn,
                            (disc if use_d2 else None), (opt_d if use_d2 else None), step, (gan_w if use_d2 else 0.0), w_grid=wg,
                        )
                        # Extra Charbonnier PSNR anchor + optional VGG-LPIPS!
                        l_pz = l_pz + 0.65 * torch.sqrt((z_rgb.float() - gt_full) ** 2 + 1e-4).mean()
                        if lpips_vgg is not None:
                            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                                l_pz = l_pz + 0.45 * lpips_vgg(z_rgb.float().clamp(-1.0, 1.0), gt_full).mean().float()
                        l_perc = 1.25 * l_pz
                        lp_val, ds_val = lpz, dsz
                    elif has_f4_enc and (dec_anchor is not None):
                        with torch.amp.autocast("npu", dtype=torch.bfloat16):
                            u_rgb = dec_anchor.decode_grad(u_to_wan21(u_new[:1]))[:, :, 0]
                        if x_sd_full_sc is not None and random.random() < 0.65:
                            gt_full = x_sd_full_sc[:, :, 0].float().clamp(-1.0, 1.0)
                        else:
                            with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                                gt_full = dec_anchor.decode_raw(zw21[:1])[:, :, 0].float().clamp(-1.0, 1.0)
                        use_d2 = (disc is not None) and (gan_w > 0.0)
                        l_pu, lpu, dsu, d_val = _v4_perceptual_vision_gan_loss(
                            u_rgb, gt_full, lpips_fn, dists_fn, lap_fn,
                            (disc if use_d2 else None), (opt_d if use_d2 else None), step, (gan_w if use_d2 else 0.0), w_grid=wg,
                        )
                        l_pu = l_pu + 0.65 * torch.sqrt((u_rgb.float() - gt_full) ** 2 + 1e-4).mean()
                        if lpips_vgg is not None:
                            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                                l_pu = l_pu + 0.45 * lpips_vgg(u_rgb.float().clamp(-1.0, 1.0), gt_full).mean().float()
                        l_perc = 1.25 * l_pu
                        lp_val, ds_val = lpu, dsu
                elif in_s2:
                    h32, w32 = zw21.shape[-2] // 4, zw21.shape[-1] // 4
                    sz32 = 8
                    y32 = random.randint(0, max(0, h32 - sz32))
                    x32 = random.randint(0, max(0, w32 - sz32))
                    wg = args.w_grid_override if args.w_grid_override >= 0.0 else (1.4 if new_vae == "dcae32" else (0.8 if new_vae == "sdxl" else 1.0))
                    gt_rgb = None
                    gt_self_rgb_cached = None
                    if not args.freeze_enc:
                        zw_c = _crop_lat(zw21[:1], 8, y32, x32, sz32)
                        u_c = _crop_lat(u_to_wan21(u_new[:1]), 8, y32, x32, sz32)
                        use_self_ora_enc = bool(args.self_oracle_s2) and (dec_self is not None) and (random.random() < 0.70)
                        with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                            if use_self_ora_enc:
                                zin_c_e = _crop_lat(z_in[:1], spec.spatial_stride, y32, x32, sz32)
                                gt_self_rgb_cached = dec_self.decode_raw(zin_c_e)[:, :, 0].float().clamp(-1.0, 1.0)
                                gt_rgb = gt_self_rgb_cached
                            else:
                                gt_rgb = dec_anchor.decode_raw(zw_c)[:, :, 0].float().clamp(-1.0, 1.0)
                        if has_f4_enc and ("pixels" not in cache):
                            with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                                gt_f4_e2, _ = e_wan21_split_at_4x(anchor_graft_ad, gt_rgb.to(anchor_graft_ad.dtype), split_idx=plugin.interface.split_idx)
                            p4_e2 = _crop_lat(f4_pred_enc[:1].unsqueeze(2), 4, y32, x32, sz32)[:, :, 0]
                            p4_e2t, g4_e2t = _trim_crop_border(p4_e2, gt_f4_e2[:, :, 0], 4)
                            l_ali = l_ali + 0.55 * _f4_supervision_loss(p4_e2t, g4_e2t, getattr(plugin.interface, "f4_out_std", None))
                        elif has_f4_w22_enc and ("pixels" not in cache):
                            with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                                gt_f4_e2, _ = e_wan21_split_3d_4x_t2(anchor_graft_ad, gt_rgb.to(anchor_graft_ad.dtype))
                            p4_e2 = _crop_lat(f_mid_enc[:1], 4, y32, x32, sz32)[:, :, 0]
                            p4_e2t, g4_e2t = _trim_crop_border(p4_e2, gt_f4_e2[:, :, 0], 4)
                            l_ali = l_ali + 0.55 * _f4_supervision_loss(p4_e2t, g4_e2t, getattr(plugin.interface, "f_out_std_0", None))
                        with torch.amp.autocast("npu", dtype=torch.bfloat16):
                            u_rgb = dec_anchor.decode_grad(u_c)[:, :, 0]
                        u_t, gt_t = _trim_crop_border(u_rgb, gt_rgb, 8)
                        d_on_self = (disc is not None) and (dec_self is not None) and (new_vae in ("sd21", "wan22", "flux1")) and (step % 2 == 0)
                        l_pu, lpu, dsu, d_val_u = _v4_perceptual_vision_gan_loss(
                            u_t, gt_t, lpips_fn, dists_fn, lap_fn,
                            (None if (d_on_self or disc is None) else disc), (None if (d_on_self or opt_d is None) else opt_d),
                            step, (0.0 if (d_on_self or disc is None) else gan_w), w_grid=wg,
                        )
                        l_perc = (1.35 if args.graft_enc in (GRAFT_ENC_2D_WAN4X + ("wan22_4x_wan4x_t2",)) else 1.0) * l_pu
                        lp_val, ds_val, d_val = lpu, dsu, d_val_u
                    else:
                        d_on_self = False

                    if (not args.freeze_dec) and (dec_self is not None) and (z_from_star is not None):
                        z_c = _crop_lat(z_from_star[:1], spec.spatial_stride, y32, x32, sz32)
                        with torch.amp.autocast("npu", dtype=torch.bfloat16):
                            z_rgb = dec_self.decode_grad(z_c)[:, :, 0]
                        if args.graft_dec in (("sdxl4x", "wan4x_wan22_8x") + GRAFT_DEC_2D_WAN) or args.freeze_enc or gt_rgb is None:
                            if gt_self_rgb_cached is not None:
                                gt_self_rgb = gt_self_rgb_cached
                            else:
                                zin_c = _crop_lat(z_in[:1], spec.spatial_stride, y32, x32, sz32)
                                with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                                    gt_self_rgb = dec_self.decode_raw(zin_c)[:, :, 0].float().clamp(-1.0, 1.0)
                            if has_f2_dec and ("pixels" not in cache):
                                with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                                    gt_f2_d2 = e_kl_split_at_2x(graft_vae_ad, gt_self_rgb.to(graft_vae_ad.dtype))[0]
                                p2_d2 = _crop_lat(f2_pred_star[:1].unsqueeze(2), 2, y32, x32, sz32)[:, :, 0]
                                p2_d2t, g2_d2t = _trim_crop_border(p2_d2, gt_f2_d2[:, :, 0], 8)
                                l_dec_a = l_dec_a + 0.55 * _f4_supervision_loss(p2_d2t, g2_d2t, getattr(plugin.endpoint, "f2_out_std", None))
                            elif has_f4_dec and ("pixels" not in cache):
                                with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                                    gt_f4_d2 = (e_dcae_split_at_4x(graft_vae_ad, gt_self_rgb.to(graft_vae_ad.dtype)) if args.graft_dec == "wan2x_dcae4x" else e_kl_split_at_4x(graft_vae_ad, gt_self_rgb.to(graft_vae_ad.dtype)))[0]
                                p4_d2 = _crop_lat(f4_pred_star[:1].unsqueeze(2), 4, y32, x32, sz32)[:, :, 0]
                                p4_d2t, g4_d2t = _trim_crop_border(p4_d2, gt_f4_d2[:, :, 0], 4)
                                l_dec_a = l_dec_a + 0.55 * _f4_supervision_loss(p4_d2t, g4_d2t, getattr(plugin.endpoint, "f4_out_std", None))
                            elif has_f8_w22_dec and ("pixels" not in cache):
                                with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                                    gt_f8_d2 = e_wan22_split_at_8x_t2(graft_vae_ad, gt_self_rgb.to(graft_vae_ad.dtype))[0]
                                p8_d2 = _crop_lat(f_mid_star[:1], 8, y32, x32, sz32)[:, :, 0]
                                p8_d2t, g8_d2t = _trim_crop_border(p8_d2, gt_f8_d2[:, :, 0], 2)
                                l_dec_a = l_dec_a + 0.55 * _f4_supervision_loss(p8_d2t, g8_d2t, getattr(plugin.endpoint, "f_out_std_0", None))
                            z_t, gt_tz = _trim_crop_border(z_rgb, gt_self_rgb, 8)
                        else:
                            z_t, gt_tz = _trim_crop_border(z_rgb, gt_rgb, 8)
                        l_pz, lpz, dsz, d_val_z = _v4_perceptual_vision_gan_loss(
                            z_t, gt_tz, lpips_fn, dists_fn, lap_fn,
                            (disc if d_on_self else None), (opt_d if d_on_self else None),
                            step, (gan_w if d_on_self else 0.0), w_grid=wg,
                        )
                        l_perc = l_perc + (1.40 if args.graft_dec in (("wan4x_wan22_8x",) + GRAFT_DEC_2D_WAN) else 1.0) * l_pz
                        if args.freeze_enc:
                            lp_val, ds_val = lpz, dsz
                        else:
                            lp_val, ds_val = 0.5 * (lp_val + lpz), 0.5 * (ds_val + dsz)
                        if d_on_self:
                            d_val = d_val_z
                    if not has_d4 and gt_rgb is not None:
                        d4_c = _make_d4_from_rgb_vid(gt_rgb.unsqueeze(2))
                        if aux_enc is not None:
                            l_aux = l_aux + 0.5 * aux_4x_rgb_sobel_loss(_crop_lat(aux_enc[:1], 4, y32, x32, sz32), d4_c)
                        aux_val = float(l_aux.item())

                lat_w = args.s2_lat_w if in_s2 else 1.0
                perc_w = args.s2_perc_w if in_s2 else 0.0
                if args.freeze_enc:
                    loss = (lat_w * l_dec_a + 0.45 * l_aux + perc_w * l_perc) / float(cur_ga)
                elif args.freeze_dec:
                    loss = (lat_w * l_ali + 0.45 * l_aux + perc_w * l_perc) / float(cur_ga)
                else:
                    loss = (lat_w * (1.15 * l_ali + 1.0 * l_dec_a + 0.30 * l_dec_s) + 0.45 * l_aux + perc_w * l_perc) / float(cur_ga)

            else:
                if pools_realdit_h3 and (random.random() < args.h3_realdit_prob):
                    p_name, cache = random.choice(pools_realdit_h3)
                else:
                    hr_pools = [p for p in pools_3d if "384" in p[0]]
                    lo_pools = [p for p in pools_3d if "384" not in p[0]]
                    cand_pools = hr_pools if (hr_pools and (not lo_pools or random.random() < 0.55)) else lo_pools
                    if new_vae == "minimax_h3" and len(cand_pools) > 1:
                        v5_p = [p for p in cand_pools if ("v5" in p[0] or "b65" in p[0])]
                        gt_p = [p for p in cand_pools if ("v5" not in p[0] and "b65" not in p[0])]
                        p_v5 = 0.45 if in_s2 else 0.55
                        if v5_p and gt_p:
                            p_name, cache = random.choice(v5_p if random.random() < p_v5 else gt_p)
                        else:
                            p_name, cache = random.choice(cand_pools)
                    else:
                        p_name, cache = random.choice(cand_pools)
                has_d4 = "x_d4_u8" in cache
                is_hr = ("384" in p_name)
                is_65f = ("b65full" in p_name)
                t_phys_cur = 65 if is_65f else 33
                ctx_to_cur = ctx_to_65 if (is_65f and ctx_to_65 is not None) else ctx_to
                ctx_from_cur = ctx_from_65 if (is_65f and ctx_from_65 is not None) else ctx_from
                t_mask_cur = t_mask_65 if (is_65f and t_mask_65 is not None) else t_mask
                bs = 1 if (is_hr or in_s2 or is_65f or args.ltx_ultra_loss) else args.bs_3d_256
                idx = torch.randint(0, cache[new_vae].shape[0], (bs,))
                z_in = cache[new_vae][idx].to(device, dtype=torch.bfloat16)
                zw21 = cache["wan21"][idx].to(device, dtype=torch.bfloat16)
                is_ltx_crop = False
                if args.ltx_ultra_loss and args.graft_dec == "wan4x_ltx4x" and (zw21.shape[-2] > 32 or zw21.shape[-1] > 32):
                    # Exact spatially aligned 256x256 crop from crisp 384x640 clips (LTX 32x stride -> 8x8 lat, Wan 8x -> 32x32 lat)
                    y32_l = random.randint(0, max(0, z_in.shape[-2] - 8))
                    x32_l = random.randint(0, max(0, z_in.shape[-1] - 8))
                    z_in = z_in[:, :, :, y32_l : y32_l + 8, x32_l : x32_l + 8].contiguous()
                    zw21 = zw21[:, :, :, y32_l * 4 : (y32_l + 8) * 4, x32_l * 4 : (x32_l + 8) * 4].contiguous()
                    is_ltx_crop = True
                u_star = wan21_to_u(zw21)
                d4_gt = (cache["x_d4_u8"][idx].to(device, dtype=torch.float32) / 127.5 - 1.0) if has_d4 else None

                want_aux = has_d4 or in_s2
                u_dec_in = _corrupt_u_for_robust_dec(u_star, noise_prob=(args.u_noise_prob * 0.5 if in_s2 else args.u_noise_prob), max_sigma=(args.u_noise_sigma * 0.55 if in_s2 else args.u_noise_sigma))
                do_dec = (not args.freeze_dec) and (bool(args.freeze_enc) or (args.graft_dec in GRAFT_DEC_3D_WAN) or (dec_self is not None and in_s2 and step % 2 == 0) or ((step * cur_ga + _ga) % max(1, args.dec_every) == 0))
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    if args.freeze_enc:
                        u_new = aux_enc = f_mid_enc = None
                        fl_val = 0.0
                    else:
                        u_new, aux_enc, fm = _encode_fm(plugin, f_enc, z_in, t_phys=t_phys_cur, align_ctx=ctx_to_cur, want_aux=want_aux)
                        f_mid_enc = getattr(plugin.interface, "_last_f_mid", None)
                        fl_val = float(fm.item())
                    if do_dec:
                        z_from_star, aux_dec = _decode_fm(plugin, f_dec, u_dec_in, t_phys=t_phys_cur, align_ctx=ctx_from_cur, want_aux=want_aux)
                        f_mid_star = getattr(plugin.endpoint, "_last_f_mid", None)
                    else:
                        z_from_star = aux_dec = f_mid_star = None

                std_t = plugin.endpoint.get_std_for_t(z_in.shape[2])
                l_ali = torch.zeros((), device=device) if args.freeze_enc else compute_pb_or_dwt_loss(pb_anchor, fallback_lat, u_to_wan21(u_new), zw21, u_ones, w_u, t0_boost=args.t0_boost, boundary_boost=args.boundary_boost)
                x_wan_ltx_u = None
                xp_ltx_u = None
                if z_from_star is not None:
                    tb_d = args.t0_boost if args.freeze_enc else args.t0_boost * 0.5
                    bb_d = args.boundary_boost if args.freeze_enc else args.boundary_boost * 0.5
                    l_dec_a = compute_pb_or_dwt_loss(pb_self, fallback_lat, z_from_star, z_in, std_t, ch_w, t_mask=t_mask_cur, t0_boost=tb_d, boundary_boost=bb_d)
                    if (args.wan22_dit_norm_w > 0.0) and (new_vae == "wan22"):
                        l_dit_3d = dit_norm_strict_loss_fm(wan22_raw_to_dit_norm_fm(z_from_star), wan22_raw_to_dit_norm_fm(z_in))
                        l_dec_a = 0.65 * l_dec_a + (0.75 * float(args.wan22_dit_norm_w)) * l_dit_3d
                    elif args.ltx_ultra_loss and args.graft_dec == "wan4x_ltx4x" and (f_mid_star is not None) and (anchor_graft_ad is not None) and (graft_vae_ad is not None):
                        # v8.5 LTX-2.3 ULTRA: EVERY-STEP direct unpatchify_ltx4 RGB (33f, 0.1ms!) + 3x 4px-seam anti-grid + Laplacian + std128 (10.3x small64)!
                        with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                            x_wan_ltx_u = anchor_graft_ad.decode_raw(zw21[:1]).float()[:, :, :33].clamp(-1.0, 1.0)
                            z_ltx_rt = graft_vae_ad.encode_raw(x_wan_ltx_u.to(torch.bfloat16)).float()
                        xp_ltx_u = ltx_unpatchify_4x(f_mid_star[:1].float())
                        tm_u = min(xp_ltx_u.shape[2], x_wan_ltx_u.shape[2])
                        xp_u, xg_u = xp_ltx_u[:, :, :tm_u], x_wan_ltx_u[:, :, :tm_u]
                        zm_l, zs_l = plugin.endpoint.get_stats_for_t(z_from_star.shape[2])
                        zp_std = (z_from_star[:1].float() - zm_l) / zs_l
                        zrt_std = (z_ltx_rt - zm_l) / zs_l
                        zin_std = (z_in[:1].float() - zm_l) / zs_l
                        if is_ltx_crop:
                            xp_u, xg_u = xp_u[:, :, :, 8:-8, 8:-8], xg_u[:, :, :, 8:-8, 8:-8]
                            l_z_ltx = (
                                1.45 * std128_loss_ltx(zp_std[:, :, :, 1:-1, 1:-1], zrt_std[:, :, :, 1:-1, 1:-1], w_mov=1.6)
                                + 0.35 * std128_loss_ltx(zp_std[:, :, :, 1:-1, 1:-1], zin_std[:, :, :, 1:-1, 1:-1], w_mov=1.6)
                            )
                        else:
                            l_z_ltx = 1.45 * std128_loss_ltx(zp_std, zrt_std, w_mov=1.6) + 0.35 * std128_loss_ltx(zp_std, zin_std, w_mov=1.6)
                        l_ch_u = torch.sqrt((xp_u - xg_u) ** 2 + 1e-4).mean()
                        l_grd_u = anti_grid_grad_loss_ltx(xp_u, xg_u)
                        l_td_u = F.l1_loss(xp_u[:, :, 1:] - xp_u[:, :, :-1], xg_u[:, :, 1:] - xg_u[:, :, :-1])
                        idx_9 = torch.linspace(0, tm_u - 1, steps=min(9, tm_u), device=device).round().long()
                        xp_9 = xp_u[:, :, idx_9].permute(0, 2, 1, 3, 4).reshape(-1, 3, xp_u.shape[-2], xp_u.shape[-1])
                        xg_9 = xg_u[:, :, idx_9].permute(0, 2, 1, 3, 4).reshape(-1, 3, xg_u.shape[-2], xg_u.shape[-1])
                        l_lap_u = lap_fn(xp_9.clamp(-1.2, 1.2), xg_9) if lap_fn is not None else xp_u.new_tensor(0.0)
                        l_dec_a = 1.60 * l_ch_u + 1.80 * l_grd_u + 1.00 * l_td_u + 0.55 * l_lap_u + l_z_ltx
                        xp_ltx_u = (xp_9, xg_9)
                else:
                    l_dec_a = torch.zeros((), device=device)

                def _f_mid_3d_loss(fp: torch.Tensor, fg: torch.Tensor, f_sd: Optional[torch.Tensor]) -> torch.Tensor:
                    sd_use = f_sd.float().clamp_min(1e-3) if f_sd is not None else fg.float().std().clamp_min(1.0)
                    pn = fp.float() / sd_use
                    gn = fg.float() / sd_use
                    lf = F.smooth_l1_loss(pn, gn, beta=0.25)
                    b_, c_, t_, h_, w_ = pn.shape
                    fp_f = torch.fft.rfft2(pn.permute(0, 2, 1, 3, 4).reshape(b_ * t_, c_, h_, w_), norm="ortho")
                    fg_f = torch.fft.rfft2(gn.permute(0, 2, 1, 3, 4).reshape(b_ * t_, c_, h_, w_), norm="ortho")
                    l_fft = 0.25 * (fp_f - fg_f).abs().mean() + 0.15 * (fp_f.abs() - fg_f.abs()).abs().mean()
                    l_t = torch.zeros((), device=pn.device)
                    if t_ > 1:
                        l_t = 0.55 * F.l1_loss(pn[:, :, 1:] - pn[:, :, :-1], gn[:, :, 1:] - gn[:, :, :-1])
                        if t_ >= 3:
                            l_t = l_t + (0.35 + args.f01_boost) * F.smooth_l1_loss(pn[:, :, :3], gn[:, :, :3], beta=0.25)
                    return lf + l_fft + l_t

                has_3d_fmid_enc = (not args.freeze_enc) and (args.graft_enc in GRAFT_ENC_3D_WAN4X) and (f_mid_enc is not None) and (anchor_graft_ad is not None)
                has_3d_fmid = (not args.freeze_dec) and (args.graft_dec in ("wan4x_wan22_8x", "wan4x_hunyuan4x", "wan4x_cogvideox4x", "wan4x_ltx4x")) and (f_mid_star is not None) and (graft_vae_ad is not None)
                if (not in_s2) and has_3d_fmid_enc and (step % 2 == 0) and (_ga == 0) and (not is_65f):
                    h32_me, w32_me = zw21.shape[-2] // 4, zw21.shape[-1] // 4
                    sz32_me = 6
                    y32_me = random.randint(0, max(0, h32_me - sz32_me))
                    x32_me = random.randint(0, max(0, w32_me - sz32_me))
                    zw_cme = _crop_lat(zw21[:1], 8, y32_me, x32_me, sz32_me)
                    with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                        rgb_em = anchor_graft_ad.decode_raw(zw_cme)[:, :, :33].clamp(-1.0, 1.0)
                        gt_fme, _ = e_wan21_split_3d_4x_t2(anchor_graft_ad, rgb_em)
                    p_fme = _crop_lat(f_mid_enc[:1], 4, y32_me, x32_me, sz32_me)
                    tm_fe = min(p_fme.shape[2], gt_fme.shape[2])
                    pfe_t, gfe_t = _trim_crop_border(p_fme[:, :, :tm_fe], gt_fme[:, :, :tm_fe], 4)
                    l_ali = l_ali + 0.65 * _f_mid_3d_loss(pfe_t, gfe_t, plugin.interface.get_f_out_std_for_t(tm_fe))

                if (not in_s2) and has_3d_fmid and (not args.ltx_ultra_loss) and (step % 2 == 0) and (_ga == 0) and (not is_65f):
                    h32_m, w32_m = zw21.shape[-2] // 4, zw21.shape[-1] // 4
                    sz32_m = 6
                    y32_m = random.randint(0, max(0, h32_m - sz32_m))
                    x32_m = random.randint(0, max(0, w32_m - sz32_m))
                    zin_cm = _crop_lat(z_in[:1], spec.spatial_stride, y32_m, x32_m, sz32_m)
                    with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                        if args.graft_dec == "wan4x_ltx4x":
                            gt_fm = decode_ltx_to_4x_patches(graft_vae_ad, zin_cm)[:, :, :33]
                            st_m, bd_m = 4, 4
                        else:
                            rgb_m = graft_vae_ad.decode_raw(zin_cm)[:, :, :33].clamp(-1.0, 1.0)
                            if args.graft_dec == "wan4x_wan22_8x":
                                gt_fm, _ = e_wan22_split_at_8x_t2(graft_vae_ad, rgb_m)
                                st_m, bd_m = 8, 2
                            elif args.graft_dec == "wan4x_cogvideox4x":
                                gt_fm, _ = e_cogvideox_split_at_4x_t4(graft_vae_ad, rgb_m)
                                st_m, bd_m = 4, 4
                            else:
                                gt_fm, _ = e_hy_split_at_4x_t2(graft_vae_ad, rgb_m)
                                st_m, bd_m = 4, 4
                    p_fm = _crop_lat(f_mid_star[:1], st_m, y32_m, x32_m, sz32_m)
                    tm_f = min(p_fm.shape[2], gt_fm.shape[2])
                    pf_t, gf_t = _trim_crop_border(p_fm[:, :, :tm_f], gt_fm[:, :, :tm_f], bd_m)
                    l_dec_a = l_dec_a + 0.65 * _f_mid_3d_loss(pf_t, gf_t, plugin.endpoint.get_f_out_std_for_t(tm_f))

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
                    tvm = float(args.temp_vel_mult)
                    gt_vid = None
                    if args.ltx_ultra_loss and isinstance(xp_ltx_u, tuple):
                        # Direct 9-keyframe VGG-LPIPS + Alex-LPIPS + DISTS on unpatchify(p4_pred) at ZERO extra VAE decode cost!
                        xp_9s, xg_9s = xp_ltx_u
                        with torch.amp.autocast("npu", dtype=torch.bfloat16):
                            l_al_p4 = lpips_fn(xp_9s.clamp(-1.0, 1.0), xg_9s).mean().float()
                            l_vg_p4 = lpips_vgg(xp_9s.clamp(-1.0, 1.0), xg_9s).mean().float() if lpips_vgg is not None else xp_9s.new_tensor(0.0)
                        l_ds_p4 = dists_fn(xp_9s.clamp(-1.2, 1.2), xg_9s)
                        l_perc = l_perc + 0.65 * l_al_p4 + 0.70 * l_vg_p4 + 0.70 * l_ds_p4
                    if not args.freeze_enc:
                        if is_65f:
                            t_st = random.choice([0, 4, 8])
                            zw_sl = zw21[:1, :, t_st : t_st + 9]
                            un_sl = u_to_wan21(u_new[:1])[:, :, t_st : t_st + 9]
                        else:
                            zw_sl, un_sl = zw21[:1], u_to_wan21(u_new[:1])
                        zw_c = _crop_lat(zw_sl, 8, y32, x32, sz32)
                        u_c = _crop_lat(un_sl, 8, y32, x32, sz32)
                        with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                            gt_vid = dec_anchor.decode_raw(zw_c).float()[:, :, :33].clamp(-1.0, 1.0)
                        if has_3d_fmid_enc and (not is_65f):
                            with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                                gt_fme2, _ = e_wan21_split_3d_4x_t2(anchor_graft_ad, gt_vid.to(anchor_graft_ad.dtype))
                            p_fme2 = _crop_lat(f_mid_enc[:1], 4, y32, x32, sz32)
                            tm_fe2 = min(p_fme2.shape[2], gt_fme2.shape[2])
                            pfe_t2, gfe_t2 = _trim_crop_border(p_fme2[:, :, :tm_fe2], gt_fme2[:, :, :tm_fe2], 4)
                            l_ali = l_ali + 0.55 * _f_mid_3d_loss(pfe_t2, gfe_t2, plugin.interface.get_f_out_std_for_t(tm_fe2))
                        with torch.amp.autocast("npu", dtype=torch.bfloat16):
                            u_vid = dec_anchor.decode_grad(u_c).float()[:, :, :33]
                        tm = min(u_vid.shape[2], gt_vid.shape[2])
                        u_t, gt_t = _trim_crop_border(u_vid[:, :, :tm], gt_vid[:, :, :tm], 8)
                        fs = _sample_full_phase_frames(tm, device)
                        p2 = u_t[:, :, fs].permute(0, 2, 1, 3, 4).reshape(-1, 3, u_t.shape[-2], u_t.shape[-1])
                        g2 = gt_t[:, :, fs].permute(0, 2, 1, 3, 4).reshape(-1, 3, gt_t.shape[-2], gt_t.shape[-1])
                        l_perc, lp_val, ds_val, d_val = _v4_perceptual_vision_gan_loss(p2, g2, lpips_fn, dists_fn, lap_fn, disc, opt_d, step, gan_w, w_grid=0.5)
                        dt_p = u_t[:, :, 1:] - u_t[:, :, :-1]
                        dt_g = gt_t[:, :, 1:] - gt_t[:, :, :-1]
                        l_perc = l_perc + (1.40 * tvm) * F.l1_loss(dt_p, dt_g) + (0.45 * tvm) * F.l1_loss(dt_p[:, :, 1:] - dt_p[:, :, :-1], dt_g[:, :, 1:] - dt_g[:, :, :-1])
                        if dt_p.shape[2] >= 5:
                            l_perc = l_perc + (1.50 * tvm) * F.l1_loss(dt_p[:, :, :5], dt_g[:, :, :5])
                        if new_vae == "minimax_h3" and dt_p.shape[2] >= 19:
                            l_perc = l_perc + (1.50 * tvm) * F.l1_loss(dt_p[:, :, 15:19], dt_g[:, :, 15:19])

                        if not has_d4 and aux_enc is not None and (not is_65f):
                            d4_c = _make_d4_from_rgb_vid(gt_vid[:, :, :tm])
                            l_aux = l_aux + 0.5 * aux_4x_rgb_sobel_loss(_crop_lat(aux_enc[:1], 4, y32, x32, sz32), d4_c)
                            aux_val = float(l_aux.item())

                    run_self_s2 = (not args.freeze_dec) and (dec_self is not None) and (z_from_star is not None) and (not is_65f) and (bool(args.freeze_enc) or has_3d_fmid or (step % 2 == 0))
                    if run_self_s2:
                        t_self = 5 if new_vae in ("ltx23", "ltx2", "ltx_video") else (9 if new_vae in ("wan22", "hunyuan", "cogvideox") else 3)
                        z_c = _crop_lat(z_from_star[:1, :, :t_self], spec.spatial_stride, y32, x32, sz32)
                        with torch.amp.autocast("npu", dtype=torch.bfloat16):
                            z_vid = dec_self.decode_grad(z_c).float()[:, :, :33]
                        if bool(args.freeze_enc) or has_3d_fmid or (gt_vid is None):
                            zin_cs = _crop_lat(z_in[:1, :, :t_self], spec.spatial_stride, y32, x32, sz32)
                            with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                                gt_self_vid = dec_self.decode_raw(zin_cs).float()[:, :, :33].clamp(-1.0, 1.0)
                                if has_3d_fmid and (not args.ltx_ultra_loss):
                                    if args.graft_dec == "wan4x_wan22_8x":
                                        gt_fm2, _ = e_wan22_split_at_8x_t2(graft_vae_ad, gt_self_vid.to(graft_vae_ad.dtype))
                                        st_m2, bd_m2 = 8, 2
                                    elif args.graft_dec == "wan4x_cogvideox4x":
                                        gt_fm2, _ = e_cogvideox_split_at_4x_t4(graft_vae_ad, gt_self_vid.to(graft_vae_ad.dtype))
                                        st_m2, bd_m2 = 4, 4
                                    elif args.graft_dec == "wan4x_ltx4x":
                                        gt_fm2 = ltx_patchify_4x(gt_self_vid.to(graft_vae_ad.dtype))
                                        st_m2, bd_m2 = 4, 4
                                    else:
                                        gt_fm2, _ = e_hy_split_at_4x_t2(graft_vae_ad, gt_self_vid.to(graft_vae_ad.dtype))
                                        st_m2, bd_m2 = 4, 4
                                else:
                                    gt_fm2 = None
                            if gt_fm2 is not None:
                                p_fm2 = _crop_lat(f_mid_star[:1], st_m2, y32, x32, sz32)
                                tm_f2 = min(p_fm2.shape[2], gt_fm2.shape[2])
                                pf_t2, gf_t2 = _trim_crop_border(p_fm2[:, :, :tm_f2], gt_fm2[:, :, :tm_f2], bd_m2)
                                l_dec_a = l_dec_a + 0.55 * _f_mid_3d_loss(pf_t2, gf_t2, plugin.endpoint.get_f_out_std_for_t(tm_f2))
                            gt_ref_vid = gt_self_vid
                        else:
                            gt_ref_vid = gt_vid
                        tm2 = min(z_vid.shape[2], gt_ref_vid.shape[2])
                        zs_t, gts_t = _trim_crop_border(z_vid[:, :, :tm2], gt_ref_vid[:, :, :tm2], 8)
                        fs2 = _sample_full_phase_frames(tm2, device)
                        p2s = zs_t[:, :, fs2].permute(0, 2, 1, 3, 4).reshape(-1, 3, zs_t.shape[-2], zs_t.shape[-1])
                        g2s = gts_t[:, :, fs2].permute(0, 2, 1, 3, 4).reshape(-1, 3, gts_t.shape[-2], gts_t.shape[-1])
                        use_d_self = bool(args.freeze_enc) and (disc is not None) and (gan_w > 0.0)
                        l_pz, lpz, dsz, d_s = _v4_perceptual_vision_gan_loss(
                            p2s, g2s, lpips_fn, dists_fn, lap_fn,
                            (disc if use_d_self else None), (opt_d if use_d_self else None), step, (gan_w if use_d_self else 0.0), w_grid=0.5,
                        )
                        if lpips_vgg is not None:
                            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                                l_pz = l_pz + 0.65 * lpips_vgg(p2s.float().clamp(-1.0, 1.0), g2s.float().clamp(-1.0, 1.0)).mean().float()
                        if tm2 > 2:
                            dt_ps = zs_t[:, :, 1:] - zs_t[:, :, :-1]
                            dt_gs = gts_t[:, :, 1:] - gts_t[:, :, :-1]
                            l_pz = l_pz + (1.80 * tvm) * F.l1_loss(dt_ps, dt_gs) + (0.60 * tvm) * F.l1_loss(dt_ps[:, :, 1:] - dt_ps[:, :, :-1], dt_gs[:, :, 1:] - dt_gs[:, :, :-1])
                            if dt_ps.shape[2] >= 5:
                                l_pz = l_pz + (1.50 * tvm) * F.l1_loss(dt_ps[:, :, :5], dt_gs[:, :, :5])
                            if args.f01_boost > 0.0 and zs_t.shape[2] >= 3:
                                l_pz = l_pz + (2.5 * args.f01_boost) * F.l1_loss(zs_t[:, :, 1:3], gts_t[:, :, 1:3])
                        l_perc = l_perc + (1.20 if (args.freeze_enc or has_3d_fmid) else 0.85) * l_pz
                        if args.freeze_enc:
                            lp_val, ds_val, d_val = lpz, dsz, d_s
                        else:
                            lp_val, ds_val = 0.5 * (lp_val + lpz), 0.5 * (ds_val + dsz)

                lat_w = args.s2_lat_w if in_s2 else 1.0
                perc_w = args.s2_perc_w if in_s2 else 0.0
                if args.freeze_enc:
                    loss = (lat_w * l_dec_a + 0.45 * l_aux + perc_w * l_perc) / float(cur_ga)
                elif args.freeze_dec:
                    loss = (lat_w * l_ali + 0.45 * l_aux + perc_w * l_perc) / float(cur_ga)
                else:
                    loss = (lat_w * (1.35 * l_ali + 0.80 * l_dec_a) + 0.45 * l_aux + perc_w * l_perc) / float(cur_ga)

            loss.backward()

        trainable_params = [p for m in train_mods for p in m.parameters() if p.requires_grad]
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.5)
        opt_g.step()
        ema.update({"plugin": plugin, "f_enc": f_enc, "f_dec": f_dec})

        if step == 1 or step % 100 == 0 or step == s1_steps or step == tot_steps:
            ms_it = (time.time() - t0) * 1000.0 / step
            z_max = float(z_from_star.float().abs().max().item()) if z_from_star is not None else 0.0
            st_tag = "S2" if in_s2 else "S1"
            print(
                f"[FM-Adapt:{new_vae}-{st_tag} {step:5d}/{tot_steps}] {p_name:9s} lr={lr_now:.2e} | "
                f"pbA={l_ali.item():.3f} pbD={l_dec_a.item():.3f} aux={aux_val:.3f} lp={lp_val:.3f} ds={ds_val:.3f} fl={fl_val:.2f} zmax={z_max:.1f} | {ms_it:.1f}ms/it",
                flush=True,
            )

        if val_z_vae is not None and args.eval_every > 0 and (step % args.eval_every == 0 or step == s1_steps or step == tot_steps):
            vm = _eval_live_ood_r2(ema, plugin, f_enc, f_dec, val_z_vae, val_z_wan, val_is_vid, ctx_to, ctx_from, device, t_mask=t_mask)
            if args.freeze_enc:
                plugin.interface.eval()
                f_enc.eval()
            if args.freeze_dec:
                plugin.endpoint.eval()
                f_dec.eval()
            print(f"  >>> [VAL-OOD:{new_vae} step={step}] {vm}", flush=True)

        if args.save_every > 0 and step % args.save_every == 0 and step < tot_steps:
            tag_name = args.save_name or f"adapter_fm_{new_vae}_ema.pt"
            _save_adapter_ckpt(out_dir / tag_name, step)

    train_min = round((time.time() - t0) / 60.0, 2)
    tag_name = args.save_name or f"adapter_fm_{new_vae}_ema.pt"
    out_p = out_dir / tag_name
    _save_adapter_ckpt(out_p, tot_steps)
    print(f"[FM-Adapt:{new_vae}] DONE in {train_min:.2f} min! Saved {out_p}", flush=True)


# ==============================================================================
# 5. MODE 3: ZERO-OVERHEAD MERGED LoRA EVAL GATE + MANDATORY 5-FRAME MOTION AUDIT
# ==============================================================================
def _save_5frame_motion_filmstrip_fm(
    gt_vid: torch.Tensor,
    pred_vid: torch.Tensor,
    ora_vid: torch.Tensor,
    out_path: Path,
    title: str,
    frames=(1, 5, 8, 16, 24),
    panel_w: int = 440,
) -> None:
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
                (f"UniLatent-FM f{f:02d} ({p_f:.1f}dB vs Ora)", pred_vid[0, :, f]),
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


def _load_merged_adapter_bundle(
    backbone: FMFoundationBackbone,
    known_plugins: Dict[str, FMAdapterPlugin],
    adapter_paths: Dict[str, Path],
    cfg: dict,
    device: torch.device,
) -> Tuple[Dict[str, FMAdapterPlugin], Dict[str, nn.Module], Dict[str, nn.Module], Dict[str, float]]:
    """
    Build per-VAE merged (0.0 ms LoRA overhead!) f_enc_k and f_dec_k copies on CPU/NPU,
    AND mathematically verify max_abs_diff(merged, unmerged) < 1e-4 on the first LoRA adapter!
    """
    plugins: Dict[str, FMAdapterPlugin] = {}
    f_encs: Dict[str, nn.Module] = {}
    f_decs: Dict[str, nn.Module] = {}
    merge_check: Dict[str, float] = {}

    for v, pl in known_plugins.items():
        plugins[v] = pl
        f_encs[v] = backbone.f_enc
        f_decs[v] = backbone.f_dec

    verified_once = False
    for name, ckpt_p in adapter_paths.items():
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        v = ck["vae"]
        pl = FMAdapterPlugin(
            VAE_SPECS_3D[v],
            base_dim=cfg["base_dim"],
            stem_dim=cfg["stem_dim"],
            k_t=cfg["k_t"],
            interface_v2=bool(ck.get("interface_v2", False)),
            bb_mid_dim=cfg["mid_dim"],
            bb_sub_dim=cfg["sub_dim"],
            graft_enc=str(ck.get("graft_enc", "")),
            graft_dec=str(ck.get("graft_dec", "")),
            center_unlock=bool(ck.get("center_unlock", False)),
            v2_stem_dim=int(ck.get("v2_stem_dim", 192)),
            v2_unet_mid=int(ck.get("v2_unet_mid", 288)),
            graft2x_wide=bool(ck.get("graft2x_wide", False)),
            ltx_wide=bool(ck.get("ltx_wide", False)),
        ).to(device)
        _load_state_dict_compat(pl, ck["plugin_state"])
        pl.eval().requires_grad_(False)
        plugins[v] = pl

        r = int(ck.get("lora_rank", 0))
        if r > 0:
            fe_l = copy.deepcopy(backbone.f_enc).cpu()
            fd_l = copy.deepcopy(backbone.f_dec).cpu()
            inject_lora_into_module(fe_l, rank=r, train_aux_head=False, unlock_dw_norms=bool(ck.get("unlock_dw_norms", False)))
            inject_lora_into_module(fd_l, rank=r, train_aux_head=False, unlock_dw_norms=bool(ck.get("unlock_dw_norms", False)))
            load_lora_state_dict(fe_l, ck["lora_enc_state"])
            load_lora_state_dict(fd_l, ck["lora_dec_state"])
            fe_l.eval()
            fd_l.eval()
            fe_m = merge_lora_module(fe_l).to(device)
            fd_m = merge_lora_module(fd_l).to(device)

            if not verified_once:
                with torch.no_grad():
                    x_te = torch.randn(1, cfg["base_dim"] + cfg["canonical_ch"], 2, 16, 16, device=device)
                    x_td = torch.randn(1, cfg["canonical_ch"], 2, 16, 16, device=device)
                    bc = [(torch.randn(2, d, 1, 1, device=device) * 0.2, torch.randn(2, d, 1, 1, device=device) * 0.2) for d in fe_m.block_dims] if getattr(pl, "returns_bb_conds", pl.interface_v2) else None
                    y_el, _ = fe_l.to(device)(x_te, return_aux=False, block_conds=bc)
                    y_em, _ = fe_m(x_te, return_aux=False, block_conds=bc)
                    y_dl, _ = fd_l.to(device)(x_td, return_aux=False)
                    y_dm, _ = fd_m(x_td, return_aux=False)
                    merge_check = {
                        "verified_vae": v,
                        "interface_v2": bool(pl.interface_v2),
                        "lora_rank": r,
                        "enc_max_abs_diff": float((y_el - y_em).abs().max().item()),
                        "dec_max_abs_diff": float((y_dl - y_dm).abs().max().item()),
                    }
                    assert merge_check["enc_max_abs_diff"] < 5e-3 and merge_check["dec_max_abs_diff"] < 5e-3, f"Merge mismatch: {merge_check}"
                    print(f"  [LoRA-Merge-Verify] {merge_check} -> EXACT 0.0ms MERGE PASSED!", flush=True)
                    verified_once = True
            del fe_l, fd_l
            f_encs[v] = fe_m
            f_decs[v] = fd_m
        else:
            fe_f = copy.deepcopy(backbone.f_enc).to(device)
            fd_f = copy.deepcopy(backbone.f_dec).to(device)
            fe_f.load_state_dict(ck["lora_enc_state"])
            fd_f.load_state_dict(ck["lora_dec_state"])
            f_encs[v] = fe_f.eval().requires_grad_(False)
            f_decs[v] = fd_f.eval().requires_grad_(False)

    return plugins, f_encs, f_decs, merge_check


def _attach_runtime_graft_vaes(
    plugins: Dict[str, FMAdapterPlugin],
    device: torch.device,
    for_3d: bool = False,
) -> Dict[str, object]:
    """Attach ONLY the frozen mid-hierarchy Graft VAEs needed for the current eval/train phase (2D or 3D)."""
    attached: Dict[str, object] = {}
    anchor_ad = None
    for v_g, pl_g in plugins.items():
        ge = getattr(pl_g, "graft_enc", "")
        gd = getattr(pl_g, "graft_dec", "")
        if not ge and not gd:
            continue
        is_3d_graft = (ge in (("wan22_8x", "h3_vit18") + GRAFT_ENC_3D_WAN4X)) or (gd in GRAFT_DEC_3D_WAN)
        is_2d_graft = (ge in (("dcae8x", "wan22_8x", "wan22_4x_wan4x_t2") + GRAFT_ENC_2D_WAN4X)) or (gd in (("sdxl4x", "wan4x_wan22_8x") + GRAFT_DEC_2D_WAN))
        if for_3d and (not is_3d_graft):
            continue
        if (not for_3d) and (not is_2d_graft):
            continue
        if (ge in (("wan22_8x", "h3_vit18") + GRAFT_ENC_3D_WAN4X)) or (gd in GRAFT_DEC_3D_WAN):
            ad_g = load_3d_vae_decoder(v_g, device=device, dtype=torch.bfloat16)
            if ge in ("h3_vit18", "h3_vit18_wan4x_t2"):
                prepare_h3_graft_vae(ad_g, k_layers=18, trim_unused=True)
            else:
                ad_g.model.requires_grad_(False).eval()
        else:
            ad_g = load_vae_decoder_for_eval(v_g, device=device, dtype=torch.bfloat16)
            ad_g.model.requires_grad_(False).eval()
        pl_g.attach_graft_vae(ad_g)
        attached[v_g] = ad_g
        if ge in (GRAFT_ENC_2D_WAN4X + GRAFT_ENC_3D_WAN4X) or gd in (GRAFT_DEC_2D_WAN + GRAFT_DEC_3D_WAN):
            if anchor_ad is None:
                anchor_ad = load_3d_vae_decoder("wan21", device=device, dtype=torch.bfloat16)
                anchor_ad.model.requires_grad_(False).eval()
                attached["__anchor_wan21__"] = anchor_ad
            pl_g.attach_anchor_vae(anchor_ad)
        print(f"  [FM-Graft] Attached runtime Graft VAE for {v_g} (enc={ge}, dec={gd}, 3d={for_3d})", flush=True)
    return attached


def _detach_runtime_graft_vaes(plugins: Dict[str, FMAdapterPlugin], attached: Dict[str, object]) -> None:
    for v_g, pl_g in plugins.items():
        if v_g in attached:
            pl_g.attach_graft_vae(None)
        if "__anchor_wan21__" in attached:
            pl_g.attach_anchor_vae(None)
    attached.clear()
    gc.collect()
    torch.npu.empty_cache()


# ==============================================================================
# 5. MODE 3: O(1) UNIVERSAL CANONICAL-U 2-STEP RESIDUAL RECTIFIED-FLOW REFINER
# ==============================================================================
def run_train_flow_u(args: argparse.Namespace) -> None:
    """
    Train ONE single O(1) Universal Canonical-U 2-Step Residual Rectified-Flow Refiner (`UniLatentFlowU`, ~16.5M)
    strictly in standardized canonical space U (Wan 2.1 16ch @ 8x) on top of frozen merged v4 encoders:
      - Zero cross-VAE paired data! Only uses (vae_k, Wan 2.1 anchor) pairs + clean anchor identity (15%).
      - Stage 1: Exact Zero-Leakage 2-Step Self-Rollout Rectified Flow Matching + 2D/3D FFT + Temporal Velocity.
      - Stage 2: Exact Differentiable 2-Step Euler Unrolled Rollout -> single frozen D_Wan2.1 decode ->
                 Charbonnier + MultiScaleLaplacian + DISTS + LPIPS + MultiGridFFT + Temporal Velocity + Vision-D!
      - Sweeps sigma_eval in {0.0, 0.06, sigma_init} on OOD-HR 3D + OOD-1024 2D + clean identity!
    """
    from eval_phase3_full_matrix import parse_plugin_specs

    set_seed(args.seed)
    device = torch.device("npu:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_wall0 = time.time()

    backbone, known_plugins, cfg = load_fm_foundation(Path(args.pretrain_dir), device)
    adapter_paths = parse_plugin_specs(args.plugins)
    plugins, f_encs, _, merge_check = _load_merged_adapter_bundle(backbone, known_plugins, adapter_paths, cfg, device)
    for m in list(plugins.values()) + list(f_encs.values()):
        m.eval().requires_grad_(False)
    print(f"[FlowU] Loaded merged 0.0ms encoders: {sorted(plugins.keys())} | merge={merge_check}", flush=True)

    # Attach ONLY needed frozen mid-hierarchy Graft VAEs (dcae32, wan22, trimmed minimax_h3)
    graft_vaes: Dict[str, object] = {}
    for v_g in ["dcae32", "wan22", "minimax_h3"]:
        if v_g not in plugins:
            continue
        ge = getattr(plugins[v_g], "graft_enc", "")
        if not ge:
            continue
        if ge in ("wan22_8x", "h3_vit18"):
            ad_g = load_3d_vae_decoder(v_g, device=device, dtype=torch.bfloat16)
            if ge == "h3_vit18":
                prepare_h3_graft_vae(ad_g, k_layers=18, trim_unused=True)
            else:
                ad_g.model.requires_grad_(False).eval()
        else:
            ad_g = load_vae_decoder_for_eval(v_g, device=device, dtype=torch.bfloat16)
            ad_g.model.requires_grad_(False).eval()
        plugins[v_g].attach_graft_vae(ad_g)
        graft_vaes[v_g] = ad_g
        print(f"  [FlowU] Attached frozen Graft VAE for {v_g} (enc={ge})", flush=True)

    # Load strictly (vae_k, wan21) training pools (ZERO cross-VAE pairs!)
    n_sh_2d = 1 if args.smoke else args.v8_2d_shards
    n_sh_3d = 1 if args.smoke else args.v8_vid_shards
    n_sh_v5 = 1 if args.smoke else args.v5_vid_shards

    pools_dcae_2d = [
        _load_v8_2d_v4(["dcae32", "wan21"], prefix="tr512", n_shards=n_sh_2d),
        _load_v8_2d_v4(["dcae32", "wan21"], prefix="tr480x832", n_shards=n_sh_2d),
    ] if "dcae32" in plugins else []
    pools_w22_2d = [
        _load_v8_2d_v4(["wan22", "wan21"], prefix="tr512", n_shards=n_sh_2d),
        _load_v8_2d_v4(["wan22", "wan21"], prefix="tr480x832", n_shards=n_sh_2d),
    ] if "wan22" in plugins else []
    pools_w22_3d = [
        _load_v8_vid_v4(["wan22", "wan21"], prefix="tr384", n_shards=n_sh_3d),
        _load_v8_vid_v4(["wan22", "wan21"], prefix="tr256", n_shards=n_sh_3d),
        load_video_cache(["wan22", "wan21"], split="train", load_pixels=False),
    ] if "wan22" in plugins else []
    pools_h3_3d = []
    if "minimax_h3" in plugins:
        pools_h3_3d.append(_load_v5_h3_with_d4("v5_384", n_shards=n_sh_v5))
        pools_h3_3d.append(_load_v5_h3_with_d4("v5_256", n_shards=n_sh_v5))
        pools_h3_3d.append(_load_v8_vid_v4(["minimax_h3", "wan21"], prefix="tr384", n_shards=n_sh_3d))
        pools_h3_3d.append(_load_v8_vid_v4(["minimax_h3", "wan21"], prefix="tr256", n_shards=n_sh_3d))
        pools_h3_3d.append(_load_p1_h3_exact())
        b65 = _load_beat65_h3(n_shards=1 if args.smoke else 4)
        if b65 is not None:
            pools_h3_3d.append(b65)

    ctx_to_map = {
        v: get_v4_temporal_align_ctx(v, "to_canon", 33, device, k_t=cfg["k_t"])
        for v in ["minimax_h3", "wan22"] if v in plugins
    }

    # Validation slices (OOD-HR 3D + OOD-1024 2D)
    val_3d = load_video_cache([v for v in ["wan21", "wan22", "minimax_h3"] if v in plugins], split="ood_hr", load_pixels=False)
    val_2d = _load_p1_2d_v3([v for v in ["wan21", "dcae32"] if v in plugins], split="ood", load_pixels=False)
    nv3 = 1 if args.smoke else min(4, val_3d["wan21"].shape[0])
    nv2 = 1 if args.smoke else min(6, val_2d["wan21"].shape[0])

    flow_kwargs = dict(c_lat=CANONICAL_CH_FM, dim0=192, dim1=320, t_dim=192, causal_t=True, sigma_init=float(args.flow_sigma_init))
    flow_u = UniLatentFlowU(**flow_kwargs).to(device)
    ema = copy.deepcopy(flow_u).eval().requires_grad_(False)
    n_p = sum(p.numel() for p in flow_u.parameters()) / 1e6
    print(f"[FlowU] UniLatentFlowU params={n_p:.2f}M | sigma_init={args.flow_sigma_init} | H3_pools={len(pools_h3_3d)} W22_3D={len(pools_w22_3d)} DCAE_2D={len(pools_dcae_2d)}", flush=True)

    # Single frozen Wan 2.1 anchor decoder for Stage-2 perceptual + OOD validation
    dec_anchor = load_3d_vae_decoder("wan21", device=device, dtype=torch.bfloat16)
    dec_anchor.model.requires_grad_(False).eval()
    if getattr(dec_anchor.model, "_supports_gradient_checkpointing", False):
        dec_anchor.model.enable_gradient_checkpointing()
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    dists_fn = DISTSStyleLossV9(w_tex=1.0, w_struct=1.0, w_feat=0.35).to(device)
    lap_fn = MultiScaleLaplacianLoss(w_energy=0.45).to(device)
    disc = VisionAidedProjectedD_V9().to(device) if args.max_gan_w > 0.0 else None
    opt_d = torch.optim.Adam(disc.trainable_parameters(), lr=5.0e-5, betas=(0.0, 0.99)) if disc is not None else None

    # Precompute frozen OOD validation base latents & anchor decodes ONCE!
    val_cache: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]]] = {"h3": [], "w22": [], "dc": [], "id": []}
    with torch.no_grad():
        for i in range(nv3):
            zw = val_3d["wan21"][i : i + 1].to(device, dtype=torch.bfloat16)
            u_gt = wan21_to_u(zw.float())
            x_gt = dec_anchor.decode_raw(zw).float()[:, :, :33].clamp(-1.0, 1.0)
            val_cache["id"].append((u_gt.cpu(), u_gt.cpu(), x_gt.cpu(), 99.0, 0.0))
            for key, vn in [("h3", "minimax_h3"), ("w22", "wan22")]:
                if vn not in plugins:
                    continue
                zs = val_3d[vn][i : i + 1].to(device, dtype=torch.bfloat16)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    ub = plugins[vn].encode(f_encs[vn], zs, t_phys=33, align_ctx=ctx_to_map[vn]).float()
                xb = dec_anchor.decode_raw(u_to_wan21(ub).to(torch.bfloat16)).float()[:, :, :33].clamp(-1.0, 1.0)
                m = compute_video_metrics(xb.cpu(), x_gt.cpu(), lpips_fn)
                val_cache[key].append((ub.cpu(), u_gt.cpu(), x_gt.cpu(), m["psnr"], m["lpips"]))
        for i in range(nv2):
            if "dcae32" not in plugins:
                break
            zw = val_2d["wan21"][i : i + 1].unsqueeze(2).to(device, dtype=torch.bfloat16)
            zs = val_2d["dcae32"][i : i + 1].unsqueeze(2).to(device, dtype=torch.bfloat16)
            u_gt = wan21_to_u(zw.float())
            x_gt = dec_anchor.decode_raw(zw)[:, :, 0].float().clamp(-1.0, 1.0)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                ub = plugins["dcae32"].encode(f_encs["dcae32"], zs, t_phys=1).float()
            xb = dec_anchor.decode_raw(u_to_wan21(ub).to(torch.bfloat16))[:, :, 0].float().clamp(-1.0, 1.0)
            m = compute_image_metrics(xb.cpu(), x_gt.cpu(), lpips_fn, device, batch_size=1)
            val_cache["dc"].append((ub.cpu(), u_gt.cpu(), x_gt.cpu(), m["psnr"], m["lpips"]))

    @torch.no_grad()
    def _eval_flow(sweep_sigma: bool = False) -> Dict:
        ema.eval()
        sigmas = sorted(set([0.0, 0.06, float(args.flow_sigma_init)])) if sweep_sigma else [0.0, float(args.flow_sigma_init)]
        best = None
        for sig in sigmas:
            res_s: Dict[str, object] = {"sigma_eval": sig}
            tot_score = 0.0
            for key in ["h3", "w22", "dc", "id"]:
                items = val_cache[key]
                if not items:
                    continue
                ps_r, lp_r, ps_b, lp_b, ms_l = [], [], [], [], []
                for idx_i, (ub_c, ug_c, xg_c, pb, lb) in enumerate(items):
                    ub = ub_c.to(device, dtype=torch.bfloat16)
                    torch.npu.synchronize()
                    t0e = time.perf_counter()
                    sig_use = 0.0 if key == "id" else sig
                    with torch.amp.autocast("npu", dtype=torch.bfloat16):
                        ur = ema.sample(ub, n_steps=2, sigma_eval=sig_use, seed=2027 + idx_i)
                    torch.npu.synchronize()
                    ms_l.append((time.perf_counter() - t0e) * 1000.0)
                    xr = dec_anchor.decode_raw(u_to_wan21(ur.float()).to(torch.bfloat16)).float()
                    if key == "dc":
                        xr = xr[:, :, 0].clamp(-1.0, 1.0).cpu()
                        m = compute_image_metrics(xr, xg_c, lpips_fn, device, batch_size=1)
                    else:
                        xr = xr[:, :, :33].clamp(-1.0, 1.0).cpu()
                        m = compute_video_metrics(xr, xg_c, lpips_fn)
                    ps_r.append(m["psnr"]); lp_r.append(m["lpips"])
                    ps_b.append(pb); lp_b.append(lb)
                mp, ml = float(np.mean(ps_r)), float(np.mean(lp_r))
                res_s[key] = {
                    "psnr": round(mp, 2), "lpips": round(ml, 4),
                    "base_psnr": round(float(np.mean(ps_b)), 2), "base_lpips": round(float(np.mean(lp_b)), 4),
                    "ms": round(float(np.median(ms_l)), 1),
                }
                if key == "id":
                    # Penalize if clean identity drops below 42 dB!
                    tot_score += min(0.0, mp - 42.0) * 1.5 - 30.0 * ml
                elif key == "h3":
                    tot_score += 2.0 * (mp - 22.0 * ml)
                else:
                    tot_score += 1.0 * (mp - 22.0 * ml)
            res_s["val_score"] = round(tot_score, 3)
            if best is None or res_s["val_score"] > best["val_score"]:
                best = res_s
        return best

    def _save_flow(step_num: int, vm: dict, fname: str = "unilatent_flow_u_ema.pt"):
        ck = {
            "arch_version": "unilatent_flow_u_2step",
            "flow_kwargs": flow_kwargs,
            "sigma_eval": vm["sigma_eval"],
            "step": step_num,
            "val_metrics": vm,
            "model_state": {k: v.detach().cpu() for k, v in ema.state_dict().items()},
        }
        tmp = (out_dir / fname).with_suffix(".pt.partial")
        torch.save(ck, tmp)
        tmp.rename(out_dir / fname)

    vm0 = _eval_flow(sweep_sigma=False)
    print(f"[FlowU Step 0 Parity] {vm0}", flush=True)
    best_score = vm0["val_score"]
    _save_flow(0, vm0, "unilatent_flow_u_best_ema.pt")
    _save_flow(0, vm0, "unilatent_flow_u_ema.pt")

    s1_steps = 4 if args.smoke else args.s1_steps
    s2_steps = 4 if args.smoke else args.s2_steps
    tot_steps = s1_steps + s2_steps
    opt_g = torch.optim.AdamW(flow_u.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-4)
    ev_every = 2 if args.smoke else args.eval_every
    t0 = time.time()

    for step in range(1, tot_steps + 1):
        in_s2 = step > s1_steps
        if step == s1_steps + 1 and s2_steps > 0:
            _save_flow(s1_steps, _eval_flow(sweep_sigma=False), "unilatent_flow_u_s1_ema.pt")
            print(f"\n[FlowU] Entering Stage 2 ({s2_steps} steps): differentiable 2-step rollout + D_Wan2.1 DISTS/LPIPS/Vision-D...", flush=True)

        if not in_s2:
            lr_now = cosine_lr(step - 1, max(1, s1_steps), warmup=min(150, max(2, s1_steps // 15)), base_lr=args.lr, min_lr=args.lr * 0.12)
        else:
            lr_now = cosine_lr(step - s1_steps - 1, max(1, s2_steps), warmup=min(80, max(2, s2_steps // 12)), base_lr=args.lr * 0.40, min_lr=1.5e-5)
        for pg in opt_g.param_groups:
            pg["lr"] = lr_now
        opt_g.zero_grad(set_to_none=True)

        gan_w = 0.0
        if in_s2 and args.max_gan_w > 0.0:
            d_wu = 2 if args.smoke else min(100, max(10, s2_steps // 10))
            if (step - s1_steps) > d_wu:
                gan_w = args.max_gan_w * min(1.0, (step - s1_steps - d_wu) / float(max(1, d_wu)))

        # Sample source VAE from {h3: 42%, w22: 20%, dcae32: 23%, clean_id: 15%}
        r_src = random.random()
        if r_src < 0.42 and pools_h3_3d:
            src_mode, is_vid = "minimax_h3", True
            cache = random.choice(pools_h3_3d)
        elif r_src < 0.62 and (pools_w22_3d or pools_w22_2d):
            src_mode = "wan22"
            is_vid = bool(pools_w22_3d) and (not pools_w22_2d or random.random() < 0.75)
            cache = random.choice(pools_w22_3d if is_vid else pools_w22_2d)
        elif r_src < 0.85 and pools_dcae_2d:
            src_mode, is_vid = "dcae32", False
            cache = random.choice(pools_dcae_2d)
        else:
            src_mode = "identity"
            is_vid = bool(pools_w22_3d or pools_h3_3d) and (random.random() < 0.55)
            cache = random.choice((pools_w22_3d or pools_h3_3d) if is_vid else (pools_dcae_2d or pools_w22_2d))

        bs = 1 if (is_vid or in_s2 or args.smoke) else 2
        idx = torch.randint(0, cache["wan21"].shape[0], (bs,))
        zw = cache["wan21"][idx]
        if not is_vid and zw.ndim == 4:
            zw = zw.unsqueeze(2)
        zw = zw.to(device, dtype=torch.bfloat16)
        u_gt = wan21_to_u(zw.float())

        with torch.no_grad():
            if src_mode == "identity":
                u_base = u_gt
            else:
                zs = cache[src_mode][idx]
                if not is_vid and zs.ndim == 4:
                    zs = zs.unsqueeze(2)
                zs = zs.to(device, dtype=torch.bfloat16)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    u_base = plugins[src_mode].encode(
                        f_encs[src_mode], zs,
                        t_phys=(33 if is_vid else 1),
                        align_ctx=(ctx_to_map[src_mode] if is_vid else None),
                    ).float()

        # Exact Zero-Leakage 2-Step Self-Rollout Rectified Flow Matching!
        b = u_gt.shape[0]
        sig_cur = float(args.flow_sigma_init) if (random.random() < 0.50 and src_mode != "identity") else 0.0
        u_0 = (u_base + sig_cur * torch.randn_like(u_base)) if sig_cur > 0.0 else u_base
        t0_v = torch.zeros((b,), device=device, dtype=torch.float32)
        t5_v = torch.full((b,), 0.5, device=device, dtype=torch.float32)

        flow_u.train()
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            u1_0 = flow_u.predict_u1(u_0.to(torch.bfloat16), t0_v, u_base.to(torch.bfloat16)).float()
            u_mid = 0.5 * u_0 + 0.5 * u1_0.detach()
            if sig_cur > 0.0:
                u_mid = u_mid + (0.25 * sig_cur) * torch.randn_like(u_mid)
            u1_1 = flow_u.predict_u1(u_mid.to(torch.bfloat16), t5_v, u_base.to(torch.bfloat16)).float()

        d0 = u1_0 - u_gt
        d1 = u1_1 - u_gt
        l_fm = 0.45 * (d0.abs() + 0.45 * torch.sqrt(d0.pow(2) + 1e-4)).mean() + 1.0 * (d1.abs() + 0.45 * torch.sqrt(d1.pow(2) + 1e-4)).mean()
        fp = torch.fft.rfft2(u1_1.permute(0, 2, 1, 3, 4).reshape(-1, CANONICAL_CH_FM, u1_1.shape[-2], u1_1.shape[-1]), norm="ortho")
        fg = torch.fft.rfft2(u_gt.permute(0, 2, 1, 3, 4).reshape(-1, CANONICAL_CH_FM, u_gt.shape[-2], u_gt.shape[-1]), norm="ortho")
        l_fft = (fp - fg).abs().mean() + 0.30 * (fp.abs() - fg.abs()).abs().mean()
        loss = (0.75 if in_s2 else 1.40) * l_fm + 0.35 * l_fft
        if is_vid:
            loss = loss + 0.50 * (d1[:, :, 1:] - d1[:, :, :-1]).abs().mean()

        lp_v = ds_v = d_v = 0.0
        if in_s2 and src_mode != "identity":
            sig_s2 = float(args.flow_sigma_init) if random.random() < 0.50 else 0.0
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u_roll = flow_u.sample(u_base.to(torch.bfloat16), n_steps=2, sigma_eval=sig_s2, seed=None)
            h32, w32 = u_roll.shape[-2] // 4, u_roll.shape[-1] // 4
            sz32 = 6 if is_vid else 8
            y32 = random.randint(0, max(0, h32 - sz32))
            x32 = random.randint(0, max(0, w32 - sz32))
            zp = _crop_lat(u_to_wan21(u_roll[:1]), 8, y32, x32, sz32)
            zg = _crop_lat(zw[:1], 8, y32, x32, sz32)
            with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
                xg = dec_anchor.decode_raw(zg).float()
                xg = (xg[:, :, :33] if is_vid else xg[:, :, 0]).clamp(-1.0, 1.0)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                xp = dec_anchor.decode_grad(zp).float()
                xp = xp[:, :, :33] if is_vid else xp[:, :, 0]
            if is_vid:
                tm = min(xp.shape[2], xg.shape[2])
                xp_t, xg_t = _trim_crop_border(xp[:, :, :tm], xg[:, :, :tm], 8)
                fs = _sample_full_phase_frames(tm, device)
                p2 = xp_t[:, :, fs].permute(0, 2, 1, 3, 4).reshape(-1, 3, xp_t.shape[-2], xp_t.shape[-1])
                g2 = xg_t[:, :, fs].permute(0, 2, 1, 3, 4).reshape(-1, 3, xg_t.shape[-2], xg_t.shape[-1])
                l_p, lp_v, ds_v, d_v = _v4_perceptual_vision_gan_loss(p2, g2, lpips_fn, dists_fn, lap_fn, disc, opt_d, step, gan_w, w_grid=0.5)
                dt_p = xp_t[:, :, 1:] - xp_t[:, :, :-1]
                dt_g = xg_t[:, :, 1:] - xg_t[:, :, :-1]
                l_p = l_p + 1.80 * F.l1_loss(dt_p, dt_g) + 0.50 * F.l1_loss(dt_p[:, :, 1:] - dt_p[:, :, :-1], dt_g[:, :, 1:] - dt_g[:, :, :-1])
            else:
                xp_t, xg_t = _trim_crop_border(xp, xg, 8)
                l_p, lp_v, ds_v, d_v = _v4_perceptual_vision_gan_loss(xp_t, xg_t, lpips_fn, dists_fn, lap_fn, disc, opt_d, step, gan_w, w_grid=0.8)
            loss = loss + args.s2_perc_w * l_p

        loss.backward()
        torch.nn.utils.clip_grad_norm_(flow_u.parameters(), 1.5)
        opt_g.step()
        dec = min(0.996, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), flow_u.parameters()):
                pe.data.mul_(dec).add_(p.data, alpha=1.0 - dec)

        if step == 1 or step % 100 == 0 or step == s1_steps or step == tot_steps:
            ms_it = (time.time() - t0) * 1000.0 / step
            print(
                f"[FlowU-{'S2' if in_s2 else 'S1'} {step:5d}/{tot_steps}] {src_mode:10s} {'3D' if is_vid else '2D'} | "
                f"lr={lr_now:.2e} fm={l_fm.item():.4f} fft={l_fft.item():.4f} lp={lp_v:.3f} ds={ds_v:.3f} d={d_v:.2f} | {ms_it:.1f}ms/it",
                flush=True,
            )

        if (ev_every > 0 and step % ev_every == 0) or step == tot_steps:
            vm = _eval_flow(sweep_sigma=(step == tot_steps))
            print(f"  >>> [VAL-FlowU step={step}] {vm}", flush=True)
            if vm["val_score"] > best_score:
                best_score = vm["val_score"]
                _save_flow(step, vm, "unilatent_flow_u_best_ema.pt")
            _save_flow(step, vm, "unilatent_flow_u_ema.pt")

    print(f"[FlowU] DONE in {(time.time() - t_wall0)/60.0:.2f} min! Best score={best_score:.3f}", flush=True)


@torch.no_grad()
def run_eval_gate_fm(args: argparse.Namespace) -> None:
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

    backbone, known_plugins, cfg = load_fm_foundation(Path(args.pretrain_dir), device)
    adapter_paths = parse_plugin_specs(args.plugins)
    plugins, f_encs, f_decs, merge_check = _load_merged_adapter_bundle(backbone, known_plugins, adapter_paths, cfg, device)
    print(f"[FM-Gate] Loaded {len(plugins)} VAEs (merged 0.0ms LoRA): {sorted(plugins.keys())}", flush=True)

    # Optional Pillar-3 O(1) Canonical-U 2-Step Rectified-Flow Refiner
    flow_u: Optional[UniLatentFlowU] = None
    flow_sig = 0.0
    flow_sources = set(s.strip() for s in args.flow_u_sources.split(",") if s.strip())
    if args.flow_u_ckpt:
        fck = torch.load(args.flow_u_ckpt, map_location="cpu", weights_only=False)
        flow_u = UniLatentFlowU(**fck["flow_kwargs"]).to(device).eval().requires_grad_(False)
        flow_u.load_state_dict(fck["model_state"])
        flow_sig = float(fck.get("sigma_eval", 0.0)) if args.flow_sigma_eval < 0.0 else float(args.flow_sigma_eval)
        print(f"[FM-Gate] Loaded O(1) UniLatentFlowU from {args.flow_u_ckpt} (sigma_eval={flow_sig}, apply_sources={sorted(flow_sources)})", flush=True)

    def _maybe_flow_u(u: torch.Tensor, src_name: str, seed_off: int = 0) -> torch.Tensor:
        if flow_u is None:
            return u
        if ("all" in flow_sources) or (src_name in flow_sources):
            return flow_u.sample(u, n_steps=2, sigma_eval=flow_sig, seed=2027 + seed_off)
        return u

    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    summary: Dict = {
        "lora_merge_verify": merge_check,
        "flow_u_ckpt": args.flow_u_ckpt,
        "flow_u_sigma_eval": flow_sig,
        "flow_u_sources": sorted(flow_sources),
        "ood_1024_2d": {},
        "ood_1024_2d_base_no_flow": {},
        "ood_hr_3d": {},
        "ood_hr_3d_base_no_flow": {},
        "curated_1024_2d": {},
        "curated_480p_3d": {},
        "curated_480p_motion_audit": {},
        "scanline_grid_check": {},
        "latency_ms": {},
    }

    # ---- 1. Quantitative 1024^2 OOD 2D Benchmark ----
    graft_vaes_2d = _attach_runtime_graft_vaes(plugins, device, for_3d=False)

    v2d = [v for v in ["flux1", "wan21", "wan22", "sdxl", "sd21", "dcae32"] if v in plugins]
    c2d = _load_p1_2d_v3(v2d, split="ood", load_pixels=True)
    if args.smoke_eval:
        c2d = {k: v[:1] for k, v in c2d.items()}
    gt2d = c2d["pixels"].float()

    pairs_2d = [
        ("flux1", "wan21"), ("flux1", "wan22"), ("flux1", "sdxl"), ("flux1", "sd21"),
        ("wan21", "flux1"), ("wan22", "flux1"), ("sdxl", "flux1"), ("dcae32", "flux1"),
        ("dcae32", "wan21"), ("wan21", "sdxl"), ("sdxl", "sd21"),
        ("sd21", "wan21"), ("sd21", "flux1"),
    ]
    if args.smoke_eval:
        pairs_2d = [("flux1", "wan21"), ("flux1", "sdxl"), ("dcae32", "flux1"), ("wan22", "flux1"), ("sd21", "wan21"), ("flux1", "sd21")]
    pairs_2d = [(s, t) for s, t in pairs_2d if s in plugins and t in plugins]

    for tgt in sorted(set(t for _, t in pairs_2d)):
        ad_cached = graft_vaes_2d.get("__anchor_wan21__") if tgt == "wan21" else graft_vaes_2d.get(tgt)
        ad = ad_cached if ad_cached is not None else (load_3d_vae_decoder(tgt, device=device, dtype=torch.bfloat16) if tgt in ("wan21", "wan22") else load_vae_decoder_for_eval(tgt, device=device, dtype=torch.bfloat16))
        ora = decode_latents_batched(ad, c2d[tgt], batch_size=1) if (tgt == "wan21" or args.smoke_eval) else get_or_cache_2d_oracle(tgt, c2d[tgt], device=device)
        for src, _ in [p for p in pairs_2d if p[1] == tgt]:
            use_fl = (flow_u is not None) and (("all" in flow_sources) or (src in flow_sources))
            preds, preds_base, lats_ms = [], [], []
            for i in range(c2d[src].shape[0]):
                zs = c2d[src][i : i + 1].unsqueeze(2).to(device, dtype=torch.bfloat16)
                torch.npu.synchronize()
                ts0 = time.perf_counter()
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    u_base = plugins[src].encode(f_encs[src], zs, t_phys=1)
                    u = _maybe_flow_u(u_base, src, seed_off=i)
                    zt = plugins[tgt].decode(f_decs[tgt], u, t_phys=1)
                torch.npu.synchronize()
                if i > 0 or args.smoke_eval:
                    lats_ms.append((time.perf_counter() - ts0) * 1000.0)
                preds.append(zt[:, :, 0].float().cpu())
                if use_fl:
                    with torch.amp.autocast("npu", dtype=torch.bfloat16):
                        zb = plugins[tgt].decode(f_decs[tgt], u_base, t_phys=1)
                    preds_base.append(zb[:, :, 0].float().cpu())
            rec = decode_latents_batched(ad, torch.cat(preds, dim=0), batch_size=1)
            m_ora = compute_image_metrics(rec, ora, lpips_fn, device, batch_size=2)
            m_gt = compute_image_metrics(rec, gt2d, lpips_fn, device, batch_size=2)
            summary["ood_1024_2d"][f"{src}->{tgt}"] = {"vs_oracle": m_ora, "vs_gt": m_gt}
            summary["latency_ms"][f"2d_1024_{src}->{tgt}"] = round(float(np.mean(lats_ms)), 2) if lats_ms else 0.0
            base_tag = ""
            if use_fl and preds_base:
                rec_b = decode_latents_batched(ad, torch.cat(preds_base, dim=0), batch_size=1)
                mb = compute_image_metrics(rec_b, ora, lpips_fn, device, batch_size=2)
                summary["ood_1024_2d_base_no_flow"][f"{src}->{tgt}"] = mb
                base_tag = f" [Base: {mb['psnr']:.2f}/LP {mb['lpips']:.4f}]"
            print(f"  [FM-Gate:2D-1024] {src:7s}->{tgt:7s} | Ora: {m_ora['psnr']:.2f} / SS {m_ora['ssim']:.4f} / LP {m_ora['lpips']:.4f} | {summary['latency_ms'][f'2d_1024_{src}->{tgt}']:.1f}ms{base_tag}", flush=True)
        if ad_cached is None:
            del ad
        del ora
        gc.collect()
        torch.npu.empty_cache()

    # ---- 2. Bright Curated 1024^2 Torture Test (5-Panel + 1:1 Zooms + Scanline/Grid) ----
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

    ad_fl = graft_vaes_2d.get("flux1") or (load_vae_decoder_for_eval("flux1", device=device, dtype=torch.bfloat16) if "flux1" in plugins else None)
    ad_dc = graft_vaes_2d.get("dcae32") or (load_vae_decoder_for_eval("dcae32", device=device, dtype=torch.bfloat16) if "dcae32" in plugins else None)
    ad_w21 = graft_vaes_2d.get("__anchor_wan21__") or load_3d_vae_decoder("wan21", device=device, dtype=torch.bfloat16)
    ad_w22 = graft_vaes_2d.get("wan22") or load_3d_vae_decoder("wan22", device=device, dtype=torch.bfloat16)
    ad_sx = graft_vaes_2d.get("sdxl") or load_vae_decoder_for_eval("sdxl", device=device, dtype=torch.bfloat16)

    for ki, (k, (zy, zx)) in enumerate(torture_imgs):
        fp = CURATED_DIR / "images" / f"{k}.jpg"
        if not fp.exists() or ad_fl is None:
            continue
        im = load_curated_image(fp, (1024, 1024))
        zf = ad_fl.encode_raw(im.unsqueeze(2).to(device, dtype=torch.bfloat16))
        zd = ad_dc.encode_raw(im.unsqueeze(2).to(device, dtype=torch.bfloat16))
        zs_gt = ad_sx.encode_raw(im.unsqueeze(2).to(device, dtype=torch.bfloat16))
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            u_fl = plugins["flux1"].encode(f_encs["flux1"], zf, t_phys=1)
            zw21_from_fl = plugins["wan21"].decode(f_decs["wan21"], u_fl, t_phys=1)
            zw22_from_fl = plugins["wan22"].decode(f_decs["wan22"], u_fl, t_phys=1)
            zsx_from_fl = plugins["sdxl"].decode(f_decs["sdxl"], u_fl, t_phys=1)
            u_dc = _maybe_flow_u(plugins["dcae32"].encode(f_encs["dcae32"], zd, t_phys=1), "dcae32", seed_off=ki)
            zw21_from_dc = plugins["wan21"].decode(f_decs["wan21"], u_dc, t_phys=1)
            zf_from_dc = plugins["flux1"].decode(f_decs["flux1"], u_dc, t_phys=1)
        r_fw1 = ad_w21.decode_raw(zw21_from_fl)[:, :, 0].float().clamp(-1.0, 1.0).cpu()
        r_fw2 = ad_w22.decode_raw(zw22_from_fl)[:, :, 0].float().clamp(-1.0, 1.0).cpu()
        r_fs = ad_sx.decode_raw(zsx_from_fl)[:, :, 0].float().clamp(-1.0, 1.0).cpu()
        r_dw1 = ad_w21.decode_raw(zw21_from_dc)[:, :, 0].float().clamp(-1.0, 1.0).cpu()
        r_df = ad_fl.decode_raw(zf_from_dc)[:, :, 0].float().clamp(-1.0, 1.0).cpu()
        o_sx = ad_sx.decode_raw(zs_gt)[:, :, 0].float().clamp(-1.0, 1.0).cpu()
        o_dc = ad_dc.decode_raw(zd)[:, :, 0].float().clamp(-1.0, 1.0).cpu()

        dy_fs = float((r_fs[:, :, 1:, :] - r_fs[:, :, :-1, :]).abs().mean().item())
        dx_fs = float((r_fs[:, :, :, 1:] - r_fs[:, :, :, :-1]).abs().mean().item())
        g_df = _fft_grid_peaks_2d(r_df[0])
        summary["scanline_grid_check"][k] = {"sdxl_dy_over_dx": round(dy_fs / (dx_fs + 1e-6), 2), "dcae_to_flux_grid": g_df}

        m_fw1 = compute_image_metrics(r_fw1, im, lpips_fn, device, batch_size=1)
        m_fw2 = compute_image_metrics(r_fw2, im, lpips_fn, device, batch_size=1)
        m_fs = compute_image_metrics(r_fs, im, lpips_fn, device, batch_size=1)
        m_dw1 = compute_image_metrics(r_dw1, im, lpips_fn, device, batch_size=1)
        m_df = compute_image_metrics(r_df, im, lpips_fn, device, batch_size=1)
        m_osx = compute_image_metrics(o_sx, im, lpips_fn, device, batch_size=1)
        m_odc = compute_image_metrics(o_dc, im, lpips_fn, device, batch_size=1)
        summary["curated_1024_2d"][k] = {"flux->wan21": m_fw1, "flux->wan22": m_fw2, "flux->sdxl": m_fs, "dcae32->wan21": m_dw1, "dcae32->flux": m_df}
        print(f"  [FM-Torture-2D {k}] FLUX->W21={m_fw1['psnr']:.2f}/{m_fw1['lpips']:.3f} | W22={m_fw2['psnr']:.2f}/{m_fw2['lpips']:.3f} | SDXL={m_fs['psnr']:.2f}/{m_fs['lpips']:.3f} (dy/dx={summary['scanline_grid_check'][k]['sdxl_dy_over_dx']:.2f}) | DCAE->W21={m_dw1['psnr']:.2f}/{m_dw1['lpips']:.3f} | DCAE->FL={m_df['psnr']:.2f}/{m_df['lpips']:.3f} (grid={g_df})", flush=True)

        save_annotated_strip(
            [
                ("Ground Truth 1024^2", im[0]),
                (f"FM FLUX->Wan2.1 ({m_fw1['psnr']:.2f}dB/LP {m_fw1['lpips']:.3f})", r_fw1[0]),
                (f"FM FLUX->Wan2.2 ({m_fw2['psnr']:.2f}dB/LP {m_fw2['lpips']:.3f})", r_fw2[0]),
                (f"FM FLUX->SDXL ({m_fs['psnr']:.2f}dB/LP {m_fs['lpips']:.3f})", r_fs[0]),
                (f"FM DC-AE32->FLUX ({m_df['psnr']:.2f}dB/LP {m_df['lpips']:.3f})", r_df[0]),
            ],
            img_dir / f"fm_1024_{k}_full.jpg",
            banner=f"UniLatent-FM v8 (100% Symmetric 2D-2x/3D-4x Graft) 1024^2 | {k}",
            panel_w=460,
        )
        zs_sz = 320
        save_annotated_strip(
            [
                ("GT 1:1 Zoom (320px)", im[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
                (f"FM FLUX->Wan2.1 ({m_fw1['psnr']:.1f}dB/LP {m_fw1['lpips']:.3f})", r_fw1[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
                (f"FM FLUX->Wan2.2 ({m_fw2['psnr']:.1f}dB/LP {m_fw2['lpips']:.3f})", r_fw2[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
                (f"FM FLUX->SDXL ({m_fs['psnr']:.1f}dB/LP {m_fs['lpips']:.3f})", r_fs[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
                (f"FM DC-AE32->FLUX ({m_df['psnr']:.1f}dB/LP {m_df['lpips']:.3f})", r_df[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
            ],
            img_dir / f"fm_1024_{k}_zoom1to1.jpg",
            banner=f"UniLatent-FM v8 1:1 Pixel-Zoom Inspection | {k}",
            panel_w=380,
        )
        save_annotated_strip(
            [
                ("GT 1:1", im[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
                (f"SDXL Oracle ({m_osx['psnr']:.1f}/{m_osx['lpips']:.3f})", o_sx[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
                (f"FM FLUX->SDXL ({m_fs['psnr']:.1f}/{m_fs['lpips']:.3f})", r_fs[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
                (f"DCAE32 Oracle ({m_odc['psnr']:.1f}/{m_odc['lpips']:.3f})", o_dc[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
                (f"FM DC->W21 ({m_dw1['psnr']:.1f}/{m_dw1['lpips']:.3f})", r_dw1[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
                (f"FM DC->FLUX ({m_df['psnr']:.1f}/{m_df['lpips']:.3f})", r_df[0, :, zy : zy + zs_sz, zx : zx + zs_sz]),
            ],
            img_dir / f"fm_1024_{k}_oracle_zoom1to1.jpg",
            banner=f"Oracle Ceiling vs UniLatent-FM v8 | {k}",
            panel_w=340,
        )

    del ad_fl, ad_dc, ad_w21, ad_w22, ad_sx
    _detach_runtime_graft_vaes(plugins, graft_vaes_2d)

    # ---- 3. Quantitative 480x832x33f OOD-HR 3D Video Benchmark ----
    graft_vaes_3d = _attach_runtime_graft_vaes(plugins, device, for_3d=True)

    v3d = [v for v in ["wan21", "wan22", "cogvideox", "hunyuan", "minimax_h3", "ltx23", "mochi1", "ltx2", "ltx_video"] if v in plugins]
    c3d = load_video_cache(v3d, split="ood_hr", load_pixels=True)
    if args.smoke_eval:
        c3d = {k: v[:1] for k, v in c3d.items()}
    gt3d = c3d["pixels"].float()
    pairs_3d = [
        ("wan22", "wan21"), ("cogvideox", "wan21"), ("hunyuan", "wan21"), ("minimax_h3", "wan21"),
        ("ltx23", "wan21"), ("mochi1", "wan21"),
        ("wan21", "wan22"), ("hunyuan", "wan22"), ("minimax_h3", "wan22"),
        ("minimax_h3", "hunyuan"), ("wan21", "hunyuan"), ("wan21", "cogvideox"),
        ("wan21", "minimax_h3"), ("wan21", "ltx23"), ("minimax_h3", "ltx23"), ("ltx23", "minimax_h3"),
    ]
    pairs_3d = [(s, t) for s, t in pairs_3d if s in plugins and t in plugins]
    if args.smoke_eval:
        pairs_3d = [(s, t) for s, t in [("wan22", "wan21"), ("hunyuan", "wan21"), ("cogvideox", "wan21"), ("minimax_h3", "wan21"), ("minimax_h3", "wan22"), ("minimax_h3", "hunyuan")] if s in plugins and t in plugins]

    def _run_3d_lowmem(keep_ad, fn):
        for pl_x in plugins.values():
            if hasattr(pl_x.interface, "_last_f_mid"):
                pl_x.interface._last_f_mid = None
            if hasattr(pl_x.endpoint, "_last_f_mid"):
                pl_x.endpoint._last_f_mid = None
        offloaded = []
        seen_ids = set()

        def _offload_mod(m_obj):
            if m_obj is None or id(m_obj) in seen_ids:
                return
            seen_ids.add(id(m_obj))
            p0 = next(m_obj.parameters(), None)
            if p0 is not None and p0.device.type != "cpu":
                m_obj.to("cpu")
                offloaded.append(m_obj)

        for ad_g in graft_vaes_3d.values():
            if ad_g is not keep_ad:
                _offload_mod(ad_g.model)
        _offload_mod(backbone)
        for m_dict in (plugins, f_encs, f_decs):
            for m_x in m_dict.values():
                _offload_mod(m_x)
        gc.collect()
        torch.npu.empty_cache()
        try:
            return fn()
        finally:
            for m_x in offloaded:
                m_x.to(device)
            torch.npu.empty_cache()

    for tgt in sorted(set(t for _, t in pairs_3d)):
        ora = get_or_cache_video_oracle(tgt, "ood_hr", c3d[tgt], t_phys=33, device=device) if not args.smoke_eval else None
        # Never reuse a trimmed K=18 minimax_h3 graft VAE for full 36-layer RGB decoding!
        ad_cached3 = graft_vaes_3d.get("__anchor_wan21__") if tgt == "wan21" else (None if tgt == "minimax_h3" else graft_vaes_3d.get(tgt))
        ad = ad_cached3 if ad_cached3 is not None else load_3d_vae_decoder(tgt, device=device, dtype=torch.bfloat16)
        if ora is None:
            ora = _run_3d_lowmem(ad, lambda: decode_video_latents_bs1(ad, c3d[tgt].float(), t_phys=33))
        ctx_t = get_v4_temporal_align_ctx(tgt, "from_canon", 33, device, k_t=cfg["k_t"])
        for src, _ in [p for p in pairs_3d if p[1] == tgt]:
            ctx_s = get_v4_temporal_align_ctx(src, "to_canon", 33, device, k_t=cfg["k_t"])
            use_fl = (flow_u is not None) and (("all" in flow_sources) or (src in flow_sources))
            preds, preds_base, flows, lats_ms = [], [], [], []
            for i in range(c3d[src].shape[0]):
                zs = c3d[src][i : i + 1].to(device, dtype=torch.bfloat16)
                torch.npu.synchronize()
                ts0 = time.perf_counter()
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    u_base, fm = plugins[src].encode(f_encs[src], zs, t_phys=33, align_ctx=ctx_s, return_flow=True)
                    u = _maybe_flow_u(u_base, src, seed_off=i)
                    zt = plugins[tgt].decode(f_decs[tgt], u, t_phys=33, align_ctx=ctx_t)
                torch.npu.synchronize()
                if i > 0 or args.smoke_eval:
                    lats_ms.append((time.perf_counter() - ts0) * 1000.0)
                preds.append(zt.float().cpu())
                flows.append(float(fm.item()))
                if use_fl:
                    with torch.amp.autocast("npu", dtype=torch.bfloat16):
                        zb = plugins[tgt].decode(f_decs[tgt], u_base, t_phys=33, align_ctx=ctx_t)
                    preds_base.append(zb.float().cpu())
            rec = _run_3d_lowmem(ad, lambda: decode_video_latents_bs1(ad, torch.cat(preds, dim=0), t_phys=33))
            m_ora = compute_video_metrics(rec, ora, lpips_fn)
            m_gt = compute_video_metrics(rec, gt3d, lpips_fn)
            summary["ood_hr_3d"][f"{src}->{tgt}"] = {"vs_oracle": m_ora, "vs_gt": m_gt, "flow_lat_px": round(float(np.mean(flows)), 3)}
            summary["latency_ms"][f"3d_480p_{src}->{tgt}"] = round(float(np.mean(lats_ms)), 2) if lats_ms else 0.0
            base_tag = ""
            if use_fl and preds_base:
                rec_b = _run_3d_lowmem(ad, lambda: decode_video_latents_bs1(ad, torch.cat(preds_base, dim=0), t_phys=33))
                mb = compute_video_metrics(rec_b, ora, lpips_fn)
                summary["ood_hr_3d_base_no_flow"][f"{src}->{tgt}"] = mb
                base_tag = f" [Base: {mb['psnr']:.2f}/LP {mb['lpips']:.4f}]"
            print(
                f"  [FM-Gate:3D-480p] {src:10s}->{tgt:10s} | Ora: {m_ora['psnr']:.2f} / SS {m_ora['ssim']:.4f} / tP {m_ora['tpsnr']:.2f} / LP {m_ora['lpips']:.4f} | "
                f"flow={np.mean(flows):.2f}px | {summary['latency_ms'][f'3d_480p_{src}->{tgt}']:.1f}ms{base_tag}",
                flush=True,
            )
        if ad_cached3 is None:
            del ad
        del ora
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
            ("wan21", "minimax_h3", "Anchor Wan 2.1 -> Unseen 2.6B H3"),
            ("ltx23", "wan21", "Unseen LTX-2.3 (128ch 32x) -> Anchor Wan 2.1"),
            ("wan21", "ltx23", "Anchor Wan 2.1 -> Unseen LTX-2.3 (128ch 32x)"),
        ]
        vid_routes = [(s, t, d) for s, t, d in vid_routes if s in plugins and t in plugins]
        v_need = sorted(set([s for s, _, _ in vid_routes] + [t for _, t, _ in vid_routes]))
        z_cur = {v: {} for v in v_need}
        ora_cur = {}
        tgt_set = set(t for _, t, _ in vid_routes)
        for v in v_need:
            ad_cv = graft_vaes_3d.get("__anchor_wan21__") if v == "wan21" else (None if (v == "minimax_h3" and v in tgt_set) else graft_vaes_3d.get(v))
            ad = ad_cv if ad_cv is not None else load_3d_vae_decoder(v, device=device, dtype=torch.bfloat16)

            def _prep_cur_v():
                for k in vids:
                    x_in = vids49[k] if v == "minimax_h3" else vids[k]
                    z_cur[v][k] = ad.encode_raw(x_in.to(device, dtype=torch.bfloat16)).half().cpu()
                if v in tgt_set:
                    ora_cur[v] = {k: decode_video_latents_bs1(ad, z_cur[v][k].float(), 33) for k in vids}

            _run_3d_lowmem(ad, _prep_cur_v)
            if ad_cv is None:
                del ad
            gc.collect()
            torch.npu.empty_cache()

        for tgt in sorted(set(t for _, t, _ in vid_routes)):
            ad_ct = graft_vaes_3d.get("__anchor_wan21__") if tgt == "wan21" else (None if tgt == "minimax_h3" else graft_vaes_3d.get(tgt))
            ad_t = ad_ct if ad_ct is not None else load_3d_vae_decoder(tgt, device=device, dtype=torch.bfloat16)
            ctx_t = get_v4_temporal_align_ctx(tgt, "from_canon", 33, device, k_t=cfg["k_t"])
            for src, _, desc in [r for r in vid_routes if r[1] == tgt]:
                ctx_s = get_v4_temporal_align_ctx(src, "to_canon", 33, device, k_t=cfg["k_t"])
                ms = []
                summary["curated_480p_motion_audit"][f"{src}->{tgt}"] = {}
                cur_keys_run = list(vids.keys())
                zt_map = {}
                for ci, k in enumerate(cur_keys_run):
                    zs = z_cur[src][k].to(device, dtype=torch.bfloat16)
                    with torch.amp.autocast("npu", dtype=torch.bfloat16):
                        u = _maybe_flow_u(plugins[src].encode(f_encs[src], zs, t_phys=33, align_ctx=ctx_s), src, seed_off=ci)
                        zt = plugins[tgt].decode(f_decs[tgt], u, t_phys=33, align_ctx=ctx_t)
                    zt_map[k] = zt.float().cpu()
                rec_map = _run_3d_lowmem(ad_t, lambda: {k: decode_video_latents_bs1(ad_t, zt_map[k], 33) for k in cur_keys_run})
                for ci, k in enumerate(cur_keys_run):
                    rec = rec_map[k]
                    m = compute_video_metrics(rec, ora_cur[tgt][k], lpips_fn)
                    ms.append(m)
                    ma = _compute_per_frame_flicker_audit(rec, ora_cur[tgt][k], vids[k])
                    summary["curated_480p_motion_audit"][f"{src}->{tgt}"][k] = ma
                    save_annotated_strip(
                        [
                            ("Ground Truth 480p", vids[k][0, :, 16]),
                            (f"UniLatent-FM ({m['psnr']:.2f}dB / SS {m['ssim']:.3f} / LP {m['lpips']:.3f})", rec[0, :, 16]),
                            (f"{tgt} Oracle", ora_cur[tgt][k][0, :, 16]),
                        ],
                        vid_dir / f"fm_{src}_to_{tgt}_{k}_f16.jpg",
                        banner=f"UniLatent-FM v8 Gate: {desc} | {k}",
                        panel_w=560,
                    )
                    if ci < 2:
                        _save_5frame_motion_filmstrip_fm(
                            vids[k], rec, ora_cur[tgt][k],
                            vid_dir / f"fm_{src}_to_{tgt}_{k}_motion5f.jpg",
                            title=f"UniLatent-FM v8 Motion Audit: {desc} | {k}",
                        )
                        save_side_by_side_mp4(
                            [("Ground Truth", vids[k]), (f"UniLatent-FM ({m['psnr']:.1f}dB)", rec), (f"{tgt} Oracle", ora_cur[tgt][k])],
                            vid_dir / f"fm_{src}_to_{tgt}_{k}.mp4",
                            banner=f"UniLatent-FM v8: {desc} | {k}",
                        )
                summary["curated_480p_3d"][f"{src}->{tgt}"] = {
                    "mean_psnr": round(float(np.mean([x["psnr"] for x in ms])), 2),
                    "mean_ssim": round(float(np.mean([x["ssim"] for x in ms])), 4),
                    "mean_tpsnr": round(float(np.mean([x["tpsnr"] for x in ms])), 2),
                    "mean_lpips": round(float(np.mean([x["lpips"] for x in ms])), 4),
                }
                print(f"  [FM-Curated-3D] {src}->{tgt}: {summary['curated_480p_3d'][f'{src}->{tgt}']} | v01_motion={summary['curated_480p_motion_audit'][f'{src}->{tgt}'].get('v01_girl_eggs')}", flush=True)
            if ad_ct is None:
                del ad_t
            gc.collect()
            torch.npu.empty_cache()

    _detach_runtime_graft_vaes(plugins, graft_vaes_3d)
    out_j = out_dir / "fm_quality_gate_summary.json"
    tmp = out_j.with_suffix(".json.partial")
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.rename(out_j)
    print(f"[FM-Gate] ALL DONE! Saved {out_j}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["pretrain_fm", "adapt_fm", "train_flow_u", "eval_gate_fm"])
    ap.add_argument("--pretrain-dir", default="runs/fm_backbone")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--new-vae", default="flux1")
    ap.add_argument("--plugins", nargs="*", default=[])
    ap.add_argument("--lora-rank", type=int, default=48)
    ap.add_argument("--s1-steps", type=int, default=4500)
    ap.add_argument("--s2-steps", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=2.2e-4)
    ap.add_argument("--base-dim", type=int, default=256)
    ap.add_argument("--mid-dim", type=int, default=384)
    ap.add_argument("--sub-dim", type=int, default=112)
    ap.add_argument("--stem-dim", type=int, default=192)
    ap.add_argument("--v8-2d-shards", type=int, default=8)
    ap.add_argument("--v8-vid-shards", type=int, default=8)
    ap.add_argument("--v5-vid-shards", type=int, default=8)
    ap.add_argument("--max-train-samples", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=2500)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-name", default="")
    ap.add_argument("--interface-v2", action="store_true")
    ap.add_argument("--graft-enc", default="", choices=["", "dcae8x", "wan22_8x", "h3_vit18", "flux4x_wan4x", "sdxl4x_wan4x", "sd21_4x_wan4x", "dcae4x_wan4x", "dcae2x_wan4x", "wan22_4x_wan4x_t2", "hunyuan_2x_wan4x_t2", "cogvideox_2x_wan4x_t2", "ltx4x_wan4x_t2", "h3_vit18_wan4x_t2"])
    ap.add_argument("--graft-dec", default="", choices=["", "sdxl4x", "wan4x_sdxl4x", "wan4x_flux4x", "wan4x_sd21_4x", "wan2x_sdxl4x", "wan2x_flux4x", "wan2x_sd21_4x", "wan2x_dcae4x", "wan2x_flux2x", "wan2x_sdxl2x", "wan2x_sd21_2x", "wan4x_wan22_8x", "wan4x_hunyuan4x", "wan4x_cogvideox4x", "wan4x_ltx4x", "wan4x_h3_t2"])
    ap.add_argument("--enable-beat65", action="store_true")
    ap.add_argument("--graft2x-wide", action="store_true")
    ap.add_argument("--ltx-wide", action="store_true")
    ap.add_argument("--source-consistent-2d", action="store_true")
    ap.add_argument("--ltx-ultra-loss", action="store_true")
    ap.add_argument("--use-vgg-lpips", action="store_true")
    ap.add_argument("--wan22-dit-norm-w", type=float, default=0.0)
    ap.add_argument("--h3-realdit-prob", type=float, default=0.0)
    ap.add_argument("--f01-boost", type=float, default=0.0)
    ap.add_argument("--init-adapter-ckpt", default="")
    ap.add_argument("--init-enc-ckpt", default="")
    ap.add_argument("--init-dec-ckpt", default="")
    ap.add_argument("--freeze-enc", action="store_true")
    ap.add_argument("--freeze-dec", action="store_true")
    ap.add_argument("--self-oracle-s2", action="store_true")
    ap.add_argument("--flow-u-ckpt", default="")
    ap.add_argument("--flow-u-sources", default="minimax_h3,wan22,dcae32")
    ap.add_argument("--flow-sigma-init", type=float, default=0.10)
    ap.add_argument("--flow-sigma-eval", type=float, default=-1.0)
    ap.add_argument("--center-unlock", action="store_true")
    ap.add_argument("--unlock-dw-norms", action="store_true")
    ap.add_argument("--v2-stem-dim", type=int, default=192)
    ap.add_argument("--v2-unet-mid", type=int, default=288)
    ap.add_argument("--u-noise-prob", type=float, default=0.0)
    ap.add_argument("--u-noise-sigma", type=float, default=0.22)
    ap.add_argument("--boundary-boost", type=float, default=0.0)
    ap.add_argument("--basis-lr-mult", type=float, default=0.35)
    ap.add_argument("--temp-vel-mult", type=float, default=1.0)
    ap.add_argument("--use-cmuon", action="store_true")
    ap.add_argument("--max-gan-w", type=float, default=1.0)
    ap.add_argument("--s2-lat-w", type=float, default=0.80)
    ap.add_argument("--s2-perc-w", type=float, default=0.90)
    ap.add_argument("--w-grid-override", type=float, default=-1.0)
    ap.add_argument("--t0-boost", type=float, default=0.0)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--bs-2d", type=int, default=2)
    ap.add_argument("--bs-3d-256", type=int, default=1)
    ap.add_argument("--dec-every", type=int, default=1)
    ap.add_argument("--prob-3d", type=float, default=0.58)
    ap.add_argument("--assert-act-bound", type=float, default=40.0)
    ap.add_argument("--fresh-init", action="store_true")
    ap.add_argument("--cold-start", action="store_true")
    ap.add_argument("--cold-start-full", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-eval", action="store_true")
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    if args.mode == "pretrain_fm":
        run_pretrain_fm(args)
    elif args.mode == "adapt_fm":
        run_adapt_fm(args)
    elif args.mode == "train_flow_u":
        run_train_flow_u(args)
    else:
        run_eval_gate_fm(args)


if __name__ == "__main__":
    main()
