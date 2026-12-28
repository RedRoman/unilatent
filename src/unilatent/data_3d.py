"""
Unified 2D + 3D data loading, temporal support profiles, pullback-weighted spatiotemporal losses,
and exact decoded OOD evaluation (480x832x33f HR video, 256x256x65f Long video, 1024x1024 2D image).
"""
from __future__ import annotations

import gc
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lpips
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data_and_loss import (
    CL_ROOT,
    compute_image_metrics,
    decode_latents_batched,
    load_aligned_cache,
    load_vae_decoder_for_eval,
)
from .model_3d import VAESpec3D

UL_ROOT = Path("/cache/zihaohe/uni_latent_backbone")
LOCAL_ASSETS = Path(__file__).resolve().parents[2] / "assets" / "support_profiles"
REMOTE_SUPPORT = CL_ROOT / "runs" / "p0_1"

VAE_SPECS_3D: Dict[str, VAESpec3D] = {
    # 3D & hybrid 2D/3D video VAEs
    "wan21": VAESpec3D("wan21", channels=16, spatial_stride=8, nominal_t_stride=4.0, is_video=True),
    "wan22": VAESpec3D("wan22", channels=48, spatial_stride=16, nominal_t_stride=4.0, is_video=True),
    "cogvideox": VAESpec3D("cogvideox", channels=16, spatial_stride=8, nominal_t_stride=4.0, is_video=True),
    "hunyuan": VAESpec3D("hunyuan", channels=16, spatial_stride=8, nominal_t_stride=4.0, is_video=True),
    "sd21": VAESpec3D("sd21", channels=4, spatial_stride=8, nominal_t_stride=1.0, is_video=True),
    "minimax_h3": VAESpec3D("minimax_h3", channels=24, spatial_stride=16, nominal_t_stride=3.4, is_video=True),
    "mochi1": VAESpec3D("mochi1", channels=12, spatial_stride=8, nominal_t_stride=6.0, is_video=True),
    "ltx23": VAESpec3D("ltx23", channels=128, spatial_stride=32, nominal_t_stride=8.0, is_video=True),
    "ltx2": VAESpec3D("ltx2", channels=128, spatial_stride=32, nominal_t_stride=8.0, is_video=True),
    "ltx_video": VAESpec3D("ltx_video", channels=128, spatial_stride=32, nominal_t_stride=8.0, is_video=True),
    # 2D-only image VAEs
    "sdxl": VAESpec3D("sdxl", channels=4, spatial_stride=8, nominal_t_stride=1.0, is_video=False),
    "flux1": VAESpec3D("flux1", channels=16, spatial_stride=8, nominal_t_stride=1.0, is_video=False),
    "dcae32": VAESpec3D("dcae32", channels=32, spatial_stride=32, nominal_t_stride=1.0, is_video=False),
}


def get_support_dir() -> Path:
    if LOCAL_ASSETS.exists():
        return LOCAL_ASSETS
    if REMOTE_SUPPORT.exists():
        return REMOTE_SUPPORT
    raise FileNotFoundError(f"Support profiles not found at {LOCAL_ASSETS} or {REMOTE_SUPPORT}")


def get_temporal_centers(vae_name: str, t_phys: int, device: torch.device) -> torch.Tensor:
    """
    Return exact measured physical frame centers [T_lat] for `vae_name` at physical clip length `t_phys`
    (matching the exact protocol of data_cache_p1: T=33 or T=65, with H3 T49/T81 slicing).
    """
    if t_phys <= 1:
        return torch.zeros(1, device=device, dtype=torch.float32)
    if vae_name in ("sd21", "sdxl", "flux1", "dcae32"):
        return torch.arange(t_phys, device=device, dtype=torch.float32)

    sdir = get_support_dir()
    if vae_name == "minimax_h3":
        npz = sdir / ("support_minimax_h3_T49.npz" if t_phys <= 37 else "support_minimax_h3_T81.npz")
        sup = np.load(npz)["support_matrix"][:, :t_phys].copy()
        empty = sup.sum(axis=1) < 1e-6
        sup[empty, -1] = 1.0
        sup = sup / (sup.sum(axis=1, keepdims=True) + 1e-12)
        t_idx = np.arange(t_phys, dtype=np.float64)
        centers = (sup * t_idx[None, :]).sum(axis=1)
        return torch.tensor(centers, device=device, dtype=torch.float32)

    if vae_name in ("wan21", "wan22", "cogvideox", "hunyuan"):
        t_u = 1 + (t_phys - 1) // 4
        return torch.tensor([0.0] + [2.5 + 4.0 * k for k in range(t_u - 1)], device=device, dtype=torch.float32)

    if vae_name in ("ltx23", "ltx2", "ltx_video", "mochi1"):
        npz = sdir / f"support_{vae_name}_T{t_phys}.npz"
        d = np.load(npz)
        sup = d["support_matrix"]
        sup = sup / (sup.sum(axis=1, keepdims=True) + 1e-12)
        t_idx = np.arange(t_phys, dtype=np.float64)
        centers = (sup * t_idx[None, :]).sum(axis=1)
        return torch.tensor(centers, device=device, dtype=torch.float32)

    raise ValueError(f"Unsupported temporal centers for {vae_name}")


def _load_support_matrix(vae_name: str, t_phys: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (support_matrix [T_lat, t_phys], centers [T_lat], eff_widths [T_lat]) for any VAE or 'canon'."""
    if vae_name == "canon":
        tu = 1 + (t_phys - 1) // 4
        s = np.zeros((tu, t_phys), dtype=np.float64)
        s[0, 0] = 1.0
        for k in range(1, tu):
            s[k, 4 * k - 3 : 4 * k + 1] = 0.25
        c = np.array([0.0] + [2.5 + 4.0 * k for k in range(tu - 1)], dtype=np.float64)
        w = np.array([1.0] + [4.0] * (tu - 1), dtype=np.float64)
        return s, c, w

    sdir = get_support_dir()
    if vae_name == "minimax_h3":
        npz = sdir / ("support_minimax_h3_T49.npz" if t_phys <= 37 else "support_minimax_h3_T81.npz")
        d = np.load(npz)
        s = d["support_matrix"][:, :t_phys].copy()
        w = d["eff_widths"].astype(np.float64)
    else:
        npz = sdir / f"support_{vae_name}_T{t_phys}.npz"
        d = np.load(npz)
        s = d["support_matrix"][:, :t_phys].copy()
        w = d["eff_widths"].astype(np.float64)

    t_idx = np.arange(t_phys, dtype=np.float64)
    row_sum = s.sum(axis=1)
    # Keep raw row weights (do NOT invent fake support on future tokens!) for accurate overlap!
    s_norm = np.zeros_like(s)
    valid = row_sum > 1e-6
    s_norm[valid] = s[valid] / row_sum[valid, None]
    c = np.where(valid, (s_norm * t_idx[None, :]).sum(axis=1), float(t_phys + 4))
    return s_norm, c, w


def get_valid_t_mask(vae_name: str, t_phys: int, device: torch.device) -> Optional[torch.Tensor]:
    """Return [1, 1, T_lat, 1, 1] mask of tokens actually covering frames [0..t_phys-1] (masks H3 future chunk)."""
    if vae_name != "minimax_h3" or t_phys <= 1:
        return None
    s_norm, _, _ = _load_support_matrix(vae_name, t_phys)
    valid = (s_norm.sum(axis=1) > 0.05).astype(np.float32)
    return torch.from_numpy(valid).view(1, 1, -1, 1, 1).to(device)


def get_temporal_align_ctx(
    vae_name: str,
    direction: str,
    t_phys: int,
    device: torch.device,
    k_t: int = 5,
) -> Optional[Dict[str, torch.Tensor]]:
    """
    Build black-box support-guided K_t=5 alignment tensors between `vae_name` and canonical 4x grid:
      - direction='to_canon': source=vae_name -> target='canon' (for VAEInterface3D)
      - direction='from_canon': source='canon' -> target=vae_name (for VAEEndpoint3D)
    Returns None for identity / pack_1x / T=1 VAEs.
    """
    spec = VAE_SPECS_3D[vae_name]
    if spec.temporal_mode != "subphase" or t_phys <= 1:
        return None

    if direction == "to_canon":
        s_src, c_src, w_src = _load_support_matrix(vae_name, t_phys)
        s_tgt, c_tgt, w_tgt = _load_support_matrix("canon", t_phys)
    elif direction == "from_canon":
        s_src, c_src, w_src = _load_support_matrix("canon", t_phys)
        s_tgt, c_tgt, w_tgt = _load_support_matrix(vae_name, t_phys)
    else:
        raise ValueError(direction)

    t_src, t_tgt = s_src.shape[0], s_tgt.shape[0]
    s_src_col = s_src / (s_src.sum(axis=0, keepdims=True) + 1e-12)
    overlap = s_tgt @ s_src_col.T  # [T_tgt, T_src]
    empty_row = overlap.sum(axis=1) < 1e-6
    overlap[empty_row, -1] = 1.0
    overlap = overlap / (overlap.sum(axis=1, keepdims=True) + 1e-12)

    half = k_t // 2
    nbr_idx = np.zeros((t_tgt, k_t), dtype=np.int64)
    phase_feat = np.zeros((t_tgt, 4 + 4 * k_t), dtype=np.float32)

    for m in range(t_tgt):
        n_center = int(np.argmax(overlap[m]))
        raw_idxs = [n_center + d for d in range(-half, half + 1)]
        idxs = [min(max(r, 0), t_src - 1) for r in raw_idxs]
        in_bounds = [1.0 if 0 <= r < t_src else 0.0 for r in raw_idxs]
        nbr_idx[m] = idxs

        ov_k = np.array([overlap[m, idxs[j]] * in_bounds[j] for j in range(k_t)], dtype=np.float64)
        ov_sum = ov_k.sum()
        ov_k_norm = ov_k / ov_sum if ov_sum > 1e-8 else np.ones(k_t) / k_t

        ent = -float(np.sum(overlap[m] * np.log(overlap[m] + 1e-12))) / math.log(max(t_src, 2))
        dts = [(float(c_src[idxs[j]]) - float(c_tgt[m])) / 8.0 for j in range(k_t)]
        ws = [float(w_src[idxs[j]]) / 10.0 for j in range(k_t)]
        feat = [
            float(w_tgt[m]) / 10.0,
            1.0 if m == 0 else 0.0,
            1.0 if m == t_tgt - 1 else 0.0,
            ent,
            *dts,
            *ws,
            *ov_k_norm.tolist(),
            *in_bounds,
        ]
        phase_feat[m] = np.array(feat, dtype=np.float32)

    return {
        "nbr_idx": torch.from_numpy(nbr_idx).long().to(device),
        "overlap_mat": torch.from_numpy(overlap.astype(np.float32)).to(device),
        "phase_feat": torch.from_numpy(phase_feat).to(device),
    }


def load_video_cache(
    vaes: List[str],
    split: str = "train",
    load_pixels: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Load strictly aligned 3D video caches (fp16 on CPU).
    Splits:
      - 'train': 1024 clips, 33x256x256 (uses `train_minimax_h3_exact.pt` for bit-exact H3 alignment!)
      - 'val': 32 clips, 33x256x256
      - 'ood_hr': 12 clips, 33x480x832
      - 'ood_long': 12 clips, 65x256x256
    """
    d1 = CL_ROOT / "data_cache_p1"
    out: Dict[str, torch.Tensor] = {}
    for v in vaes:
        if split == "train" and v == "minimax_h3":
            fname = d1 / "train_minimax_h3_exact.pt"
        elif split == "train" and (UL_ROOT / "data_3d" / f"train_{v}.pt").exists():
            fname = UL_ROOT / "data_3d" / f"train_{v}.pt"
        else:
            fname = d1 / f"{split}_{v}.pt"
        out[v] = torch.load(fname, map_location="cpu", weights_only=True).contiguous()

    if load_pixels:
        if split == "train":
            pf = UL_ROOT / "data_3d" / "train_pixels_33x256.pt"
            out["pixels"] = torch.load(pf, map_location="cpu", weights_only=True).contiguous()
        elif split == "val":
            out["pixels"] = torch.load(d1 / "val_pixels_49x256.pt", map_location="cpu", weights_only=True)[:, :, :33].contiguous()
        elif split == "ood_hr":
            out["pixels"] = torch.load(d1 / "ood_hr_pixels_49x480x832.pt", map_location="cpu", weights_only=True)[:, :, :33].contiguous()
        elif split == "ood_long":
            out["pixels"] = torch.load(d1 / "ood_long_pixels_81x256.pt", map_location="cpu", weights_only=True)[:, :, :65].contiguous()
        else:
            raise ValueError(split)
    return out


def compute_channel_stats_5d(tensor: torch.Tensor, max_n: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-channel (mean, std) from 4D [N, C, H, W] or 5D [N, C, T, H, W] tensor."""
    t = tensor[:max_n] if max_n is not None else tensor
    tf = t.float()
    dims = (0, 2, 3, 4) if tf.ndim == 5 else (0, 2, 3)
    mean = tf.mean(dim=dims)
    std = tf.std(dim=dims).clamp_min(1e-4)
    return mean, std


def load_channel_weights_3d(vae_name: str, device: torch.device) -> torch.Tensor:
    """Load normalized per-channel pullback importance weights [1, C, 1, 1, 1] from offline pullback bank."""
    p3 = CL_ROOT / "pullback_bank" / f"pullback_{vae_name}.pt"
    p6 = CL_ROOT / "pullback_bank_v6" / f"pullback_{vae_name}.pt"
    p2 = CL_ROOT / "pullback_bank_2d" / f"pullback_2d_{vae_name}.pt"
    p = p3 if p3.exists() else (p6 if p6.exists() else p2)
    if not p.exists():
        c = VAE_SPECS_3D[vae_name].channels
        return torch.ones(1, c, 1, 1, 1, device=device, dtype=torch.float32)
    bank = torch.load(p, map_location="cpu", weights_only=False)
    ch_diag = bank["ch_diag"].float().clamp_min(1e-4)
    w = ch_diag.sqrt()
    w = (w / w.mean().clamp_min(1e-6)).clamp(0.45, 2.5)
    w = w / w.mean().clamp_min(1e-6)
    return w.view(1, -1, 1, 1, 1).to(device)


class FastLatentLoss3D(nn.Module):
    """
    Unified 2D + 3D pullback-weighted latent reconstruction loss:
      - Standardized pullback-weighted Charbonnier loss
      - Spatial gradient loss (H/W)
      - Temporal difference gradient loss (when T > 1 -> sharp motion & high tPSNR!)
      - Per-frame 2D-FFT frequency-preconditioned complex + log-amplitude loss
    """

    def __init__(
        self,
        w_charb: float = 1.0,
        w_fft: float = 0.25,
        w_grad: float = 0.15,
        w_tgrad: float = 0.35,
    ):
        super().__init__()
        self.w_charb = w_charb
        self.w_fft = w_fft
        self.w_grad = w_grad
        self.w_tgrad = w_tgrad

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        z_std: torch.Tensor,
        ch_weight: Optional[torch.Tensor] = None,
        t_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if pred.ndim == 4:
            pred = pred.unsqueeze(2)
        if target.ndim == 4:
            target = target.unsqueeze(2)
        if t_mask is not None:
            # Slice to valid frames covering [0..t_phys-1] (avoids future-chunk noise on MiniMax-H3)
            n_valid = int(t_mask.sum().item())
            pred = pred[:, :, :n_valid]
            target = target[:, :, :n_valid]
        std = z_std.view(1, -1, 1, 1, 1).to(pred.device, dtype=torch.float32)
        p = pred.float() / std
        t = target.float() / std
        diff = p - t

        cw = ch_weight.view(1, -1, 1, 1, 1).to(pred.device, dtype=torch.float32) if ch_weight is not None else 1.0
        charb = (cw * torch.sqrt(diff * diff + 1e-4)).mean()

        gx = (p[:, :, :, :, 1:] - p[:, :, :, :, :-1]) - (t[:, :, :, :, 1:] - t[:, :, :, :, :-1])
        gy = (p[:, :, :, 1:, :] - p[:, :, :, :-1, :]) - (t[:, :, :, 1:, :] - t[:, :, :, :-1, :])
        grad_l = 0.5 * ((cw * gx.abs()).mean() + (cw * gy.abs()).mean())

        tgrad_l = pred.new_zeros((), dtype=torch.float32)
        if p.shape[2] > 1:
            gt_d = (p[:, :, 1:] - p[:, :, :-1]) - (t[:, :, 1:] - t[:, :, :-1])
            tgrad_l = (cw * torch.sqrt(gt_d * gt_d + 1e-4)).mean()

        # Per-frame 2D-FFT (strictly fp32 on NPU)
        b, c, tt, h, w = p.shape
        p2 = p.permute(0, 2, 1, 3, 4).reshape(b * tt, c, h, w)
        t2 = t.permute(0, 2, 1, 3, 4).reshape(b * tt, c, h, w)
        cw2 = cw.view(1, -1, 1, 1) if isinstance(cw, torch.Tensor) else 1.0
        fp = torch.fft.rfft2(p2, norm="ortho")
        ft = torch.fft.rfft2(t2, norm="ortho")
        fy = torch.fft.fftfreq(h, device=p.device)[:, None]
        fx = torch.fft.rfftfreq(w, device=p.device)[None, :]
        rad = torch.sqrt(fy * fy + fx * fx)
        hf_w = (1.0 + 1.5 * (rad / 0.5).clamp(0.0, 1.5)).view(1, 1, h, ft.shape[-1])
        fft_diff = fp - ft
        fft_l = (cw2 * hf_w * (fft_diff.real.abs() + fft_diff.imag.abs())).mean()
        amp_l = (cw2 * hf_w * (torch.log1p(fp.abs()) - torch.log1p(ft.abs())).abs()).mean()

        return (
            self.w_charb * charb
            + self.w_grad * grad_l
            + self.w_tgrad * tgrad_l
            + self.w_fft * (0.6 * fft_l + 0.4 * amp_l)
        )


def pixel_ground_loss_3d(pred_rgb: torch.Tensor, gt_rgb: torch.Tensor) -> torch.Tensor:
    """L1 + spatial Sobel edge + temporal difference L1 for 2D/3D pixel anchor grounding."""
    if pred_rgb.ndim == 4:
        pred_rgb = pred_rgb.unsqueeze(2)
    if gt_rgb.ndim == 4:
        gt_rgb = gt_rgb.unsqueeze(2)
    p = pred_rgb.float()
    g = gt_rgb.float()
    l1 = F.l1_loss(p, g)
    dx_p, dx_g = p[:, :, :, :, 1:] - p[:, :, :, :, :-1], g[:, :, :, :, 1:] - g[:, :, :, :, :-1]
    dy_p, dy_g = p[:, :, :, 1:, :] - p[:, :, :, :-1, :], g[:, :, :, 1:, :] - g[:, :, :, :-1, :]
    edge = 0.5 * (F.l1_loss(dx_p, dx_g) + F.l1_loss(dy_p, dy_g))
    loss = l1 + 0.25 * edge
    if p.shape[2] > 1:
        dt_p, dt_g = p[:, :, 1:] - p[:, :, :-1], g[:, :, 1:] - g[:, :, :-1]
        loss = loss + 0.5 * F.l1_loss(dt_p, dt_g)
    return loss


def invariant_align_loss_3d(u_src: torch.Tensor, u_anchor: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Spatial + temporal + 2D-FFT alignment to stop-grad canonical high-band anchor U*."""
    a = u_src.float()
    b = u_anchor.float()
    l1 = F.l1_loss(a, b)
    cos = F.cosine_similarity(a, b, dim=1).mean()
    loss = l1 + 0.35 * (1.0 - cos)
    if a.shape[2] > 1:
        loss = loss + 0.35 * F.l1_loss(a[:, :, 1:] - a[:, :, :-1], b[:, :, 1:] - b[:, :, :-1])
    # Per-frame 2D-FFT alignment
    bb, cc, tt, hh, ww = a.shape
    fa = torch.fft.rfft2(a.permute(0, 2, 1, 3, 4).reshape(bb * tt, cc, hh, ww), norm="ortho")
    fb = torch.fft.rfft2(b.permute(0, 2, 1, 3, 4).reshape(bb * tt, cc, hh, ww), norm="ortho")
    fd = fa - fb
    fft_l = (fd.real.abs() + fd.imag.abs()).mean()
    loss = loss + 0.15 * fft_l
    return loss, float(cos.item())


def invariant_variance_reg_3d(u: torch.Tensor, target_std: float = 0.80) -> Tuple[torch.Tensor, float]:
    """VICReg variance floor + mild channel decorrelation over [B, C, T, H, W]."""
    uf = u.float()
    ch_std = torch.sqrt(uf.var(dim=(0, 2, 3, 4), unbiased=False) + 1e-4)
    var_loss = F.relu(target_std - ch_std).mean()
    b, c, t, h, w = uf.shape
    flat = uf.permute(0, 2, 3, 4, 1).reshape(-1, c)
    if flat.shape[0] > 4096:
        idx = torch.linspace(0, flat.shape[0] - 1, 4096, device=uf.device).long()
        flat = flat[idx]
    flat = flat - flat.mean(dim=0, keepdim=True)
    cov = (flat.T @ flat) / max(flat.shape[0] - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = off_diag.pow(2).sum() / (c * (c - 1) + 1e-6)
    return var_loss + 0.05 * cov_loss, float(ch_std.mean().item())


def load_3d_vae_decoder(name: str, device: torch.device, dtype: torch.dtype = torch.bfloat16):
    if str(CL_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(CL_ROOT / "src"))
    if name in ("sdxl", "dcae32"):
        from cross_latent.adapters_2d import load_2d_vae_adapter
        return load_2d_vae_adapter(name, device=device, dtype=dtype)
    from cross_latent.adapters import load_vae_adapter
    return load_vae_adapter(name, device=device, dtype=dtype)


@torch.no_grad()
def decode_video_latents_bs1(adapter, z_5d: torch.Tensor, t_phys: int) -> torch.Tensor:
    """Decode [N, C, T_lat, H_lat, W_lat] at bs=1 to prevent NPU OOM; returns CPU fp32 [N, 3, t_phys, H, W]."""
    outs = []
    for i in range(z_5d.shape[0]):
        rec = adapter.decode_raw(z_5d[i : i + 1].to(adapter.device)).cpu().float()[:, :, :t_phys]
        outs.append(rec)
    return torch.cat(outs, dim=0)


@torch.no_grad()
def compute_video_metrics(
    pred_vids: torch.Tensor,
    ref_vids: torch.Tensor,
    lpips_fn: lpips.LPIPS,
) -> Dict[str, float]:
    """Compute mean PSNR, SSIM, tPSNR, Alex-LPIPS across [N, 3, T, H, W] video clips in [-1, 1]."""
    if str(CL_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(CL_ROOT / "src"))
    from cross_latent.video_io import compute_lpips_video, compute_psnr, compute_ssim_video, compute_temporal_psnr

    ps, ss, tp, lp = [], [], [], []
    t_cmp = min(pred_vids.shape[2], ref_vids.shape[2])
    for i in range(pred_vids.shape[0]):
        p = pred_vids[i : i + 1, :, :t_cmp].float().clamp(-1.0, 1.0)
        r = ref_vids[i : i + 1, :, :t_cmp].float().clamp(-1.0, 1.0)
        ps.append(float(compute_psnr(p, r)))
        ss.append(float(compute_ssim_video(p, r)))
        tp.append(float(compute_temporal_psnr(p, r)))
        lp.append(float(compute_lpips_video(p, r, lpips_fn, chunk_frames=12)))
    return {
        "psnr": round(float(np.mean(ps)), 3),
        "ssim": round(float(np.mean(ss)), 4),
        "tpsnr": round(float(np.mean(tp)), 3),
        "lpips": round(float(np.mean(lp)), 4),
    }


@torch.no_grad()
def get_or_cache_video_oracle(
    vae_name: str,
    split: str,
    z_all: torch.Tensor,
    t_phys: int,
    device: torch.device,
) -> torch.Tensor:
    cache_dir = UL_ROOT / "runs" / "_oracle_cache_3d"
    cache_dir.mkdir(parents=True, exist_ok=True)
    p = cache_dir / f"oracle_{split}_{vae_name}_T{t_phys}.pt"
    if p.exists():
        return torch.load(p, map_location="cpu", weights_only=True).float()
    ad = load_3d_vae_decoder(vae_name, device=device, dtype=torch.bfloat16)
    rec = decode_video_latents_bs1(ad, z_all, t_phys=t_phys)
    del ad
    gc.collect()
    torch.npu.empty_cache()
    tmp = p.with_suffix(f".pt.pid{os.getpid()}.partial")
    torch.save(rec.half(), tmp)
    tmp.rename(p)
    return rec


@torch.no_grad()
def get_or_cache_2d_oracle(
    vae_name: str,
    z_all_4d: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    cache_dir = UL_ROOT / "runs" / "_oracle_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    p = cache_dir / f"oracle_1024_{vae_name}.pt"
    if p.exists():
        return torch.load(p, map_location="cpu", weights_only=True).float()
    ad = load_vae_decoder_for_eval(vae_name, device=device, dtype=torch.bfloat16)
    rec = decode_latents_batched(ad, z_all_4d, batch_size=1)
    del ad
    gc.collect()
    torch.npu.empty_cache()
    tmp = p.with_suffix(f".pt.pid{os.getpid()}.partial")
    torch.save(rec.half(), tmp)
    tmp.rename(p)
    return rec
