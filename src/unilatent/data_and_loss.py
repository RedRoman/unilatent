"""
Data loader, fast pullback-aware losses, and 1024x1024 decoded evaluation for Phase-1 UniLatent Pilot.
Reads existing aligned caches on 30837 strictly read-only.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lpips
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import VAESpec

CL_ROOT = Path("/cache/zihaohe/cross_latent_icml27")

VAE_SPECS: Dict[str, VAESpec] = {
    "sd21": VAESpec("sd21", channels=4, stride=8),
    "sdxl": VAESpec("sdxl", channels=4, stride=8),
    "flux1": VAESpec("flux1", channels=16, stride=8),
    "wan22": VAESpec("wan22", channels=48, stride=16),
    "dcae32": VAESpec("dcae32", channels=32, stride=32),
}


def load_aligned_cache(
    vaes: List[str],
    split: str = "train",
    load_pixels: bool = True,
    load_dct48: bool = False,
) -> Dict[str, torch.Tensor]:
    """Load strictly aligned 5-VAE + pixel caches (fp16 on CPU)."""
    d2 = CL_ROOT / "data_cache_2d"
    dw = CL_ROOT / "data_cache_v66_wan22"
    out: Dict[str, torch.Tensor] = {}

    for v in vaes:
        if v == "wan22":
            fname = {
                "train": dw / "train_wan22_512.pt",
                "val": dw / "val_wan22_512.pt",
                "ood": dw / "ood_wan22_1024.pt",
            }[split]
        else:
            prefix = "ood_hr" if split == "ood" else split
            fname = d2 / f"{prefix}_{v}.pt"
        t = torch.load(fname, map_location="cpu", weights_only=True)
        # Store compact 4D [N, C, H, W]
        if t.ndim == 5:
            t = t[:, :, 0]
        out[v] = t.contiguous()

    if load_pixels:
        pf = {
            "train": d2 / "train_pixels_512.pt",
            "val": d2 / "val_pixels_512.pt",
            "ood": d2 / "ood_pixels_1024.pt",
        }[split]
        p = torch.load(pf, map_location="cpu", weights_only=True)
        if p.ndim == 5:
            p = p[:, :, 0]
        out["pixels"] = p.contiguous()

    if load_dct48:
        prefix = "ood_hr" if split == "ood" else split
        t = torch.load(d2 / f"{prefix}_u2d_dct48.pt", map_location="cpu", weights_only=True)
        if t.ndim == 5:
            t = t[:, :, 0]
        out["dct48"] = t.contiguous()

    return out


def compute_channel_stats(tensor: torch.Tensor, max_n: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-channel (mean, std) from a 4D [N, C, H, W] tensor."""
    t = tensor[:max_n] if max_n is not None else tensor
    tf = t.float()
    mean = tf.mean(dim=(0, 2, 3))
    std = tf.std(dim=(0, 2, 3)).clamp_min(1e-4)
    return mean, std


def load_channel_weights(vae_name: str, device: torch.device) -> torch.Tensor:
    """
    Load normalized per-channel decoder sensitivity weights sqrt(g_c) from offline pullback bank.
    Falls back gracefully to uniform ones if bank is absent.
    """
    if vae_name == "wan22":
        p = CL_ROOT / "pullback_bank" / "pullback_wan22.pt"
    else:
        p = CL_ROOT / "pullback_bank_2d" / f"pullback_2d_{vae_name}.pt"
    if not p.exists():
        c = VAE_SPECS[vae_name].channels
        return torch.ones(1, c, 1, 1, device=device, dtype=torch.float32)
    bank = torch.load(p, map_location="cpu", weights_only=False)
    ch_diag = bank["ch_diag"].float().clamp_min(1e-4)
    # Mildly damp extreme spread for stability while preserving channel prioritization
    w = ch_diag.sqrt()
    w = w / w.mean().clamp_min(1e-6)
    return w.view(1, -1, 1, 1).to(device)


class FastLatentLoss(nn.Module):
    """
    Fast, NPU-friendly latent reconstruction loss combining:
      - Pullback-channel-weighted Charbonnier loss (normalized by target std so all VAEs share scale)
      - 2D-FFT frequency-weighted amplitude + complex residual loss (prevents blurry high-frequency collapse)
      - Spatial gradient loss (preserves crisp edges)
    """

    def __init__(self, w_charb: float = 1.0, w_fft: float = 0.25, w_grad: float = 0.15):
        super().__init__()
        self.w_charb = w_charb
        self.w_fft = w_fft
        self.w_grad = w_grad

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        z_std: torch.Tensor,
        ch_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Operate in standardized target units so loss scale is balanced across 4ch/16ch/32ch/48ch VAEs
        std = z_std.view(1, -1, 1, 1).to(pred.device, dtype=torch.float32)
        p = pred.float() / std
        t = target.float() / std
        diff = p - t

        cw = ch_weight.to(pred.device, dtype=torch.float32) if ch_weight is not None else 1.0
        charb = (cw * torch.sqrt(diff * diff + 1e-4)).mean()

        # Spatial edge gradient loss
        gx = (p[:, :, :, 1:] - p[:, :, :, :-1]) - (t[:, :, :, 1:] - t[:, :, :, :-1])
        gy = (p[:, :, 1:, :] - p[:, :, :-1, :]) - (t[:, :, 1:, :] - t[:, :, :-1, :])
        grad_l = 0.5 * ((cw * gx.abs()).mean() + (cw * gy.abs()).mean())

        # 2D-FFT frequency-preconditioned complex + log-magnitude loss (strictly fp32 on NPU)
        fp = torch.fft.rfft2(p, norm="ortho")
        ft = torch.fft.rfft2(t, norm="ortho")
        h, w = p.shape[-2], p.shape[-1]
        fy = torch.fft.fftfreq(h, device=p.device)[:, None]
        fx = torch.fft.rfftfreq(w, device=p.device)[None, :]
        rad = torch.sqrt(fy * fy + fx * fx)  # [0, ~0.707]
        hf_w = (1.0 + 1.5 * (rad / 0.5).clamp(0.0, 1.5)).view(1, 1, h, ft.shape[-1])
        fft_diff = fp - ft
        fft_l = (cw * hf_w * (fft_diff.real.abs() + fft_diff.imag.abs())).mean()
        amp_l = (cw * hf_w * (torch.log1p(fp.abs()) - torch.log1p(ft.abs())).abs()).mean()

        return self.w_charb * charb + self.w_grad * grad_l + self.w_fft * (0.6 * fft_l + 0.4 * amp_l)


def pixel_ground_loss(pred_rgb: torch.Tensor, gt_rgb: torch.Tensor) -> torch.Tensor:
    """Fast L1 + Sobel edge loss for pixel anchor grounding."""
    p = pred_rgb.float()
    g = gt_rgb.float()
    l1 = F.l1_loss(p, g)
    dx_p, dx_g = p[:, :, :, 1:] - p[:, :, :, :-1], g[:, :, :, 1:] - g[:, :, :, :-1]
    dy_p, dy_g = p[:, :, 1:, :] - p[:, :, :-1, :], g[:, :, 1:, :] - g[:, :, :-1, :]
    edge = 0.5 * (F.l1_loss(dx_p, dx_g) + F.l1_loss(dy_p, dy_g))
    return l1 + 0.25 * edge


def invariant_align_loss(u_a: torch.Tensor, u_b: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """L1 + 1 - cosine similarity alignment in canonical invariant space U."""
    a = u_a.float()
    b = u_b.float()
    l1 = F.l1_loss(a, b)
    cos = F.cosine_similarity(a, b, dim=1).mean()
    return l1 + 0.5 * (1.0 - cos), float(cos.item())


def invariant_variance_reg(u: torch.Tensor, target_std: float = 0.75) -> Tuple[torch.Tensor, float]:
    """
    VICReg-style spatial-batch variance floor + mild channel decorrelation on U.
    Prevents constant-vector collapse while preserving global per-image DC information.
    """
    uf = u.float()
    ch_std = torch.sqrt(uf.var(dim=(0, 2, 3), unbiased=False) + 1e-4)
    var_loss = F.relu(target_std - ch_std).mean()
    # Mild off-diagonal covariance penalty across invariant channels
    b, c, h, w = uf.shape
    flat = uf.permute(0, 2, 3, 1).reshape(-1, c)
    flat = flat - flat.mean(dim=0, keepdim=True)
    cov = (flat.T @ flat) / max(flat.shape[0] - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag.pow(2).sum() / (c * (c - 1) + 1e-6))
    return var_loss + 0.05 * cov_loss, float(ch_std.mean().item())


def load_vae_decoder_for_eval(name: str, device: torch.device, dtype: torch.dtype = torch.bfloat16):
    """Unified wrapper to load any of the 5 Phase-1 VAEs for exact pixel decoding evaluation."""
    import sys
    if str(CL_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(CL_ROOT / "src"))
    if name == "wan22":
        from cross_latent.adapters import load_vae_adapter
        return load_vae_adapter("wan22", device=device, dtype=dtype)
    else:
        from cross_latent.adapters_2d import load_2d_vae_adapter
        return load_2d_vae_adapter(name, device=device, dtype=dtype)


@torch.no_grad()
def compute_image_metrics(
    pred_imgs: torch.Tensor,
    ref_imgs: torch.Tensor,
    lpips_fn: lpips.LPIPS,
    device: torch.device,
    batch_size: int = 4,
) -> Dict[str, float]:
    """Compute mean PSNR, SSIM, and Alex-LPIPS on [-1, 1] [N, 3, H, W] image tensors."""
    import sys
    if str(CL_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(CL_ROOT / "src"))
    from cross_latent.video_io import compute_ssim_video

    n = pred_imgs.shape[0]
    psnrs, ssims, lps = [], [], []
    for i in range(0, n, batch_size):
        p = pred_imgs[i : i + batch_size].float().clamp(-1.0, 1.0)
        r = ref_imgs[i : i + batch_size].float().clamp(-1.0, 1.0)
        mse = ((p - r) ** 2).mean(dim=(1, 2, 3))
        ps = -10.0 * torch.log10(mse / 4.0 + 1e-10)
        psnrs.extend(ps.tolist())
        for j in range(p.shape[0]):
            ssims.append(float(compute_ssim_video(p[j : j + 1].unsqueeze(2), r[j : j + 1].unsqueeze(2))))
        lp = lpips_fn(p.to(device), r.to(device)).flatten().cpu().tolist()
        lps.extend(lp)
    return {
        "psnr": round(sum(psnrs) / len(psnrs), 3),
        "ssim": round(sum(ssims) / len(ssims), 4),
        "lpips": round(sum(lps) / len(lps), 4),
    }


@torch.no_grad()
def decode_latents_batched(adapter, z_4d: torch.Tensor, batch_size: int = 2) -> torch.Tensor:
    """Decode [N, C, H, W] latents -> [N, 3, H_px, W_px] CPU fp32 images in [-1, 1]."""
    outs = []
    for i in range(0, z_4d.shape[0], batch_size):
        zb = z_4d[i : i + batch_size].unsqueeze(2)  # [B, C, 1, H, W]
        xb = adapter.decode_raw(zb).cpu().float()[:, :, 0]
        outs.append(xb)
    return torch.cat(outs, dim=0)
