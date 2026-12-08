"""
UniLatent-3D (Phase-2): Unified 2D Image + 3D Video Pretrained Invariant Latent Backbone.

Unifies arbitrary 2D image VAEs (T=1) and heterogeneous 3D video VAEs (4x, 6x, 8x, 17f coprime
Transformer, 1x frame-wise) inside a SINGLE canonical spatiotemporal invariant space:
    U in R^{B x C_u x T_u x (H/8) x (W/8)},   where T_u = 1 + (T - 1) // 4, C_u = 64.

Key architectural principles:
  1. Bit-exact 2D/3D t=0 & static-video unification via 3D PixelUnshuffle(4, 8, 8) Pixel Anchor:
     replicating frame 0 three times makes a 2D image (T=1) mathematically identical to a static
     4-frame video chunk in U, enabling zero-decode 2D-image-on-3D-video compositing!
  2. Asymmetric High-Band Anchor + Amplitude-Preserving Bounded Manifold (`6 * tanh(u / 6)`),
     preventing lowest-common-denominator collapse across 8x/16x/32x & 1t/4t/6t/8t/17f VAEs.
  3. Zero-init factorized 3D temporal residual blocks + 1D-RoPE temporal attention (skipped when T=1),
     allowing arbitrary spatial (256^2 -> 480x832 -> 1024^2) and temporal (33f -> 65f) generalization.
  4. Phase-Aware Sub-Frame Temporal Pack/Unpack Pure-IO plug-ins:
     - Canonical 4x VAEs (Wan 2.1, Wan 2.2, CogVideoX, Hunyuan) & 2D VAEs (SDXL, FLUX, DC-AE):
       exact identity along time (zero temporal overhead).
     - Non-4x 3D VAEs (1x SD2.1, 17f coprime MiniMax-H3, 6x Mochi-1, 8x LTX-2.3):
       multi-phase sub-frame unpacking/packing via measured black-box physical-time support windows,
       eliminating rank-1 linear temporal blur while staying strictly Pure-IO (no backbone LoRA).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import (
    CANONICAL_STRIDE,
    Windowed2DRoPEAttn,
    _apply_rope,
    _build_rope_1d,
    _gn,
)


@dataclass(frozen=True)
class VAESpec3D:
    name: str
    channels: int
    spatial_stride: int        # 8, 16, or 32
    nominal_t_stride: float    # 1.0 (2D/framewise), 4.0 (Wan/Cog/HY), 3.4 (H3 17f), 6.0 (Mochi), 8.0 (LTX)
    is_video: bool = True      # False for purely 2D VAEs (SDXL, FLUX, DC-AE); True for 3D or hybrid 2D/3D (SD2.1)

    @property
    def is_canonical_4x(self) -> bool:
        return abs(self.nominal_t_stride - 4.0) < 0.05

    @property
    def temporal_mode(self) -> str:
        """
        - 'identity': 2D-only VAEs (T=1) or canonical 4x 3D VAEs (Wan2.1, Wan2.2, CogVideoX, Hunyuan).
        - 'pack_1x': frame-wise video/image VAE (SD2.1 1x: lossless 4-frame TemporalUnshuffle/Shuffle).
        - 'subphase': non-4x compressed 3D VAEs (MiniMax-H3, Mochi-1, LTX-2.3).
        """
        if (not self.is_video) or self.is_canonical_4x:
            return "identity"
        if self.nominal_t_stride <= 1.5:
            return "pack_1x"
        return "subphase"

    @property
    def k_sub(self) -> int:
        if self.temporal_mode != "subphase":
            return 1
        if self.nominal_t_stride <= 4.5:
            return 2  # MiniMax-H3 (~2.9-3.4x)
        if self.nominal_t_stride <= 6.5:
            return 3  # Mochi-1 (6x)
        return 4      # LTX-2.3 (8x)


def canonical_t_centers(num_frames: int, device: torch.device) -> torch.Tensor:
    """Physical frame centers for canonical 4x temporal grid T_u = 1 + (T - 1) // 4."""
    if num_frames <= 1:
        return torch.zeros(1, device=device, dtype=torch.float32)
    t_u = 1 + (num_frames - 1) // 4
    centers = [0.0] + [2.5 + 4.0 * k for k in range(t_u - 1)]
    return torch.tensor(centers, device=device, dtype=torch.float32)


def build_subphase_centers(
    centers: torch.Tensor,
    eff_widths: Optional[torch.Tensor],
    k_sub: int,
    t_phys: int,
) -> torch.Tensor:
    """
    Place `k_sub` physical sub-phase centers across each VAE token's temporal span.
    Returns tensor of shape [T_vae * k_sub] in physical frame coordinates [0, t_phys - 1].
    """
    t_vae = centers.numel()
    device = centers.device
    if k_sub == 1:
        return centers.float()

    # Estimate local step spacing around each token center (more faithful than wide causal tail eff_width)
    if t_vae > 1:
        diffs = centers[1:] - centers[:-1]
        med_step = float(diffs.median().clamp(min=1.0).item())
    else:
        med_step = 1.0

    # Offsets uniformly distributed inside [-0.38*step, +0.38*step]
    rel = torch.linspace(-0.38, 0.38, k_sub, device=device, dtype=torch.float32)
    sub_list = []
    for i in range(t_vae):
        c = float(centers[i].item())
        if i == 0 and abs(c) < 0.75:
            # Causal anchor frame t=0 stays sharply pinned near frame 0
            sub_list.append(torch.zeros(k_sub, device=device, dtype=torch.float32))
        else:
            step_i = float(centers[i] - centers[i - 1]) if i > 0 else med_step
            if i + 1 < t_vae:
                step_r = float(centers[i + 1] - centers[i])
                step_i = 0.5 * (step_i + step_r)
            step_i = max(1.0, min(step_i, med_step * 1.5))
            pts = (c + rel * step_i).clamp(0.0, float(max(0, t_phys - 1)))
            sub_list.append(pts)
    return torch.cat(sub_list, dim=0)


def build_gaussian_resample_matrix(
    src_pos: torch.Tensor,
    tgt_pos: torch.Tensor,
    sigma: float,
    pin_t0: bool = True,
) -> torch.Tensor:
    """Normalized physical-time Gaussian kernel W in R^{N_tgt x N_src}."""
    dist = tgt_pos[:, None] - src_pos[None, :]
    logits = -0.5 * (dist / max(sigma, 0.35)) ** 2
    if pin_t0 and src_pos.numel() > 0 and tgt_pos.numel() > 0:
        if float(src_pos[0].abs().item()) < 0.5 and float(tgt_pos[0].abs().item()) < 0.5:
            # Pin exact frame 0 to t=0 sub-tokens
            t0_mask = src_pos.abs() < 0.5
            if t0_mask.any():
                logits[0] = torch.where(t0_mask, torch.zeros_like(logits[0]), torch.full_like(logits[0], -1e4))
    return F.softmax(logits, dim=-1)


class SupportGuidedTemporalAligner(nn.Module):
    """
    Black-box empirical-support-guided K_t=5 local temporal neighbor gather + continuous phase FiLM.
    Eliminates Gaussian smearing, chunk-boundary holes (e.g. MiniMax-H3 17f), causal lag collapse
    (e.g. LTX-2.3 -9.8f), and out-of-range future-token contamination while generalizing 33f -> 65f.
    """

    def __init__(self, in_ch: int, out_ch: int, sub_ch: int = 64, k_t: int = 5, phase_dim: int = 24):
        super().__init__()
        self.sub_ch = sub_ch
        self.k_t = k_t
        self.pre_proj = nn.Conv3d(in_ch, sub_ch, kernel_size=1)
        self.fuse_proj = nn.Conv3d(sub_ch * k_t, out_ch, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.skip_proj = nn.Conv3d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
        self.phase_mlp = nn.Sequential(
            nn.Linear(phase_dim, 64),
            nn.SiLU(),
            nn.Linear(64, out_ch * 2),
        )
        nn.init.zeros_(self.phase_mlp[-1].weight)
        nn.init.zeros_(self.phase_mlp[-1].bias)
        self.norm = _gn(out_ch)
        self.post_conv = nn.Conv3d(out_ch, out_ch, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        nn.init.zeros_(self.post_conv.weight)
        nn.init.zeros_(self.post_conv.bias)

    def forward(self, x: torch.Tensor, align_ctx: Dict[str, torch.Tensor]) -> torch.Tensor:
        b, _, t_in, h, w = x.shape
        nbr_idx = align_ctx["nbr_idx"].to(device=x.device)          # [T_out, K_t]
        ov_mat = align_ctx["overlap_mat"].to(device=x.device, dtype=x.dtype)  # [T_out, T_in]
        phase_feat = align_ctx["phase_feat"].to(device=x.device, dtype=x.dtype)  # [T_out, 24]
        t_out = nbr_idx.shape[0]

        xs = self.pre_proj(x)  # [B, sub_ch, T_in, H, W]
        xg = xs[:, :, nbr_idx.reshape(-1)].view(b, self.sub_ch, t_out, self.k_t, h, w)
        xcat = xg.permute(0, 1, 3, 2, 4, 5).reshape(b, self.sub_ch * self.k_t, t_out, h, w).contiguous()

        h_out = self.fuse_proj(xcat)
        gb = self.phase_mlp(phase_feat).transpose(0, 1).view(1, -1, t_out, 1, 1)
        gamma, beta = gb.chunk(2, dim=1)
        h_out = h_out * (1.0 + gamma) + beta

        x_ov = torch.einsum("ot,bcthw->bcohw", ov_mat, self.skip_proj(x)).contiguous()
        return x_ov + h_out + self.post_conv(F.silu(self.norm(h_out)))


class ReplicateTemporalConv3d(nn.Module):
    """Temporal-only 1D conv (kernel=(k, 1, 1)) with replicate edge padding (prevents t=0 anchor darkening)."""

    def __init__(self, channels: int, k: int = 3):
        super().__init__()
        self.pad_t = k // 2
        self.conv = nn.Conv3d(channels, channels, kernel_size=(k, 1, 1), padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_t > 0:
            xp = F.pad(x, (0, 0, 0, 0, self.pad_t, self.pad_t), mode="replicate")
        else:
            xp = x
        return self.conv(xp)


def _gn_5d(norm: nn.GroupNorm, x: torch.Tensor, per_frame: bool) -> torch.Tensor:
    if (not per_frame) or x.shape[2] <= 1:
        return norm(x)
    b, c, t, h, w = x.shape
    y = norm(x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w))
    return y.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()


class MultiScaleSTBlock3D(nn.Module):
    """
    Unified 2D+3D spatiotemporal block:
      - Spatial branch runs identically on T=1 images and T>1 video frames.
      - Zero-init temporal residual branch activates ONLY when T>1, guaranteeing clean 2D/3D sharing.
    """

    def __init__(self, channels: int, mlp_ratio: float = 1.5, per_frame_norm: bool = False):
        super().__init__()
        self.channels = channels
        self.per_frame_norm = per_frame_norm
        hid = max(64, int(round(channels * mlp_ratio / 32)) * 32)
        self.norm1 = _gn(channels)
        self.conv3 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.dw5 = nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels)
        self.pw_mix = nn.Conv2d(channels, channels, kernel_size=1)
        self.norm2 = _gn(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

        self.ffn_norm = _gn(channels)
        self.ffn_in = nn.Conv2d(channels, hid * 2, kernel_size=1)
        self.ffn_out = nn.Conv2d(hid, channels, kernel_size=1)
        nn.init.zeros_(self.ffn_out.weight)
        nn.init.zeros_(self.ffn_out.bias)

        self.t_norm1 = _gn(channels)
        self.t_conv1 = ReplicateTemporalConv3d(channels, k=3)
        self.t_norm2 = _gn(channels)
        self.t_conv2 = ReplicateTemporalConv3d(channels, k=3)
        nn.init.zeros_(self.t_conv2.conv.weight)
        nn.init.zeros_(self.t_conv2.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        x2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)

        h2 = F.silu(self.norm1(x2d))
        h2 = self.conv3(h2) + self.pw_mix(self.dw5(h2))
        x2d = x2d + self.conv2(F.silu(self.norm2(h2)))

        u, v = self.ffn_in(self.ffn_norm(x2d)).chunk(2, dim=1)
        x2d = x2d + self.ffn_out(F.silu(u) * v)

        out = x2d.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()
        if t > 1:
            ht = self.t_conv1(F.silu(_gn_5d(self.t_norm1, out, self.per_frame_norm)))
            out = out + self.t_conv2(F.silu(_gn_5d(self.t_norm2, ht, self.per_frame_norm)))
        return out


class Temporal1DRoPEAttn(nn.Module):
    """Factorized per-(h, w) 1D-RoPE self-attention along time axis T (zero-init, O(T^2 HW))."""

    def __init__(self, dim: int, num_heads: int = 8):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert dim % num_heads == 0 and self.head_dim % 2 == 0
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        if t <= 1:
            return x
        xt = x.permute(0, 3, 4, 2, 1).reshape(b * h * w, t, c)
        qkv = self.qkv(self.norm(xt))
        q, k, v = qkv.chunk(3, dim=-1)
        n_seq = xt.shape[0]
        q = q.view(n_seq, t, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.view(n_seq, t, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(n_seq, t, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        q = q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        cos_t, sin_t = _build_rope_1d(t, self.head_dim, x.device, q.dtype)
        q = _apply_rope(q, cos_t[None, None, :, :], sin_t[None, None, :, :])
        k = _apply_rope(k, cos_t[None, None, :, :], sin_t[None, None, :, :])

        attn = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(attn, dim=-1).to(v.dtype)
        out = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(n_seq, t, c)
        xt = xt + self.proj(out)
        return xt.view(b, h, w, t, c).permute(0, 4, 3, 1, 2).contiguous()


class CanonicalUNetHalf3D(nn.Module):
    """Symmetric 2D+3D half (B_enc or B_dec) operating on [B, D, T_u, H/8, W/8]."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        base_dim: int = 256,
        mid_dim: int = 384,
        n_high: int = 3,
        n_mid: int = 3,
        n_attn: int = 2,
        num_heads: int = 8,
        bound_scale: float = 0.0,
        per_frame_norm: bool = False,
    ):
        super().__init__()
        self.per_frame_norm = per_frame_norm
        self.in_proj = nn.Conv3d(in_dim, base_dim, kernel_size=1) if in_dim != base_dim else nn.Identity()
        self.pre_blocks = nn.ModuleList([MultiScaleSTBlock3D(base_dim, per_frame_norm=per_frame_norm) for _ in range(n_high)])

        self.down = nn.Conv2d(base_dim, mid_dim, kernel_size=3, stride=2, padding=1)
        self.mid_blocks = nn.ModuleList([MultiScaleSTBlock3D(mid_dim, per_frame_norm=per_frame_norm) for _ in range(n_mid)])
        self.mid_s_attns = nn.ModuleList([
            Windowed2DRoPEAttn(mid_dim, num_heads=num_heads, win_size=8, shift_size=0 if i % 2 == 0 else 4)
            for i in range(n_attn)
        ])
        self.mid_t_attns = nn.ModuleList([Temporal1DRoPEAttn(mid_dim, num_heads=num_heads) for _ in range(n_attn)])

        self.up_conv = nn.Conv2d(mid_dim, base_dim, kernel_size=3, padding=1)
        self.skip_fuse = nn.Conv3d(base_dim * 2, base_dim, kernel_size=1)
        self.post_blocks = nn.ModuleList([MultiScaleSTBlock3D(base_dim, per_frame_norm=per_frame_norm) for _ in range(n_high)])

        self.out_norm = _gn(base_dim)
        self.out_proj = nn.Conv3d(base_dim, out_dim, kernel_size=1)
        self.direct_skip = nn.Conv3d(in_dim, out_dim, kernel_size=1, bias=False)
        nn.init.zeros_(self.direct_skip.weight)
        self.bound_scale = bound_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.pre_blocks:
            h = blk(h)
        skip = h

        b, c, t, hh, ww = h.shape
        hm2d = self.down(h.permute(0, 2, 1, 3, 4).reshape(b * t, c, hh, ww))
        hm = hm2d.reshape(b, t, -1, hm2d.shape[-2], hm2d.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()

        for i, blk in enumerate(self.mid_blocks):
            hm = blk(hm)
            if i < len(self.mid_s_attns):
                bm, cm, tm, hmh, wmw = hm.shape
                hs = self.mid_s_attns[i](hm.permute(0, 2, 1, 3, 4).reshape(bm * tm, cm, hmh, wmw))
                hm = hs.reshape(bm, tm, cm, hmh, wmw).permute(0, 2, 1, 3, 4).contiguous()
                if tm > 1:
                    hm = self.mid_t_attns[i](hm)

        bm, cm, tm, hmh, wmw = hm.shape
        hu2d = F.interpolate(
            hm.permute(0, 2, 1, 3, 4).reshape(bm * tm, cm, hmh, wmw),
            size=(hh, ww), mode="bilinear", align_corners=False,
        )
        hu2d = self.up_conv(hu2d)
        hu = hu2d.reshape(b, t, c, hh, ww).permute(0, 2, 1, 3, 4).contiguous()

        h = self.skip_fuse(torch.cat([hu, skip], dim=1))
        for blk in self.post_blocks:
            h = blk(h)

        out = self.out_proj(F.silu(_gn_5d(self.out_norm, h, self.per_frame_norm))) + self.direct_skip(x)
        if self.bound_scale > 0.0:
            out = self.bound_scale * torch.tanh(out / self.bound_scale)
        return out


class PixelAnchorInterface3D(nn.Module):
    """
    Bit-exact unified 2D+3D lossless pixel stem:
      - Replicates frame 0 three times: [B, 3, T, H, W] -> [B, 3, 4*T_u, H, W]
      - 3D Spatiotemporal PixelUnshuffle (4, 8, 8) -> [B, 768, T_u, H/8, W/8]
      - For T=1 images, produces the EXACT same 768-ch tensor as t=0 of a 3D video (or any static chunk)!
    """

    def __init__(self, out_dim: int = 256):
        super().__init__()
        self.proj = nn.Conv3d(768, out_dim, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.block = MultiScaleSTBlock3D(out_dim, mlp_ratio=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            x = x.unsqueeze(2)
        b, c, t, h, w = x.shape
        assert c == 3 and h % 8 == 0 and w % 8 == 0
        x_pad = torch.cat([x[:, :, :1].repeat(1, 1, 3, 1, 1), x], dim=2)
        tu = x_pad.shape[2] // 4
        assert x_pad.shape[2] == 4 * tu, f"Expected T=1+4k, got T={t}"
        hl, wl = h // 8, w // 8
        packed = (
            x_pad.view(b, 3, tu, 4, hl, 8, wl, 8)
            .permute(0, 1, 3, 5, 7, 2, 4, 6)
            .reshape(b, 768, tu, hl, wl)
            .contiguous()
        )
        return self.block(self.proj(packed))


class PixelAnchorEndpoint3D(nn.Module):
    """Fast zero-waste 2D+3D canonical H/8 -> 1x RGB preview decoder (slices [:, 3:] BEFORE spatial upsample!)."""

    def __init__(self, in_dim: int = 256):
        super().__init__()
        self.t_expand = nn.Conv3d(in_dim, 128 * 4, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.spatial_up = nn.Sequential(
            nn.Conv2d(128, 96 * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2), _gn(96), nn.SiLU(),
            nn.Conv2d(96, 48 * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2), _gn(48), nn.SiLU(),
            nn.Conv2d(48, 24 * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2), _gn(24), nn.SiLU(),
            nn.Conv2d(24, 3, kernel_size=3, padding=1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, c, tu, hl, wl = h.shape
        t_out = tu * 4 - 3
        # Expand canonical slots -> drop 3 replicated pad frames BEFORE spatial_up (4x faster on T=1 images!)
        te = (
            self.t_expand(h)
            .view(b, 128, 4, tu, hl, wl)
            .permute(0, 3, 2, 1, 4, 5)
            .reshape(b, tu * 4, 128, hl, wl)[:, 3:]
            .reshape(b * t_out, 128, hl, wl)
            .contiguous()
        )
        rgb = self.spatial_up(te).view(b, t_out, 3, hl * 8, wl * 8).permute(0, 2, 1, 3, 4).contiguous()
        return rgb


class SharedInvariantBackbone3D(nn.Module):
    """Unified 2D + 3D Pretrained Invariant Latent Backbone B = (B_enc, B_dec) + 3D Pixel Anchor."""

    def __init__(
        self,
        base_dim: int = 256,
        mid_dim: int = 384,
        invariant_ch: int = 64,
        n_high: int = 3,
        n_mid: int = 3,
        n_attn: int = 2,
        num_heads: int = 8,
        bound_scale: float = 6.0,
        per_frame_norm: bool = False,
    ):
        super().__init__()
        self.base_dim = base_dim
        self.mid_dim = mid_dim
        self.invariant_ch = invariant_ch
        self.bound_scale = bound_scale
        self.per_frame_norm = per_frame_norm

        self.b_enc = CanonicalUNetHalf3D(
            in_dim=base_dim, out_dim=invariant_ch,
            base_dim=base_dim, mid_dim=mid_dim,
            n_high=n_high, n_mid=n_mid, n_attn=n_attn,
            num_heads=num_heads, bound_scale=bound_scale,
            per_frame_norm=per_frame_norm,
        )
        self.b_dec = CanonicalUNetHalf3D(
            in_dim=invariant_ch, out_dim=base_dim,
            base_dim=base_dim, mid_dim=mid_dim,
            n_high=n_high, n_mid=n_mid, n_attn=n_attn,
            num_heads=num_heads, bound_scale=0.0,
            per_frame_norm=per_frame_norm,
        )
        self.pix_interface = PixelAnchorInterface3D(out_dim=base_dim)
        self.pix_endpoint = PixelAnchorEndpoint3D(in_dim=base_dim)

    def encode_to_invariant(self, h: torch.Tensor) -> torch.Tensor:
        return self.b_enc(h)

    def decode_from_invariant(self, u: torch.Tensor) -> torch.Tensor:
        return self.b_dec(u)

    def encode_pixels_to_invariant(self, x: torch.Tensor) -> torch.Tensor:
        return self.b_enc(self.pix_interface(x))

    def decode_invariant_to_pixels(self, u: torch.Tensor) -> torch.Tensor:
        return self.pix_endpoint(self.b_dec(u))


class VAEInterface3D(nn.Module):
    """
    Ultra-lightweight Pure-IO source plug-in for ANY 2D or 3D VAE:
      - Per-channel stats normalization
      - Spatial stride alignment via progressive anti-aliased PixelShuffle(2) (8x/16x/32x -> 8x)
      - Phase-aware temporal alignment -> canonical T_u grid:
          * identity for 2D-only & 4x VAEs
          * lossless frame-0-replicated TemporalUnshuffle(4) for 1x VAEs (SD2.1: bit-exact 2D/3D!)
          * multi-phase sub-frame unpacking -> T_phys -> TemporalUnshuffle(4) for non-4x VAEs (H3, Mochi, LTX)
      - 2 lightweight factorized 3D residual blocks
    """

    def __init__(self, spec: VAESpec3D, out_dim: int = 256, stem_dim: int = 128, sub_dim: int = 48):
        super().__init__()
        self.spec = spec
        self.stem_dim = stem_dim
        self.sub_dim = sub_dim
        self.temporal_mode = spec.temporal_mode
        self.k_sub = spec.k_sub
        self.register_buffer("z_mean", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std", torch.ones(1, spec.channels, 1, 1, 1))

        up_stages = int(round(math.log2(spec.spatial_stride // CANONICAL_STRIDE)))
        assert spec.spatial_stride == CANONICAL_STRIDE * (2 ** up_stages)

        self.pre_t = ReplicateTemporalConv3d(spec.channels, k=3) if spec.is_video else None
        if self.pre_t is not None:
            nn.init.zeros_(self.pre_t.conv.weight)
            nn.init.zeros_(self.pre_t.conv.bias)

        layers: List[nn.Module] = [
            nn.Conv2d(spec.channels, stem_dim, kernel_size=3, padding=1),
            _gn(stem_dim),
            nn.SiLU(),
        ]
        for _ in range(up_stages):
            layers += [
                nn.Conv2d(stem_dim, stem_dim * 4, kernel_size=3, padding=1),
                nn.PixelShuffle(2),
                _gn(stem_dim),
                nn.SiLU(),
                nn.Conv2d(stem_dim, stem_dim, kernel_size=3, padding=1),
                _gn(stem_dim),
                nn.SiLU(),
            ]
        self.spatial_stem = nn.Sequential(*layers)

        if self.temporal_mode == "pack_1x":
            self.to_sub = nn.Conv3d(stem_dim, sub_dim, kernel_size=1)
            self.t_pack = nn.Conv3d(sub_dim * 4, stem_dim, kernel_size=1)
            self.support_align = None
        elif self.temporal_mode == "subphase":
            self.to_sub = None
            self.t_pack = None
            self.support_align = SupportGuidedTemporalAligner(stem_dim, stem_dim, sub_ch=64, k_t=5)
        else:
            self.to_sub = None
            self.t_pack = None
            self.support_align = None

        self.res1 = MultiScaleSTBlock3D(stem_dim, mlp_ratio=1.0)
        self.res2 = MultiScaleSTBlock3D(stem_dim, mlp_ratio=1.0)
        self.to_backbone = nn.Conv3d(stem_dim, out_dim, kernel_size=1)
        self.shortcut = (
            nn.Conv3d(spec.channels, out_dim, kernel_size=1)
            if (up_stages == 0 and self.temporal_mode == "identity")
            else None
        )

    def set_stats(self, z_mean: torch.Tensor, z_std: torch.Tensor) -> None:
        self.z_mean.copy_(z_mean.view(1, -1, 1, 1, 1))
        self.z_std.copy_(z_std.clamp_min(1e-4).view(1, -1, 1, 1, 1))

    def _pack_phys_to_canonical(self, f_phys: torch.Tensor) -> torch.Tensor:
        """Frame-0-replicated TemporalUnshuffle(4): [B, sub_dim, T_phys, H, W] -> [B, stem_dim, T_u, H, W]."""
        b, c, t_phys, hh, ww = f_phys.shape
        f_pad = torch.cat([f_phys[:, :, :1].repeat(1, 1, 3, 1, 1), f_phys], dim=2)
        tu = f_pad.shape[2] // 4
        assert f_pad.shape[2] == 4 * tu, f"Expected T_phys=1+4k, got {t_phys}"
        packed = f_pad.view(b, c, tu, 4, hh, ww).permute(0, 1, 3, 2, 4, 5).reshape(b, c * 4, tu, hh, ww).contiguous()
        return self.t_pack(packed)

    def forward(
        self,
        z: torch.Tensor,
        src_centers: Optional[torch.Tensor] = None,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if z.ndim == 4:
            z = z.unsqueeze(2)
        zn = (z - self.z_mean) / self.z_std
        if self.pre_t is not None and zn.shape[2] > 1:
            zn = zn + self.pre_t(zn)

        b, c, t_in, h, w = zn.shape
        h2d = self.spatial_stem(zn.permute(0, 2, 1, 3, 4).reshape(b * t_in, c, h, w))
        hh, ww = h2d.shape[-2], h2d.shape[-1]
        h5d = h2d.reshape(b, t_in, self.stem_dim, hh, ww).permute(0, 2, 1, 3, 4).contiguous()

        if self.temporal_mode == "pack_1x":
            f_phys = self.to_sub(h5d)
            h5d = self._pack_phys_to_canonical(f_phys)
        elif self.temporal_mode == "subphase":
            if t_in > 1 or (t_phys is not None and t_phys > 1):
                assert align_ctx is not None, "subphase VAEInterface3D requires support align_ctx"
                h5d = self.support_align(h5d, align_ctx)

        h5d = self.res2(self.res1(h5d))
        out = self.to_backbone(h5d)
        if self.shortcut is not None:
            out = out + self.shortcut(zn)
        return out


class VAEEndpoint3D(nn.Module):
    """
    Ultra-lightweight Pure-IO target plug-in for ANY 2D or 3D VAE:
      - Exact temporal identity for 2D-only & canonical 4x VAEs
      - Lossless TemporalShuffle(4) for 1x VAEs (SD2.1: bit-exact 2D/3D!)
      - TemporalShuffle(4) -> multi-phase physical-time gathering for non-4x VAEs (H3, Mochi, LTX)
    """

    def __init__(self, spec: VAESpec3D, in_dim: int = 256, head_dim: int = 128, sub_dim: int = 48):
        super().__init__()
        self.spec = spec
        self.head_dim = head_dim
        self.sub_dim = sub_dim
        self.temporal_mode = spec.temporal_mode
        self.k_sub = spec.k_sub
        self.register_buffer("z_mean", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std", torch.ones(1, spec.channels, 1, 1, 1))

        down_stages = int(round(math.log2(spec.spatial_stride // CANONICAL_STRIDE)))
        assert spec.spatial_stride == CANONICAL_STRIDE * (2 ** down_stages)

        self.from_backbone = nn.Conv3d(in_dim, head_dim, kernel_size=1)
        self.res1 = MultiScaleSTBlock3D(head_dim, mlp_ratio=1.0)
        self.res2 = MultiScaleSTBlock3D(head_dim, mlp_ratio=1.0)

        if self.temporal_mode == "pack_1x":
            self.t_unpack = nn.Conv3d(head_dim, sub_dim * 4, kernel_size=1)
            self.from_sub = nn.Conv3d(sub_dim, head_dim, kernel_size=1)
            self.support_align = None
        elif self.temporal_mode == "subphase":
            self.t_unpack = None
            self.from_sub = None
            self.support_align = SupportGuidedTemporalAligner(head_dim, head_dim, sub_ch=64, k_t=5)
        else:
            self.t_unpack = None
            self.from_sub = None
            self.support_align = None

        layers: List[nn.Module] = []
        for _ in range(down_stages):
            layers += [
                nn.PixelUnshuffle(2),
                nn.Conv2d(head_dim * 4, head_dim, kernel_size=3, padding=1),
                _gn(head_dim),
                nn.SiLU(),
                nn.Conv2d(head_dim, head_dim, kernel_size=3, padding=1),
                _gn(head_dim),
                nn.SiLU(),
            ]
        self.spatial_down = nn.Sequential(*layers) if layers else nn.Identity()
        self.out_norm = _gn(head_dim)
        self.out_conv = nn.Conv2d(head_dim, spec.channels, kernel_size=3, padding=1)
        self.shortcut = (
            nn.Conv3d(in_dim, spec.channels, kernel_size=1)
            if (down_stages == 0 and self.temporal_mode == "identity")
            else None
        )
        self.post_t = ReplicateTemporalConv3d(spec.channels, k=3) if spec.is_video else None
        if self.post_t is not None:
            nn.init.zeros_(self.post_t.conv.weight)
            nn.init.zeros_(self.post_t.conv.bias)

    def set_stats(self, z_mean: torch.Tensor, z_std: torch.Tensor) -> None:
        self.z_mean.copy_(z_mean.view(1, -1, 1, 1, 1))
        self.z_std.copy_(z_std.clamp_min(1e-4).view(1, -1, 1, 1, 1))

    def _unpack_canonical_to_phys(self, h0: torch.Tensor) -> torch.Tensor:
        """TemporalShuffle(4) + slice [:, :, 3:]: [B, head_dim, T_u, H, W] -> [B, sub_dim, 4*T_u-3, H, W]."""
        b, _, tu, hh, ww = h0.shape
        unpacked = (
            self.t_unpack(h0)
            .view(b, self.sub_dim, 4, tu, hh, ww)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(b, self.sub_dim, tu * 4, hh, ww)[:, :, 3:]
            .contiguous()
        )
        return unpacked

    def forward(
        self,
        h: torch.Tensor,
        tgt_centers: Optional[torch.Tensor] = None,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        h0 = self.res2(self.res1(self.from_backbone(h)))

        if self.temporal_mode == "pack_1x":
            f_phys = self._unpack_canonical_to_phys(h0)
            h0 = self.from_sub(f_phys)
        elif self.temporal_mode == "subphase":
            if h0.shape[2] > 1 or (t_phys is not None and t_phys > 1):
                assert align_ctx is not None, "subphase VAEEndpoint3D requires support align_ctx"
                h0 = self.support_align(h0, align_ctx)

        b, c, t, hh, ww = h0.shape
        d2d = self.spatial_down(h0.permute(0, 2, 1, 3, 4).reshape(b * t, c, hh, ww))
        zn2d = self.out_conv(F.silu(self.out_norm(d2d)))
        zn = zn2d.reshape(b, t, self.spec.channels, zn2d.shape[-2], zn2d.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()
        if self.shortcut is not None:
            zn = zn + self.shortcut(h)
        if self.post_t is not None and zn.shape[2] > 1:
            zn = zn + self.post_t(zn)
        return zn * self.z_std + self.z_mean


class VAEPlugin3D(nn.Module):
    """Self-contained Pure-IO plug-in for a single 2D or 3D VAE."""

    def __init__(self, spec: VAESpec3D, backbone: SharedInvariantBackbone3D, stem_dim: int = 128):
        super().__init__()
        self.spec = spec
        self.interface = VAEInterface3D(spec, out_dim=backbone.base_dim, stem_dim=stem_dim)
        self.endpoint = VAEEndpoint3D(spec, in_dim=backbone.base_dim, head_dim=stem_dim)

    def set_stats(self, z_mean: torch.Tensor, z_std: torch.Tensor) -> None:
        self.interface.set_stats(z_mean, z_std)
        self.endpoint.set_stats(z_mean, z_std)

    def encode(
        self,
        backbone: SharedInvariantBackbone3D,
        z: torch.Tensor,
        src_centers: Optional[torch.Tensor] = None,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        return backbone.encode_to_invariant(
            self.interface(z, src_centers=src_centers, t_phys=t_phys, align_ctx=align_ctx)
        )

    def decode(
        self,
        backbone: SharedInvariantBackbone3D,
        u: torch.Tensor,
        tgt_centers: Optional[torch.Tensor] = None,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        return self.endpoint(
            backbone.decode_from_invariant(u), tgt_centers=tgt_centers, t_phys=t_phys, align_ctx=align_ctx
        )

    def param_breakdown(self) -> Dict[str, float]:
        in_m = round(sum(p.numel() for p in self.interface.parameters()) / 1e6, 3)
        out_m = round(sum(p.numel() for p in self.endpoint.parameters()) / 1e6, 3)
        return {"interface_m": in_m, "endpoint_m": out_m, "total_m": round(in_m + out_m, 3)}
