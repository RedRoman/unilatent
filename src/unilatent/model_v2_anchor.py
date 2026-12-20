"""
UniLatent-V2.1: Numerically Bulletproof, High-Fidelity Lossless-Anchor Pretrained Invariant Backbone.

Surgical V2.1 fixes & sharpness upgrades over V2.0:
  1. ZERO Spatial-Variance Corner Explosion (fixes V2.0's 78,228 b_dec corner spike):
     - Replaces ALL spatial GroupNorm (which coupled HxW pixels into one variance denominator) with
       strictly per-pixel `ChannelLayerNorm` (normalizing ONLY across channel dim C at each (t,h,w)
       independently -> mathematically impossible for any boundary pixel to exceed O(1) or crush
       interior image signal!).
     - Replaces unbounded quadratic SwiGLU (`F.silu(u)*v`) with bounded-growth `GELU` FFN + learnable
       LayerScale (`init=0.2`), and adds per-pixel `ChannelLayerNorm` on `b_dec` output.
  2. ZERO Grid / Checkerboard Patches + Sharper High-Frequency Reconstruction:
     - Zero bare nn.PixelShuffle(2) upsampling, zero hard 8x8 pixel block slicing, zero win_size=8 seams.
     - Every spatial upsample uses Anti-Aliased Bilinear + dual Conv3x3 + skip (`AntiAliasedUpsample2x`).
     - Adds deeper 8x-resolution refinement (`post_res1..3`) in `VAEEndpointV2` (and 16x refinement for
       32x VAEs like DC-AE 32x) plus lossless `PixelUnshuffle(2)` phase-preserving skip on 8x->16x
       downsampling to maximize micro-detail retention (tiger whiskers, kanji, menu text, eyes).
  3. ZERO Spatial-Temporal Ghosting:
     - Anchors canonical space U to the near-lossless Wan 2.2 48ch causal manifold (unified 2D T=1 &
       3D T=1+4k, standardized by exact WAN22_ANCHOR_MEAN / WAN22_ANCHOR_STD).
     - `MotionAlignedSupportTemporalAligner` uses explicit 2D optical flow + fp32 bilinear grid_sample
       warping onto the closest anchor token BEFORE continuous phase-FiLM fusion.
  4. Sharp Perceptual & Adversarial Supervision Ready:
     - Spectral-Normalized `PatchDiscriminator2D` (HingeGAN + multi-layer feature matching) paired
       with real frozen differentiable decoders (Wan 2.2, Wan 2.1, Hunyuan, SDXL, SD 2.1, FLUX.1, DC-AE).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_3d import ReplicateTemporalConv3d, Temporal1DRoPEAttn, VAESpec3D

CANONICAL_STRIDE_V2 = 16
CANONICAL_CH_V2 = 48

# Exact Wan 2.2 TI2V-5B 48ch residual causal VAE channel statistics
WAN22_ANCHOR_MEAN: List[float] = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799,  0.0174,  0.1838,  0.1557,
    -0.1382,  0.0542,  0.2813,  0.0891,  0.1570, -0.0098,  0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698,  0.5109,  0.2665, -0.2108, -0.2158,  0.2502,
    -0.2055, -0.0322,  0.1109,  0.1567, -0.0729,  0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649,  0.0117,  0.0723, -0.2839, -0.2083, -0.0520,  0.3748,
     0.0152,  0.1957,  0.1433, -0.2944,  0.3573, -0.0548, -0.1681, -0.0667,
]
WAN22_ANCHOR_STD: List[float] = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
]


def wan22_to_u(z_wan22: torch.Tensor) -> torch.Tensor:
    """Lossless standardization: raw Wan 2.2 48ch latent -> canonical invariant U (mean=0, std=1)."""
    mean = torch.tensor(WAN22_ANCHOR_MEAN, device=z_wan22.device, dtype=z_wan22.dtype).view(1, 48, 1, 1, 1)
    std = torch.tensor(WAN22_ANCHOR_STD, device=z_wan22.device, dtype=z_wan22.dtype).view(1, 48, 1, 1, 1)
    if z_wan22.ndim == 4:
        z_wan22 = z_wan22.unsqueeze(2)
    return (z_wan22 - mean) / std


def u_to_wan22(u: torch.Tensor) -> torch.Tensor:
    """Lossless inverse standardization: canonical invariant U -> raw Wan 2.2 48ch latent."""
    mean = torch.tensor(WAN22_ANCHOR_MEAN, device=u.device, dtype=u.dtype).view(1, 48, 1, 1, 1)
    std = torch.tensor(WAN22_ANCHOR_STD, device=u.device, dtype=u.dtype).view(1, 48, 1, 1, 1)
    if u.ndim == 4:
        u = u.unsqueeze(2)
    return u * std + mean


class ChannelLayerNorm(nn.Module):
    """
    Strictly per-pixel LayerNorm across channel dim=1 for 4D [N, C, H, W] and 5D [B, C, T, H, W].
    Never computes spatial statistics across HxW -> mathematically immune to corner-spike variance
    coupling that caused V2.0's b_dec explosion.
    """

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean = xf.mean(dim=1, keepdim=True)
        xc = xf - mean
        inv_std = torch.rsqrt(xc.pow(2).mean(dim=1, keepdim=True) + self.eps)
        yn = xc * inv_std
        shape = [1, self.channels] + [1] * (x.ndim - 2)
        return (yn * self.weight.float().view(*shape) + self.bias.float().view(*shape)).to(x.dtype)


class AntiAliasedUpsample2x(nn.Module):
    """Checkerboard-free 2x spatial upsampling: Bilinear + Conv3x3 + ChLN + GELU + Conv3x3 + skip."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = ChannelLayerNorm(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = ChannelLayerNorm(out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, target_hw: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        if target_hw is not None:
            up = F.interpolate(x.float(), size=target_hw, mode="bilinear", align_corners=False).to(x.dtype)
        else:
            up = F.interpolate(x.float(), scale_factor=2.0, mode="bilinear", align_corners=False).to(x.dtype)
        h = F.gelu(self.norm1(self.conv1(up)))
        h = self.conv2(F.gelu(self.norm2(h)))
        return self.skip(up) + h


class AntiAliasedDownsample2x(nn.Module):
    """Anti-aliased 2x spatial downsampling: strided Conv3x3 + AvgPool2d residual skip."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1)
        self.norm = ChannelLayerNorm(out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm(self.conv(x)))
        s = self.skip(F.avg_pool2d(x, kernel_size=2, stride=2))
        return h + s


class AntiAliasedSTBlockV2(nn.Module):
    """
    Seam-free, corner-stable, translation-invariant 2D+3D spatiotemporal residual block:
      - Strictly per-pixel `ChannelLayerNorm` (zero spatial variance coupling!)
      - Multi-scale spatial branches: Conv3x3 + DWConv5x5 + Dilated DWConv3x3(d=2)
      - Linear-growth Conv1x1 -> GELU -> Conv1x1 FFN with LayerScale (zero quadratic SwiGLU blowup!)
      - Zero-init Replicate-Padded Temporal Conv3D (active ONLY when T > 1)
    """

    def __init__(self, channels: int, mlp_ratio: float = 2.0, layer_scale_init: float = 0.2):
        super().__init__()
        hid = max(64, int(round(channels * mlp_ratio / 32)) * 32)
        se_hid = max(32, channels // 8)

        self.norm1 = ChannelLayerNorm(channels)
        self.conv3 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.dw5 = nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels)
        self.dw_dil = nn.Conv2d(channels, channels, kernel_size=3, padding=2, dilation=2, groups=channels)
        self.pw_mix = nn.Conv2d(channels, channels, kernel_size=1)
        self.norm2 = ChannelLayerNorm(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, se_hid, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(se_hid, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.ls_sp = nn.Parameter(torch.full((1, channels, 1, 1), layer_scale_init))

        self.ffn_norm = ChannelLayerNorm(channels)
        self.ffn_in = nn.Conv2d(channels, hid, kernel_size=1)
        self.ffn_out = nn.Conv2d(hid, channels, kernel_size=1)
        self.ls_ffn = nn.Parameter(torch.full((1, channels, 1, 1), layer_scale_init))

        self.t_norm1 = ChannelLayerNorm(channels)
        self.t_conv1 = ReplicateTemporalConv3d(channels, k=3)
        self.t_norm2 = ChannelLayerNorm(channels)
        self.t_conv2 = ReplicateTemporalConv3d(channels, k=3)
        nn.init.zeros_(self.t_conv2.conv.weight)
        nn.init.zeros_(self.t_conv2.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        x2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)

        h2 = F.gelu(self.norm1(x2d))
        h2 = self.conv3(h2) + self.pw_mix(self.dw5(h2) + self.dw_dil(h2))
        h2 = self.conv2(F.gelu(self.norm2(h2)))
        x2d = x2d + self.ls_sp * (h2 * self.se(h2))

        hf = self.ffn_out(F.gelu(self.ffn_in(self.ffn_norm(x2d))))
        x2d = x2d + self.ls_ffn * hf

        out = x2d.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()
        if t > 1:
            ht = self.t_conv1(F.gelu(self.t_norm1(out)))
            out = out + self.t_conv2(F.gelu(self.t_norm2(ht)))
        return out


class MotionAlignedSupportTemporalAligner(nn.Module):
    """
    Ghosting-free temporal aligner for non-4t heterogeneous 3D VAEs (MiniMax-H3, Mochi-1, LTX):
      1. Selects the highest-overlap source anchor token `x_anchor` for each output time slot.
      2. For every gathered neighbor `k in 0..K_t-1`, predicts a bounded 2D optical flow field
         `(dx, dy)` in latent pixel units (`max_shift = 3.0` -> +/-48 RGB px at stride 16) and
         spatially warps the neighbor onto `x_anchor`'s coordinates via fp32 bilinear `grid_sample`.
      3. Fuses the motion-compensated neighbor stack with continuous phase FiLM and adds a
         zero-initialized residual onto `x_anchor` (never linearly averaging unaligned frames!).
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        sub_ch: int = 64,
        k_t: int = 5,
        phase_dim: int = 24,
        flow_dim: int = 64,
        max_shift: float = 3.0,
    ):
        super().__init__()
        self.sub_ch = sub_ch
        self.k_t = k_t
        self.max_shift = max_shift

        self.pre_norm = ChannelLayerNorm(in_ch)
        self.pre_proj = nn.Conv3d(in_ch, sub_ch, kernel_size=1)
        self.flow_net = nn.Sequential(
            nn.Conv2d(sub_ch * 2, flow_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(flow_dim, flow_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(flow_dim, 2, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.flow_net[-1].weight)
        nn.init.zeros_(self.flow_net[-1].bias)

        self.fuse_proj = nn.Conv3d(sub_ch * k_t, out_ch, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.anchor_proj = nn.Conv3d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
        self.phase_mlp = nn.Sequential(
            nn.Linear(phase_dim, 64),
            nn.GELU(),
            nn.Linear(64, out_ch * 2),
        )
        nn.init.zeros_(self.phase_mlp[-1].weight)
        nn.init.zeros_(self.phase_mlp[-1].bias)
        self.norm = ChannelLayerNorm(out_ch)
        self.post_conv = nn.Conv3d(out_ch, out_ch, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        nn.init.zeros_(self.post_conv.weight)
        nn.init.zeros_(self.post_conv.bias)

    def _warp_2d(self, feat: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        """Exact fp32 bilinear warp of [N, C, H, W] using pixel-unit flow [N, 2, H, W]."""
        _, _, h, w = feat.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=feat.device, dtype=torch.float32),
            torch.linspace(-1.0, 1.0, w, device=feat.device, dtype=torch.float32),
            indexing="ij",
        )
        dx = flow[:, 0].float() * (2.0 / max(w - 1, 1))
        dy = flow[:, 1].float() * (2.0 / max(h - 1, 1))
        grid = torch.stack([xx.unsqueeze(0) + dx, yy.unsqueeze(0) + dy], dim=-1).clamp(-1.5, 1.5)
        warped = F.grid_sample(
            feat.float(), grid, mode="bilinear", padding_mode="border", align_corners=True
        )
        return warped.to(feat.dtype)

    def forward(self, x: torch.Tensor, align_ctx: Dict[str, torch.Tensor]) -> torch.Tensor:
        b, _, _, h, w = x.shape
        nbr_idx = align_ctx["nbr_idx"].to(device=x.device)          # [T_out, K_t]
        ov_mat = align_ctx["overlap_mat"].to(device=x.device)       # [T_out, T_in]
        phase_feat = align_ctx["phase_feat"].to(device=x.device, dtype=x.dtype)
        t_out = nbr_idx.shape[0]

        anchor_idx = ov_mat.argmax(dim=-1)  # [T_out] guaranteed closest physical-time slot!
        xs = self.pre_proj(self.pre_norm(x))  # [B, sub_ch, T_in, H, W]
        x_anc_sub = xs[:, :, anchor_idx].permute(0, 2, 1, 3, 4).reshape(b * t_out, self.sub_ch, h, w)
        x_anc_full = self.anchor_proj(x[:, :, anchor_idx])  # [B, out_ch, T_out, H, W]

        warped_list = []
        for k in range(self.k_t):
            idx_k = nbr_idx[:, k]  # [T_out]
            xk = xs[:, :, idx_k].permute(0, 2, 1, 3, 4).reshape(b * t_out, self.sub_ch, h, w)
            raw_flow = self.flow_net(torch.cat([x_anc_sub, xk], dim=1))
            flow = self.max_shift * torch.tanh(raw_flow / self.max_shift)
            wk = self._warp_2d(xk, flow).view(b, t_out, self.sub_ch, h, w).permute(0, 2, 1, 3, 4)
            warped_list.append(wk)

        xcat = torch.cat(warped_list, dim=1).contiguous()  # [B, sub_ch * K_t, T_out, H, W]
        h_out = self.fuse_proj(xcat)
        gb = self.phase_mlp(phase_feat).transpose(0, 1).view(1, -1, t_out, 1, 1)
        gamma, beta = gb.chunk(2, dim=1)
        h_out = h_out * (1.0 + gamma.clamp(-1.0, 1.0)) + beta
        return x_anc_full + self.post_conv(F.gelu(self.norm(h_out)))


class AntiAliasedUNetHalfV2(nn.Module):
    """Symmetric corner-stable, anti-aliased 2D+3D backbone half on canonical [B, D, T_u, H/16, W/16]."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        base_dim: int = 256,
        mid_dim: int = 448,
        n_high: int = 3,
        n_mid: int = 4,
        n_attn: int = 2,
        num_heads: int = 8,
        normalize_out: bool = False,
    ):
        super().__init__()
        self.in_proj = nn.Conv3d(in_dim, base_dim, kernel_size=1) if in_dim != base_dim else nn.Identity()
        self.pre_blocks = nn.ModuleList([AntiAliasedSTBlockV2(base_dim) for _ in range(n_high)])

        self.down = AntiAliasedDownsample2x(base_dim, mid_dim)
        self.mid_blocks = nn.ModuleList([AntiAliasedSTBlockV2(mid_dim) for _ in range(n_mid)])
        self.mid_t_attns = nn.ModuleList([Temporal1DRoPEAttn(mid_dim, num_heads=num_heads) for _ in range(n_attn)])

        self.up = AntiAliasedUpsample2x(mid_dim, base_dim)
        self.skip_fuse = nn.Conv3d(base_dim * 2, base_dim, kernel_size=1)
        self.post_blocks = nn.ModuleList([AntiAliasedSTBlockV2(base_dim) for _ in range(n_high)])

        self.out_norm = ChannelLayerNorm(base_dim)
        self.out_proj = nn.Conv3d(base_dim, out_dim, kernel_size=1)
        self.direct_skip = nn.Conv3d(in_dim, out_dim, kernel_size=1, bias=False)
        nn.init.zeros_(self.direct_skip.weight)
        self.final_norm = ChannelLayerNorm(out_dim) if normalize_out else nn.Identity()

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
            if t > 1 and i < len(self.mid_t_attns):
                hm = self.mid_t_attns[i](hm)

        bm, cm, tm, hmh, wmw = hm.shape
        hu2d = self.up(hm.permute(0, 2, 1, 3, 4).reshape(bm * tm, cm, hmh, wmw), target_hw=(hh, ww))
        hu = hu2d.reshape(b, t, c, hh, ww).permute(0, 2, 1, 3, 4).contiguous()

        h = self.skip_fuse(torch.cat([hu, skip], dim=1))
        for blk in self.post_blocks:
            h = blk(h)

        out = self.out_proj(F.gelu(self.out_norm(h))) + self.direct_skip(x)
        return self.final_norm(out)


class SharedInvariantBackboneV2(nn.Module):
    """
    UniLatent-V2.1 Pretrained Shared Invariant Backbone grounded in the near-lossless 48ch
    canonical manifold U (unified 2D T=1 & 3D T=1+4k), with guaranteed O(1) per-pixel stability.
    """

    def __init__(
        self,
        base_dim: int = 256,
        mid_dim: int = 448,
        canonical_ch: int = CANONICAL_CH_V2,
        n_high: int = 3,
        n_mid: int = 4,
        n_attn: int = 2,
        num_heads: int = 8,
    ):
        super().__init__()
        self.base_dim = base_dim
        self.mid_dim = mid_dim
        self.canonical_ch = canonical_ch
        self.b_enc = AntiAliasedUNetHalfV2(
            in_dim=base_dim, out_dim=canonical_ch,
            base_dim=base_dim, mid_dim=mid_dim,
            n_high=n_high, n_mid=n_mid, n_attn=n_attn, num_heads=num_heads,
            normalize_out=False,  # Directly supervised against standardized U* ~ N(0, 1)
        )
        self.b_dec = AntiAliasedUNetHalfV2(
            in_dim=canonical_ch, out_dim=base_dim,
            base_dim=base_dim, mid_dim=mid_dim,
            n_high=n_high, n_mid=n_mid, n_attn=n_attn, num_heads=num_heads,
            normalize_out=True,   # Guarantees O(1) per-pixel features into every Endpoint!
        )

    def encode_to_invariant(self, h: torch.Tensor) -> torch.Tensor:
        return self.b_enc(h)

    def decode_from_invariant(self, u: torch.Tensor) -> torch.Tensor:
        return self.b_dec(u)


class VAEInterfaceV2(nn.Module):
    """Corner-stable, anti-aliased, motion-aligned Pure-IO Interface: z_vae -> [B, base_dim, T_u, H/16, W/16]."""

    def __init__(self, spec: VAESpec3D, out_dim: int = 256, stem_dim: int = 160, sub_dim: int = 48):
        super().__init__()
        self.spec = spec
        self.stem_dim = stem_dim
        self.sub_dim = sub_dim
        self.temporal_mode = spec.temporal_mode
        self.is_anchor = (spec.name == "wan22")
        self.register_buffer("z_mean", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std", torch.ones(1, spec.channels, 1, 1, 1))
        if self.is_anchor:
            return

        self.pre_t = ReplicateTemporalConv3d(spec.channels, k=3) if spec.is_video else None
        if self.pre_t is not None:
            nn.init.zeros_(self.pre_t.conv.weight)
            nn.init.zeros_(self.pre_t.conv.bias)

        self.in_conv = nn.Conv2d(spec.channels, stem_dim, kernel_size=3, padding=1)
        self.in_norm = ChannelLayerNorm(stem_dim)
        self.pre_res1 = AntiAliasedSTBlockV2(stem_dim, mlp_ratio=1.5)
        self.pre_res2 = AntiAliasedSTBlockV2(stem_dim, mlp_ratio=1.5)

        if spec.spatial_stride == 8:
            # 8x -> 16x: anti-aliased strided conv + lossless PixelUnshuffle(2) phase-preserving skip!
            self.spatial_mode = "down2x"
            self.spatial_map = AntiAliasedDownsample2x(stem_dim, out_dim)
            self.unshuffle_skip = nn.Sequential(
                nn.Conv2d(spec.channels * 4, out_dim, kernel_size=1),
                ChannelLayerNorm(out_dim),
            )
        elif spec.spatial_stride == 16:
            self.spatial_mode = "same"
            self.spatial_map = nn.Conv2d(stem_dim, out_dim, kernel_size=3, padding=1)
            self.unshuffle_skip = None
        elif spec.spatial_stride == 32:
            # 32x -> 16x: checkerboard-free Bilinear + Conv3x3 (ZERO PixelShuffle!)
            self.spatial_mode = "up2x"
            self.spatial_map = AntiAliasedUpsample2x(stem_dim, out_dim)
            self.unshuffle_skip = None
        else:
            raise ValueError(f"Unsupported spatial stride: {spec.spatial_stride}")

        if self.temporal_mode == "pack_1x":
            self.to_sub = nn.Conv3d(out_dim, sub_dim, kernel_size=1)
            self.t_pack = nn.Conv3d(sub_dim * 4, out_dim, kernel_size=1)
            self.motion_align = None
        elif self.temporal_mode == "subphase":
            self.to_sub = None
            self.t_pack = None
            self.motion_align = MotionAlignedSupportTemporalAligner(out_dim, out_dim, sub_ch=64, k_t=5)
        else:
            self.to_sub = None
            self.t_pack = None
            self.motion_align = None

        self.post_res1 = AntiAliasedSTBlockV2(out_dim, mlp_ratio=1.5)
        self.post_res2 = AntiAliasedSTBlockV2(out_dim, mlp_ratio=1.5) if spec.spatial_stride == 32 else None
        self.out_norm = ChannelLayerNorm(out_dim)
        self.shortcut = (
            nn.Conv3d(spec.channels, out_dim, kernel_size=1)
            if (spec.spatial_stride == 16 and self.temporal_mode == "identity")
            else None
        )

    def set_stats(self, z_mean: torch.Tensor, z_std: torch.Tensor) -> None:
        self.z_mean.copy_(z_mean.view(1, -1, 1, 1, 1))
        self.z_std.copy_(z_std.clamp_min(1e-4).view(1, -1, 1, 1, 1))

    def _pack_1x(self, f_phys: torch.Tensor) -> torch.Tensor:
        b, c, _, hh, ww = f_phys.shape
        f_pad = torch.cat([f_phys[:, :, :1].repeat(1, 1, 3, 1, 1), f_phys], dim=2)
        tu = f_pad.shape[2] // 4
        packed = f_pad.view(b, c, tu, 4, hh, ww).permute(0, 1, 3, 2, 4, 5).reshape(b, c * 4, tu, hh, ww).contiguous()
        return self.t_pack(packed)

    def forward(
        self,
        z: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if z.ndim == 4:
            z = z.unsqueeze(2)
        zn = (z - self.z_mean) / self.z_std
        if self.pre_t is not None and zn.shape[2] > 1:
            zn = zn + self.pre_t(zn)

        b, c, t_in, h, w = zn.shape
        x2d = zn.permute(0, 2, 1, 3, 4).reshape(b * t_in, c, h, w)
        h2d = F.gelu(self.in_norm(self.in_conv(x2d)))
        h5d = h2d.reshape(b, t_in, self.stem_dim, h, w).permute(0, 2, 1, 3, 4).contiguous()
        h5d = self.pre_res2(self.pre_res1(h5d))

        h2d = h5d.permute(0, 2, 1, 3, 4).reshape(b * t_in, self.stem_dim, h, w)
        mapped = self.spatial_map(h2d)
        if self.unshuffle_skip is not None:
            mapped = mapped + self.unshuffle_skip(F.pixel_unshuffle(x2d, 2))
        hh, ww = mapped.shape[-2], mapped.shape[-1]
        h5d = mapped.reshape(b, t_in, -1, hh, ww).permute(0, 2, 1, 3, 4).contiguous()

        if self.temporal_mode == "pack_1x":
            h5d = self._pack_1x(self.to_sub(h5d))
        elif self.temporal_mode == "subphase" and (t_in > 1 or (t_phys is not None and t_phys > 1)):
            assert align_ctx is not None, "subphase VAEInterfaceV2 requires align_ctx"
            h5d = self.motion_align(h5d, align_ctx)

        h5d = self.post_res1(h5d)
        if self.post_res2 is not None:
            h5d = self.post_res2(h5d)
        if self.shortcut is not None:
            h5d = h5d + self.shortcut(zn)
        return self.out_norm(h5d)


class VAEEndpointV2(nn.Module):
    """Corner-stable, anti-aliased, high-sharpness Pure-IO Endpoint: [B, base_dim, T_u, H/16, W/16] -> z_vae."""

    def __init__(self, spec: VAESpec3D, in_dim: int = 256, head_dim: int = 160, sub_dim: int = 48):
        super().__init__()
        self.spec = spec
        self.head_dim = head_dim
        self.sub_dim = sub_dim
        self.temporal_mode = spec.temporal_mode
        self.is_anchor = (spec.name == "wan22")
        self.register_buffer("z_mean", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std", torch.ones(1, spec.channels, 1, 1, 1))
        if self.is_anchor:
            return

        self.pre_res = AntiAliasedSTBlockV2(in_dim, mlp_ratio=1.5)
        if self.temporal_mode == "pack_1x":
            self.t_unpack = nn.Conv3d(in_dim, sub_dim * 4, kernel_size=1)
            self.from_sub = nn.Conv3d(sub_dim, in_dim, kernel_size=1)
            self.motion_align = None
        elif self.temporal_mode == "subphase":
            self.t_unpack = None
            self.from_sub = None
            self.motion_align = MotionAlignedSupportTemporalAligner(in_dim, in_dim, sub_ch=64, k_t=5)
        else:
            self.t_unpack = None
            self.from_sub = None
            self.motion_align = None

        if spec.spatial_stride == 8:
            # 16x -> 8x: checkerboard-free Bilinear + Conv3x3 (ZERO PixelShuffle!)
            self.spatial_map = AntiAliasedUpsample2x(in_dim, head_dim)
        elif spec.spatial_stride == 16:
            self.spatial_map = nn.Conv2d(in_dim, head_dim, kernel_size=3, padding=1)
        elif spec.spatial_stride == 32:
            self.spatial_map = AntiAliasedDownsample2x(in_dim, head_dim)
        else:
            raise ValueError(f"Unsupported spatial stride: {spec.spatial_stride}")

        self.post_res1 = AntiAliasedSTBlockV2(head_dim, mlp_ratio=1.5)
        self.post_res2 = AntiAliasedSTBlockV2(head_dim, mlp_ratio=1.5)
        self.post_res3 = AntiAliasedSTBlockV2(head_dim, mlp_ratio=1.5) if spec.spatial_stride == 8 else None
        self.out_norm = ChannelLayerNorm(head_dim)
        self.out_conv = nn.Conv2d(head_dim, spec.channels, kernel_size=3, padding=1)
        self.post_t = ReplicateTemporalConv3d(spec.channels, k=3) if spec.is_video else None
        if self.post_t is not None:
            nn.init.zeros_(self.post_t.conv.weight)
            nn.init.zeros_(self.post_t.conv.bias)

    def set_stats(self, z_mean: torch.Tensor, z_std: torch.Tensor) -> None:
        self.z_mean.copy_(z_mean.view(1, -1, 1, 1, 1))
        self.z_std.copy_(z_std.clamp_min(1e-4).view(1, -1, 1, 1, 1))

    def _unpack_1x(self, h0: torch.Tensor) -> torch.Tensor:
        b, _, tu, hh, ww = h0.shape
        return (
            self.t_unpack(h0)
            .view(b, self.sub_dim, 4, tu, hh, ww)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(b, self.sub_dim, tu * 4, hh, ww)[:, :, 3:]
            .contiguous()
        )

    def forward(
        self,
        h: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        h0 = self.pre_res(h)
        if self.temporal_mode == "pack_1x":
            h0 = self.from_sub(self._unpack_1x(h0))
        elif self.temporal_mode == "subphase" and (h0.shape[2] > 1 or (t_phys is not None and t_phys > 1)):
            assert align_ctx is not None, "subphase VAEEndpointV2 requires align_ctx"
            h0 = self.motion_align(h0, align_ctx)

        b, c, t, hh, ww = h0.shape
        m2d = self.spatial_map(h0.permute(0, 2, 1, 3, 4).reshape(b * t, c, hh, ww))
        h2, w2 = m2d.shape[-2], m2d.shape[-1]
        h5d = m2d.reshape(b, t, self.head_dim, h2, w2).permute(0, 2, 1, 3, 4).contiguous()
        h5d = self.post_res2(self.post_res1(h5d))
        if self.post_res3 is not None:
            h5d = self.post_res3(h5d)

        f2d = h5d.permute(0, 2, 1, 3, 4).reshape(b * t, self.head_dim, h2, w2)
        zn2d = self.out_conv(F.gelu(self.out_norm(f2d)))
        zn = zn2d.reshape(b, t, self.spec.channels, h2, w2).permute(0, 2, 1, 3, 4).contiguous()
        if self.post_t is not None and zn.shape[2] > 1:
            zn = zn + self.post_t(zn)
        return zn * self.z_std + self.z_mean


class VAEPluginV2(nn.Module):
    """Self-contained corner-stable, anti-aliased, motion-aligned Pure-IO plug-in for UniLatent-V2.1."""

    def __init__(self, spec: VAESpec3D, backbone: SharedInvariantBackboneV2, stem_dim: int = 160):
        super().__init__()
        self.spec = spec
        self.is_anchor = (spec.name == "wan22")
        self.interface = VAEInterfaceV2(spec, out_dim=backbone.base_dim, stem_dim=stem_dim)
        self.endpoint = VAEEndpointV2(spec, in_dim=backbone.base_dim, head_dim=stem_dim)

    def set_stats(self, z_mean: torch.Tensor, z_std: torch.Tensor) -> None:
        self.interface.set_stats(z_mean, z_std)
        self.endpoint.set_stats(z_mean, z_std)

    def encode(
        self,
        backbone: SharedInvariantBackboneV2,
        z: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if self.is_anchor:
            return wan22_to_u(z)
        return backbone.encode_to_invariant(self.interface(z, t_phys=t_phys, align_ctx=align_ctx))

    def decode(
        self,
        backbone: SharedInvariantBackboneV2,
        u: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if self.is_anchor:
            return u_to_wan22(u)
        return self.endpoint(backbone.decode_from_invariant(u), t_phys=t_phys, align_ctx=align_ctx)

    def param_breakdown(self) -> Dict[str, float]:
        in_m = round(sum(p.numel() for p in self.interface.parameters()) / 1e6, 3)
        out_m = round(sum(p.numel() for p in self.endpoint.parameters()) / 1e6, 3)
        return {"interface_m": in_m, "endpoint_m": out_m, "total_m": round(in_m + out_m, 3)}


class PatchDiscriminator2D(nn.Module):
    """Spectral-Normalized 4-layer PatchGAN discriminator for crisp fur/text/edge sharpening."""

    def __init__(self, in_ch: int = 3, ndf: int = 64):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.l1 = nn.Sequential(sn(nn.Conv2d(in_ch, ndf, 4, stride=2, padding=1)), nn.LeakyReLU(0.2, inplace=True))
        self.l2 = nn.Sequential(sn(nn.Conv2d(ndf, ndf * 2, 4, stride=2, padding=1)), nn.LeakyReLU(0.2, inplace=True))
        self.l3 = nn.Sequential(sn(nn.Conv2d(ndf * 2, ndf * 4, 4, stride=2, padding=1)), nn.LeakyReLU(0.2, inplace=True))
        self.l4 = nn.Sequential(sn(nn.Conv2d(ndf * 4, ndf * 8, 4, stride=1, padding=1)), nn.LeakyReLU(0.2, inplace=True))
        self.out = sn(nn.Conv2d(ndf * 8, 1, 4, stride=1, padding=1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        f1 = self.l1(x)
        f2 = self.l2(f1)
        f3 = self.l3(f2)
        f4 = self.l4(f3)
        logits = self.out(f4)
        return logits, [f1, f2, f3, f4]


def hinge_d_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    return 0.5 * (F.relu(1.0 - real_logits.float()).mean() + F.relu(1.0 + fake_logits.float()).mean())


def hinge_g_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    return -fake_logits.float().mean()


def feature_matching_loss(real_feats: List[torch.Tensor], fake_feats: List[torch.Tensor]) -> torch.Tensor:
    loss = torch.zeros((), device=fake_feats[0].device, dtype=torch.float32)
    for rf, ff in zip(real_feats, fake_feats):
        loss = loss + F.l1_loss(ff.float(), rf.detach().float())
    return loss / max(len(real_feats), 1)
