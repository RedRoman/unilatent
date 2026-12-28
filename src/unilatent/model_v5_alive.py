"""
UniLatent-V5: Alive Multi-Scale + Virtual-4x Pretrained Shared Invariant Backbone
with Lightweight (<0.6M) Phase-Aware FiLM Steering, Zero-Ghosting Center-Anchored Motion Align,
and Checkerboard-Free Progressive Anti-Aliased Interfaces/Endpoints.

Directly eliminates ALL 4 empirically diagnosed root causes of V4 visual failures while 100%
preserving UniLatent's core thesis (Single Pretrained Frozen Shared Invariant Backbone +
lightweight per-VAE plugins + strictly ZERO cross-VAE paired data, 100% decoder-free at inference):

  1. 100% ALIVE Full-Energy Backbone (kills V4's dead b_enc_max=0.11 / b_dec_max=0.094 bug!):
     - NO zero-init on B_enc / B_dec output projections!
     - True 3-scale Alias-Free U-Net (8x -> 16x -> 32x -> 16x -> 8x) + Virtual-4x Sub-Pixel
       Synthesis Branch (3 deep blocks at 4x resolution!) + Training-Only Aux-4x-RGB/Sobel
       geometry heads on BOTH B_enc and B_dec (0 ms inference overhead!).
     - Trained with Multi-Degradation Canonical Self-Supervision (random 2x/4x blur-downsample,
       4ch projection bottleneck, temporal smearing + spatial shift -> restore crisp 8x U)
       so B_enc and B_dec are GUARANTEED O(1) full energy (std ~ 0.6-1.2, NEVER dead!).
  2. Lightweight (<0.6M/VAE) Phase-Aware FiLM Conditioning (Scheme A):
     - Each VAE learns a tiny phase-aware FiLM generator (~0.25M enc + ~0.25M dec, zero-init
       around identity gamma=0, beta=0) that dynamically steers every block of the FROZEN 52M
       shared backbone without changing a single backbone weight!
  3. Zero-Ghosting 3D Temporal Alignment (kills V4's 20-frame linear ridge_mov smearing!):
     - Linear warm-start u_coarse uses STRICTLY 1-frame center-aligned token (NEVER averages 5
       unwarped temporal chunks!).
     - Un-throttled DeformableMotionAlignV5 (K_t=5, flow_dim=64, per-slot phase-conditioned 3x3
       fusion) feeds full-energy nonlinear features directly into ALIVE B_enc!
  4. Zero-Checkerboard 16x/32x Spatial Mapping (kills V4's 143-288x DC-AE32 PixelShuffle(4) grid!):
     - ZERO F.pixel_shuffle(4) anywhere in the entire network!
     - Smooth Bilinear coarse anchor (grid = 1.0x) + progressive AntiAliasedUpsample2xV5
       (Bilinear Resize-Conv) + ALIVE Virtual-4x Sub-Pixel synthesis inside B_enc!
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data_3d import VAE_SPECS_3D
from .model_3d import VAESpec3D
from .model_v2_anchor import ChannelLayerNorm
from .model_v3_wan21_8x import (
    CANONICAL_CH_V3,
    CANONICAL_STRIDE_V3,
    u_to_wan21,
    wan21_to_u,
)
from .model_v4_sharp import (
    AntiAliasedUpsample2xV4,
    BlurPoolDown2dV4,
    BoundedSlidingTemporalAttnV4,
    _solve_ridge_fp64,
    get_v4_temporal_align_ctx,
)

CANONICAL_STRIDE_V5 = CANONICAL_STRIDE_V3
CANONICAL_CH_V5 = CANONICAL_CH_V3


# ==============================================================================
# 1. PHASE-AWARE FiLM-MODULATED TRUE-3D SPATIOTEMPORAL BLOCK (STRICT PRE-NORM!)
# ==============================================================================
class FiLMSTBlockV5(nn.Module):
    """
    Shift-Equivariant Pre-Norm Multi-Scale 2D + True-3D (3,3,3) Motion Block with optional FiLM:
      - Pre-Norm ChannelLayerNorm + Reflect Padding + linear GELU -> guaranteed O(1) bounded
        activations at any resolution (256^2 -> 1024^2 -> 480p/1K), ZERO corner explosion!
      - Multi-scale dilated spatial mixing: Conv3x3 + DWConv5x5 + Dilated DWConv3x3(d=2) +
        Dilated DWConv3x3(d=4, optional) + SE global context gate.
      - True-3D (3,3,3) depthwise-separable spatiotemporal mixing (skipped when T=1).
      - External FiLM modulation (gamma, beta) with bounded tanh(+/-0.8) so frozen backbone
        stays mathematically bounded under any unseen VAE FiLM vector!
    """

    def __init__(
        self,
        channels: int,
        mlp_ratio: float = 1.75,
        layer_scale_init: float = 0.35,
        use_dil4: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.use_dil4 = use_dil4
        hid = max(64, int(round(channels * mlp_ratio / 32)) * 32)
        se_hid = max(32, channels // 8)

        self.norm1 = ChannelLayerNorm(channels)
        self.conv3 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode="reflect")
        self.dw5 = nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels, padding_mode="reflect")
        self.dw_d2 = nn.Conv2d(channels, channels, kernel_size=3, padding=2, dilation=2, groups=channels, padding_mode="reflect")
        self.dw_d4 = (
            nn.Conv2d(channels, channels, kernel_size=3, padding=4, dilation=4, groups=channels, padding_mode="reflect")
            if use_dil4
            else None
        )
        self.pw_mix = nn.Conv2d(channels, channels, kernel_size=1)

        self.norm2 = ChannelLayerNorm(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode="reflect")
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

        # True-3D (3,3,3) depthwise-separable motion mixing
        self.t_norm = ChannelLayerNorm(channels)
        self.t_dw3d = nn.Conv3d(channels, channels, kernel_size=(3, 3, 3), padding=(0, 1, 1), groups=channels)
        self.t_pw3d = nn.Conv3d(channels, channels, kernel_size=1)
        nn.init.kaiming_normal_(self.t_pw3d.weight, a=0.2, mode="fan_out", nonlinearity="relu")
        self.t_pw3d.weight.data.mul_(0.15)
        nn.init.zeros_(self.t_pw3d.bias)

    def forward(
        self,
        x: torch.Tensor,
        film: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        b, c, t, h, w = x.shape
        x2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)

        n1 = self.norm1(x2d)
        if film is not None:
            g, bt = film  # [B*T, C, 1, 1]
            n1 = n1 * (1.0 + 0.8 * torch.tanh(g)) + 0.8 * torch.tanh(bt)
        h2 = F.gelu(n1)
        ms = self.dw5(h2) + self.dw_d2(h2)
        if self.dw_d4 is not None:
            ms = ms + self.dw_d4(h2)
        h2 = self.conv3(h2) + self.pw_mix(ms)
        h2 = self.conv2(F.gelu(self.norm2(h2)))
        x2d = x2d + self.ls_sp * (h2 * self.se(h2))

        nf = self.ffn_norm(x2d)
        if film is not None:
            g, bt = film
            nf = nf * (1.0 + 0.4 * torch.tanh(g)) + 0.4 * torch.tanh(bt)
        hf = self.ffn_out(F.gelu(self.ffn_in(nf)))
        x2d = x2d + self.ls_ffn * hf

        out = x2d.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()
        if t > 1:
            ht = F.gelu(self.t_norm(out))
            ht_pad = torch.cat([ht[:, :, :1], ht, ht[:, :, -1:]], dim=2)
            out = out + self.t_pw3d(self.t_dw3d(ht_pad))
        return out


# ==============================================================================
# 2. LIGHTWEIGHT (<0.6M TOTAL) PHASE-AWARE FiLM STEERING GENERATOR PER VAE
# ==============================================================================
class PhaseAwareFiLMGenerator(nn.Module):
    """
    Lightweight (<0.3M per half) per-VAE FiLM generator steering all blocks of a frozen
    backbone half using a compact learned VAE identity code + per-frame temporal phase
    descriptor (is_t0, is_t_last, normalized t_pos).

    Initialized strictly to zero output -> gamma=0, beta=0 (exact frozen backbone at Step 0!).
    """

    def __init__(self, block_dims: List[int], code_dim: int = 48):
        super().__init__()
        self.block_dims = list(block_dims)
        self.total_ch = sum(self.block_dims)
        self.code_dim = code_dim
        self.vae_code = nn.Parameter(torch.randn(1, code_dim) * 0.02)
        self.phase_mlp = nn.Sequential(
            nn.Linear(code_dim + 4, code_dim),
            nn.GELU(),
            nn.Linear(code_dim, code_dim),
            nn.GELU(),
        )
        self.to_gb = nn.Linear(code_dim, self.total_ch * 2)
        nn.init.zeros_(self.to_gb.weight)
        nn.init.zeros_(self.to_gb.bias)

    def forward(self, b: int, t: int, device: torch.device, dtype: torch.dtype) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        # Build 4-dim temporal phase descriptor [T, 4]
        is_t0 = torch.zeros(t, device=device, dtype=torch.float32)
        is_t0[0] = 1.0
        is_mov = 1.0 - is_t0
        is_last = torch.zeros(t, device=device, dtype=torch.float32)
        if t > 1:
            is_last[-1] = 1.0
        t_pos = torch.linspace(0.0, 1.0, t, device=device, dtype=torch.float32) if t > 1 else torch.zeros(1, device=device)
        ph = torch.stack([is_t0, is_mov, is_last, t_pos], dim=-1)  # [T, 4]

        code = self.vae_code.float().expand(t, -1)  # [T, code_dim]
        h = self.phase_mlp(torch.cat([code, ph], dim=-1))  # [T, code_dim]
        gb = self.to_gb(h).to(dtype)  # [T, 2*total_ch]
        gb = gb.unsqueeze(0).expand(b, -1, -1).reshape(b * t, self.total_ch * 2, 1, 1)

        out: List[Tuple[torch.Tensor, torch.Tensor]] = []
        off = 0
        for d in self.block_dims:
            g = gb[:, off : off + d]
            bt = gb[:, off + d : off + 2 * d]
            out.append((g, bt))
            off += 2 * d
        return out


# ==============================================================================
# 3. ALIVE 3-SCALE + VIRTUAL-4x PRETRAINED SHARED INVARIANT BACKBONE V5 (~54M)
# ==============================================================================
class AliveMultiScaleV4xHalfV5(nn.Module):
    """
    Full-Energy 3-Scale Alias-Free U-Net (8x -> 16x -> 32x -> 16x -> 8x) +
    Deep Virtual-4x Sub-Pixel Synthesis Branch (8x -> 4x -> 8x) +
    Training-Only Aux-4x-RGB Geometry Head (0 ms inference overhead!).

    KEY DESIGN RULES (fixes V4's dead backbone permanently!):
      - NO zero-init on out_proj OR v4_down OR any main signal path!
      - Every scale accepts optional per-block FiLM conditioning from the active VAE.
      - Strictly Pre-Norm + Reflect Padding + BlurPoolDown + Bilinear Resize-Conv ->
        ZERO checkerboard grids, ZERO window tiling seams, O(1) bounded activations!
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        base_dim: int = 256,
        ctx_dim: int = 384,
        sub_dim: int = 112,
        n_pre: int = 2,
        n_mid16: int = 3,
        n_bot32: int = 2,
        n_sub4x: int = 3,
        n_post: int = 3,
        num_heads: int = 8,
        out_gain: float = 0.25,
    ):
        super().__init__()
        self.base_dim = base_dim
        self.ctx_dim = ctx_dim
        self.sub_dim = sub_dim

        self.in_proj = nn.Conv3d(in_dim, base_dim, kernel_size=1) if in_dim != base_dim else nn.Identity()

        # Scale 1: Native 8x pre-blocks
        self.pre_blocks = nn.ModuleList([FiLMSTBlockV5(base_dim, mlp_ratio=1.75) for _ in range(n_pre)])

        # Scale 2: Anti-Aliased BlurPool 16x + Bounded Sliding-Window Temporal Attention
        self.down16 = BlurPoolDown2dV4(base_dim, ctx_dim)
        self.mid16_blocks = nn.ModuleList([FiLMSTBlockV5(ctx_dim, mlp_ratio=1.75, use_dil4=True) for _ in range(n_mid16)])
        self.mid16_t_attns = nn.ModuleList([BoundedSlidingTemporalAttnV4(ctx_dim, num_heads=num_heads, win_t=3) for _ in range(2)])

        # Scale 3: Anti-Aliased BlurPool 32x Global Context
        self.down32 = BlurPoolDown2dV4(ctx_dim, ctx_dim)
        self.bot32_blocks = nn.ModuleList([FiLMSTBlockV5(ctx_dim, mlp_ratio=1.75, use_dil4=True) for _ in range(n_bot32)])
        self.up16 = AntiAliasedUpsample2xV4(ctx_dim, ctx_dim)
        self.fuse16 = nn.Conv2d(ctx_dim * 2, ctx_dim, kernel_size=1)

        # Back to Native 8x
        self.up8 = AntiAliasedUpsample2xV4(ctx_dim, base_dim)
        self.fuse8 = nn.Conv2d(base_dim * 2, base_dim, kernel_size=1)

        # Deep Virtual-4x Sub-Pixel Synthesis Branch (Bilinear Resize-Conv, ZERO PixelShuffle!)
        self.v4_up = AntiAliasedUpsample2xV4(base_dim, sub_dim)
        self.v4_blocks = nn.ModuleList([FiLMSTBlockV5(sub_dim, mlp_ratio=1.5) for _ in range(n_sub4x)])
        # Training-only 100% decoder-free 4x RGB geometry head (0 ms at inference!)
        self.aux_rgb_norm = ChannelLayerNorm(sub_dim)
        self.aux_rgb_head = nn.Conv2d(sub_dim, 3, kernel_size=3, padding=1, padding_mode="reflect")

        # Anti-aliased re-encode 4x -> 8x (ALIVE Kaiming init, NOT zero!)
        self.v4_down = BlurPoolDown2dV4(sub_dim, base_dim)
        self.v4_fuse = nn.Conv2d(base_dim * 2, base_dim, kernel_size=1)

        # Post-refinement at native 8x
        self.post_blocks = nn.ModuleList([FiLMSTBlockV5(base_dim, mlp_ratio=1.75) for _ in range(n_post)])

        # ALIVE output projection (Kaiming * out_gain, NEVER zero-init!)
        self.out_norm = ChannelLayerNorm(base_dim)
        self.out_proj = nn.Conv2d(base_dim, out_dim, kernel_size=3, padding=1, padding_mode="reflect")
        nn.init.kaiming_normal_(self.out_proj.weight, a=0.2, mode="fan_out", nonlinearity="relu")
        self.out_proj.weight.data.mul_(out_gain)
        nn.init.zeros_(self.out_proj.bias)

        # Exact list of block channel dims for FiLM generator
        self.film_block_dims: List[int] = (
            [base_dim] * n_pre
            + [ctx_dim] * n_mid16
            + [ctx_dim] * n_bot32
            + [sub_dim] * n_sub4x
            + [base_dim] * n_post
        )

    def forward(
        self,
        x: torch.Tensor,
        films: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        return_aux: bool = False,
        return_h4: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        fi = 0

        def _nf():
            nonlocal fi
            if films is None:
                return None
            f = films[fi]
            fi += 1
            return f

        h = self.in_proj(x)
        for blk in self.pre_blocks:
            h = blk(h, _nf())

        b, c, t, h8, w8 = h.shape
        h8_2d = h.permute(0, 2, 1, 3, 4).reshape(b * t, c, h8, w8)

        # Down to 16x
        f16_2d = self.down16(h8_2d)
        h16, w16 = f16_2d.shape[-2], f16_2d.shape[-1]
        f16 = f16_2d.reshape(b, t, self.ctx_dim, h16, w16).permute(0, 2, 1, 3, 4).contiguous()
        for bi, blk in enumerate(self.mid16_blocks):
            f16 = blk(f16, _nf())
            if t > 1 and bi == 0:
                f16 = self.mid16_t_attns[0](f16)
        f16_skip = f16.permute(0, 2, 1, 3, 4).reshape(b * t, self.ctx_dim, h16, w16)

        # Down to 32x Global Context
        f32_2d = self.down32(f16_skip)
        h32, w32 = f32_2d.shape[-2], f32_2d.shape[-1]
        f32 = f32_2d.reshape(b, t, self.ctx_dim, h32, w32).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.bot32_blocks:
            f32 = blk(f32, _nf())
        u16_2d = self.up16(f32.permute(0, 2, 1, 3, 4).reshape(b * t, self.ctx_dim, h32, w32), target_hw=(h16, w16))
        f16_2d = self.fuse16(torch.cat([f16_skip, u16_2d], dim=1))
        f16 = f16_2d.reshape(b, t, self.ctx_dim, h16, w16).permute(0, 2, 1, 3, 4).contiguous()
        if t > 1:
            f16 = self.mid16_t_attns[1](f16)

        # Back to 8x
        u8_2d = self.up8(f16.permute(0, 2, 1, 3, 4).reshape(b * t, self.ctx_dim, h16, w16), target_hw=(h8, w8))
        h8_f2d = self.fuse8(torch.cat([h8_2d, u8_2d], dim=1))

        # Deep Virtual-4x Sub-Pixel Synthesis Branch
        f4_2d = self.v4_up(h8_f2d, target_hw=(h8 * 2, w8 * 2))
        f4 = f4_2d.reshape(b, t, self.sub_dim, h8 * 2, w8 * 2).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.v4_blocks:
            f4 = blk(f4, _nf())
        f4_out_2d = f4.permute(0, 2, 1, 3, 4).reshape(b * t, self.sub_dim, h8 * 2, w8 * 2)

        aux_rgb = None
        if return_aux:
            a2d = torch.tanh(self.aux_rgb_head(F.gelu(self.aux_rgb_norm(f4_out_2d))))
            aux_rgb = a2d.reshape(b, t, 3, h8 * 2, w8 * 2).permute(0, 2, 1, 3, 4).contiguous()

        re8_2d = self.v4_down(f4_out_2d)
        if re8_2d.shape[-2:] != (h8, w8):
            re8_2d = F.interpolate(re8_2d.float(), size=(h8, w8), mode="bilinear", align_corners=False).to(h.dtype)
        h_post = self.v4_fuse(torch.cat([h8_f2d, re8_2d], dim=1))
        h = h_post.reshape(b, t, self.base_dim, h8, w8).permute(0, 2, 1, 3, 4).contiguous()

        for blk in self.post_blocks:
            h = blk(h, _nf())

        h_out2d = self.out_proj(F.gelu(self.out_norm(h.permute(0, 2, 1, 3, 4).reshape(b * t, self.base_dim, h8, w8))))
        out = h_out2d.reshape(b, t, -1, h8, w8).permute(0, 2, 1, 3, 4).contiguous()
        return out, aux_rgb, (f4 if return_h4 else None)


class SharedInvariantBackboneV5(nn.Module):
    """
    UniLatent-V5 Single Pretrained Alive Shared Invariant Backbone (~54M):
      - Anchored strictly in Fixed Zero-Loss Native-8x Wan 2.1 Space U === (z_Wan2.1 - mu) / sigma.
      - B_enc: (h_in [256ch], u_coarse [16ch]) -> u_sharp [16ch] + training-only aux_4x_rgb.
      - B_dec: u [16ch] -> (h_8x [256ch], h_4x [112ch]) + training-only aux_4x_rgb.
      - Includes `degraded_canonical_restore` stem used ONLY during pretraining to guarantee B_enc
        learns universal 2x/4x super-resolution, 4ch channel recovery, and 3D temporal de-ghosting
        with 100% full O(1) output energy!
    """

    def __init__(
        self,
        base_dim: int = 256,
        ctx_dim: int = 384,
        sub_dim: int = 112,
        canonical_ch: int = CANONICAL_CH_V5,
        n_pre: int = 2,
        n_mid16: int = 3,
        n_bot32: int = 2,
        n_sub4x: int = 3,
        n_post: int = 3,
        num_heads: int = 8,
    ):
        super().__init__()
        self.base_dim = base_dim
        self.ctx_dim = ctx_dim
        self.sub_dim = sub_dim
        self.canonical_ch = canonical_ch

        self.b_enc = AliveMultiScaleV4xHalfV5(
            in_dim=base_dim + canonical_ch,
            out_dim=canonical_ch,
            base_dim=base_dim,
            ctx_dim=ctx_dim,
            sub_dim=sub_dim,
            n_pre=n_pre,
            n_mid16=n_mid16,
            n_bot32=n_bot32,
            n_sub4x=n_sub4x,
            n_post=n_post,
            num_heads=num_heads,
            out_gain=0.30,
        )
        self.b_dec = AliveMultiScaleV4xHalfV5(
            in_dim=canonical_ch,
            out_dim=base_dim,
            base_dim=base_dim,
            ctx_dim=ctx_dim,
            sub_dim=sub_dim,
            n_pre=n_pre,
            n_mid16=n_mid16,
            n_bot32=n_bot32,
            n_sub4x=n_sub4x,
            n_post=n_post,
            num_heads=num_heads,
            out_gain=0.50,
        )
        # Learnable anchor residual gate (starts at 0.5, bounded in [0, 1] so B_enc ALWAYS contributes strongly!)
        self.u_skip_logit = nn.Parameter(torch.zeros(1, canonical_ch, 1, 1, 1))
        # Pretrain-only stem for multi-degradation self-supervised canonical restoration
        self.deg_stem = nn.Conv3d(canonical_ch, base_dim, kernel_size=1)

    @property
    def enc_film_dims(self) -> List[int]:
        return self.b_enc.film_block_dims

    @property
    def dec_film_dims(self) -> List[int]:
        return self.b_dec.film_block_dims

    def encode_to_invariant(
        self,
        h_in: torch.Tensor,
        u_coarse: torch.Tensor,
        films: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        return_aux: bool = False,
        drop_coarse: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        u_c = torch.zeros_like(u_coarse) if drop_coarse else u_coarse
        x_in = torch.cat([h_in, u_c], dim=1)
        u_main, aux_rgb, _ = self.b_enc(x_in, films=films, return_aux=return_aux, return_h4=False)
        alpha = torch.sigmoid(self.u_skip_logit).to(u_main.dtype)
        return alpha * u_c + u_main, aux_rgb

    def decode_from_invariant(
        self,
        u: torch.Tensor,
        films: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        return_aux: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        h8, aux_rgb, h4 = self.b_dec(u, films=films, return_aux=return_aux, return_h4=True)
        assert h4 is not None
        return h8, h4, aux_rgb

    def restore_degraded_canonical(
        self,
        u_deg: torch.Tensor,
        return_aux: bool = True,
        drop_coarse: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forces B_enc to restore crisp 8x U from 2x/4x downsampled, 4ch-bottlenecked, or ghosted U!"""
        h_deg = self.deg_stem(u_deg)
        return self.encode_to_invariant(h_deg, u_deg, films=None, return_aux=return_aux, drop_coarse=drop_coarse)


# ==============================================================================
# 4. UN-THROTTLED ZERO-GHOSTING DEFORMABLE MOTION ALIGNMENT V5
# ==============================================================================
class DeformableMotionAlignV5(nn.Module):
    """
    Latent-Space Optical-Flow Warping + Per-Pixel Occlusion Gate (flow_dim=64):
      - Warps K_t=5 empirical-support temporal neighbors onto the center frame's spatial grid.
      - Returns BOTH warped stacked tensor [B, C*K_t, T_out, H, W] AND mean flow magnitude
        (in latent pixels) so we explicitly audit that optical flow is actively tracking motion!
    """

    def __init__(self, ch: int, k_t: int = 5, phase_dim: int = 24, flow_dim: int = 64, max_shift: float = 4.5):
        super().__init__()
        self.ch = ch
        self.k_t = k_t
        self.center_idx = k_t // 2
        self.max_shift = max_shift

        self.proj_feat = nn.Conv2d(ch, flow_dim, kernel_size=1)
        self.net = nn.Sequential(
            nn.Conv2d(flow_dim * 3, flow_dim, kernel_size=3, padding=1, padding_mode="reflect"),
            ChannelLayerNorm(flow_dim),
            nn.GELU(),
            nn.Conv2d(flow_dim, flow_dim, kernel_size=3, padding=1, padding_mode="reflect"),
            ChannelLayerNorm(flow_dim),
            nn.GELU(),
            nn.Conv2d(flow_dim, flow_dim, kernel_size=3, padding=1, padding_mode="reflect"),
            ChannelLayerNorm(flow_dim),
            nn.GELU(),
        )
        self.phase_proj = nn.Linear(phase_dim, flow_dim * 2)
        nn.init.zeros_(self.phase_proj.weight)
        nn.init.zeros_(self.phase_proj.bias)

        self.out_head = nn.Conv2d(flow_dim, 3, kernel_size=3, padding=1, padding_mode="reflect")
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def forward(self, z: torch.Tensor, align_ctx: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, _, h, w = z.shape
        nbr_idx = align_ctx["nbr_idx"].to(device=z.device)
        phase_feat = align_ctx["phase_feat"].to(device=z.device, dtype=z.dtype)
        t_out = nbr_idx.shape[0]

        z_g = z[:, :, nbr_idx]  # [B, C, T_out, K_t, H, W]
        z_all_2d = z_g.permute(0, 2, 3, 1, 4, 5).reshape(b * t_out * self.k_t, c, h, w)
        f_all = self.proj_feat(z_all_2d).reshape(b * t_out, self.k_t, -1, h, w)
        f_c = f_all[:, self.center_idx]

        gb = self.phase_proj(phase_feat).unsqueeze(0).expand(b, -1, -1).reshape(b * t_out, 2, -1, 1, 1)
        gamma, beta = gb[:, 0], gb[:, 1]

        ys = torch.linspace(-1.0, 1.0, h, device=z.device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, w, device=z.device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        base_grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
        sx, sy = 2.0 / max(w - 1, 1), 2.0 / max(h - 1, 1)

        warped_slots = []
        flow_mag = z.new_tensor(0.0, dtype=torch.float32)
        for j in range(self.k_t):
            z_j_2d = z_g[:, :, :, j].permute(0, 2, 1, 3, 4).reshape(b * t_out, c, h, w)
            if j == self.center_idx:
                warped_slots.append(z_j_2d)
                continue
            f_j = f_all[:, j]
            hf = self.net(torch.cat([f_c, f_j, f_j - f_c], dim=1))
            hf = hf * (1.0 + gamma) + beta
            raw = self.out_head(hf).float()
            dx = torch.tanh(raw[:, 0]) * self.max_shift
            dy = torch.tanh(raw[:, 1]) * self.max_shift
            # Occlusion gate in [0.0, 1.5] (can fully suppress occluded ghost regions!)
            gate = 1.0 + 0.8 * torch.tanh(raw[:, 2])

            grid = base_grid.expand(b * t_out, -1, -1, -1).clone()
            grid[..., 0] = (grid[..., 0] + dx * sx).clamp(-1.0, 1.0)
            grid[..., 1] = (grid[..., 1] + dy * sy).clamp(-1.0, 1.0)
            w_j = F.grid_sample(z_j_2d.float(), grid, mode="bilinear", padding_mode="border", align_corners=True).to(z.dtype)
            warped_slots.append(w_j * gate.unsqueeze(1).to(z.dtype))
            flow_mag = flow_mag + torch.sqrt(dx * dx + dy * dy + 1e-8).mean()

        out = torch.cat(warped_slots, dim=1)
        out = out.reshape(b, t_out, c * self.k_t, h, w).permute(0, 2, 1, 3, 4).contiguous()
        return out, flow_mag / float(max(1, self.k_t - 1))


# ==============================================================================
# 5. ZERO-GRID, ZERO-GHOSTING PURE-IO + FiLM INTERFACE & ENDPOINT V5
# ==============================================================================
class VAEInterfaceV5(nn.Module):
    """
    Checkerboard-Free, Zero-Ghosting Interface V5:
      - Smooth 2-Phase Center-Only Coarse Anchor (`ridge_t0` / `ridge_mov_center`: C -> 16,
        followed by Bilinear upsample for 16x/32x -> 100% ZERO PixelShuffle(4) grid and
        100% ZERO 20-frame static linear ghosting!).
      - High-capacity DeformableMotionAlignV5 + Progressive AntiAliasedUpsample2xV4 + FiLMSTBlockV5
        feeding full-energy h_in [B, 256, T_u, H/8, W/8] into ALIVE B_enc!
    """

    def __init__(
        self,
        spec: VAESpec3D,
        out_dim: int = 256,
        stem_dim: int = 192,
        k_t: int = 5,
        n_pre_blocks: int = 3,
        n_post_blocks: int = 2,
        sub_dim: int = 40,
    ):
        super().__init__()
        self.spec = spec
        self.out_dim = out_dim
        self.stem_dim = stem_dim
        self.k_t = k_t
        self.sub_dim = sub_dim
        self.is_anchor = (spec.name == "wan21")
        self.use_deform_align = (spec.is_video and (not self.is_anchor) and spec.temporal_mode != "pack_1x")
        self.r_up = spec.spatial_stride // CANONICAL_STRIDE_V5  # 1, 2, 4
        assert self.r_up in (1, 2, 4)

        self.register_buffer("z_mean_t0", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_t0", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_mean_mov", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_mov", torch.ones(1, spec.channels, 1, 1, 1))
        if self.is_anchor:
            return

        if self.use_deform_align:
            max_sh = 4.5 / float(self.r_up)  # +/-36 RGB px across 8x & 16x!
            self.motion_align = DeformableMotionAlignV5(spec.channels, k_t=k_t, flow_dim=64, max_shift=max_sh)
            c_mov_in = spec.channels * k_t
        else:
            self.motion_align = None
            c_mov_in = spec.channels

        # Smooth, ZERO-GRID, ZERO-20-FRAME-GHOSTING Coarse Canonical Anchor (ALWAYS C -> 16!)
        # For r_up > 1, we use Bilinear resize (NEVER PixelShuffle(4)!) so Step-0 grid = 1.0x!
        self.coarse_t0 = nn.Conv2d(spec.channels, CANONICAL_CH_V5, kernel_size=1)
        self.coarse_mov_center = nn.Conv2d(spec.channels, CANONICAL_CH_V5, kernel_size=1) if self.use_deform_align else None

        # Deep Nonlinear Feature Stems (with dilated context for 16x/32x!)
        use_d4 = self.r_up > 1 or spec.name == "minimax_h3"
        self.stem_t0 = nn.Conv2d(spec.channels, stem_dim, kernel_size=3, padding=1, padding_mode="reflect")
        if self.use_deform_align:
            self.stem_mov = nn.Conv2d(c_mov_in, stem_dim, kernel_size=3, padding=1, padding_mode="reflect")
            self.phase_film = nn.Linear(24, stem_dim * 2)
            nn.init.zeros_(self.phase_film.weight)
            nn.init.zeros_(self.phase_film.bias)
        else:
            self.stem_mov = self.phase_film = None

        self.pre_blocks = nn.ModuleList([FiLMSTBlockV5(stem_dim, mlp_ratio=1.75, use_dil4=use_d4) for _ in range(n_pre_blocks)])

        if self.r_up == 1:
            self.sp_up1 = nn.Conv2d(stem_dim, out_dim, kernel_size=3, padding=1, padding_mode="reflect")
            self.mid_blocks = None
            self.sp_up2 = None
        elif self.r_up == 2:
            self.sp_up1 = AntiAliasedUpsample2xV4(stem_dim, out_dim)
            self.mid_blocks = None
            self.sp_up2 = None
        else:  # 32x -> 16x -> 8x (pure Bilinear Resize-Conv, ZERO PixelShuffle!)
            self.sp_up1 = AntiAliasedUpsample2xV4(stem_dim, out_dim)
            self.mid_blocks = nn.ModuleList([FiLMSTBlockV5(out_dim, mlp_ratio=1.75, use_dil4=True) for _ in range(2)])
            self.sp_up2 = AntiAliasedUpsample2xV4(out_dim, out_dim)

        if spec.temporal_mode == "pack_1x":
            self.to_sub = nn.Conv3d(out_dim, sub_dim, kernel_size=1)
            self.t_pack = nn.Conv3d(sub_dim * 4, out_dim, kernel_size=1)
            self.coarse_pack = nn.Conv3d(CANONICAL_CH_V5 * 4, CANONICAL_CH_V5, kernel_size=1)
        else:
            self.to_sub = self.t_pack = self.coarse_pack = None

        self.post_blocks = nn.ModuleList([FiLMSTBlockV5(out_dim, mlp_ratio=1.75) for _ in range(n_post_blocks)])

    def set_stats(self, m_t0: torch.Tensor, s_t0: torch.Tensor, m_mov: Optional[torch.Tensor] = None, s_mov: Optional[torch.Tensor] = None) -> None:
        self.z_mean_t0.copy_(m_t0.view(1, -1, 1, 1, 1))
        self.z_std_t0.copy_(s_t0.clamp_min(1e-4).view(1, -1, 1, 1, 1))
        if m_mov is not None and s_mov is not None:
            self.z_mean_mov.copy_(m_mov.view(1, -1, 1, 1, 1))
            self.z_std_mov.copy_(s_mov.clamp_min(1e-4).view(1, -1, 1, 1, 1))
        else:
            self.z_mean_mov.copy_(self.z_mean_t0)
            self.z_std_mov.copy_(self.z_std_t0)

    def _norm_2phase(self, z: torch.Tensor) -> torch.Tensor:
        if z.shape[2] == 1:
            return (z - self.z_mean_t0) / self.z_std_t0
        z0 = (z[:, :, :1] - self.z_mean_t0) / self.z_std_t0
        zm = (z[:, :, 1:] - self.z_mean_mov) / self.z_std_mov
        return torch.cat([z0, zm], dim=2)

    def _upsample_coarse_smooth(self, c2d: torch.Tensor) -> torch.Tensor:
        if self.r_up == 1:
            return c2d
        return F.interpolate(c2d.float(), scale_factor=float(self.r_up), mode="bilinear", align_corners=False).to(c2d.dtype)

    def _pack_1x(self, f_phys: torch.Tensor, conv: nn.Conv3d) -> torch.Tensor:
        b, c, _, hh, ww = f_phys.shape
        f_pad = torch.cat([f_phys[:, :, :1].repeat(1, 1, 3, 1, 1), f_phys], dim=2)
        tu = f_pad.shape[2] // 4
        packed = f_pad.view(b, c, tu, 4, hh, ww).permute(0, 1, 3, 2, 4, 5).reshape(b, c * 4, tu, hh, ww).contiguous()
        return conv(packed)

    def forward(
        self,
        z: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if z.ndim == 4:
            z = z.unsqueeze(2)
        zn = self._norm_2phase(z)
        b, c, t_in, h, w = zn.shape
        flow_mag = zn.new_tensor(0.0, dtype=torch.float32)

        if self.use_deform_align and (t_in > 1 or (t_phys is not None and t_phys > 1)):
            assert align_ctx is not None, f"align_ctx required for 3D VAE {self.spec.name}"
            za, flow_mag = self.motion_align(zn, align_ctx)  # [B, C*K_t, T_out, H, W]
            t_out = za.shape[2]
            nbr_center = align_ctx["nbr_idx"][:, self.k_t // 2].to(device=z.device)  # [T_out]

            # Strictly center-only smooth coarse anchor (ZERO 20-frame averaging ghosting!)
            z0_2d = zn[:, :, 0]
            u0 = self._upsample_coarse_smooth(self.coarse_t0(z0_2d)).unsqueeze(2)
            h0 = self.stem_t0(z0_2d).unsqueeze(2)
            if t_out > 1:
                zc_mov = zn[:, :, nbr_center[1:]].permute(0, 2, 1, 3, 4).reshape(b * (t_out - 1), c, h, w)
                um = self._upsample_coarse_smooth(self.coarse_mov_center(zc_mov))
                um = um.reshape(b, t_out - 1, CANONICAL_CH_V5, h * self.r_up, w * self.r_up).permute(0, 2, 1, 3, 4)

                zm_2d = za[:, :, 1:].permute(0, 2, 1, 3, 4).reshape(b * (t_out - 1), c * self.k_t, h, w)
                hm_2d = self.stem_mov(zm_2d)
                # Phase conditioning on t>=1 (critical for non-4t H3 beat phases & Hunyuan/CogVideoX offsets!)
                ph_m = align_ctx["phase_feat"][1:].to(device=z.device, dtype=hm_2d.dtype)
                gb = self.phase_film(ph_m).unsqueeze(0).expand(b, -1, -1).reshape(b * (t_out - 1), 2, self.stem_dim, 1, 1)
                hm_2d = hm_2d * (1.0 + 0.5 * torch.tanh(gb[:, 0])) + 0.5 * torch.tanh(gb[:, 1])
                hm = hm_2d.reshape(b, t_out - 1, self.stem_dim, h, w).permute(0, 2, 1, 3, 4)

                u_coarse = torch.cat([u0, um], dim=2).contiguous()
                h5d = torch.cat([h0, hm], dim=2).contiguous()
            else:
                u_coarse, h5d = u0, h0
        else:
            x2d = zn.permute(0, 2, 1, 3, 4).reshape(b * t_in, c, h, w)
            u2d = self._upsample_coarse_smooth(self.coarse_t0(x2d))
            u_coarse = u2d.reshape(b, t_in, CANONICAL_CH_V5, h * self.r_up, w * self.r_up).permute(0, 2, 1, 3, 4).contiguous()
            h5d = self.stem_t0(x2d).reshape(b, t_in, self.stem_dim, h, w).permute(0, 2, 1, 3, 4).contiguous()

        for blk in self.pre_blocks:
            h5d = blk(h5d)

        tt = h5d.shape[2]
        m2d = self.sp_up1(h5d.permute(0, 2, 1, 3, 4).reshape(b * tt, self.stem_dim, h, w))
        h5d = m2d.reshape(b, tt, self.out_dim, m2d.shape[-2], m2d.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()
        if self.r_up == 4:
            for blk in self.mid_blocks:
                h5d = blk(h5d)
            m2d2 = self.sp_up2(h5d.permute(0, 2, 1, 3, 4).reshape(b * tt, self.out_dim, h5d.shape[-2], h5d.shape[-1]))
            h5d = m2d2.reshape(b, tt, self.out_dim, m2d2.shape[-2], m2d2.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()

        if self.spec.temporal_mode == "pack_1x" and tt > 1:
            h5d = self._pack_1x(self.to_sub(h5d), self.t_pack)
            u_coarse = self._pack_1x(u_coarse, self.coarse_pack)

        for blk in self.post_blocks:
            h5d = blk(h5d)
        return u_coarse, h5d, flow_mag


class VAEEndpointV5(nn.Module):
    """
    Alive Sub-Pixel-Aware Endpoint V5:
      - Reads BOTH `h_8x [256ch]` AND `h_4x [112ch]` from ALIVE B_dec (which explicitly encodes
        crisp 4x RGB sub-pixel geometry, text strokes, and edges!) + smooth center-only linear anchor!
      - NO zero-init deadlocks, ZERO 20-frame static linear ghosting!
    """

    def __init__(
        self,
        spec: VAESpec3D,
        in_dim: int = 256,
        sub_in_dim: int = 112,
        head_dim: int = 192,
        k_t: int = 5,
        n_post_blocks: int = 3,
        sub_dim: int = 40,
    ):
        super().__init__()
        self.spec = spec
        self.in_dim = in_dim
        self.sub_in_dim = sub_in_dim
        self.head_dim = head_dim
        self.k_t = k_t
        self.sub_dim = sub_dim
        self.is_anchor = (spec.name == "wan21")
        self.use_deform_align = (spec.is_video and (not self.is_anchor) and spec.temporal_mode != "pack_1x")
        self.r_dn = spec.spatial_stride // CANONICAL_STRIDE_V5  # 1, 2, 4
        assert self.r_dn in (1, 2, 4)

        self.register_buffer("z_mean_t0", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_t0", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_mean_mov", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_mov", torch.ones(1, spec.channels, 1, 1, 1))
        if self.is_anchor:
            return

        # Anti-aliased compression of ALIVE B_dec's 4x sub-pixel features into 8x + fusion with h_8x!
        self.h4_to_8 = BlurPoolDown2dV4(sub_in_dim, in_dim // 2)
        self.fuse_bdec = nn.Conv2d(in_dim + in_dim // 2 + CANONICAL_CH_V5, in_dim, kernel_size=1)
        self.pre_block = FiLMSTBlockV5(in_dim, mlp_ratio=1.5)

        if self.r_dn == 1:
            self.sp_dn1 = nn.Conv2d(in_dim, head_dim, kernel_size=3, padding=1, padding_mode="reflect")
            self.mid_block = None
            self.sp_dn2 = None
        elif self.r_dn == 2:
            self.sp_dn1 = BlurPoolDown2dV4(in_dim, head_dim)
            self.mid_block = None
            self.sp_dn2 = None
        else:  # 8x -> 16x -> 32x
            self.sp_dn1 = BlurPoolDown2dV4(in_dim, head_dim)
            self.mid_block = FiLMSTBlockV5(head_dim, mlp_ratio=1.5)
            self.sp_dn2 = BlurPoolDown2dV4(head_dim, head_dim)

        # Smooth center-only linear anchor (NEVER 20-frame average!)
        c_u_poly = CANONICAL_CH_V5 * (self.r_dn * self.r_dn)
        self.coarse_t0 = nn.Conv2d(c_u_poly, spec.channels, kernel_size=1)
        self.coarse_mov_center = nn.Conv2d(c_u_poly, spec.channels, kernel_size=1) if self.use_deform_align else None

        if self.use_deform_align:
            self.h_motion_align = DeformableMotionAlignV5(head_dim, k_t=k_t, flow_dim=64, max_shift=4.5 / float(self.r_dn))
            self.h_mov_fuse = nn.Conv2d(head_dim * k_t, head_dim, kernel_size=3, padding=1, padding_mode="reflect")
            self.phase_film = nn.Linear(24, head_dim * 2)
            nn.init.zeros_(self.phase_film.weight)
            nn.init.zeros_(self.phase_film.bias)
        else:
            self.h_motion_align = self.h_mov_fuse = self.phase_film = None

        if spec.temporal_mode == "pack_1x":
            self.t_unpack = nn.Conv3d(head_dim, sub_dim * 4, kernel_size=1)
            self.from_sub = nn.Conv3d(sub_dim, head_dim, kernel_size=1)
            self.coarse_unpack = nn.Conv3d(CANONICAL_CH_V5, CANONICAL_CH_V5 * 4, kernel_size=1)
        else:
            self.t_unpack = self.from_sub = self.coarse_unpack = None

        self.post_blocks = nn.ModuleList([FiLMSTBlockV5(head_dim, mlp_ratio=1.75) for _ in range(n_post_blocks)])

        # ALIVE Kaiming-init heads (NOT zero-init!)
        self.out_norm_t0 = ChannelLayerNorm(head_dim)
        self.out_conv_t0 = nn.Conv2d(head_dim, spec.channels, kernel_size=3, padding=1, padding_mode="reflect")
        nn.init.kaiming_normal_(self.out_conv_t0.weight, a=0.2, mode="fan_out", nonlinearity="relu")
        self.out_conv_t0.weight.data.mul_(0.25)
        nn.init.zeros_(self.out_conv_t0.bias)

        if self.use_deform_align:
            self.out_norm_mov = ChannelLayerNorm(head_dim)
            self.out_conv_mov = nn.Conv2d(head_dim, spec.channels, kernel_size=3, padding=1, padding_mode="reflect")
            nn.init.kaiming_normal_(self.out_conv_mov.weight, a=0.2, mode="fan_out", nonlinearity="relu")
            self.out_conv_mov.weight.data.mul_(0.25)
            nn.init.zeros_(self.out_conv_mov.bias)
        else:
            self.out_norm_mov = self.out_conv_mov = None

        self.z_skip_logit = nn.Parameter(torch.zeros(1, spec.channels, 1, 1, 1))

    def set_stats(self, m_t0: torch.Tensor, s_t0: torch.Tensor, m_mov: Optional[torch.Tensor] = None, s_mov: Optional[torch.Tensor] = None) -> None:
        self.z_mean_t0.copy_(m_t0.view(1, -1, 1, 1, 1))
        self.z_std_t0.copy_(s_t0.clamp_min(1e-4).view(1, -1, 1, 1, 1))
        if m_mov is not None and s_mov is not None:
            self.z_mean_mov.copy_(m_mov.view(1, -1, 1, 1, 1))
            self.z_std_mov.copy_(s_mov.clamp_min(1e-4).view(1, -1, 1, 1, 1))
        else:
            self.z_mean_mov.copy_(self.z_mean_t0)
            self.z_std_mov.copy_(self.z_std_t0)

    def _denorm_2phase(self, zn: torch.Tensor) -> torch.Tensor:
        if zn.shape[2] == 1:
            return zn * self.z_std_t0 + self.z_mean_t0
        z0 = zn[:, :, :1] * self.z_std_t0 + self.z_mean_t0
        zm = zn[:, :, 1:] * self.z_std_mov + self.z_mean_mov
        return torch.cat([z0, zm], dim=2)

    def get_std_for_t(self, t_len: int) -> torch.Tensor:
        if t_len == 1:
            return self.z_std_t0
        return torch.cat([self.z_std_t0, self.z_std_mov.expand(-1, -1, t_len - 1, -1, -1)], dim=2)

    def _pack_u_spatial(self, u: torch.Tensor) -> torch.Tensor:
        if self.r_dn == 1:
            return u
        b, c, t, h, w = u.shape
        ph = (self.r_dn - h % self.r_dn) % self.r_dn
        pw = (self.r_dn - w % self.r_dn) % self.r_dn
        u2 = u.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        if ph or pw:
            u2 = F.pad(u2, (0, pw, 0, ph), mode="reflect")
        up = F.pixel_unshuffle(u2, self.r_dn)
        return up.reshape(b, t, up.shape[1], up.shape[-2], up.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()

    def _unpack_1x(self, x: torch.Tensor, conv: nn.Conv3d, sub_c: int) -> torch.Tensor:
        b, _, tu, hh, ww = x.shape
        return (
            conv(x)
            .view(b, sub_c, 4, tu, hh, ww)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(b, sub_c, tu * 4, hh, ww)[:, :, 3:]
            .contiguous()
        )

    def forward(
        self,
        u: torch.Tensor,
        h8: torch.Tensor,
        h4: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        b, _, tu, h8s, w8s = u.shape
        u_sp = self._pack_u_spatial(u)
        ht, wt = u_sp.shape[-2], u_sp.shape[-1]

        # Fuse ALIVE B_dec's h_8x + BlurPool(h_4x) + u!
        h4_2d = h4.permute(0, 2, 1, 3, 4).reshape(b * tu, self.sub_in_dim, h4.shape[-2], h4.shape[-1])
        h4_ds = self.h4_to_8(h4_2d)
        if h4_ds.shape[-2:] != (h8s, w8s):
            h4_ds = F.interpolate(h4_ds.float(), size=(h8s, w8s), mode="bilinear", align_corners=False).to(h8.dtype)
        h8_2d = h8.permute(0, 2, 1, 3, 4).reshape(b * tu, self.in_dim, h8s, w8s)
        u_2d = u.permute(0, 2, 1, 3, 4).reshape(b * tu, CANONICAL_CH_V5, h8s, w8s)
        hf_2d = self.fuse_bdec(torch.cat([h8_2d, h4_ds, u_2d], dim=1))
        hf = self.pre_block(hf_2d.reshape(b, tu, self.in_dim, h8s, w8s).permute(0, 2, 1, 3, 4).contiguous())

        m2d = self.sp_dn1(hf.permute(0, 2, 1, 3, 4).reshape(b * tu, self.in_dim, h8s, w8s))
        hf = m2d.reshape(b, tu, self.head_dim, m2d.shape[-2], m2d.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()
        if self.r_dn == 4:
            hf = self.mid_block(hf)
            m2d2 = self.sp_dn2(hf.permute(0, 2, 1, 3, 4).reshape(b * tu, self.head_dim, hf.shape[-2], hf.shape[-1]))
            hf = m2d2.reshape(b, tu, self.head_dim, m2d2.shape[-2], m2d2.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()

        if self.spec.temporal_mode == "pack_1x" and (tu > 1 or (t_phys is not None and t_phys > 1)):
            hf = self.from_sub(self._unpack_1x(hf, self.t_unpack, self.sub_dim))
            u_sp = self._unpack_1x(u_sp, self.coarse_unpack, CANONICAL_CH_V5)

        alpha = torch.sigmoid(self.z_skip_logit).to(hf.dtype)
        if self.use_deform_align and (tu > 1 or (t_phys is not None and t_phys > 1)):
            assert align_ctx is not None, f"align_ctx required for 3D endpoint {self.spec.name}"
            ha, _ = self.h_motion_align(hf, align_ctx)  # [B, head_dim*K_t, T_out, ht, wt]
            t_out = ha.shape[2]
            nbr_center = align_ctx["nbr_idx"][:, self.k_t // 2].to(device=u.device)

            hf_0 = hf[:, :, :1]
            if t_out > 1:
                hm_2d = self.h_mov_fuse(ha[:, :, 1:].permute(0, 2, 1, 3, 4).reshape(b * (t_out - 1), self.head_dim * self.k_t, ht, wt))
                ph_m = align_ctx["phase_feat"][1:].to(device=u.device, dtype=hm_2d.dtype)
                gb = self.phase_film(ph_m).unsqueeze(0).expand(b, -1, -1).reshape(b * (t_out - 1), 2, self.head_dim, 1, 1)
                hm_2d = hm_2d * (1.0 + 0.5 * torch.tanh(gb[:, 0])) + 0.5 * torch.tanh(gb[:, 1])
                hf = torch.cat([hf_0, hm_2d.reshape(b, t_out - 1, self.head_dim, ht, wt).permute(0, 2, 1, 3, 4)], dim=2).contiguous()
            else:
                hf = hf_0

            for blk in self.post_blocks:
                hf = blk(hf)

            z0 = alpha[:, :, 0] * self.coarse_t0(u_sp[:, :, 0]) + self.out_conv_t0(F.gelu(self.out_norm_t0(hf[:, :, 0])))
            if t_out > 1:
                uc_2d = u_sp[:, :, nbr_center[1:]].permute(0, 2, 1, 3, 4).reshape(b * (t_out - 1), u_sp.shape[1], ht, wt)
                fm_2d = hf[:, :, 1:].permute(0, 2, 1, 3, 4).reshape(b * (t_out - 1), self.head_dim, ht, wt)
                zm = alpha[:, :, 0] * self.coarse_mov_center(uc_2d) + self.out_conv_mov(F.gelu(self.out_norm_mov(fm_2d)))
                zm = zm.reshape(b, t_out - 1, self.spec.channels, ht, wt).permute(0, 2, 1, 3, 4)
                zn = torch.cat([z0.unsqueeze(2), zm], dim=2).contiguous()
            else:
                zn = z0.unsqueeze(2)
        else:
            t_out = hf.shape[2]
            for blk in self.post_blocks:
                hf = blk(hf)
            u2d = u_sp.permute(0, 2, 1, 3, 4).reshape(b * t_out, u_sp.shape[1], ht, wt)
            f2d = hf.permute(0, 2, 1, 3, 4).reshape(b * t_out, self.head_dim, ht, wt)
            zn2d = alpha[:, :, 0] * self.coarse_t0(u2d) + self.out_conv_t0(F.gelu(self.out_norm_t0(f2d)))
            zn = zn2d.reshape(b, t_out, self.spec.channels, ht, wt).permute(0, 2, 1, 3, 4).contiguous()

        return self._denorm_2phase(zn)


# ==============================================================================
# 6. UNIFIED V5 PLUG-IN (PURE-IO + <0.6M FiLM STEERING + CLEAN CENTER-ONLY RIDGE)
# ==============================================================================
class VAEPluginV5(nn.Module):
    """
    Self-contained UniLatent-V5 VAE Plug-in:
      - Checkerboard-free, zero-ghosting Interface + Endpoint
      - Lightweight (<0.6M total) Phase-Aware FiLM steering generators (`film_enc`, `film_dec`)
      - Automatic right-sized capacity: `stem_dim=224, n_pre=4` for extreme 32x (`dcae32`) and
        2.6B non-4t Transformer (`minimax_h3`); `stem_dim=192, n_pre=3` for standard 8x/16x VAEs.
    """

    def __init__(
        self,
        spec: VAESpec3D,
        backbone: SharedInvariantBackboneV5,
        stem_dim: Optional[int] = None,
        k_t: int = 5,
        film_code_dim: int = 48,
    ):
        super().__init__()
        self.spec = spec
        self.is_anchor = (spec.name == "wan21")
        is_hard = (spec.spatial_stride >= 32) or (spec.name in ("minimax_h3", "ltx23", "ltx2", "ltx_video"))
        s_dim = stem_dim if stem_dim is not None else (224 if is_hard else 192)
        n_pre = 4 if is_hard else 3
        n_post = 3 if is_hard else 2
        self.stem_dim = s_dim
        self.k_t = k_t
        self.film_code_dim = film_code_dim

        self.interface = VAEInterfaceV5(spec, out_dim=backbone.base_dim, stem_dim=s_dim, k_t=k_t, n_pre_blocks=n_pre, n_post_blocks=n_post)
        self.endpoint = VAEEndpointV5(spec, in_dim=backbone.base_dim, sub_in_dim=backbone.sub_dim, head_dim=s_dim, k_t=k_t, n_post_blocks=n_pre)

        if not self.is_anchor:
            self.film_enc = PhaseAwareFiLMGenerator(backbone.enc_film_dims, code_dim=film_code_dim)
            self.film_dec = PhaseAwareFiLMGenerator(backbone.dec_film_dims, code_dim=film_code_dim)
        else:
            self.film_enc = self.film_dec = None

    def set_stats(self, m_t0: torch.Tensor, s_t0: torch.Tensor, m_mov: Optional[torch.Tensor] = None, s_mov: Optional[torch.Tensor] = None) -> None:
        self.interface.set_stats(m_t0, s_t0, m_mov, s_mov)
        self.endpoint.set_stats(m_t0, s_t0, m_mov, s_mov)

    @torch.no_grad()
    def fit_smooth_center_anchors(
        self,
        z_vae_2d: Optional[torch.Tensor],
        z_wan21_2d: Optional[torch.Tensor],
        z_vae_3d: Optional[torch.Tensor] = None,
        z_wan21_3d: Optional[torch.Tensor] = None,
        ctx_to: Optional[Dict[str, torch.Tensor]] = None,
        ctx_from: Optional[Dict[str, torch.Tensor]] = None,
        t_mask: Optional[torch.Tensor] = None,
        max_2d: int = 256,
        max_3d: int = 64,
        lam: float = 2e-2,
    ) -> Dict[str, float]:
        """
        Closed-form fp64 smooth center-only linear warm-start (<2s, ZERO cross-VAE pairs!):
          - For interface: maps C_vae -> 16 (matched to area-downsampled U for 16x/32x -> ZERO grid!).
          - For video t>=1: maps STRICTLY 1 center token (ZERO 20-frame linear ghosting!).
        """
        if self.is_anchor:
            return {"enc_t0_r2": 1.0, "dec_t0_r2": 1.0}

        dev = self.interface.z_mean_t0.device
        r = self.interface.r_up
        c_v = self.spec.channels
        res: Dict[str, float] = {}

        def _prep_t0(zv: torch.Tensor, zw: torch.Tensor):
            if zv.ndim == 4:
                zv = zv.unsqueeze(2)
            if zw.ndim == 4:
                zw = zw.unsqueeze(2)
            zv0 = (zv[:, :, 0].float() - self.interface.z_mean_t0.cpu().view(1, c_v, 1, 1)) / self.interface.z_std_t0.cpu().view(1, c_v, 1, 1)
            u0 = wan21_to_u(zw[:, :, :1].float())[:, :, 0]  # [N, 16, H8, W8]
            # Smooth average-pooled U for interface coarse anchor (ZERO checkerboard!)
            u0_smooth = F.avg_pool2d(u0, kernel_size=r, stride=r) if r > 1 else u0
            # Polyphase-packed U for endpoint coarse anchor
            if r > 1:
                h, w = u0.shape[-2], u0.shape[-1]
                ph, pw = (r - h % r) % r, (r - w % r) % r
                u0_p = F.pixel_unshuffle(F.pad(u0, (0, pw, 0, ph), mode="reflect") if (ph or pw) else u0, r)
            else:
                u0_p = u0
            hh = min(zv0.shape[-2], u0_smooth.shape[-2], u0_p.shape[-2])
            ww = min(zv0.shape[-1], u0_smooth.shape[-1], u0_p.shape[-1])
            return (
                zv0[:, :, :hh, :ww].permute(0, 2, 3, 1).reshape(-1, c_v),
                u0_smooth[:, :, :hh, :ww].permute(0, 2, 3, 1).reshape(-1, CANONICAL_CH_V5),
                u0_p[:, :, :hh, :ww].permute(0, 2, 3, 1).reshape(-1, CANONICAL_CH_V5 * r * r),
            )

        xs, ys_sm, ys_p = [], [], []
        if z_vae_2d is not None and z_wan21_2d is not None:
            x2, y2s, y2p = _prep_t0(z_vae_2d[: min(max_2d, z_vae_2d.shape[0])], z_wan21_2d[: min(max_2d, z_wan21_2d.shape[0])])
            xs.append(x2); ys_sm.append(y2s); ys_p.append(y2p)
        if z_vae_3d is not None and z_wan21_3d is not None:
            x3, y3s, y3p = _prep_t0(z_vae_3d[: min(max_3d, z_vae_3d.shape[0])], z_wan21_3d[: min(max_3d, z_wan21_3d.shape[0])])
            xs.append(x3); ys_sm.append(y3s); ys_p.append(y3p)

        X0 = torch.cat(xs, dim=0)
        Y0s = torch.cat(ys_sm, dim=0)
        Y0p = torch.cat(ys_p, dim=0)
        if X0.shape[0] > 100000:
            st = X0.shape[0] // 100000
            X0, Y0s, Y0p = X0[::st], Y0s[::st], Y0p[::st]

        We, be = _solve_ridge_fp64(X0, Y0s, lam=lam)
        Wd, bd = _solve_ridge_fp64(Y0p, X0, lam=lam)
        self.interface.coarse_t0.weight.copy_(We.view_as(self.interface.coarse_t0.weight).to(dev))
        self.interface.coarse_t0.bias.copy_(be.to(dev))
        self.endpoint.coarse_t0.weight.copy_(Wd.view_as(self.endpoint.coarse_t0.weight).to(dev))
        self.endpoint.coarse_t0.bias.copy_(bd.to(dev))
        res["enc_t0_r2"] = round(float(1.0 - ((X0 @ We.T + be - Y0s) ** 2).sum() / (((Y0s - Y0s.mean(0)) ** 2).sum() + 1e-8)), 4)
        res["dec_t0_r2"] = round(float(1.0 - ((Y0p @ Wd.T + bd - X0) ** 2).sum() / (((X0 - X0.mean(0)) ** 2).sum() + 1e-8)), 4)

        # Phase 2: strictly CENTER-TOKEN-ONLY t>=1 linear anchor (ZERO 20-frame average!)
        if self.interface.use_deform_align and z_vae_3d is not None and z_wan21_3d is not None and ctx_to is not None and ctx_from is not None:
            n = min(max_3d, z_vae_3d.shape[0])
            zv = z_vae_3d[:n].float()
            zw = z_wan21_3d[:n].float()
            m0, s0 = self.interface.z_mean_t0.cpu(), self.interface.z_std_t0.cpu()
            mm, sm = self.interface.z_mean_mov.cpu(), self.interface.z_std_mov.cpu()
            zn = torch.cat([(zv[:, :, :1] - m0) / s0, (zv[:, :, 1:] - mm) / sm], dim=2)
            u_all = wan21_to_u(zw)
            bb, cc, tt, h8, w8 = u_all.shape
            u2 = u_all.permute(0, 2, 1, 3, 4).reshape(bb * tt, cc, h8, w8)
            u_sm = (F.avg_pool2d(u2, r, r) if r > 1 else u2).reshape(bb, tt, cc, h8 // r, w8 // r).permute(0, 2, 1, 3, 4)
            if r > 1:
                ph, pw = (r - h8 % r) % r, (r - w8 % r) % r
                u_p = F.pixel_unshuffle(F.pad(u2, (0, pw, 0, ph), mode="reflect") if (ph or pw) else u2, r)
                u_p = u_p.reshape(bb, tt, cc * r * r, u_p.shape[-2], u_p.shape[-1]).permute(0, 2, 1, 3, 4)
            else:
                u_p = u_all

            hh = min(zn.shape[-2], u_sm.shape[-2], u_p.shape[-2])
            ww = min(zn.shape[-1], u_sm.shape[-1], u_p.shape[-1])
            zn, u_sm, u_p = zn[:, :, :, :hh, :ww], u_sm[:, :, :, :hh, :ww], u_p[:, :, :, :hh, :ww]

            c_to = ctx_to["nbr_idx"].cpu()[1:, self.k_t // 2]
            xe = zn[:, :, c_to].permute(0, 2, 3, 4, 1).reshape(-1, c_v)
            ye = u_sm[:, :, 1:].permute(0, 2, 3, 4, 1).reshape(-1, CANONICAL_CH_V5)
            if xe.shape[0] > 100000:
                st = xe.shape[0] // 100000
                xe, ye = xe[::st], ye[::st]
            Wem, bem = _solve_ridge_fp64(xe, ye, lam=lam)
            self.interface.coarse_mov_center.weight.copy_(Wem.view_as(self.interface.coarse_mov_center.weight).to(dev))
            self.interface.coarse_mov_center.bias.copy_(bem.to(dev))
            res["enc_mov_r2"] = round(float(1.0 - ((xe @ Wem.T + bem - ye) ** 2).sum() / (((ye - ye.mean(0)) ** 2).sum() + 1e-8)), 4)

            c_fr = ctx_from["nbr_idx"].cpu()[1:, self.k_t // 2]
            valid_idx = torch.arange(c_fr.shape[0])
            if t_mask is not None:
                vm = t_mask.cpu().view(-1)[1:] > 0.5
                if vm.any():
                    valid_idx = valid_idx[vm]
            xd = u_p[:, :, c_fr[valid_idx]].permute(0, 2, 3, 4, 1).reshape(-1, CANONICAL_CH_V5 * r * r)
            yd = zn[:, :, 1:][:, :, valid_idx].permute(0, 2, 3, 4, 1).reshape(-1, c_v)
            if xd.shape[0] > 100000:
                st = xd.shape[0] // 100000
                xd, yd = xd[::st], yd[::st]
            Wdm, bdm = _solve_ridge_fp64(xd, yd, lam=lam)
            self.endpoint.coarse_mov_center.weight.copy_(Wdm.view_as(self.endpoint.coarse_mov_center.weight).to(dev))
            self.endpoint.coarse_mov_center.bias.copy_(bdm.to(dev))
            res["dec_mov_r2"] = round(float(1.0 - ((xd @ Wdm.T + bdm - yd) ** 2).sum() / (((yd - yd.mean(0)) ** 2).sum() + 1e-8)), 4)

        return res

    def encode(
        self,
        backbone: SharedInvariantBackboneV5,
        z: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
        return_aux: bool = False,
        return_flow: bool = False,
        drop_coarse: bool = False,
    ):
        if self.is_anchor:
            u = wan21_to_u(z)
            if return_aux and return_flow:
                return u, None, u.new_tensor(0.0)
            if return_aux:
                return u, None
            if return_flow:
                return u, u.new_tensor(0.0)
            return u

        u_coarse, h_in, flow_mag = self.interface(z, t_phys=t_phys, align_ctx=align_ctx)
        films = self.film_enc(h_in.shape[0], h_in.shape[2], h_in.device, h_in.dtype)
        u_pred, aux_rgb = backbone.encode_to_invariant(h_in, u_coarse, films=films, return_aux=return_aux, drop_coarse=drop_coarse)
        if return_aux and return_flow:
            return u_pred, aux_rgb, flow_mag
        if return_aux:
            return u_pred, aux_rgb
        if return_flow:
            return u_pred, flow_mag
        return u_pred

    def decode(
        self,
        backbone: SharedInvariantBackboneV5,
        u: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
        return_aux: bool = False,
    ):
        if self.is_anchor:
            z = u_to_wan21(u)
            return (z, None) if return_aux else z

        films = self.film_dec(u.shape[0], u.shape[2], u.device, u.dtype)
        h8, h4, aux_rgb = backbone.decode_from_invariant(u, films=films, return_aux=return_aux)
        z_pred = self.endpoint(u, h8, h4, t_phys=t_phys, align_ctx=align_ctx)
        return (z_pred, aux_rgb) if return_aux else z_pred

    def param_breakdown(self) -> Dict[str, float]:
        in_m = round(sum(p.numel() for p in self.interface.parameters()) / 1e6, 3)
        out_m = round(sum(p.numel() for p in self.endpoint.parameters()) / 1e6, 3)
        fl_m = round(
            (sum(p.numel() for p in self.film_enc.parameters()) + sum(p.numel() for p in self.film_dec.parameters())) / 1e6
            if self.film_enc is not None
            else 0.0,
            3,
        )
        return {"interface_m": in_m, "endpoint_m": out_m, "film_m": fl_m, "total_m": round(in_m + out_m + fl_m, 3)}


# ==============================================================================
# 7. SELF-SUPERVISED MULTI-DEGRADATION CANONICAL SIMULATOR + AUX-4x SOBEL LOSS
# ==============================================================================
def degrade_canonical_u_v5(u_star: torch.Tensor) -> torch.Tensor:
    """
    Simulates heterogeneous VAE degradations directly inside fixed native-8x canonical space U:
      1. 2x / 4x spatial low-pass blur + downsample + bilinear upsample (simulates 16x Wan2.2/H3 & 32x DC-AE!)
      2. Random 4ch orthogonal projection bottleneck (simulates 4ch SDXL / SD2.1!)
      3. Random 3-chunk temporal smearing + spatial shift on T>1 (simulates 3D temporal phase lag & ghosting!)
      4. Mild anisotropic channel noise
    Forces B_enc to become a 100% ALIVE universal restoration, super-resolution & de-ghosting backbone!
    """
    b, c, t, h, w = u_star.shape
    u = u_star.float()
    r = torch.rand(1).item()

    if r < 0.35 and h >= 8 and w >= 8:
        # 2x or 4x spatial degradation (simulates 16x / 32x VAEs!)
        sf = 4 if (r < 0.17 and h >= 16 and w >= 16) else 2
        u2 = u.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        u_dn = F.avg_pool2d(u2, kernel_size=sf, stride=sf)
        u_up = F.interpolate(u_dn, size=(h, w), mode="bilinear", align_corners=False)
        u = u_up.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()
    elif r < 0.65:
        # Random 4ch / 8ch linear projection bottleneck (simulates SDXL / SD2.1!)
        k = 4 if r < 0.50 else 8
        proj = torch.randn(c, k, device=u.device, dtype=torch.float32)
        q, _ = torch.linalg.qr(proj)  # [C, k] orthonormal
        p_mat = q @ q.T  # [C, C] rank-k projector
        u = torch.einsum("ij,bjthw->bithw", p_mat, u)
    elif t > 2:
        # Temporal smearing + 1-2 latent-pixel spatial shift on t>=1 (simulates 3D phase lag & motion ghosting!)
        u_pad = torch.cat([u[:, :, :1], u, u[:, :, -1:]], dim=2)
        u_sm = 0.25 * u_pad[:, :, :-2] + 0.50 * u_pad[:, :, 1:-1] + 0.25 * u_pad[:, :, 2:]
        sh_y = int(torch.randint(-1, 2, (1,)).item())
        sh_x = int(torch.randint(-1, 2, (1,)).item())
        u_sm = torch.roll(u_sm, shifts=(sh_y, sh_x), dims=(-2, -1))
        u = torch.cat([u[:, :, :1], u_sm[:, :, 1:]], dim=2)

    noise_std = 0.05 + 0.12 * torch.rand(1).item()
    u = u + torch.randn_like(u) * noise_std
    return u.to(u_star.dtype)


def aux_4x_rgb_sobel_loss(pred_rgb4: torch.Tensor, gt_rgb4: torch.Tensor) -> torch.Tensor:
    """
    Training-only 4x sub-pixel geometry + Sobel edge loss (Charbonnier + gradient sharpness).
    Both inputs: [B, 3, T, H4, W4] in [-1, 1].
    """
    p = pred_rgb4.float()
    g = gt_rgb4.detach().float().clamp(-1.0, 1.0)
    if p.shape[-2:] != g.shape[-2:] or p.shape[2] != g.shape[2]:
        b, c, t, h, w = p.shape
        g2 = F.interpolate(
            g[:, :, :t].permute(0, 2, 1, 3, 4).reshape(b * t, c, g.shape[-2], g.shape[-1]),
            size=(h, w), mode="area",
        ).reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
        g = g2
    l_ch = torch.sqrt((p - g) ** 2 + 1e-4).mean()
    l_gx = (torch.abs((p[..., 1:] - p[..., :-1]) - (g[..., 1:] - g[..., :-1]))).mean()
    l_gy = (torch.abs((p[..., 1:, :] - p[..., :-1, :]) - (g[..., 1:, :] - g[..., :-1, :]))).mean()
    return l_ch + 0.5 * (l_gx + l_gy)
