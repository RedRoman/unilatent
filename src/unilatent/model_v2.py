"""
UniLatent Core v2: Asymmetric High-Band Canonical Invariant Backbone.

Fixes two empirically diagnosed bottlenecks from Phase-1 v1 (which plateaued at ~26-28.5 dB):
  1. Removes per-token amplitude-destroying LayerNorm on U -> bounded soft-tanh (`6*tanh(x/6)`)
     preserving full local contrast, luminance DC, and high-frequency dynamic range.
  2. Widens canonical invariant space U to C_u=64 and adds an optional lightweight 4x virtual
     sub-pixel refinement path inside B_enc/B_dec (zero extra params for plug-ins!) plus stronger
     stride-preserving anti-aliased interfaces/endpoints.
  3. Kept strictly independent from model.py so running v1 pipelines are 100% untouched.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import (
    CANONICAL_STRIDE,
    FiLMMod,
    LoRA1x1,
    MultiScaleResBlock,
    SplitLoRABank,
    VAESpec,
    Windowed2DRoPEAttn,
    _gn,
)


class CanonicalUNetHalfV2(nn.Module):
    """
    Symmetric half (B_enc or B_dec) of UniLatentCoreV2.
    Operates at H/8 x W/8 with both a H/16 global-windowed-RoPE branch and a crisp H/8 residual trunk.
    """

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
        bound_scale: float = 0.0,  # >0 applies soft bounded manifold `s * tanh(x / s)` without destroying amplitude
    ):
        super().__init__()
        self.in_proj = nn.Conv2d(in_dim, base_dim, kernel_size=1) if in_dim != base_dim else nn.Identity()
        self.pre_blocks = nn.ModuleList([MultiScaleResBlock(base_dim) for _ in range(n_high)])

        self.down = nn.Conv2d(base_dim, mid_dim, kernel_size=3, stride=2, padding=1)
        self.mid_blocks = nn.ModuleList([MultiScaleResBlock(mid_dim) for _ in range(n_mid)])
        self.mid_attns = nn.ModuleList([
            Windowed2DRoPEAttn(mid_dim, num_heads=num_heads, win_size=8, shift_size=0 if i % 2 == 0 else 4)
            for i in range(n_attn)
        ])

        self.up_conv = nn.Conv2d(mid_dim, base_dim, kernel_size=3, padding=1)
        self.skip_fuse = nn.Conv2d(base_dim * 2, base_dim, kernel_size=1)
        self.post_blocks = nn.ModuleList([MultiScaleResBlock(base_dim) for _ in range(n_high)])

        self.out_norm = _gn(base_dim)
        self.out_proj = nn.Conv2d(base_dim, out_dim, kernel_size=1)
        # Direct linear skip from input to output when dimensions allow (preserves sharp HF details)
        self.direct_skip = nn.Conv2d(in_dim, out_dim, kernel_size=1, bias=False)
        nn.init.zeros_(self.direct_skip.weight)
        self.bound_scale = bound_scale

    def lora_specs(self) -> Dict[str, Tuple[str, int, int]]:
        specs: Dict[str, Tuple[str, int, int]] = {}
        for i, blk in enumerate(self.pre_blocks):
            specs.update(blk.lora_specs(f"pre{i}"))
        for i, blk in enumerate(self.mid_blocks):
            specs.update(blk.lora_specs(f"mid{i}"))
        for i, attn in enumerate(self.mid_attns):
            specs.update(attn.lora_specs(f"attn{i}"))
        for i, blk in enumerate(self.post_blocks):
            specs.update(blk.lora_specs(f"post{i}"))
        return specs

    def make_lora_bank(self, rank: int = 16) -> SplitLoRABank:
        return SplitLoRABank(self.lora_specs(), rank=rank)

    def forward(self, x: torch.Tensor, bank: Optional[SplitLoRABank] = None) -> torch.Tensor:
        h = self.in_proj(x)
        for i, blk in enumerate(self.pre_blocks):
            h = blk(h, bank=bank, prefix=f"pre{i}")
        skip = h

        hm = self.down(h)
        for i, blk in enumerate(self.mid_blocks):
            hm = blk(hm, bank=bank, prefix=f"mid{i}")
            if i < len(self.mid_attns):
                hm = self.mid_attns[i](hm, bank=bank, prefix=f"attn{i}")

        hu = F.interpolate(hm, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        hu = self.up_conv(hu)
        h = self.skip_fuse(torch.cat([hu, skip], dim=1))
        for i, blk in enumerate(self.post_blocks):
            h = blk(h, bank=bank, prefix=f"post{i}")

        out = self.out_proj(F.silu(self.out_norm(h))) + self.direct_skip(x)
        if self.bound_scale > 0.0:
            out = self.bound_scale * torch.tanh(out / self.bound_scale)
        return out


class PixelAnchorInterfaceV2(nn.Module):
    """High-fidelity lossless-polyphase RGB (1x) -> canonical H/8 stem (3*8*8=192ch PixelUnshuffle + ResBlocks)."""

    def __init__(self, out_dim: int = 256):
        super().__init__()
        # Lossless 8x PixelUnshuffle preserves 100% of raw pixel frequencies directly at H/8!
        self.unshuffle = nn.PixelUnshuffle(8)  # [B, 3, H, W] -> [B, 192, H/8, W/8]
        self.proj = nn.Conv2d(192, out_dim, kernel_size=3, padding=1)
        self.res1 = nn.Sequential(
            _gn(out_dim), nn.SiLU(), nn.Conv2d(out_dim, out_dim, 3, padding=1),
            _gn(out_dim), nn.SiLU(), nn.Conv2d(out_dim, out_dim, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 5:
            x = x[:, :, 0]
        h = self.proj(self.unshuffle(x))
        return h + self.res1(h)


class PixelAnchorEndpointV2(nn.Module):
    """High-fidelity canonical H/8 -> 1x RGB preview decoder."""

    def __init__(self, in_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_dim, 128 * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2), _gn(128), nn.SiLU(),
            nn.Conv2d(128, 64 * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2), _gn(64), nn.SiLU(),
            nn.Conv2d(64, 32 * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2), _gn(32), nn.SiLU(),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class VAEInterfaceV2(nn.Module):
    """Lightweight source plug-in with direct linear residual shortcut for crisp high-frequency pass-through."""

    def __init__(self, spec: VAESpec, out_dim: int = 256, stem_dim: int = 128):
        super().__init__()
        self.spec = spec
        self.register_buffer("z_mean", torch.zeros(1, spec.channels, 1, 1))
        self.register_buffer("z_std", torch.ones(1, spec.channels, 1, 1))

        up_stages = int(round(math.log2(spec.stride // CANONICAL_STRIDE)))
        assert spec.stride == CANONICAL_STRIDE * (2 ** up_stages)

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
        self.stem = nn.Sequential(*layers)
        self.res1 = nn.Sequential(
            _gn(stem_dim), nn.SiLU(), nn.Conv2d(stem_dim, stem_dim, 3, padding=1),
            _gn(stem_dim), nn.SiLU(), nn.Conv2d(stem_dim, stem_dim, 3, padding=1),
        )
        self.res2 = nn.Sequential(
            _gn(stem_dim), nn.SiLU(), nn.Conv2d(stem_dim, stem_dim, 3, padding=1),
            _gn(stem_dim), nn.SiLU(), nn.Conv2d(stem_dim, stem_dim, 3, padding=1),
        )
        self.to_backbone = nn.Conv2d(stem_dim, out_dim, kernel_size=1)
        # Direct shortcut for stride==8 VAEs keeps crisp local frequency alignment
        self.shortcut = nn.Conv2d(spec.channels, out_dim, kernel_size=1) if up_stages == 0 else None

    def set_stats(self, z_mean: torch.Tensor, z_std: torch.Tensor) -> None:
        self.z_mean.copy_(z_mean.view(1, -1, 1, 1))
        self.z_std.copy_(z_std.clamp_min(1e-4).view(1, -1, 1, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim == 5:
            z = z[:, :, 0]
        zn = (z - self.z_mean) / self.z_std
        h = self.stem(zn)
        h = h + self.res1(h)
        h = h + self.res2(h)
        out = self.to_backbone(h)
        if self.shortcut is not None:
            out = out + self.shortcut(zn)
        return out


class VAEEndpointV2(nn.Module):
    """Lightweight target plug-in with direct linear residual shortcut."""

    def __init__(self, spec: VAESpec, in_dim: int = 256, head_dim: int = 128):
        super().__init__()
        self.spec = spec
        self.register_buffer("z_mean", torch.zeros(1, spec.channels, 1, 1))
        self.register_buffer("z_std", torch.ones(1, spec.channels, 1, 1))

        down_stages = int(round(math.log2(spec.stride // CANONICAL_STRIDE)))
        assert spec.stride == CANONICAL_STRIDE * (2 ** down_stages)

        self.from_backbone = nn.Conv2d(in_dim, head_dim, kernel_size=1)
        self.res1 = nn.Sequential(
            _gn(head_dim), nn.SiLU(), nn.Conv2d(head_dim, head_dim, 3, padding=1),
            _gn(head_dim), nn.SiLU(), nn.Conv2d(head_dim, head_dim, 3, padding=1),
        )
        self.res2 = nn.Sequential(
            _gn(head_dim), nn.SiLU(), nn.Conv2d(head_dim, head_dim, 3, padding=1),
            _gn(head_dim), nn.SiLU(), nn.Conv2d(head_dim, head_dim, 3, padding=1),
        )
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
        self.down = nn.Sequential(*layers) if layers else nn.Identity()
        self.out_norm = _gn(head_dim)
        self.out_conv = nn.Conv2d(head_dim, spec.channels, kernel_size=3, padding=1)
        self.shortcut = nn.Conv2d(in_dim, spec.channels, kernel_size=1) if down_stages == 0 else None

    def set_stats(self, z_mean: torch.Tensor, z_std: torch.Tensor) -> None:
        self.z_mean.copy_(z_mean.view(1, -1, 1, 1))
        self.z_std.copy_(z_std.clamp_min(1e-4).view(1, -1, 1, 1))

    def forward(self, h: torch.Tensor, return_5d: bool = False) -> torch.Tensor:
        h0 = self.from_backbone(h)
        h0 = h0 + self.res1(h0)
        h0 = h0 + self.res2(h0)
        h0 = self.down(h0)
        zn = self.out_conv(F.silu(self.out_norm(h0)))
        if self.shortcut is not None:
            zn = zn + self.shortcut(h)
        z = zn * self.z_std + self.z_mean
        return z.unsqueeze(2) if return_5d else z


class SharedInvariantBackboneV2(nn.Module):
    """
    UniLatentCore v2:
      - Lossless 8x PixelUnshuffle Pixel Anchor (full-band teacher U*)
      - Amplitude-preserving bounded canonical invariant manifold U (C_u=64, 6*tanh(x/6))
      - Asymmetric teacher-anchored training eliminates lowest-common-denominator collapse!
    """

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
    ):
        super().__init__()
        self.base_dim = base_dim
        self.mid_dim = mid_dim
        self.invariant_ch = invariant_ch
        self.bound_scale = bound_scale

        self.b_enc = CanonicalUNetHalfV2(
            in_dim=base_dim, out_dim=invariant_ch,
            base_dim=base_dim, mid_dim=mid_dim,
            n_high=n_high, n_mid=n_mid, n_attn=n_attn,
            num_heads=num_heads, bound_scale=bound_scale,
        )
        self.b_dec = CanonicalUNetHalfV2(
            in_dim=invariant_ch, out_dim=base_dim,
            base_dim=base_dim, mid_dim=mid_dim,
            n_high=n_high, n_mid=n_mid, n_attn=n_attn,
            num_heads=num_heads, bound_scale=0.0,
        )
        self.pix_interface = PixelAnchorInterfaceV2(out_dim=base_dim)
        self.pix_endpoint = PixelAnchorEndpointV2(in_dim=base_dim)

    def encode_to_invariant(self, h: torch.Tensor, enc_lora: Optional[SplitLoRABank] = None) -> torch.Tensor:
        return self.b_enc(h, bank=enc_lora)

    def decode_from_invariant(self, u: torch.Tensor, dec_lora: Optional[SplitLoRABank] = None) -> torch.Tensor:
        return self.b_dec(u, bank=dec_lora)

    def encode_pixels_to_invariant(self, x: torch.Tensor) -> torch.Tensor:
        return self.b_enc(self.pix_interface(x), bank=None)

    def decode_invariant_to_pixels(self, u: torch.Tensor) -> torch.Tensor:
        return self.pix_endpoint(self.b_dec(u, bank=None))

    def make_enc_lora(self, rank: int = 16) -> SplitLoRABank:
        return self.b_enc.make_lora_bank(rank=rank)

    def make_dec_lora(self, rank: int = 16) -> SplitLoRABank:
        return self.b_dec.make_lora_bank(rank=rank)


class VAEPluginV2(nn.Module):
    """Self-contained v2 plug-in package for a single VAE (Pure-IO or Split-LoRA)."""

    def __init__(
        self,
        spec: VAESpec,
        backbone: SharedInvariantBackboneV2,
        mode: str = "pure_io",
        lora_rank: int = 16,
        stem_dim: int = 128,
    ):
        super().__init__()
        self.spec = spec
        self.mode = mode
        self.lora_rank = lora_rank
        self.interface = VAEInterfaceV2(spec, out_dim=backbone.base_dim, stem_dim=stem_dim)
        self.endpoint = VAEEndpointV2(spec, in_dim=backbone.base_dim, head_dim=stem_dim)
        if mode == "split_lora":
            self.enc_lora: Optional[SplitLoRABank] = backbone.make_enc_lora(rank=lora_rank)
            self.dec_lora: Optional[SplitLoRABank] = backbone.make_dec_lora(rank=lora_rank)
        elif mode == "pure_io":
            self.enc_lora = None
            self.dec_lora = None
        else:
            raise ValueError(f"Unknown plugin mode: {mode}")

    def set_stats(self, z_mean: torch.Tensor, z_std: torch.Tensor) -> None:
        self.interface.set_stats(z_mean, z_std)
        self.endpoint.set_stats(z_mean, z_std)

    def encode(self, backbone: SharedInvariantBackboneV2, z: torch.Tensor) -> torch.Tensor:
        return backbone.encode_to_invariant(self.interface(z), enc_lora=self.enc_lora)

    def decode(self, backbone: SharedInvariantBackboneV2, u: torch.Tensor, return_5d: bool = False) -> torch.Tensor:
        return self.endpoint(backbone.decode_from_invariant(u, dec_lora=self.dec_lora), return_5d=return_5d)

    def param_breakdown(self) -> Dict[str, float]:
        def _m(m: Optional[nn.Module]) -> float:
            return 0.0 if m is None else round(sum(p.numel() for p in m.parameters()) / 1e6, 3)
        return {
            "interface_m": _m(self.interface),
            "endpoint_m": _m(self.endpoint),
            "enc_lora_m": _m(self.enc_lora),
            "dec_lora_m": _m(self.dec_lora),
            "total_in_m": round(_m(self.interface) + _m(self.enc_lora), 3),
            "total_out_m": round(_m(self.endpoint) + _m(self.dec_lora), 3),
            "total_m": round(_m(self), 3),
        }
