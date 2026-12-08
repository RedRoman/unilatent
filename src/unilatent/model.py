"""
UniLatent Core: Pretrained Invariant Latent Backbone + Lightweight Plug-In Interfaces/Endpoints.

Supports strict O(N) zero-shot cross-VAE transcoding, few-shot unseen-VAE onboarding,
and native in-latent cross-model compositing in a shared canonical invariant space U.

Two plug-in regimes on the EXACT SAME frozen pretrained backbone B = (B_enc, B_dec):
  1. Pure-IO:    only lightweight stride-adaptive Interface (phi_A) & Endpoint (psi_B) (~0.7-1.6M/side).
  2. Split-LoRA: lightweight I/O + decoupled low-rank internal modulation injected into
                 B_enc (source-only) and B_dec (target-only) (~2.5-4.5M/side total),
                 preserving 100% strict O(N) zero-shot composability across arbitrary (A, B) pairs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class VAESpec:
    name: str
    channels: int
    stride: int  # spatial stride relative to 1x RGB pixels: 8, 16, or 32


CANONICAL_STRIDE = 8


def _gn(channels: int, max_groups: int = 32) -> nn.GroupNorm:
    g = min(max_groups, channels)
    while channels % g != 0:
        g //= 2
    return nn.GroupNorm(g, channels)


def _build_rope_1d(length: int, dim: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    half = dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / max(half, 1)))
    pos = torch.arange(length, device=device, dtype=torch.float32)
    ang = pos[:, None] * inv_freq[None, :]
    ang = torch.cat([ang, ang], dim=-1)
    return ang.cos().to(dtype), ang.sin().to(dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


class LoRA1x1(nn.Module):
    """Zero-initialized low-rank adapter for Conv2d(1x1), Spatial Conv2d(3x3), or Linear layers."""

    def __init__(self, in_dim: int, out_dim: int, rank: int = 16, kind: str = "conv1x1"):
        super().__init__()
        self.rank = rank
        self.kind = kind
        self.scale = 1.0 / math.sqrt(max(rank, 1))
        if kind == "conv1x1":
            self.down = nn.Conv2d(in_dim, rank, kernel_size=1, bias=False)
            self.up = nn.Conv2d(rank, out_dim, kernel_size=1, bias=False)
        elif kind == "conv3x3":
            self.down = nn.Conv2d(in_dim, rank, kernel_size=3, padding=1, bias=False)
            self.up = nn.Conv2d(rank, out_dim, kernel_size=1, bias=False)
        elif kind == "linear":
            self.down = nn.Linear(in_dim, rank, bias=False)
            self.up = nn.Linear(rank, out_dim, bias=False)
        else:
            raise ValueError(f"Unknown LoRA kind: {kind}")
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x)) * self.scale


class FiLMMod(nn.Module):
    """Zero-initialized per-channel affine modulation (scale, shift)."""

    def __init__(self, channels: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + self.gamma) + self.beta


class SplitLoRABank(nn.Module):
    """Decoupled per-VAE internal modulation bank injected into EITHER B_enc OR B_dec."""

    def __init__(self, spec_map: Dict[str, Tuple[str, int, int]], rank: int = 16):
        super().__init__()
        self.rank = rank
        self.mods = nn.ModuleDict()
        for key, (kind, in_d, out_d) in spec_map.items():
            if kind == "film":
                self.mods[key] = FiLMMod(in_d)
            elif kind in ("conv1x1", "conv3x3", "linear"):
                self.mods[key] = LoRA1x1(in_d, out_d, rank=rank, kind=kind)
            else:
                raise ValueError(f"Unknown modulation kind: {kind}")

    def film(self, key: str, x: torch.Tensor) -> torch.Tensor:
        if key in self.mods:
            return self.mods[key](x)
        return x

    def delta(self, key: str, x: torch.Tensor) -> torch.Tensor:
        if key in self.mods:
            return self.mods[key](x)
        return torch.zeros_like(x)


class MultiScaleResBlock(nn.Module):
    """Translation-equivariant ConvNeXt-style multi-scale block + SwiGLU FFN + optional Split-LoRA/FiLM."""

    def __init__(self, channels: int, mlp_ratio: float = 1.5):
        super().__init__()
        self.channels = channels
        self.hid = max(64, int(round(channels * mlp_ratio / 32)) * 32)
        self.norm1 = _gn(channels)
        self.conv3 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.dw5 = nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels)
        self.pw_mix = nn.Conv2d(channels, channels, kernel_size=1)
        self.norm2 = _gn(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

        self.ffn_norm = _gn(channels)
        self.ffn_in = nn.Conv2d(channels, self.hid * 2, kernel_size=1)
        self.ffn_out = nn.Conv2d(self.hid, channels, kernel_size=1)
        nn.init.zeros_(self.ffn_out.weight)
        nn.init.zeros_(self.ffn_out.bias)

    def lora_specs(self, prefix: str) -> Dict[str, Tuple[str, int, int]]:
        return {
            f"{prefix}_film1": ("film", self.channels, self.channels),
            f"{prefix}_conv3": ("conv3x3", self.channels, self.channels),
            f"{prefix}_pw": ("conv1x1", self.channels, self.channels),
            f"{prefix}_film2": ("film", self.channels, self.channels),
            f"{prefix}_conv2": ("conv3x3", self.channels, self.channels),
            f"{prefix}_ffn_in": ("conv1x1", self.channels, self.hid * 2),
            f"{prefix}_ffn_out": ("conv1x1", self.hid, self.channels),
        }

    def forward(self, x: torch.Tensor, bank: Optional[SplitLoRABank] = None, prefix: str = "") -> torch.Tensor:
        h = self.norm1(x)
        if bank is not None:
            h = bank.film(f"{prefix}_film1", h)
        h = F.silu(h)
        h_dw = self.dw5(h)
        h_pw = self.pw_mix(h_dw)
        h_c3 = self.conv3(h)
        if bank is not None:
            h_pw = h_pw + bank.delta(f"{prefix}_pw", h_dw)
            h_c3 = h_c3 + bank.delta(f"{prefix}_conv3", h)
        h = h_c3 + h_pw
        h = self.norm2(h)
        if bank is not None:
            h = bank.film(f"{prefix}_film2", h)
        h_act = F.silu(h)
        h_c2 = self.conv2(h_act)
        if bank is not None:
            h_c2 = h_c2 + bank.delta(f"{prefix}_conv2", h_act)
        x = x + h_c2

        fn = self.ffn_norm(x)
        uv = self.ffn_in(fn)
        if bank is not None:
            uv = uv + bank.delta(f"{prefix}_ffn_in", fn)
        u, v = uv.chunk(2, dim=1)
        gated = F.silu(u) * v
        out = self.ffn_out(gated)
        if bank is not None:
            out = out + bank.delta(f"{prefix}_ffn_out", gated)
        return x + out


class Windowed2DRoPEAttn(nn.Module):
    """Resolution-agnostic O(HW) shifted windowed 2D-RoPE self-attention with optional Split-LoRA."""

    def __init__(self, dim: int, num_heads: int = 8, win_size: int = 8, shift_size: int = 0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert dim % num_heads == 0 and self.head_dim % 4 == 0
        self.win_size = win_size
        self.shift_size = shift_size

        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def lora_specs(self, prefix: str) -> Dict[str, Tuple[str, int, int]]:
        return {
            f"{prefix}_qkv": ("linear", self.dim, self.dim * 3),
            f"{prefix}_proj": ("linear", self.dim, self.dim),
        }

    def forward(self, x: torch.Tensor, bank: Optional[SplitLoRABank] = None, prefix: str = "") -> torch.Tensor:
        b, c, h, w = x.shape
        ws = self.win_size
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        xp = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h > 0 or pad_w > 0) else x
        hp, wp = xp.shape[2], xp.shape[3]

        if self.shift_size > 0 and hp > ws and wp > ws:
            xp = torch.roll(xp, shifts=(-self.shift_size, -self.shift_size), dims=(2, 3))

        # Partition windows: [B * nH * nW, ws*ws, C]
        nh, nw = hp // ws, wp // ws
        win = xp.view(b, c, nh, ws, nw, ws).permute(0, 2, 4, 3, 5, 1).reshape(b * nh * nw, ws * ws, c)

        h_norm = self.norm(win)
        qkv = self.qkv(h_norm)
        if bank is not None:
            qkv = qkv + bank.delta(f"{prefix}_qkv", h_norm)
        q, k, v = qkv.chunk(3, dim=-1)

        n_win = win.shape[0]
        q = q.view(n_win, ws, ws, self.num_heads, self.head_dim).permute(0, 3, 1, 2, 4)
        k = k.view(n_win, ws, ws, self.num_heads, self.head_dim).permute(0, 3, 1, 2, 4)
        v = v.view(n_win, ws * ws, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # RMSNorm on Q/K for stability across resolutions
        q = q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

        # Separable 2D-RoPE inside window
        half_hd = self.head_dim // 2
        cos_y, sin_y = _build_rope_1d(ws, half_hd, x.device, q.dtype)
        cos_x, sin_x = _build_rope_1d(ws, half_hd, x.device, q.dtype)
        qy, qx = q[..., :half_hd], q[..., half_hd:]
        ky, kx = k[..., :half_hd], k[..., half_hd:]
        qy = _apply_rope(qy, cos_y[None, None, :, None, :], sin_y[None, None, :, None, :])
        ky = _apply_rope(ky, cos_y[None, None, :, None, :], sin_y[None, None, :, None, :])
        qx = _apply_rope(qx, cos_x[None, None, None, :, :], sin_x[None, None, None, :, :])
        kx = _apply_rope(kx, cos_x[None, None, None, :, :], sin_x[None, None, None, :, :])

        q = torch.cat([qy, qx], dim=-1).reshape(n_win, self.num_heads, ws * ws, self.head_dim)
        k = torch.cat([ky, kx], dim=-1).reshape(n_win, self.num_heads, ws * ws, self.head_dim)

        scale = 1.0 / math.sqrt(self.head_dim)
        attn = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1).to(v.dtype)
        out = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(n_win, ws * ws, c)

        proj_out = self.proj(out)
        if bank is not None:
            proj_out = proj_out + bank.delta(f"{prefix}_proj", out)
        win = win + proj_out

        out_map = win.view(b, nh, nw, ws, ws, c).permute(0, 5, 1, 3, 2, 4).reshape(b, c, hp, wp)
        if self.shift_size > 0 and hp > ws and wp > ws:
            out_map = torch.roll(out_map, shifts=(self.shift_size, self.shift_size), dims=(2, 3))
        if pad_h > 0 or pad_w > 0:
            out_map = out_map[:, :, :h, :w]
        return out_map.contiguous()


class CanonicalUNetHalf(nn.Module):
    """
    One symmetric half (either B_enc or B_dec) of the Shared Invariant Backbone.
    Operates at canonical H/8 x W/8 grid with a H/16 x W/16 multi-scale windowed-RoPE bottleneck.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        base_dim: int = 256,
        mid_dim: int = 384,
        n_high: int = 2,
        n_mid: int = 3,
        n_attn: int = 2,
        num_heads: int = 8,
        normalize_out: bool = False,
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
        self.normalize_out = normalize_out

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

        out = self.out_proj(F.silu(self.out_norm(h)))
        if self.normalize_out:
            # Zero-mean unit-std per spatial token prevents trivial constant-offset collapse
            mean = out.mean(dim=1, keepdim=True)
            out_c = out - mean
            out = out_c * torch.rsqrt(out_c.pow(2).mean(dim=1, keepdim=True) + 1e-5)
        return out


class VAEInterface(nn.Module):
    """Lightweight source-side plug-in mapping ANY VAE latent (8x/16x/32x) -> canonical H/8 feature grid."""

    def __init__(self, spec: VAESpec, out_dim: int = 256, stem_dim: int = 128):
        super().__init__()
        self.spec = spec
        self.register_buffer("z_mean", torch.zeros(1, spec.channels, 1, 1))
        self.register_buffer("z_std", torch.ones(1, spec.channels, 1, 1))

        up_stages = int(round(math.log2(spec.stride // CANONICAL_STRIDE)))
        assert spec.stride == CANONICAL_STRIDE * (2 ** up_stages), f"Unsupported stride {spec.stride}"

        layers: List[nn.Module] = [
            nn.Conv2d(spec.channels, stem_dim, kernel_size=3, padding=1),
            _gn(stem_dim),
            nn.SiLU(),
        ]
        cur_dim = stem_dim
        for s in range(up_stages):
            # Anti-aliased progressive 2x PixelShuffle unpacking (32x -> 16x -> 8x)
            next_dim = stem_dim
            layers += [
                nn.Conv2d(cur_dim, next_dim * 4, kernel_size=3, padding=1),
                nn.PixelShuffle(2),
                _gn(next_dim),
                nn.SiLU(),
                nn.Conv2d(next_dim, next_dim, kernel_size=3, padding=1),
                _gn(next_dim),
                nn.SiLU(),
            ]
            cur_dim = next_dim
        self.stem = nn.Sequential(*layers)
        self.res1 = nn.Sequential(
            _gn(cur_dim), nn.SiLU(), nn.Conv2d(cur_dim, cur_dim, 3, padding=1),
            _gn(cur_dim), nn.SiLU(), nn.Conv2d(cur_dim, cur_dim, 3, padding=1),
        )
        self.res2 = nn.Sequential(
            _gn(cur_dim), nn.SiLU(), nn.Conv2d(cur_dim, cur_dim, 3, padding=1),
            _gn(cur_dim), nn.SiLU(), nn.Conv2d(cur_dim, cur_dim, 3, padding=1),
        )
        self.to_backbone = nn.Conv2d(cur_dim, out_dim, kernel_size=1)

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
        return self.to_backbone(h)


class VAEEndpoint(nn.Module):
    """Lightweight target-side plug-in mapping canonical H/8 feature grid -> ANY target VAE latent."""

    def __init__(self, spec: VAESpec, in_dim: int = 256, head_dim: int = 128):
        super().__init__()
        self.spec = spec
        self.register_buffer("z_mean", torch.zeros(1, spec.channels, 1, 1))
        self.register_buffer("z_std", torch.ones(1, spec.channels, 1, 1))

        down_stages = int(round(math.log2(spec.stride // CANONICAL_STRIDE)))
        assert spec.stride == CANONICAL_STRIDE * (2 ** down_stages), f"Unsupported stride {spec.stride}"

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
        cur_dim = head_dim
        for s in range(down_stages):
            layers += [
                nn.PixelUnshuffle(2),
                nn.Conv2d(cur_dim * 4, head_dim, kernel_size=3, padding=1),
                _gn(head_dim),
                nn.SiLU(),
                nn.Conv2d(head_dim, head_dim, kernel_size=3, padding=1),
                _gn(head_dim),
                nn.SiLU(),
            ]
            cur_dim = head_dim
        self.down = nn.Sequential(*layers) if layers else nn.Identity()
        self.out_norm = _gn(cur_dim)
        self.out_conv = nn.Conv2d(cur_dim, spec.channels, kernel_size=3, padding=1)

    def set_stats(self, z_mean: torch.Tensor, z_std: torch.Tensor) -> None:
        self.z_mean.copy_(z_mean.view(1, -1, 1, 1))
        self.z_std.copy_(z_std.clamp_min(1e-4).view(1, -1, 1, 1))

    def forward(self, h: torch.Tensor, return_5d: bool = False) -> torch.Tensor:
        h = self.from_backbone(h)
        h = h + self.res1(h)
        h = h + self.res2(h)
        h = self.down(h)
        zn = self.out_conv(F.silu(self.out_norm(h)))
        z = zn * self.z_std + self.z_mean
        return z.unsqueeze(2) if return_5d else z


class PixelAnchorInterface(nn.Module):
    """Lightweight RGB (1x) -> canonical H/8 feature grid anchor stem (shares B_enc!)."""

    def __init__(self, out_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1),
            _gn(64), nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            _gn(128), nn.SiLU(),
            nn.Conv2d(128, 192, kernel_size=3, stride=2, padding=1),
            _gn(192), nn.SiLU(),
            nn.Conv2d(192, out_dim, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 5:
            x = x[:, :, 0]
        return self.net(x)


class PixelAnchorEndpoint(nn.Module):
    """Lightweight canonical H/8 feature grid -> fast 1x RGB preview decoder (for grounding & instant UI preview)."""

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


class SharedInvariantBackbone(nn.Module):
    """
    Pretrained Foundation Latent Backbone B = (B_enc, B_dec) + Canonical Pixel Anchor.
    Maps any registered or newly onboarded VAE into/out of a shared canonical invariant space U.
    """

    def __init__(
        self,
        base_dim: int = 256,
        mid_dim: int = 384,
        invariant_ch: int = 32,
        n_high: int = 2,
        n_mid: int = 3,
        n_attn: int = 2,
        num_heads: int = 8,
    ):
        super().__init__()
        self.base_dim = base_dim
        self.mid_dim = mid_dim
        self.invariant_ch = invariant_ch

        self.b_enc = CanonicalUNetHalf(
            in_dim=base_dim, out_dim=invariant_ch,
            base_dim=base_dim, mid_dim=mid_dim,
            n_high=n_high, n_mid=n_mid, n_attn=n_attn,
            num_heads=num_heads, normalize_out=True,
        )
        self.b_dec = CanonicalUNetHalf(
            in_dim=invariant_ch, out_dim=base_dim,
            base_dim=base_dim, mid_dim=mid_dim,
            n_high=n_high, n_mid=n_mid, n_attn=n_attn,
            num_heads=num_heads, normalize_out=False,
        )
        self.pix_interface = PixelAnchorInterface(out_dim=base_dim)
        self.pix_endpoint = PixelAnchorEndpoint(in_dim=base_dim)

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


class VAEPlugin(nn.Module):
    """Self-contained plug-in package for a single VAE (either Pure-IO or Split-LoRA)."""

    def __init__(
        self,
        spec: VAESpec,
        backbone: SharedInvariantBackbone,
        mode: str = "pure_io",
        lora_rank: int = 16,
        stem_dim: int = 128,
    ):
        super().__init__()
        self.spec = spec
        self.mode = mode
        self.lora_rank = lora_rank
        self.interface = VAEInterface(spec, out_dim=backbone.base_dim, stem_dim=stem_dim)
        self.endpoint = VAEEndpoint(spec, in_dim=backbone.base_dim, head_dim=stem_dim)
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

    def encode(self, backbone: SharedInvariantBackbone, z: torch.Tensor) -> torch.Tensor:
        return backbone.encode_to_invariant(self.interface(z), enc_lora=self.enc_lora)

    def decode(self, backbone: SharedInvariantBackbone, u: torch.Tensor, return_5d: bool = False) -> torch.Tensor:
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


class PairwiseFromScratchNet(nn.Module):
    """
    Fair single-pair from-scratch baseline sharing the EXACT same architectural building blocks,
    configurable to match either plugin budget (~5M) or full backbone budget (~20M).
    """

    def __init__(
        self,
        src_spec: VAESpec,
        tgt_spec: VAESpec,
        base_dim: int = 128,
        mid_dim: int = 192,
        n_high: int = 2,
        n_mid: int = 3,
        n_attn: int = 2,
        num_heads: int = 4,
        stem_dim: int = 96,
    ):
        super().__init__()
        self.src_if = VAEInterface(src_spec, out_dim=base_dim, stem_dim=stem_dim)
        self.core = CanonicalUNetHalf(
            in_dim=base_dim, out_dim=base_dim,
            base_dim=base_dim, mid_dim=mid_dim,
            n_high=n_high, n_mid=n_mid, n_attn=n_attn,
            num_heads=num_heads, normalize_out=False,
        )
        self.tgt_ep = VAEEndpoint(tgt_spec, in_dim=base_dim, head_dim=stem_dim)

    def set_stats(self, src_mean, src_std, tgt_mean, tgt_std):
        self.src_if.set_stats(src_mean, src_std)
        self.tgt_ep.set_stats(tgt_mean, tgt_std)

    def forward(self, z_src: torch.Tensor, return_5d: bool = False) -> torch.Tensor:
        return self.tgt_ep(self.core(self.src_if(z_src)), return_5d=return_5d)


class DCT48LightAdapter(nn.Module):
    """Matched-budget lightweight adapter mapping VAE <-> Zero-Param 2D YCbCr-DCT48 (O(N) ablation)."""

    def __init__(self, spec: VAESpec, is_encoder: bool, dim: int = 160, n_blocks: int = 3):
        super().__init__()
        self.spec = spec
        self.is_encoder = is_encoder
        self.dct_spec = VAESpec("dct48", channels=48, stride=8)
        if is_encoder:
            self.inp = VAEInterface(spec, out_dim=dim, stem_dim=96)
            self.out = VAEEndpoint(self.dct_spec, in_dim=dim, head_dim=96)
        else:
            self.inp = VAEInterface(self.dct_spec, out_dim=dim, stem_dim=96)
            self.out = VAEEndpoint(spec, in_dim=dim, head_dim=96)
        self.blocks = nn.ModuleList([MultiScaleResBlock(dim, mlp_ratio=1.25) for _ in range(n_blocks)])

    def forward(self, x: torch.Tensor, return_5d: bool = False) -> torch.Tensor:
        h = self.inp(x)
        for blk in self.blocks:
            h = blk(h)
        return self.out(h, return_5d=return_5d)
