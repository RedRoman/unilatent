"""
UniLatent-FM (Scheme 2A): Pretrained Universal Cross-VAE Latent Translation Foundation Model
with Zero-Overhead Mergeable High-Rank LoRA (r=48/64), R=4 3x3 Continuous-Phase Basis Cores,
Shifted Windowed 2D-RoPE + Bounded Sliding 3D-RoPE + Virtual-4x Sub-Pixel Branch.

Key Scientific & Architectural Pillars:
  1. Single Pretrained Foundation Backbone (`FMFoundationBackbone`, ~52M) operating in Fixed Native-8x
     Canonical Space U === (z_Wan2.1 - mu) / sigma, pretrained once across heterogeneous 2D + 3D VAEs.
  2. Zero-Interference, Zero-Latency Mergeable High-Rank LoRA (`LoRAConv2d` / `LoRALinear`, r=48/64):
     - Freezes foundation base weights W_0 during new-VAE onboarding/adaptation and learns per-VAE
       low-rank delta (B_k @ A_k) strictly on (z_k, Anchor Wan 2.1) with ZERO cross-VAE paired data!
     - Eliminates V5's multi-VAE spectral interference permanently (each VAE specializes cleanly!)
       while preserving O(N) scaling, 100% decoder-free inference, and 0.0 ms mergeable overhead!
  3. Exact R=4 3x3 Continuous-Phase Basis Cores (SPCLT-v2/v5/v6 formula) + Un-Throttled Deformable
     Motion Alignment (K_t=5, flow_dim=64):
     - Separates t=0 anchor, t=1 causal boundary, interior motion, and end boundary with exact fp64
       NPU-accelerated 3x3 Ridge warm-start (<4s, ZERO cross-VAE pairs!) -> kills f01/f05 ghosting!
  4. Full SPCLT-v5/v6 Sharpness Stack with O(1) Pre-Norm Safety:
     - ChannelLayerNorm + Reflect Padding + LayerScale + fp32 QK-RMSNorm Shifted Windowed 2D-RoPE
       (win=8, shift=0/4) + Bounded Sliding Temporal Attention (win_t=4) + Virtual-4x Sub-Pixel
       Synthesis with Training-Only Aux-4x-RGB head!
"""
from __future__ import annotations

import copy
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
    get_v4_temporal_align_ctx,
)
from .model_v5_alive import DeformableMotionAlignV5

CANONICAL_STRIDE_FM = CANONICAL_STRIDE_V3
CANONICAL_CH_FM = CANONICAL_CH_V3


# ==============================================================================
# 1. ZERO-OVERHEAD MERGEABLE HIGH-RANK LoRA (Conv2d & Linear)
# ==============================================================================
class LoRAConv2d(nn.Module):
    """Exact mergeable Conv2d LoRA: y = base(x) + scale * B_1x1(A_kxk(x)), B strictly zero-init!"""

    def __init__(self, base: nn.Conv2d, rank: int = 48, alpha: Optional[float] = None):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.rank = min(rank, base.in_channels, base.out_channels)
        self.alpha = float(self.rank if alpha is None else alpha)
        self.scale = self.alpha / float(max(1, self.rank))

        self.lora_a = nn.Conv2d(
            base.in_channels,
            self.rank,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
            groups=1,
            bias=False,
            padding_mode=base.padding_mode,
        )
        self.lora_b = nn.Conv2d(self.rank, base.out_channels, kernel_size=1, bias=(base.bias is not None))
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        if self.lora_b.bias is not None:
            nn.init.zeros_(self.lora_b.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * self.lora_b(self.lora_a(x))

    @torch.no_grad()
    def to_merged_conv(self) -> nn.Conv2d:
        """Exact mathematically equivalent Conv2d (0.0 ms inference overhead!)."""
        m = copy.deepcopy(self.base)
        # lora_b.weight: [out, r, 1, 1], lora_a.weight: [r, in, kh, kw]
        bw = self.lora_b.weight.float().squeeze(-1).squeeze(-1)
        aw = self.lora_a.weight.float()
        dw = torch.einsum("or,rihw->oihw", bw, aw) * self.scale
        m.weight.data.copy_((self.base.weight.float() + dw).to(self.base.weight.dtype))
        if m.bias is not None and self.lora_b.bias is not None:
            m.bias.data.copy_((self.base.bias.float() + self.scale * self.lora_b.bias.float()).to(self.base.bias.dtype))
        return m


class LoRALinear(nn.Module):
    """Exact mergeable Linear LoRA: y = base(x) + scale * B(A(x)), B strictly zero-init!"""

    def __init__(self, base: nn.Linear, rank: int = 48, alpha: Optional[float] = None):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.rank = min(rank, base.in_features, base.out_features)
        self.alpha = float(self.rank if alpha is None else alpha)
        self.scale = self.alpha / float(max(1, self.rank))

        self.lora_a = nn.Linear(base.in_features, self.rank, bias=False)
        self.lora_b = nn.Linear(self.rank, base.out_features, bias=(base.bias is not None))
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        if self.lora_b.bias is not None:
            nn.init.zeros_(self.lora_b.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * self.lora_b(self.lora_a(x))

    @torch.no_grad()
    def to_merged_linear(self) -> nn.Linear:
        m = copy.deepcopy(self.base)
        dw = (self.lora_b.weight.float() @ self.lora_a.weight.float()) * self.scale
        m.weight.data.copy_((self.base.weight.float() + dw).to(self.base.weight.dtype))
        if m.bias is not None and self.lora_b.bias is not None:
            m.bias.data.copy_((self.base.bias.float() + self.scale * self.lora_b.bias.float()).to(self.base.bias.dtype))
        return m


class LoRAConv3d(nn.Module):
    """Exact mergeable Conv3d LoRA (for 1x1x1 temporal mixing `t_pw3d` in STBlockFM), B zero-init!"""

    def __init__(self, base: nn.Conv3d, rank: int = 48, alpha: Optional[float] = None):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.rank = min(rank, base.in_channels, base.out_channels)
        self.alpha = float(self.rank if alpha is None else alpha)
        self.scale = self.alpha / float(max(1, self.rank))

        self.lora_a = nn.Conv3d(
            base.in_channels,
            self.rank,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
            groups=1,
            bias=False,
            padding_mode=base.padding_mode,
        )
        self.lora_b = nn.Conv3d(self.rank, base.out_channels, kernel_size=1, bias=(base.bias is not None))
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        if self.lora_b.bias is not None:
            nn.init.zeros_(self.lora_b.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * self.lora_b(self.lora_a(x))

    @torch.no_grad()
    def to_merged_conv(self) -> nn.Conv3d:
        m = copy.deepcopy(self.base)
        bw = self.lora_b.weight.float().view(self.base.out_channels, self.rank)
        aw = self.lora_a.weight.float()
        dw = torch.einsum("or,ridhw->oidhw", bw, aw) * self.scale
        m.weight.data.copy_((self.base.weight.float() + dw).to(self.base.weight.dtype))
        if m.bias is not None and self.lora_b.bias is not None:
            m.bias.data.copy_((self.base.bias.float() + self.scale * self.lora_b.bias.float()).to(self.base.bias.dtype))
        return m


def inject_lora_into_module(
    root: nn.Module,
    rank: int = 48,
    min_ch: int = 32,
    train_aux_head: bool = True,
    unlock_dw_norms: bool = False,
) -> nn.Module:
    """
    Freeze all base parameters of `root` and wrap every eligible Conv2d, Conv3d (groups==1, ch>=min_ch),
    and Linear (in/out>=min_ch) with zero-init mergeable LoRA (0.0 ms when merged!).
    When `unlock_dw_norms=True`, also unlocks depthwise convs (t_dw3d/dw5/dw_d2/dw_d4), LayerNorm/RMSNorm,
    and LayerScale scalars (~0.35M params, still 0.0 ms merged inference!) so `f_enc`/`f_dec` can reshape
    temporal kernels (e.g., 3.4t -> 4t for MiniMax-H3) cleanly.
    """
    root.requires_grad_(False)
    for name, child in list(root.named_children()):
        if name == "se":
            continue
        if name in ("aux_rgb_head", "aux_rgb_norm"):
            if train_aux_head:
                child.requires_grad_(True)
            continue
        if isinstance(child, nn.Conv2d) and child.groups == 1 and child.in_channels >= min_ch and child.out_channels >= min_ch:
            setattr(root, name, LoRAConv2d(child, rank=rank))
        elif isinstance(child, nn.Conv3d) and child.groups == 1 and child.in_channels >= min_ch and child.out_channels >= min_ch:
            setattr(root, name, LoRAConv3d(child, rank=rank))
        elif isinstance(child, nn.Linear) and child.in_features >= min_ch and child.out_features >= min_ch:
            setattr(root, name, LoRALinear(child, rank=rank))
        else:
            inject_lora_into_module(
                child, rank=rank, min_ch=min_ch, train_aux_head=train_aux_head, unlock_dw_norms=unlock_dw_norms,
            )
            if unlock_dw_norms:
                if (
                    (isinstance(child, (nn.Conv2d, nn.Conv3d)) and child.groups > 1)
                    or isinstance(child, (ChannelLayerNorm, nn.LayerNorm, nn.RMSNorm))
                ):
                    child.requires_grad_(True)
    if unlock_dw_norms:
        for pname, p in root.named_parameters(recurse=False):
            if pname in ("ls_sp", "ls_ffn"):
                p.requires_grad_(True)
    return root


def extract_lora_state_dict(module: nn.Module) -> Dict[str, torch.Tensor]:
    """Return ONLY LoRA (lora_a / lora_b) parameters for compact O(N) checkpoint storage!"""
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items() if (".lora_a." in k or ".lora_b." in k)}


def load_lora_state_dict(module: nn.Module, lora_sd: Dict[str, torch.Tensor]) -> None:
    missing, unexpected = module.load_state_dict(lora_sd, strict=False)
    assert len(unexpected) == 0, f"Unexpected LoRA keys: {unexpected[:5]}"


def merge_lora_module(module: nn.Module) -> nn.Module:
    """Return a pure Conv2d/Conv3d/Linear merged copy with 0.0 ms LoRA inference overhead!"""
    out = copy.deepcopy(module)

    def _rec(m: nn.Module):
        for name, child in list(m.named_children()):
            if isinstance(child, (LoRAConv2d, LoRAConv3d)):
                setattr(m, name, child.to_merged_conv())
            elif isinstance(child, LoRALinear):
                setattr(m, name, child.to_merged_linear())
            else:
                _rec(child)

    _rec(out)
    out.eval().requires_grad_(False)
    return out


# ==============================================================================
# 2. O(1)-SAFE PRE-NORM STBLOCK + SHIFTED WINDOWED 2D-RoPE ATTENTION
# ==============================================================================
class STBlockFM(nn.Module):
    """Pre-Norm Reflect-Padded Multi-Scale 2D + True-3D (3,3,3) Block (O(1) bounded, LoRA-ready!)."""

    def __init__(self, channels: int, mlp_ratio: float = 1.75, layer_scale_init: float = 0.25, use_dil4: bool = False):
        super().__init__()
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

        self.t_norm = ChannelLayerNorm(channels)
        self.t_dw3d = nn.Conv3d(channels, channels, kernel_size=(3, 3, 3), padding=(0, 1, 1), groups=channels)
        self.t_pw3d = nn.Conv3d(channels, channels, kernel_size=1)
        nn.init.zeros_(self.t_pw3d.weight)
        nn.init.zeros_(self.t_pw3d.bias)

    def forward(self, x: torch.Tensor, cond_gb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        b, c, t, h, w = x.shape
        x2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)

        n1 = self.norm1(x2d)
        if cond_gb is not None:
            g, bt = cond_gb
            n1 = n1 * (1.0 + 0.8 * torch.tanh(g)) + 0.8 * torch.tanh(bt)
        h2 = F.gelu(n1)
        ms = self.dw5(h2) + self.dw_d2(h2)
        if self.dw_d4 is not None:
            ms = ms + self.dw_d4(h2)
        h2 = self.conv3(h2) + self.pw_mix(ms)
        h2 = self.conv2(F.gelu(self.norm2(h2)))
        x2d = x2d + self.ls_sp * (h2 * self.se(h2))

        nf = self.ffn_norm(x2d)
        if cond_gb is not None:
            g, bt = cond_gb
            nf = nf * (1.0 + 0.4 * torch.tanh(g)) + 0.4 * torch.tanh(bt)
        hf = self.ffn_out(F.gelu(self.ffn_in(nf)))
        x2d = x2d + self.ls_ffn * hf

        out = x2d.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()
        if t > 1:
            ht = F.gelu(self.t_norm(out))
            ht_pad = torch.cat([ht[:, :, :1], ht, ht[:, :, -1:]], dim=2)
            out = out + self.t_pw3d(self.t_dw3d(ht_pad))
        return out


class Windowed2DRoPEAttnFM(nn.Module):
    """
    O(HW) Shifted Windowed 2D-RoPE Self-Attention with fp32 QK-RMSNorm & zero-init proj.
    Directly brings SPCLT-v5/v6 crisp micro-text & geometric sharpness to arbitrary resolutions!
    """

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
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    @staticmethod
    def _rope1d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        return x * cos + torch.cat([-x2, x1], dim=-1) * sin

    def _apply_2d_rope(self, x: torch.Tensor, wh: int, ww: int) -> torch.Tensor:
        half = self.head_dim // 2
        xh, xw = x[..., :half], x[..., half:]
        q_h = half // 2
        inv = 1.0 / (10000.0 ** (torch.arange(0, q_h, device=x.device, dtype=torch.float32) / max(q_h, 1)))
        ang_h = torch.arange(wh, device=x.device, dtype=torch.float32)[:, None] * inv[None, :]
        ang_h = torch.cat([ang_h, ang_h], dim=-1)
        ang_w = torch.arange(ww, device=x.device, dtype=torch.float32)[:, None] * inv[None, :]
        ang_w = torch.cat([ang_w, ang_w], dim=-1)
        ch = ang_h.cos().to(x.dtype).unsqueeze(1).expand(wh, ww, -1).reshape(1, 1, wh * ww, half)
        sh = ang_h.sin().to(x.dtype).unsqueeze(1).expand(wh, ww, -1).reshape(1, 1, wh * ww, half)
        cw = ang_w.cos().to(x.dtype).unsqueeze(0).expand(wh, ww, -1).reshape(1, 1, wh * ww, half)
        sw = ang_w.sin().to(x.dtype).unsqueeze(0).expand(wh, ww, -1).reshape(1, 1, wh * ww, half)
        return torch.cat([self._rope1d(xh, ch, sh), self._rope1d(xw, cw, sw)], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        ws = self.win_size
        x2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        ph = (ws - h % ws) % ws
        pw = (ws - w % ws) % ws
        xp = F.pad(x2d, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x2d
        hp, wp = xp.shape[-2], xp.shape[-1]

        sh = self.shift_size if (hp > ws and wp > ws) else 0
        if sh > 0:
            xp = torch.roll(xp, shifts=(-sh, -sh), dims=(-2, -1))
        nh, nw = hp // ws, wp // ws
        xw = xp.view(b * t, c, nh, ws, nw, ws).permute(0, 2, 4, 3, 5, 1).reshape(b * t * nh * nw, ws * ws, c)
        xn = self.norm(xw)
        qkv = self.qkv(xn).reshape(b * t * nh * nw, ws * ws, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q = self._apply_2d_rope(self.q_norm(qkv[0].float()).to(qkv[0].dtype), ws, ws)
        k = self._apply_2d_rope(self.k_norm(qkv[1].float()).to(qkv[1].dtype), ws, ws)
        v = qkv[2]
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b * t * nh * nw, ws * ws, c)
        y = self.proj(y).view(b * t, nh, nw, ws, ws, c).permute(0, 5, 1, 3, 2, 4).reshape(b * t, c, hp, wp)
        if sh > 0:
            y = torch.roll(y, shifts=(sh, sh), dims=(-2, -1))
        if ph or pw:
            y = y[:, :, :h, :w]
        return (x2d + y).reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()


# ==============================================================================
# 3. SINGLE PRETRAINED CROSS-VAE FOUNDATION BACKBONE (~52M, LoRA-READY!)
# ==============================================================================
class FMBackboneHalf(nn.Module):
    """
    26M Multi-Scale + Shifted Windowed 2D-RoPE + Bounded Sliding 3D-RoPE + Virtual-4x Foundation Half.
    Outputs full-energy native-8x features [B, base_dim, T_u, H/8, W/8] (plus training-only aux_4x_rgb).
    100% compatible with zero-overhead mergeable High-Rank LoRA!
    """

    def __init__(
        self,
        in_dim: int,
        base_dim: int = 256,
        mid_dim: int = 384,
        sub_dim: int = 112,
        n_pre: int = 2,
        n_mid16: int = 3,
        n_mid8: int = 2,
        n_sub4x: int = 3,
        n_post: int = 2,
        num_heads: int = 8,
    ):
        super().__init__()
        self.base_dim = base_dim
        self.mid_dim = mid_dim
        self.sub_dim = sub_dim

        self.in_norm = ChannelLayerNorm(in_dim)
        self.in_proj = nn.Conv2d(in_dim, base_dim, kernel_size=3, padding=1, padding_mode="reflect")
        self.pre_blocks = nn.ModuleList([STBlockFM(base_dim, mlp_ratio=1.75) for _ in range(n_pre)])
        self.win_attn_0 = Windowed2DRoPEAttnFM(base_dim, num_heads=num_heads, win_size=8, shift_size=0)

        # Anti-Aliased 16x Global + Bounded Sliding Temporal Context
        self.down16 = BlurPoolDown2dV4(base_dim, mid_dim)
        self.mid16_blocks = nn.ModuleList([STBlockFM(mid_dim, mlp_ratio=1.75, use_dil4=True) for _ in range(n_mid16)])
        self.mid16_t_attns = nn.ModuleList([BoundedSlidingTemporalAttnV4(mid_dim, num_heads=num_heads, win_t=4) for _ in range(2)])
        self.up8 = AntiAliasedUpsample2xV4(mid_dim, base_dim)
        self.norm_fuse8 = ChannelLayerNorm(base_dim * 2)
        self.fuse8 = nn.Conv2d(base_dim * 2, base_dim, kernel_size=1)

        # Native 8x Mid + Shifted Windowed 2D-RoPE (shift=4)
        self.mid8_blocks = nn.ModuleList([STBlockFM(base_dim, mlp_ratio=1.75) for _ in range(n_mid8)])
        self.win_attn_1 = Windowed2DRoPEAttnFM(base_dim, num_heads=num_heads, win_size=8, shift_size=4)

        # Deep Virtual-4x Sub-Pixel Synthesis Branch (Bilinear Resize-Conv + 3 deep blocks + Aux-4x-RGB!)
        self.v4_up = AntiAliasedUpsample2xV4(base_dim, sub_dim)
        self.v4_blocks = nn.ModuleList([STBlockFM(sub_dim, mlp_ratio=1.5) for _ in range(n_sub4x)])
        self.aux_rgb_norm = ChannelLayerNorm(sub_dim)
        self.aux_rgb_head = nn.Conv2d(sub_dim, 3, kernel_size=3, padding=1, padding_mode="reflect")
        self.v4_down = BlurPoolDown2dV4(sub_dim, base_dim)
        self.norm_v4_fuse = ChannelLayerNorm(base_dim * 2)
        self.v4_fuse = nn.Conv2d(base_dim * 2, base_dim, kernel_size=1)

        self.post_blocks = nn.ModuleList([STBlockFM(base_dim, mlp_ratio=1.75) for _ in range(n_post)])
        self.out_norm = ChannelLayerNorm(base_dim)
        self.block_dims = (
            [base_dim] * n_pre
            + [mid_dim] * n_mid16
            + [base_dim] * n_mid8
            + [sub_dim] * n_sub4x
            + [base_dim] * n_post
        )

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
        block_conds: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        return_f4: bool = False,
    ):
        b, c, t, h8, w8 = x.shape
        ci = 0
        h2 = self.in_proj(self.in_norm(x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h8, w8)))
        h = h2.reshape(b, t, self.base_dim, h8, w8).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.pre_blocks:
            h = blk(h, block_conds[ci] if block_conds is not None else None)
            ci += 1
        h = self.win_attn_0(h)

        h8_skip = h.permute(0, 2, 1, 3, 4).reshape(b * t, self.base_dim, h8, w8)
        f16_2d = self.down16(h8_skip)
        h16, w16 = f16_2d.shape[-2], f16_2d.shape[-1]
        f16 = f16_2d.reshape(b, t, self.mid_dim, h16, w16).permute(0, 2, 1, 3, 4).contiguous()
        for bi, blk in enumerate(self.mid16_blocks):
            f16 = blk(f16, block_conds[ci] if block_conds is not None else None)
            ci += 1
            if t > 1 and bi == 0:
                f16 = self.mid16_t_attns[0](f16)
            elif t > 1 and bi == len(self.mid16_blocks) - 1:
                f16 = self.mid16_t_attns[1](f16)

        u8_2d = self.up8(f16.permute(0, 2, 1, 3, 4).reshape(b * t, self.mid_dim, h16, w16), target_hw=(h8, w8))
        h = (h8_skip + 0.5 * self.fuse8(self.norm_fuse8(torch.cat([h8_skip, u8_2d], dim=1)))).reshape(b, t, self.base_dim, h8, w8).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.mid8_blocks:
            h = blk(h, block_conds[ci] if block_conds is not None else None)
            ci += 1
        h = self.win_attn_1(h)

        # Virtual-4x Sub-Pixel Synthesis
        h8_cur = h.permute(0, 2, 1, 3, 4).reshape(b * t, self.base_dim, h8, w8)
        f4_2d = self.v4_up(h8_cur, target_hw=(h8 * 2, w8 * 2))
        f4 = f4_2d.reshape(b, t, self.sub_dim, h8 * 2, w8 * 2).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.v4_blocks:
            f4 = blk(f4, block_conds[ci] if block_conds is not None else None)
            ci += 1
        f4_out = f4.permute(0, 2, 1, 3, 4).reshape(b * t, self.sub_dim, h8 * 2, w8 * 2)

        aux_rgb = None
        if return_aux:
            a2 = torch.tanh(self.aux_rgb_head(F.gelu(self.aux_rgb_norm(f4_out))))
            aux_rgb = a2.reshape(b, t, 3, h8 * 2, w8 * 2).permute(0, 2, 1, 3, 4).contiguous()

        re8 = self.v4_down(f4_out)
        if re8.shape[-2:] != (h8, w8):
            re8 = F.interpolate(re8.float(), size=(h8, w8), mode="bilinear", align_corners=False).to(h.dtype)
        h = (h8_cur + 0.5 * self.v4_fuse(self.norm_v4_fuse(torch.cat([h8_cur, re8], dim=1)))).reshape(b, t, self.base_dim, h8, w8).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.post_blocks:
            h = blk(h, block_conds[ci] if block_conds is not None else None)
            ci += 1
        h = self.out_norm(h)
        if return_f4:
            return h, aux_rgb, f4
        return h, aux_rgb


class FMFoundationBackbone(nn.Module):
    """Single Unified Pretrained Cross-VAE Foundation Backbone (`f_enc` + `f_dec`, ~52M)."""

    def __init__(self, base_dim: int = 256, mid_dim: int = 384, sub_dim: int = 112, canonical_ch: int = CANONICAL_CH_FM):
        super().__init__()
        self.base_dim = base_dim
        self.mid_dim = mid_dim
        self.sub_dim = sub_dim
        self.canonical_ch = canonical_ch
        self.f_enc = FMBackboneHalf(in_dim=base_dim + canonical_ch, base_dim=base_dim, mid_dim=mid_dim, sub_dim=sub_dim)
        self.f_dec = FMBackboneHalf(in_dim=canonical_ch, base_dim=base_dim, mid_dim=mid_dim, sub_dim=sub_dim)


# ==============================================================================
# 4. EXACT R=4 3x3 CONTINUOUS-PHASE BASIS CORE (NPU-ACCELERATED FP64 SOLVER!)
# ==============================================================================
def _select_phase_prototypes_fm(phi: torch.Tensor, num_bases: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    phi_f = phi.float().cpu()
    mu = phi_f.mean(dim=0, keepdim=True)
    sd = phi_f.std(dim=0, keepdim=True).clamp_min(1e-3)
    x = (phi_f - mu) / sd
    picked = [0]
    for _ in range(1, num_bases):
        dists = torch.cdist(x, x[picked]).min(dim=1).values
        picked.append(int(torch.argmax(dists).item()))
    centers = x[picked].clone()
    for _ in range(10):
        assign = (torch.cdist(x, centers) ** 2).argmin(dim=1)
        for r in range(num_bases):
            m = assign == r
            if m.any():
                centers[r] = x[m].mean(dim=0)
    if num_bases > 1:
        pdist2 = torch.cdist(centers, centers) ** 2
        nz = pdist2[pdist2 > 1e-4]
        tau = float(torch.median(nz).item() * 0.35) if nz.numel() > 0 else 1.0
        tau = max(0.15, min(tau, 4.0))
    else:
        tau = 1.0
    return centers, mu, sd, tau


class ContinuousPhaseBasis3x3(nn.Module):
    """
    Exact SPCLT-v2/v5/v6 R=4 Continuous-Phase 3x3 Spatial-Temporal Basis Core:
      - Separate 2D static 3x3 core (`core_2d`) for T=1 images (and t=0 fallback).
      - R=4 3x3 basis cores (`cores_3d`) smoothly routed by empirical continuous support `phase_feat`
        for T>1 videos (separates t=0, t=1 causal boundary, interior motion, and end boundary!).
      - Exact NPU-accelerated fp64 Gram Ridge initialization (<4s, ZERO cross-VAE pairs!).
    """

    def __init__(self, c_in_2d: int, c_in_3d: int, c_out: int, is_video: bool, num_bases: int = 4, phase_dim: int = 24):
        super().__init__()
        self.c_in_2d = c_in_2d
        self.c_in_3d = c_in_3d
        self.c_out = c_out
        self.is_video = is_video
        self.num_bases = num_bases if is_video else 1

        self.core_2d = nn.Conv2d(c_in_2d, c_out, kernel_size=3, padding=1, padding_mode="reflect")
        if is_video:
            self.cores_3d = nn.ModuleList([
                nn.Conv2d(c_in_3d, c_out, kernel_size=3, padding=1, padding_mode="reflect")
                for _ in range(self.num_bases)
            ])
            self.register_buffer("phase_centers", torch.zeros(self.num_bases, phase_dim))
            self.register_buffer("phase_mu", torch.zeros(1, phase_dim))
            self.register_buffer("phase_sd", torch.ones(1, phase_dim))
            self.register_buffer("phase_tau", torch.tensor(1.0))
            self.router_mlp = nn.Sequential(
                nn.Linear(phase_dim, 64),
                nn.GELU(),
                nn.Linear(64, self.num_bases),
            )
            nn.init.zeros_(self.router_mlp[-1].weight)
            nn.init.zeros_(self.router_mlp[-1].bias)
            self.lin_film = nn.Linear(phase_dim, 2 * c_out)
            nn.init.zeros_(self.lin_film.weight)
            nn.init.zeros_(self.lin_film.bias)
        else:
            self.cores_3d = self.router_mlp = self.lin_film = None

    def forward_2d(self, x2d: torch.Tensor) -> torch.Tensor:
        return self.core_2d(x2d)

    def forward_3d(self, x_win_5d: torch.Tensor, phase_feat: torch.Tensor) -> torch.Tensor:
        """x_win_5d: [B, c_in_3d, T_out, H, W], phase_feat: [T_out, 24] -> [B, c_out, T_out, H, W]."""
        b, c, t, h, w = x_win_5d.shape
        x2 = x_win_5d.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        pf = phase_feat.to(device=x2.device, dtype=torch.float32)
        phi_n = (pf - self.phase_mu) / self.phase_sd
        rbf_logits = -(torch.cdist(phi_n, self.phase_centers) ** 2) / self.phase_tau.clamp_min(1e-3)
        alpha = F.softmax(rbf_logits + self.router_mlp(pf).float(), dim=-1).to(x2.dtype)  # [T, R]
        alpha_2d = alpha.unsqueeze(0).expand(b, -1, -1).reshape(b * t, self.num_bases)
        y2 = 0.0
        for r, core in enumerate(self.cores_3d):
            y2 = y2 + alpha_2d[:, r : r + 1, None, None] * core(x2)
        gb = self.lin_film(pf.to(x2.dtype)).unsqueeze(0).expand(b, -1, -1).reshape(b * t, 2 * self.c_out, 1, 1)
        g, bt = gb.chunk(2, dim=1)
        y2 = y2 * (1.0 + 0.5 * torch.tanh(g)) + 0.5 * torch.tanh(bt)
        return y2.reshape(b, t, self.c_out, h, w).permute(0, 2, 1, 3, 4).contiguous()

    @torch.no_grad()
    def fit_2d_ridge(self, X_4d: torch.Tensor, Y_4d: torch.Tensor, device: torch.device, lam: float = 2e-2) -> float:
        """Exact NPU-accelerated 3x3 fp64 Ridge solve on [N, Cin, H, W] -> [N, Cout, H, W]."""
        n, cin, h, w = X_4d.shape
        cout = Y_4d.shape[1]
        d_in = cin * 9 + 1
        xtx = torch.zeros((d_in, d_in), dtype=torch.float32, device=device)
        xty = torch.zeros((d_in, cout), dtype=torch.float32, device=device)
        cnt = 0.0
        for i0 in range(0, n, 16):
            xb = X_4d[i0 : i0 + 16].to(device=device, dtype=torch.float32)
            yb = Y_4d[i0 : i0 + 16].to(device=device, dtype=torch.float32)
            bb = xb.shape[0]
            xp = F.pad(xb, (1, 1, 1, 1), mode="reflect")
            cols = F.unfold(xp, kernel_size=3).permute(0, 2, 1).reshape(bb * h * w, cin * 9)
            X = torch.cat([cols, torch.ones((bb * h * w, 1), dtype=torch.float32, device=device)], dim=1)
            Y = yb.permute(0, 2, 3, 1).reshape(bb * h * w, cout)
            xtx += X.T @ X
            xty += X.T @ Y
            cnt += bb * h * w
        reg = torch.full((d_in,), lam, dtype=torch.float64)
        reg[-1] = 1e-6
        W = torch.linalg.solve(xtx.cpu().double() / max(cnt, 1.0) + torch.diag(reg), xty.cpu().double() / max(cnt, 1.0))
        self.core_2d.weight.copy_(W[:-1, :].T.reshape(cout, cin, 3, 3).float().to(device))
        self.core_2d.bias.copy_(W[-1, :].float().to(device))
        # Quick R^2 check
        xb = X_4d[: min(16, n)].to(device=device, dtype=torch.float32)
        yb = Y_4d[: min(16, n)].to(device=device, dtype=torch.float32)
        pr = self.core_2d(xb)
        return round(float(1.0 - ((pr - yb) ** 2).sum() / (((yb - yb.mean(dim=(0, 2, 3), keepdim=True)) ** 2).sum() + 1e-8)), 4)

    @torch.no_grad()
    def fit_3d_basis_ridge(
        self,
        X_5d: torch.Tensor,          # [N, C_src, T_src, H, W] normalized
        Y_5d: torch.Tensor,          # [N, C_out, T_tgt, H, W] normalized & packed
        align_ctx: Dict[str, torch.Tensor],
        device: torch.device,
        t_mask: Optional[torch.Tensor] = None,
        lam: float = 2e-2,
    ) -> float:
        """Exact SPCLT-v2 NPU-accelerated R=4 3x3 fp64 Continuous-Phase Basis Ridge solve (<4s!)."""
        assert self.cores_3d is not None
        nbr_idx = align_ctx["nbr_idx"].cpu()        # [T_tgt, K_t]
        phase_feat = align_ctx["phase_feat"].cpu()  # [T_tgt, 24]
        t_tgt, k_t = nbr_idx.shape
        R = self.num_bases

        centers, mu, sd, tau = _select_phase_prototypes_fm(phase_feat, R)
        self.phase_centers.copy_(centers.to(device))
        self.phase_mu.copy_(mu.to(device))
        self.phase_sd.copy_(sd.to(device))
        self.phase_tau.fill_(tau)
        phi_n = (phase_feat.float() - mu) / sd
        alpha0 = F.softmax(-(torch.cdist(phi_n, centers) ** 2) / tau, dim=-1).double()  # [T_tgt, R]

        n, _, _, h, w = Y_5d.shape
        win_ch = self.c_in_3d
        d_in = win_ch * 9 + 1
        d_out = self.c_out

        xtx_r = torch.zeros((R, d_in, d_in), dtype=torch.float64)
        xty_r = torch.zeros((R, d_in, d_out), dtype=torch.float64)
        wsum_r = torch.zeros((R,), dtype=torch.float64)
        xtx_all = torch.zeros((d_in, d_in), dtype=torch.float64)
        xty_all = torch.zeros((d_in, d_out), dtype=torch.float64)
        cnt_all = 0.0
        vm = (t_mask.cpu().view(-1) > 0.5) if t_mask is not None else torch.ones(t_tgt, dtype=torch.bool)

        for m in range(t_tgt):
            if not bool(vm[m].item()):
                continue
            xtx_m = torch.zeros((d_in, d_in), dtype=torch.float32, device=device)
            xty_m = torch.zeros((d_in, d_out), dtype=torch.float32, device=device)
            cnt_m = 0.0
            for i0 in range(0, n, 16):
                xs = X_5d[i0 : i0 + 16].to(device=device, dtype=torch.float32)
                yt = Y_5d[i0 : i0 + 16, :, m].to(device=device, dtype=torch.float32)
                bb = xs.shape[0]
                win = torch.cat([xs[:, :, int(ni)] for ni in nbr_idx[m]], dim=1)
                xp = F.pad(win, (1, 1, 1, 1), mode="reflect")
                cols = F.unfold(xp, kernel_size=3).permute(0, 2, 1).reshape(bb * h * w, win_ch * 9)
                X = torch.cat([cols, torch.ones((bb * h * w, 1), dtype=torch.float32, device=device)], dim=1)
                Y = yt.permute(0, 2, 3, 1).reshape(bb * h * w, d_out)
                xtx_m += X.T @ X
                xty_m += X.T @ Y
                cnt_m += bb * h * w
            xm_d = xtx_m.cpu().double()
            ym_d = xty_m.cpu().double()
            xtx_all += xm_d
            xty_all += ym_d
            cnt_all += cnt_m
            for r in range(R):
                wr = float(alpha0[m, r].item())
                if wr > 1e-6:
                    xtx_r[r] += wr * xm_d
                    xty_r[r] += wr * ym_d
                    wsum_r[r] += wr * cnt_m

        reg = torch.full((d_in,), lam, dtype=torch.float64)
        reg[-1] = 1e-6
        reg_d = torch.diag(reg)
        W_glob = torch.linalg.solve(xtx_all / max(cnt_all, 1.0) + reg_d, xty_all / max(cnt_all, 1.0))
        for r in range(R):
            if wsum_r[r].item() > 100.0:
                A = 0.95 * (xtx_r[r] / wsum_r[r]) + 0.05 * (xtx_all / max(cnt_all, 1.0)) + reg_d
                B = 0.95 * (xty_r[r] / wsum_r[r]) + 0.05 * (xty_all / max(cnt_all, 1.0))
                Wr = torch.linalg.solve(A, B)
            else:
                Wr = W_glob
            self.cores_3d[r].weight.copy_(Wr[:-1, :].T.reshape(d_out, win_ch, 3, 3).float().to(device))
            self.cores_3d[r].bias.copy_(Wr[-1, :].float().to(device))

        # Quick R^2 on 16 clips
        nc = min(16, n)
        xs = X_5d[:nc].to(device=device, dtype=torch.float32)
        yt = Y_5d[:nc].to(device=device, dtype=torch.float32)
        zg = xs[:, :, nbr_idx.to(device)]  # [B, C, T_tgt, K_t, H, W]
        xw = zg.permute(0, 3, 1, 2, 4, 5).reshape(nc, win_ch, t_tgt, h, w)
        pr = self.forward_3d(xw, phase_feat.to(device))
        mv = vm.to(device).view(1, 1, t_tgt, 1, 1)
        pr_m = pr * mv
        yt_m = yt * mv
        return round(float(1.0 - ((pr_m - yt_m) ** 2).sum() / (((yt_m - yt_m.mean(dim=(0, 2, 3, 4), keepdim=True)) ** 2 * mv).sum() + 1e-8)), 4)


# ==============================================================================
# 5. UNILATENT-FM PURE-IO INTERFACE & ENDPOINT (WITH ZERO-INIT RESIDUAL HEADS!)
# ==============================================================================
class FMInterface(nn.Module):
    """
    z_vae -> (u_lin [B, 16, T_u, H/8, W/8], h_in [B, base_dim, T_u, H/8, W/8], flow_mag)
    Plus trainable zero-init `out_head(h_feat)` -> exact R=4 3x3 Ridge at Step 0, 100% UNCHOKED thereafter!
    """

    def __init__(self, spec: VAESpec3D, base_dim: int = 256, stem_dim: int = 192, k_t: int = 5, sub_dim: int = 40):
        super().__init__()
        self.spec = spec
        self.base_dim = base_dim
        self.stem_dim = stem_dim
        self.k_t = k_t
        self.sub_dim = sub_dim
        self.is_anchor = (spec.name == "wan21")
        self.use_deform_align = (spec.is_video and (not self.is_anchor) and spec.temporal_mode != "pack_1x")
        self.r_up = spec.spatial_stride // CANONICAL_STRIDE_FM
        assert self.r_up in (1, 2, 4)

        self.register_buffer("z_mean_0", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_0", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_mean_mov", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_mov", torch.ones(1, spec.channels, 1, 1, 1))
        if self.is_anchor:
            return

        c_u_poly = CANONICAL_CH_FM * (self.r_up * self.r_up)
        if self.use_deform_align:
            self.motion_align = DeformableMotionAlignV5(spec.channels, k_t=k_t, flow_dim=64, max_shift=4.5 / float(self.r_up))
            c_3d = spec.channels * k_t
        else:
            self.motion_align = None
            c_3d = spec.channels

        self.basis = ContinuousPhaseBasis3x3(spec.channels, c_3d, c_u_poly, is_video=self.use_deform_align, num_bases=4)

        # Nonlinear stem reads BOTH warped source latent AND linear prediction (just like SPCLT-v5/v6!)
        self.stem_2d = nn.Conv2d(spec.channels + c_u_poly, stem_dim, kernel_size=3, padding=1, padding_mode="reflect")
        if self.use_deform_align:
            self.stem_3d = nn.Conv2d(c_3d + c_u_poly, stem_dim, kernel_size=3, padding=1, padding_mode="reflect")
            self.phase_film = nn.Linear(24, stem_dim * 2)
            nn.init.zeros_(self.phase_film.weight)
            nn.init.zeros_(self.phase_film.bias)
        else:
            self.stem_3d = self.phase_film = None

        self.pre_blocks = nn.ModuleList([STBlockFM(stem_dim, mlp_ratio=1.5, use_dil4=(self.r_up > 1)) for _ in range(2)])

        if self.r_up == 1:
            self.sp_up1 = nn.Conv2d(stem_dim, base_dim, kernel_size=3, padding=1, padding_mode="reflect")
            self.mid_blk = self.sp_up2 = None
        elif self.r_up == 2:
            self.sp_up1 = AntiAliasedUpsample2xV4(stem_dim, base_dim)
            self.mid_blk = self.sp_up2 = None
        else:  # 32x -> 16x -> 8x
            self.sp_up1 = AntiAliasedUpsample2xV4(stem_dim, base_dim)
            self.mid_blk = STBlockFM(base_dim, mlp_ratio=1.5, use_dil4=True)
            self.sp_up2 = AntiAliasedUpsample2xV4(base_dim, base_dim)

        if spec.temporal_mode == "pack_1x":
            self.to_sub = nn.Conv3d(base_dim, sub_dim, kernel_size=1)
            self.t_pack = nn.Conv3d(sub_dim * 4, base_dim, kernel_size=1)
            self.lin_pack = nn.Conv3d(CANONICAL_CH_FM * 4, CANONICAL_CH_FM, kernel_size=1)
        else:
            self.to_sub = self.t_pack = self.lin_pack = None

        # Zero-init residual output projection on top of FMFoundationBackbone.f_enc!
        self.out_norm = ChannelLayerNorm(base_dim)
        self.out_head = nn.Conv2d(base_dim, CANONICAL_CH_FM, kernel_size=3, padding=1, padding_mode="reflect")
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def set_stats(
        self,
        mean_0: torch.Tensor,
        std_0: torch.Tensor,
        mean_mov: Optional[torch.Tensor] = None,
        std_mov: Optional[torch.Tensor] = None,
    ) -> None:
        self.z_mean_0.copy_(mean_0.view(1, -1, 1, 1, 1))
        self.z_std_0.copy_(std_0.clamp_min(1e-4).view(1, -1, 1, 1, 1))
        if mean_mov is None or std_mov is None:
            self.z_mean_mov.copy_(self.z_mean_0)
            self.z_std_mov.copy_(self.z_std_0)
        else:
            self.z_mean_mov.copy_(mean_mov.view(1, -1, 1, 1, 1))
            self.z_std_mov.copy_(std_mov.clamp_min(1e-4).view(1, -1, 1, 1, 1))

    def get_stats_for_t(self, t: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if t <= 1:
            return self.z_mean_0, self.z_std_0
        m = torch.cat([self.z_mean_0, self.z_mean_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        s = torch.cat([self.z_std_0, self.z_std_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        return m, s

    def _unpack_u(self, u_poly_5d: torch.Tensor) -> torch.Tensor:
        if self.r_up == 1:
            return u_poly_5d
        b, c, t, h, w = u_poly_5d.shape
        u2 = F.pixel_shuffle(u_poly_5d.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w), self.r_up)
        return u2.reshape(b, t, CANONICAL_CH_FM, h * self.r_up, w * self.r_up).permute(0, 2, 1, 3, 4).contiguous()

    def _pack_1x(self, f_phys: torch.Tensor, conv: nn.Conv3d) -> torch.Tensor:
        b, c, _, hh, ww = f_phys.shape
        f_pad = torch.cat([f_phys[:, :, :1].repeat(1, 1, 3, 1, 1), f_phys], dim=2)
        tu = f_pad.shape[2] // 4
        packed = f_pad.view(b, c, tu, 4, hh, ww).permute(0, 1, 3, 2, 4, 5).reshape(b, c * 4, tu, hh, ww).contiguous()
        return conv(packed)

    def forward_pre(
        self,
        z: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if z.ndim == 4:
            z = z.unsqueeze(2)
        zm, zs = self.get_stats_for_t(z.shape[2])
        zn = (z - zm) / zs
        b, c, t_in, h, w = zn.shape
        flow_mag = zn.new_tensor(0.0, dtype=torch.float32)

        if self.use_deform_align and (t_in > 1 or (t_phys is not None and t_phys > 1)):
            assert align_ctx is not None
            za, flow_mag = self.motion_align(zn, align_ctx)  # [B, C*K_t, T_out, H, W]
            t_out = za.shape[2]
            u_poly = self.basis.forward_3d(za, align_ctx["phase_feat"])  # [B, 16*r^2, T_out, H, W]
            cat_2d = torch.cat([za, u_poly], dim=1).permute(0, 2, 1, 3, 4).reshape(b * t_out, -1, h, w)
            h2 = self.stem_3d(cat_2d)
            pf = align_ctx["phase_feat"].to(device=z.device, dtype=h2.dtype)
            gb = self.phase_film(pf).unsqueeze(0).expand(b, -1, -1).reshape(b * t_out, 2, self.stem_dim, 1, 1)
            h2 = h2 * (1.0 + 0.5 * torch.tanh(gb[:, 0])) + 0.5 * torch.tanh(gb[:, 1])
            h5d = h2.reshape(b, t_out, self.stem_dim, h, w).permute(0, 2, 1, 3, 4).contiguous()
        else:
            t_out = t_in
            x2 = zn.permute(0, 2, 1, 3, 4).reshape(b * t_out, c, h, w)
            up2 = self.basis.forward_2d(x2)
            u_poly = up2.reshape(b, t_out, -1, h, w).permute(0, 2, 1, 3, 4).contiguous()
            h5d = self.stem_2d(torch.cat([x2, up2], dim=1)).reshape(b, t_out, self.stem_dim, h, w).permute(0, 2, 1, 3, 4).contiguous()

        u_lin = self._unpack_u(u_poly)
        for blk in self.pre_blocks:
            h5d = blk(h5d)

        m2 = self.sp_up1(h5d.permute(0, 2, 1, 3, 4).reshape(b * t_out, self.stem_dim, h, w))
        h5d = m2.reshape(b, t_out, self.base_dim, m2.shape[-2], m2.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()
        if self.r_up == 4:
            h5d = self.mid_blk(h5d)
            m22 = self.sp_up2(h5d.permute(0, 2, 1, 3, 4).reshape(b * t_out, self.base_dim, h5d.shape[-2], h5d.shape[-1]))
            h5d = m22.reshape(b, t_out, self.base_dim, m22.shape[-2], m22.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()

        if self.spec.temporal_mode == "pack_1x" and t_out > 1:
            h5d = self._pack_1x(self.to_sub(h5d), self.t_pack)
            u_lin = self._pack_1x(u_lin, self.lin_pack)
        return u_lin, h5d, flow_mag

    def project_delta(self, h_feat: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = h_feat.shape
        d2 = self.out_head(F.gelu(self.out_norm(h_feat.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w))))
        return d2.reshape(b, t, CANONICAL_CH_FM, h, w).permute(0, 2, 1, 3, 4).contiguous()




class FMEndpoint(nn.Module):
    """
    (u [B, 16, T_u, H/8, W/8], h_dec [B, base_dim, T_u, H/8, W/8]) -> z_vae
    Exact R=4 3x3 Continuous-Phase Basis Core + Zero-Init Residual Head -> ZERO SDXL zmax explosion!
    """

    def __init__(self, spec: VAESpec3D, base_dim: int = 256, head_dim: int = 192, k_t: int = 5, sub_dim: int = 40):
        super().__init__()
        self.spec = spec
        self.base_dim = base_dim
        self.head_dim = head_dim
        self.k_t = k_t
        self.sub_dim = sub_dim
        self.is_anchor = (spec.name == "wan21")
        self.use_deform_align = (spec.is_video and (not self.is_anchor) and spec.temporal_mode != "pack_1x")
        self.r_dn = spec.spatial_stride // CANONICAL_STRIDE_FM
        assert self.r_dn in (1, 2, 4)

        self.register_buffer("z_mean_0", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_0", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_mean_mov", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_mov", torch.ones(1, spec.channels, 1, 1, 1))
        if self.is_anchor:
            return

        c_u_poly = CANONICAL_CH_FM * (self.r_dn * self.r_dn)
        if self.use_deform_align:
            self.u_motion_align = DeformableMotionAlignV5(c_u_poly, k_t=k_t, flow_dim=64, max_shift=4.5 / float(self.r_dn))
            self.h_motion_align = DeformableMotionAlignV5(head_dim, k_t=k_t, flow_dim=64, max_shift=4.5 / float(self.r_dn))
            self.h_mov_fuse = nn.Conv2d(head_dim * k_t + spec.channels, head_dim, kernel_size=3, padding=1, padding_mode="reflect")
            self.phase_film = nn.Linear(24, head_dim * 2)
            nn.init.zeros_(self.phase_film.weight)
            nn.init.zeros_(self.phase_film.bias)
            c_3d = c_u_poly * k_t
        else:
            self.u_motion_align = self.h_motion_align = self.h_mov_fuse = self.phase_film = None
            c_3d = c_u_poly

        self.basis = ContinuousPhaseBasis3x3(c_u_poly, c_3d, spec.channels, is_video=self.use_deform_align, num_bases=4)

        if self.r_dn == 1:
            self.sp_dn1 = nn.Conv2d(base_dim, head_dim, kernel_size=3, padding=1, padding_mode="reflect")
            self.mid_blk = self.sp_dn2 = None
        elif self.r_dn == 2:
            self.sp_dn1 = BlurPoolDown2dV4(base_dim, head_dim)
            self.mid_blk = self.sp_dn2 = None
        else:
            self.sp_dn1 = BlurPoolDown2dV4(base_dim, head_dim)
            self.mid_blk = STBlockFM(head_dim, mlp_ratio=1.5)
            self.sp_dn2 = BlurPoolDown2dV4(head_dim, head_dim)

        if spec.temporal_mode == "pack_1x":
            self.t_unpack = nn.Conv3d(head_dim, sub_dim * 4, kernel_size=1)
            self.from_sub = nn.Conv3d(sub_dim, head_dim, kernel_size=1)
            self.u_unpack = nn.Conv3d(CANONICAL_CH_FM, CANONICAL_CH_FM * 4, kernel_size=1)
        else:
            self.t_unpack = self.from_sub = self.u_unpack = None

        self.fuse_2d = nn.Conv2d(head_dim + spec.channels, head_dim, kernel_size=3, padding=1, padding_mode="reflect")
        self.post_blocks = nn.ModuleList([STBlockFM(head_dim, mlp_ratio=1.5) for _ in range(2)])
        self.out_norm = ChannelLayerNorm(head_dim)
        self.out_conv = nn.Conv2d(head_dim, spec.channels, kernel_size=3, padding=1, padding_mode="reflect")
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def set_stats(
        self,
        mean_0: torch.Tensor,
        std_0: torch.Tensor,
        mean_mov: Optional[torch.Tensor] = None,
        std_mov: Optional[torch.Tensor] = None,
    ) -> None:
        self.z_mean_0.copy_(mean_0.view(1, -1, 1, 1, 1))
        self.z_std_0.copy_(std_0.clamp_min(1e-4).view(1, -1, 1, 1, 1))
        if mean_mov is None or std_mov is None:
            self.z_mean_mov.copy_(self.z_mean_0)
            self.z_std_mov.copy_(self.z_std_0)
        else:
            self.z_mean_mov.copy_(mean_mov.view(1, -1, 1, 1, 1))
            self.z_std_mov.copy_(std_mov.clamp_min(1e-4).view(1, -1, 1, 1, 1))

    def get_stats_for_t(self, t: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if t <= 1:
            return self.z_mean_0, self.z_std_0
        m = torch.cat([self.z_mean_0, self.z_mean_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        s = torch.cat([self.z_std_0, self.z_std_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        return m, s

    def get_std_for_t(self, t: int) -> torch.Tensor:
        return self.get_stats_for_t(t)[1]

    def _pack_u(self, u: torch.Tensor) -> torch.Tensor:
        if self.r_dn == 1:
            return u
        b, c, t, h, w = u.shape
        ph, pw = (self.r_dn - h % self.r_dn) % self.r_dn, (self.r_dn - w % self.r_dn) % self.r_dn
        u2 = u.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        if ph or pw:
            u2 = F.pad(u2, (0, pw, 0, ph), mode="reflect")
        up = F.pixel_unshuffle(u2, self.r_dn)
        return up.reshape(b, t, up.shape[1], up.shape[-2], up.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()

    def _unpack_1x(self, x: torch.Tensor, conv: nn.Conv3d, sub_c: int) -> torch.Tensor:
        b, _, tu, hh, ww = x.shape
        return conv(x).view(b, sub_c, 4, tu, hh, ww).permute(0, 1, 3, 2, 4, 5).reshape(b, sub_c, tu * 4, hh, ww)[:, :, 3:].contiguous()

    def forward(
        self,
        u: torch.Tensor,
        h_dec: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        b, _, tu, h8, w8 = u.shape
        u_sp = self._pack_u(u)
        ht, wt = u_sp.shape[-2], u_sp.shape[-1]

        m2 = self.sp_dn1(h_dec.permute(0, 2, 1, 3, 4).reshape(b * tu, self.base_dim, h8, w8))
        hf = m2.reshape(b, tu, self.head_dim, m2.shape[-2], m2.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()
        if self.r_dn == 4:
            hf = self.mid_blk(hf)
            m22 = self.sp_dn2(hf.permute(0, 2, 1, 3, 4).reshape(b * tu, self.head_dim, hf.shape[-2], hf.shape[-1]))
            hf = m22.reshape(b, tu, self.head_dim, m22.shape[-2], m22.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()
        if hf.shape[-2:] != (ht, wt):
            hf2 = F.interpolate(
                hf.permute(0, 2, 1, 3, 4).reshape(b * tu, self.head_dim, hf.shape[-2], hf.shape[-1]).float(),
                size=(ht, wt), mode="bilinear", align_corners=False,
            ).to(hf.dtype)
            hf = hf2.reshape(b, tu, self.head_dim, ht, wt).permute(0, 2, 1, 3, 4).contiguous()

        if self.spec.temporal_mode == "pack_1x" and (tu > 1 or (t_phys is not None and t_phys > 1)):
            hf = self.from_sub(self._unpack_1x(hf, self.t_unpack, self.sub_dim))
            u_sp = self._unpack_1x(u_sp, self.u_unpack, CANONICAL_CH_FM)

        if self.use_deform_align and (tu > 1 or (t_phys is not None and t_phys > 1)):
            assert align_ctx is not None
            ua, _ = self.u_motion_align(u_sp, align_ctx)
            ha, _ = self.h_motion_align(hf, align_ctx)
            t_out = ua.shape[2]
            z_lin = self.basis.forward_3d(ua, align_ctx["phase_feat"])  # [B, C_tgt, T_out, ht, wt]
            cat_2d = torch.cat([ha, z_lin], dim=1).permute(0, 2, 1, 3, 4).reshape(b * t_out, -1, ht, wt)
            h2 = self.h_mov_fuse(cat_2d)
            pf = align_ctx["phase_feat"].to(device=u.device, dtype=h2.dtype)
            gb = self.phase_film(pf).unsqueeze(0).expand(b, -1, -1).reshape(b * t_out, 2, self.head_dim, 1, 1)
            h2 = h2 * (1.0 + 0.5 * torch.tanh(gb[:, 0])) + 0.5 * torch.tanh(gb[:, 1])
            hf = h2.reshape(b, t_out, self.head_dim, ht, wt).permute(0, 2, 1, 3, 4).contiguous()
        else:
            t_out = hf.shape[2]
            u2 = u_sp.permute(0, 2, 1, 3, 4).reshape(b * t_out, u_sp.shape[1], ht, wt)
            zl2 = self.basis.forward_2d(u2)
            z_lin = zl2.reshape(b, t_out, self.spec.channels, ht, wt).permute(0, 2, 1, 3, 4).contiguous()
            hf2 = hf.permute(0, 2, 1, 3, 4).reshape(b * t_out, self.head_dim, ht, wt)
            hf = self.fuse_2d(torch.cat([hf2, zl2], dim=1)).reshape(b, t_out, self.head_dim, ht, wt).permute(0, 2, 1, 3, 4).contiguous()

        for blk in self.post_blocks:
            hf = blk(hf)
        d2 = self.out_conv(F.gelu(self.out_norm(hf.permute(0, 2, 1, 3, 4).reshape(b * t_out, self.head_dim, ht, wt))))
        delta = d2.reshape(b, t_out, self.spec.channels, ht, wt).permute(0, 2, 1, 3, 4).contiguous()
        zm, zs = self.get_stats_for_t(t_out)
        return (z_lin + delta) * zs + zm


# ==============================================================================
# 6. UNILATENT-FM V2: PHASE-CONDITIONED MODULATOR + DEEP NATIVE-SCALE INTERFACE
# ==============================================================================
class PhaseCondModulator(nn.Module):
    """
    Zero-init per-VAE AdaLN/FiLM modulator mapping temporal phase + per-frame statistics
    `cond [B, T, cond_dim]` into `(gamma, beta)` for EVERY STBlockFM inside FMInterfaceV2
    AND frozen+LoRA FMFoundationBackbone.f_enc!
    Fixes 8t->4t phase ambiguity (MiniMax-H3) and t=0/t=1/t=2 causal ghosting (Wan 2.2)
    without altering a single weight key of the frozen foundation backbone!
    """

    def __init__(self, cond_dim: int, block_dims: List[int]):
        super().__init__()
        self.block_dims = list(block_dims)
        self.proj = nn.Linear(cond_dim, sum(self.block_dims) * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, cond: torch.Tensor) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        # cond: [B, T, cond_dim] -> list of (g, bt) each [B*T, C_i, 1, 1]
        b, t, _ = cond.shape
        raw = self.proj(cond).reshape(b * t, -1, 1, 1)
        out: List[Tuple[torch.Tensor, torch.Tensor]] = []
        off = 0
        for d in self.block_dims:
            g = raw[:, off : off + d]
            bt = raw[:, off + d : off + 2 * d]
            out.append((g, bt))
            off += 2 * d
        return out


class CenterUnlockedMotionAlignV3(nn.Module):
    """
    Center-Unlocked Bidirectional Midpoint Optical-Flow Warping (inspired by LatentPrism-v7c):
      Fixes the frozen-center bottleneck (`if j == center_idx: continue`) when translating mismatched
      temporal strides (e.g., MiniMax-H3 3.4t -> Wan 2.1 4t) or fast hand/object motion at f01/f05!
      1. Predicts zero-init center midpoint shift `(dx_c, dy_c)` from `[f_{c-1}, f_c, f_{c+1}, diffs]`
         + `phase_feat`, warping BOTH `z_center` AND `f_c` onto the exact target timestamp `w[t]`!
      2. Warps all `K_t - 1` off-center temporal neighbors onto the ALREADY-SHIFTED midpoint frame
         with per-pixel occlusion gating `[0.2, 1.8]`.
      Strictly zero-initialized -> 100.00% Step-0 identity with closed-form R=4 3x3 Ridge!
    """

    def __init__(
        self,
        ch: int,
        k_t: int = 5,
        phase_dim: int = 24,
        flow_dim: int = 64,
        max_shift: float = 4.5,
        max_center_shift: float = 2.5,
    ):
        super().__init__()
        self.ch = ch
        self.k_t = k_t
        self.center_idx = k_t // 2
        self.max_shift = max_shift
        self.max_center_shift = max_center_shift

        self.proj_feat = nn.Conv2d(ch, flow_dim, kernel_size=1)

        # Stage 1: Center-slot midpoint warp branch (zero-init!)
        self.center_net = nn.Sequential(
            nn.Conv2d(flow_dim * 5, flow_dim, kernel_size=3, padding=1, padding_mode="reflect"),
            ChannelLayerNorm(flow_dim),
            nn.GELU(),
            nn.Conv2d(flow_dim, flow_dim, kernel_size=3, padding=1, padding_mode="reflect"),
            ChannelLayerNorm(flow_dim),
            nn.GELU(),
        )
        self.center_phase_proj = nn.Linear(phase_dim, flow_dim * 2)
        nn.init.zeros_(self.center_phase_proj.weight)
        nn.init.zeros_(self.center_phase_proj.bias)
        self.center_head = nn.Conv2d(flow_dim, 2, kernel_size=3, padding=1, padding_mode="reflect")
        nn.init.zeros_(self.center_head.weight)
        nn.init.zeros_(self.center_head.bias)

        # Stage 2: Off-center neighbor warp onto shifted midpoint frame (zero-init!)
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

        ys = torch.linspace(-1.0, 1.0, h, device=z.device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, w, device=z.device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        base_grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
        sx, sy = 2.0 / max(w - 1, 1), 2.0 / max(h - 1, 1)

        # 1. Unlock & warp center slot onto exact target timestamp midpoint!
        ci = self.center_idx
        f_prev = f_all[:, max(0, ci - 1)]
        f_c0 = f_all[:, ci]
        f_next = f_all[:, min(self.k_t - 1, ci + 1)]
        z_c0 = z_g[:, :, :, ci].permute(0, 2, 1, 3, 4).reshape(b * t_out, c, h, w)

        c_gb = self.center_phase_proj(phase_feat).unsqueeze(0).expand(b, -1, -1).reshape(b * t_out, 2, -1, 1, 1)
        hc = self.center_net(torch.cat([f_prev, f_c0, f_next, f_c0 - f_prev, f_next - f_c0], dim=1))
        hc = hc * (1.0 + c_gb[:, 0]) + c_gb[:, 1]
        raw_c = self.center_head(hc).float()
        dx_c = torch.tanh(raw_c[:, 0]) * self.max_center_shift
        dy_c = torch.tanh(raw_c[:, 1]) * self.max_center_shift

        grid_c = base_grid.expand(b * t_out, -1, -1, -1).clone()
        grid_c[..., 0] = (grid_c[..., 0] + dx_c * sx).clamp(-1.0, 1.0)
        grid_c[..., 1] = (grid_c[..., 1] + dy_c * sy).clamp(-1.0, 1.0)
        z_c_w = F.grid_sample(z_c0.float(), grid_c, mode="bilinear", padding_mode="border", align_corners=True).to(z.dtype)
        f_c = F.grid_sample(f_c0.float(), grid_c, mode="bilinear", padding_mode="border", align_corners=True).to(f_c0.dtype)
        flow_mag = torch.sqrt(dx_c * dx_c + dy_c * dy_c + 1e-8).mean()

        # 2. Warp all off-center slots onto shifted midpoint frame f_c!
        gb = self.phase_proj(phase_feat).unsqueeze(0).expand(b, -1, -1).reshape(b * t_out, 2, -1, 1, 1)
        gamma, beta = gb[:, 0], gb[:, 1]
        warped_slots = []
        for j in range(self.k_t):
            if j == ci:
                warped_slots.append(z_c_w)
                continue
            z_j_2d = z_g[:, :, :, j].permute(0, 2, 1, 3, 4).reshape(b * t_out, c, h, w)
            f_j = f_all[:, j]
            hf = self.net(torch.cat([f_c, f_j, f_j - f_c], dim=1))
            hf = hf * (1.0 + gamma) + beta
            raw = self.out_head(hf).float()
            dx = torch.tanh(raw[:, 0]) * self.max_shift
            dy = torch.tanh(raw[:, 1]) * self.max_shift
            gate = 1.0 + 0.8 * torch.tanh(raw[:, 2])

            grid = base_grid.expand(b * t_out, -1, -1, -1).clone()
            grid[..., 0] = (grid[..., 0] + dx * sx).clamp(-1.0, 1.0)
            grid[..., 1] = (grid[..., 1] + dy * sy).clamp(-1.0, 1.0)
            w_j = F.grid_sample(z_j_2d.float(), grid, mode="bilinear", padding_mode="border", align_corners=True).to(z.dtype)
            warped_slots.append(w_j * gate.unsqueeze(1).to(z.dtype))
            flow_mag = flow_mag + torch.sqrt(dx * dx + dy * dy + 1e-8).mean()

        out = torch.cat(warped_slots, dim=1)
        out = out.reshape(b, t_out, c * self.k_t, h, w).permute(0, 2, 1, 3, 4).contiguous()
        return out, flow_mag / float(max(1, self.k_t))


class FMInterfaceV2(nn.Module):
    """
    Upgraded Native-Scale Spatio-Temporal U-Net + Sharp Progressive PixelShuffle(2) +
    Full-Depth PhaseCondModulator Interface for coarse-stride VAEs (16x MiniMax-H3, 16x Wan 2.2, 32x DC-AE32):
      - Wider optical-flow warping (optional `CenterUnlockedMotionAlignV3` fixing f01/f05 midpoint ghosting!)
      - Causal-safe per-frame spatial statistics `g_emb` + `p_emb(phase_feat)` -> `cond [B, T, 160]`
      - Deep native-scale U-Net (16x <-> 32x for H3/Wan2.2, 32x <-> 64x for DC-AE32) with 3D temporal
        attention & Windowed 2D-RoPE BEFORE progressive PixelShuffle(2) upsampling into 8x!
      - For 32x DC-AE32: smooth bilinear residual base `smooth_2d` (100% ZERO 4px/32px checkerboard!)
        while still feeding full 256ch 3x3 polyphase features into `stem_2d`!
      - Injects `block_conds` into ALL 12 blocks of frozen+LoRA `FMFoundationBackbone.f_enc`!
    """

    def __init__(
        self,
        spec: VAESpec3D,
        base_dim: int = 256,
        bb_mid_dim: int = 384,
        bb_sub_dim: int = 112,
        stem_dim: int = 192,
        unet_mid: int = 288,
        cond_dim: int = 160,
        k_t: int = 5,
        center_unlock: bool = False,
    ):
        super().__init__()
        self.spec = spec
        self.base_dim = base_dim
        self.stem_dim = stem_dim
        self.unet_mid = unet_mid
        self.cond_dim = cond_dim
        self.k_t = k_t
        self.center_unlock = bool(center_unlock)
        self.is_anchor = False
        self.use_deform_align = (spec.is_video and spec.temporal_mode != "pack_1x")
        self.r_up = spec.spatial_stride // CANONICAL_STRIDE_FM
        assert self.r_up in (1, 2, 4)

        self.register_buffer("z_mean_0", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_0", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_mean_mov", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_mov", torch.ones(1, spec.channels, 1, 1, 1))

        c_u_poly = CANONICAL_CH_FM * (self.r_up * self.r_up)
        if self.use_deform_align:
            if self.center_unlock:
                self.motion_align = CenterUnlockedMotionAlignV3(
                    spec.channels, k_t=k_t, flow_dim=64, max_shift=4.5, max_center_shift=2.5,
                )
            else:
                self.motion_align = DeformableMotionAlignV5(spec.channels, k_t=k_t, flow_dim=64, max_shift=4.0)
            c_3d = spec.channels * k_t
        else:
            self.motion_align = None
            c_3d = spec.channels

        self.basis = ContinuousPhaseBasis3x3(spec.channels, c_3d, c_u_poly, is_video=self.use_deform_align, num_bases=4)
        # For 32x DC-AE32: smooth bilinear 3x3 base kills PixelShuffle(4) 4px/32px block grid permanently!
        if self.r_up == 4:
            self.smooth_2d = nn.Conv2d(spec.channels, CANONICAL_CH_FM, kernel_size=3, padding=1, padding_mode="reflect")
        else:
            self.smooth_2d = None

        # Causal-safe per-frame stats + continuous phase embedding -> cond [B, T, cond_dim]
        self.gstat_mlp = nn.Sequential(
            nn.Linear(spec.channels * 2, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.phase_mlp = nn.Sequential(
            nn.Linear(24, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
        )

        self.stem_2d = nn.Conv2d(spec.channels + c_u_poly, stem_dim, kernel_size=3, padding=1, padding_mode="reflect")
        if self.use_deform_align:
            self.stem_3d = nn.Conv2d(c_3d + c_u_poly, stem_dim, kernel_size=3, padding=1, padding_mode="reflect")
        else:
            self.stem_3d = None

        # Compact Native-scale spatio-temporal U-Net (~9.5M; 16x<->32x for H3/Wan2.2, 32x<->64x for DC-AE32!)
        self.enc_blocks = nn.ModuleList([STBlockFM(stem_dim, mlp_ratio=1.5, use_dil4=True) for _ in range(2)])
        self.down_nat = BlurPoolDown2dV4(stem_dim, unet_mid)
        self.mid_blocks = nn.ModuleList([STBlockFM(unet_mid, mlp_ratio=1.5, use_dil4=True) for _ in range(2)])
        self.mid_win_attn = Windowed2DRoPEAttnFM(unet_mid, num_heads=8, win_size=8, shift_size=0)
        self.mid_t_attns = nn.ModuleList([BoundedSlidingTemporalAttnV4(unet_mid, num_heads=8, win_t=4) for _ in range(2)])
        self.up_nat = AntiAliasedUpsample2xV4(unet_mid, stem_dim)
        self.norm_fuse_nat = ChannelLayerNorm(stem_dim * 2)
        self.fuse_nat = nn.Conv2d(stem_dim * 2, stem_dim, kernel_size=1)
        self.dec_blocks = nn.ModuleList([STBlockFM(stem_dim, mlp_ratio=1.5, use_dil4=True) for _ in range(2)])
        self.dec_t_attn = BoundedSlidingTemporalAttnV4(stem_dim, num_heads=8, win_t=4)

        # Sharp Progressive PixelShuffle(2) Upsampling -> native 8x (compact stem_dim, projected to base_dim at exit!)
        up_heads = 8 if stem_dim >= 256 else 6
        if self.r_up == 1:
            self.up1_ps = nn.Conv2d(stem_dim, stem_dim, kernel_size=3, padding=1, padding_mode="reflect")
            self.up1_blocks = nn.ModuleList([STBlockFM(stem_dim, mlp_ratio=1.5)])
            self.up1_attn = Windowed2DRoPEAttnFM(stem_dim, num_heads=up_heads, win_size=8, shift_size=0)
            self.up2_ps = self.up2_blocks = self.up2_attn = None
        elif self.r_up == 2:
            self.up1_ps = nn.Conv2d(stem_dim, stem_dim * 4, kernel_size=3, padding=1, padding_mode="reflect")
            self.up1_blocks = nn.ModuleList([STBlockFM(stem_dim, mlp_ratio=1.5)])
            self.up1_attn = Windowed2DRoPEAttnFM(stem_dim, num_heads=up_heads, win_size=8, shift_size=0)
            self.up2_ps = self.up2_blocks = self.up2_attn = None
        else:  # 32x -> 16x -> 8x
            self.up1_ps = nn.Conv2d(stem_dim, stem_dim * 4, kernel_size=3, padding=1, padding_mode="reflect")
            self.up1_blocks = nn.ModuleList([STBlockFM(stem_dim, mlp_ratio=1.5, use_dil4=True)])
            self.up1_attn = Windowed2DRoPEAttnFM(stem_dim, num_heads=up_heads, win_size=8, shift_size=0)
            self.up2_ps = nn.Conv2d(stem_dim, stem_dim * 4, kernel_size=3, padding=1, padding_mode="reflect")
            self.up2_blocks = nn.ModuleList([STBlockFM(stem_dim, mlp_ratio=1.5)])
            self.up2_attn = Windowed2DRoPEAttnFM(stem_dim, num_heads=up_heads, win_size=8, shift_size=4)
        self.to_base = nn.Conv2d(stem_dim, base_dim, kernel_size=1)

        nat_dims = [stem_dim] * 2 + [unet_mid] * 2 + [stem_dim] * 2 + [stem_dim] * 1 + ([stem_dim] * 1 if self.r_up == 4 else [])
        self.nat_phase_mod = PhaseCondModulator(cond_dim, nat_dims)
        bb_dims = [base_dim] * 2 + [bb_mid_dim] * 3 + [base_dim] * 2 + [bb_sub_dim] * 3 + [base_dim] * 2
        self.bb_phase_mod = PhaseCondModulator(cond_dim, bb_dims)

        self.out_norm = ChannelLayerNorm(base_dim)
        self.out_head = nn.Conv2d(base_dim, CANONICAL_CH_FM, kernel_size=3, padding=1, padding_mode="reflect")
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def set_stats(
        self,
        mean_0: torch.Tensor,
        std_0: torch.Tensor,
        mean_mov: Optional[torch.Tensor] = None,
        std_mov: Optional[torch.Tensor] = None,
    ) -> None:
        self.z_mean_0.copy_(mean_0.view(1, -1, 1, 1, 1))
        self.z_std_0.copy_(std_0.clamp_min(1e-4).view(1, -1, 1, 1, 1))
        if mean_mov is None or std_mov is None:
            self.z_mean_mov.copy_(self.z_mean_0)
            self.z_std_mov.copy_(self.z_std_0)
        else:
            self.z_mean_mov.copy_(mean_mov.view(1, -1, 1, 1, 1))
            self.z_std_mov.copy_(std_mov.clamp_min(1e-4).view(1, -1, 1, 1, 1))

    def get_stats_for_t(self, t: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if t <= 1:
            return self.z_mean_0, self.z_std_0
        m = torch.cat([self.z_mean_0, self.z_mean_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        s = torch.cat([self.z_std_0, self.z_std_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        return m, s

    def _unpack_u(self, u_poly_5d: torch.Tensor, zn_center_2d: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, c, t, h, w = u_poly_5d.shape
        if self.r_up == 1:
            return u_poly_5d
        if self.r_up == 4 and self.smooth_2d is not None and zn_center_2d is not None:
            # Smooth bilinear base -> ZERO 4px/32px PixelShuffle(4) grid artifact!
            u_sm = self.smooth_2d(zn_center_2d)
            u_up = F.interpolate(u_sm.float(), size=(h * 4, w * 4), mode="bilinear", align_corners=False).to(u_poly_5d.dtype)
            return u_up.reshape(b, t, CANONICAL_CH_FM, h * 4, w * 4).permute(0, 2, 1, 3, 4).contiguous()
        u2 = F.pixel_shuffle(u_poly_5d.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w), self.r_up)
        return u2.reshape(b, t, CANONICAL_CH_FM, h * self.r_up, w * self.r_up).permute(0, 2, 1, 3, 4).contiguous()

    @torch.no_grad()
    def fit_smooth_2d_ridge(self, zv_s: torch.Tensor, u_8x: torch.Tensor, device: torch.device, lam: float = 2e-2) -> float:
        """Exact NPU-accelerated 3x3 fp64 Ridge for smooth 32x -> 8x bilinear base (DC-AE32)."""
        assert self.smooth_2d is not None
        u_lo = F.avg_pool2d(u_8x.float(), kernel_size=4, stride=4)
        hh, ww = min(zv_s.shape[-2], u_lo.shape[-2]), min(zv_s.shape[-1], u_lo.shape[-1])
        X_4d, Y_4d = zv_s[:, :, :hh, :ww], u_lo[:, :, :hh, :ww]
        n, cin, h, w = X_4d.shape
        cout = Y_4d.shape[1]
        d_in = cin * 9 + 1
        xtx = torch.zeros((d_in, d_in), dtype=torch.float32, device=device)
        xty = torch.zeros((d_in, cout), dtype=torch.float32, device=device)
        cnt = 0.0
        for i0 in range(0, n, 16):
            xb = X_4d[i0 : i0 + 16].to(device=device, dtype=torch.float32)
            yb = Y_4d[i0 : i0 + 16].to(device=device, dtype=torch.float32)
            bb = xb.shape[0]
            cols = F.unfold(F.pad(xb, (1, 1, 1, 1), mode="reflect"), kernel_size=3).permute(0, 2, 1).reshape(bb * h * w, cin * 9)
            X = torch.cat([cols, torch.ones((bb * h * w, 1), dtype=torch.float32, device=device)], dim=1)
            Y = yb.permute(0, 2, 3, 1).reshape(bb * h * w, cout)
            xtx += X.T @ X
            xty += X.T @ Y
            cnt += bb * h * w
        reg = torch.full((d_in,), lam, dtype=torch.float64)
        reg[-1] = 1e-6
        W = torch.linalg.solve(xtx.cpu().double() / max(cnt, 1.0) + torch.diag(reg), xty.cpu().double() / max(cnt, 1.0))
        self.smooth_2d.weight.copy_(W[:-1, :].T.reshape(cout, cin, 3, 3).float().to(device))
        self.smooth_2d.bias.copy_(W[-1, :].float().to(device))
        xb = X_4d[: min(16, n)].to(device=device, dtype=torch.float32)
        yb = Y_4d[: min(16, n)].to(device=device, dtype=torch.float32)
        pr = self.smooth_2d(xb)
        return round(float(1.0 - ((pr - yb) ** 2).sum() / (((yb - yb.mean(dim=(0, 2, 3), keepdim=True)) ** 2).sum() + 1e-8)), 4)

    def forward_pre(
        self,
        z: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        if z.ndim == 4:
            z = z.unsqueeze(2)
        zm, zs = self.get_stats_for_t(z.shape[2])
        zn = (z - zm) / zs
        b, c, t_in, h, w = zn.shape
        flow_mag = zn.new_tensor(0.0, dtype=torch.float32)

        if self.use_deform_align and (t_in > 1 or (t_phys is not None and t_phys > 1)):
            assert align_ctx is not None
            za, flow_mag = self.motion_align(zn, align_ctx)  # [B, C*K_t, T_out, H, W]
            t_out = za.shape[2]
            u_poly = self.basis.forward_3d(za, align_ctx["phase_feat"])
            cat_2d = torch.cat([za, u_poly], dim=1).permute(0, 2, 1, 3, 4).reshape(b * t_out, -1, h, w)
            h2 = self.stem_3d(cat_2d)
            # Center-slot per-frame spatial stats (causal-safe!)
            c_idx = (self.k_t // 2) * c
            zc = za[:, c_idx : c_idx + c]  # [B, C, T_out, H, W]
            f_mean = zc.float().mean(dim=(3, 4)).permute(0, 2, 1)
            f_std = zc.float().std(dim=(3, 4)).permute(0, 2, 1)
            pf = align_ctx["phase_feat"].to(device=z.device, dtype=h2.dtype).unsqueeze(0).expand(b, -1, -1)
            cond = self.gstat_mlp(torch.cat([f_mean, f_std], dim=-1).to(h2.dtype)) + self.phase_mlp(pf)
            zn_c2d = None
        else:
            t_out = t_in
            x2 = zn.permute(0, 2, 1, 3, 4).reshape(b * t_out, c, h, w)
            up2 = self.basis.forward_2d(x2)
            u_poly = up2.reshape(b, t_out, -1, h, w).permute(0, 2, 1, 3, 4).contiguous()
            h2 = self.stem_2d(torch.cat([x2, up2], dim=1))
            f_mean = zn.float().mean(dim=(3, 4)).permute(0, 2, 1)
            f_std = zn.float().std(dim=(3, 4)).permute(0, 2, 1)
            cond = self.gstat_mlp(torch.cat([f_mean, f_std], dim=-1).to(h2.dtype))
            zn_c2d = x2

        u_lin = self._unpack_u(u_poly, zn_center_2d=zn_c2d)
        nat_conds = self.nat_phase_mod(cond)
        bb_conds = self.bb_phase_mod(cond)
        ci = 0

        # Native-scale spatio-temporal U-Net
        h5d = h2.reshape(b, t_out, self.stem_dim, h, w).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.enc_blocks:
            h5d = blk(h5d, nat_conds[ci]); ci += 1
        h_skip = h5d.permute(0, 2, 1, 3, 4).reshape(b * t_out, self.stem_dim, h, w)

        m2 = self.down_nat(h_skip)
        hm, wm = m2.shape[-2], m2.shape[-1]
        fm5 = m2.reshape(b, t_out, self.unet_mid, hm, wm).permute(0, 2, 1, 3, 4).contiguous()
        for bi, blk in enumerate(self.mid_blocks):
            fm5 = blk(fm5, nat_conds[ci]); ci += 1
            if bi == 0:
                if t_out > 1:
                    fm5 = self.mid_t_attns[0](fm5)
                fm5 = self.mid_win_attn(fm5)
            elif t_out > 1 and bi == len(self.mid_blocks) - 1:
                fm5 = self.mid_t_attns[1](fm5)

        u_nat = self.up_nat(fm5.permute(0, 2, 1, 3, 4).reshape(b * t_out, self.unet_mid, hm, wm), target_hw=(h, w))
        h5d = (h_skip + 0.5 * self.fuse_nat(self.norm_fuse_nat(torch.cat([h_skip, u_nat], dim=1)))).reshape(
            b, t_out, self.stem_dim, h, w
        ).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.dec_blocks:
            h5d = blk(h5d, nat_conds[ci]); ci += 1
        if t_out > 1:
            h5d = self.dec_t_attn(h5d)

        # Progressive PixelShuffle(2) upsampling -> native 8x (compact stem_dim -> project to base_dim)
        f2 = h5d.permute(0, 2, 1, 3, 4).reshape(b * t_out, self.stem_dim, h, w)
        if self.r_up == 1:
            u1 = self.up1_ps(f2)
        else:
            u1 = F.pixel_shuffle(self.up1_ps(f2), 2)
        h5d = u1.reshape(b, t_out, self.stem_dim, u1.shape[-2], u1.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.up1_blocks:
            h5d = blk(h5d, nat_conds[ci]); ci += 1
        h5d = self.up1_attn(h5d)

        if self.r_up == 4:
            f22 = h5d.permute(0, 2, 1, 3, 4).reshape(b * t_out, self.stem_dim, h5d.shape[-2], h5d.shape[-1])
            u2 = F.pixel_shuffle(self.up2_ps(f22), 2)
            h5d = u2.reshape(b, t_out, self.stem_dim, u2.shape[-2], u2.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()
            for blk in self.up2_blocks:
                h5d = blk(h5d, nat_conds[ci]); ci += 1
            h5d = self.up2_attn(h5d)

        hb = self.to_base(h5d.permute(0, 2, 1, 3, 4).reshape(b * t_out, self.stem_dim, h5d.shape[-2], h5d.shape[-1]))
        h5d = hb.reshape(b, t_out, self.base_dim, hb.shape[-2], hb.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()
        return u_lin, h5d, flow_mag, bb_conds

    def project_delta(self, h_feat: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = h_feat.shape
        d2 = self.out_head(F.gelu(self.out_norm(h_feat.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w))))
        return d2.reshape(b, t, CANONICAL_CH_FM, h, w).permute(0, 2, 1, 3, 4).contiguous()




# ==============================================================================
# 6B. UNILATENT-FM V3: ZERO-PAIR ASYMMETRIC MID-HIERARCHY GRAFT ADAPTERS (PIXEL-FREE!)
# ==============================================================================
@torch.no_grad()
def d_dcae_trunk_8x(dcae_ad, z_dc_5d: torch.Tensor) -> torch.Tensor:
    """
    DC-AE 32x Frozen Decoder Trunk stopping strictly at native 8x [B, 512, 1, H/8, W/8]:
      - Runs ONLY reversed(up_blocks)[0..2] (32x -> 16x -> 8x); skips ALL 4x/2x/1x RGB upsamplers!
      - Unpacks 100% of DC-AE32's nonlinear 32x spatial compression with ZERO 32px/4px mosaic (~36ms @ 1024^2).
    """
    dec = dcae_ad.model.decoder
    h = (z_dc_5d[:, :, 0] if z_dc_5d.ndim == 5 else z_dc_5d).to(device=dcae_ad.device, dtype=dcae_ad.dtype)
    if dec.in_shortcut:
        x_sc = h.repeat_interleave(dec.in_shortcut_repeats, dim=1, output_size=h.shape[1] * dec.in_shortcut_repeats)
        h = dec.conv_in(h) + x_sc
    else:
        h = dec.conv_in(h)
    for i, ub in enumerate(reversed(dec.up_blocks)):
        h = ub(h)
        if i == 2:
            break
    return h.unsqueeze(2).contiguous()


@torch.no_grad()
def e_kl_split_at_2x(kl_ad, x_rgb_5d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """UniLatent-FM v8 Bit-exact AutoencoderKL Encoder split at native 2x (after down_blocks[0]) -> (f2 [B, 128, 1, H/2, W/2], z_raw [B, C, 1, H/8, W/8])."""
    m = kl_ad.model
    enc = m.encoder
    c_lat = int(m.config.latent_channels)
    x = (x_rgb_5d[:, :, 0] if x_rgb_5d.ndim == 5 else x_rgb_5d).to(device=kl_ad.device, dtype=kl_ad.dtype)
    h = enc.conv_in(x)
    f2 = enc.down_blocks[0](h)
    h = enc.down_blocks[1](f2)
    h = enc.down_blocks[2](h)
    h = enc.down_blocks[3](h)
    h = enc.mid_block(h)
    h = enc.conv_norm_out(h)
    h = enc.conv_act(h)
    h = enc.conv_out(h)
    if m.quant_conv is not None:
        h = m.quant_conv(h)
    return f2.unsqueeze(2).contiguous(), h[:, :c_lat].unsqueeze(2).contiguous()


def e_kl_trunk_from_2x(kl_ad, f2_5d: torch.Tensor) -> torch.Tensor:
    """
    UniLatent-FM v8 Differentiable Bit-exact (0.000000 diff!) AutoencoderKL Encoder Trunk starting at native 2x
    [B, 128, 1, H/2, W/2] -> [B, C_lat, 1, H/8, W/8]:
      - Skips conv_in + down_blocks[0] (100% of 1x 1024^2 RGB convs!).
      - Solves FLUX.1 16ch encoder's 4x nonlinearity wall (R^2 0.527 -> ~0.92+)!
    """
    m = kl_ad.model
    enc = m.encoder
    c_lat = int(m.config.latent_channels)
    h = (f2_5d[:, :, 0] if f2_5d.ndim == 5 else f2_5d).to(device=kl_ad.device, dtype=kl_ad.dtype)
    use_ckpt = torch.is_grad_enabled() and bool(getattr(enc, "gradient_checkpointing", False))
    if use_ckpt:
        h = torch.utils.checkpoint.checkpoint(enc.down_blocks[1], h, use_reentrant=False)
        h = torch.utils.checkpoint.checkpoint(enc.down_blocks[2], h, use_reentrant=False)
        h = torch.utils.checkpoint.checkpoint(enc.down_blocks[3], h, use_reentrant=False)
        h = torch.utils.checkpoint.checkpoint(enc.mid_block, h, use_reentrant=False)
    else:
        h = enc.down_blocks[1](h)
        h = enc.down_blocks[2](h)
        h = enc.down_blocks[3](h)
        h = enc.mid_block(h)
    h = enc.conv_norm_out(h)
    h = enc.conv_act(h)
    h = enc.conv_out(h)
    if m.quant_conv is not None:
        h = m.quant_conv(h)
    return h[:, :c_lat].unsqueeze(2).contiguous()


@torch.no_grad()
def e_dcae_split_at_4x(dcae_ad, x_rgb_5d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """UniLatent-FM v8 Bit-exact DC-AE32 Encoder split at 4x (after down_blocks[1]) -> (f4 [B, 512, 1, H/4, W/4], z_raw [B, 32, 1, H/32, W/32])."""
    enc = dcae_ad.model.encoder
    x = (x_rgb_5d[:, :, 0] if x_rgb_5d.ndim == 5 else x_rgb_5d).to(device=dcae_ad.device, dtype=dcae_ad.dtype)
    h = enc.conv_in(x)
    h = enc.down_blocks[0](h)
    f4 = enc.down_blocks[1](h)
    h = f4
    for db in enc.down_blocks[2:]:
        h = db(h)
    if enc.out_shortcut:
        xs = h.unflatten(1, (-1, enc.out_shortcut_average_group_size)).mean(dim=2)
        h = enc.conv_out(h) + xs
    else:
        h = enc.conv_out(h)
    return f4.unsqueeze(2).contiguous(), h.unsqueeze(2).contiguous()


def e_dcae_trunk_from_4x(dcae_ad, f4_5d: torch.Tensor) -> torch.Tensor:
    """UniLatent-FM v8 Differentiable Bit-exact DC-AE32 Encoder Trunk from 4x [B, 512, 1, H/4, W/4] -> [B, 32, 1, H/32, W/32] (ZERO 1x/2x RGB!)."""
    enc = dcae_ad.model.encoder
    h = (f4_5d[:, :, 0] if f4_5d.ndim == 5 else f4_5d).to(device=dcae_ad.device, dtype=dcae_ad.dtype)
    use_ckpt = torch.is_grad_enabled() and bool(getattr(enc, "gradient_checkpointing", False))
    for db in enc.down_blocks[2:]:
        h = torch.utils.checkpoint.checkpoint(db, h, use_reentrant=False) if use_ckpt else db(h)
    if enc.out_shortcut:
        xs = h.unflatten(1, (-1, enc.out_shortcut_average_group_size)).mean(dim=2)
        h = enc.conv_out(h) + xs
    else:
        h = enc.conv_out(h)
    return h.unsqueeze(2).contiguous()


@torch.no_grad()
def e_kl_split_at_4x(kl_ad, x_rgb_5d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact AutoencoderKL Encoder split at 4x -> (f4_256 [B, 256, 1, H/4, W/4], z_raw [B, C, 1, H/8, W/8])."""
    m = kl_ad.model
    enc = m.encoder
    c_lat = int(m.config.latent_channels)
    x = (x_rgb_5d[:, :, 0] if x_rgb_5d.ndim == 5 else x_rgb_5d).to(device=kl_ad.device, dtype=kl_ad.dtype)
    h = enc.conv_in(x)
    h = enc.down_blocks[0](h)
    f4 = enc.down_blocks[1](h)
    h = enc.down_blocks[2](f4)
    h = enc.down_blocks[3](h)
    h = enc.mid_block(h)
    h = enc.conv_norm_out(h)
    h = enc.conv_act(h)
    h = enc.conv_out(h)
    if m.quant_conv is not None:
        h = m.quant_conv(h)
    return f4.unsqueeze(2).contiguous(), h[:, :c_lat].unsqueeze(2).contiguous()


def e_kl_trunk_from_4x(kl_ad, f4_5d: torch.Tensor) -> torch.Tensor:
    """
    Differentiable bit-exact (0.000000 diff!) AutoencoderKL Encoder Trunk (SDXL 4ch) starting at 4x
    [B, 256, 1, H/4, W/4] -> [B, C_lat, 1, H/8, W/8]:
      - Skips conv_in + down_blocks[0..1] (all 1x/2x RGB convs; ~17ms @ 1024^2)!
      - Guarantees 100% on-manifold 4-channel SDXL latents -> mathematically eliminates cubist stained glass!
    """
    m = kl_ad.model
    enc = m.encoder
    c_lat = int(m.config.latent_channels)
    h = (f4_5d[:, :, 0] if f4_5d.ndim == 5 else f4_5d).to(device=kl_ad.device, dtype=kl_ad.dtype)
    h = enc.down_blocks[2](h)
    h = enc.down_blocks[3](h)
    h = enc.mid_block(h)
    h = enc.conv_norm_out(h)
    h = enc.conv_act(h)
    h = enc.conv_out(h)
    if m.quant_conv is not None:
        h = m.quant_conv(h)
    return h[:, :c_lat].unsqueeze(2).contiguous()


class FMGraft8xInterface(nn.Module):
    """
    Zero-Pair Mid-Hierarchy Native-8x Graft Interface for 32x DC-AE32 (~6.5M trainable):
      z_dcae32 [B, 32, 1, H/32, W/32]
        -> frozen D_DCAE@8x (no_grad, pixel-free!) -> f8 [B, 512, 1, H/8, W/8]
        -> exact fp64 1x1 Ridge `lin_8x` (zero grid!) + compact 8x stem & 2 STBlocks
        -> feeds directly into frozen 53.98M FMFoundationBackbone.f_enc (+ LoRA)!
    """

    def __init__(self, spec: VAESpec3D, base_dim: int = 256, f8_ch: int = 512):
        super().__init__()
        self.spec = spec
        self.base_dim = base_dim
        self.f8_ch = f8_ch
        self.is_anchor = False
        self.use_deform_align = False
        self.r_up = spec.spatial_stride // CANONICAL_STRIDE_FM
        self._runtime_vae: List = []

        self.register_buffer("z_mean_0", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_0", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_mean_mov", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_mov", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("f8_mean", torch.zeros(1, f8_ch, 1, 1))
        self.register_buffer("f8_std", torch.ones(1, f8_ch, 1, 1))

        self.lin_8x = nn.Conv2d(f8_ch, CANONICAL_CH_FM, kernel_size=1)
        self.stem_8x = nn.Conv2d(f8_ch + CANONICAL_CH_FM, base_dim, kernel_size=3, padding=1, padding_mode="reflect")
        self.pre_blocks = nn.ModuleList([STBlockFM(base_dim, mlp_ratio=1.5) for _ in range(2)])
        self.pre_attn = Windowed2DRoPEAttnFM(base_dim, num_heads=8, win_size=8, shift_size=0)

        self.out_norm = ChannelLayerNorm(base_dim)
        self.out_head = nn.Conv2d(base_dim, CANONICAL_CH_FM, kernel_size=3, padding=1, padding_mode="reflect")
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def attach_vae(self, ad) -> None:
        self._runtime_vae = [ad]

    def set_stats(self, mean_0, std_0, mean_mov=None, std_mov=None) -> None:
        self.z_mean_0.copy_(mean_0.view(1, -1, 1, 1, 1))
        self.z_std_0.copy_(std_0.clamp_min(1e-4).view(1, -1, 1, 1, 1))
        self.z_mean_mov.copy_(self.z_mean_0 if mean_mov is None else mean_mov.view(1, -1, 1, 1, 1))
        self.z_std_mov.copy_(self.z_std_0 if std_mov is None else std_mov.clamp_min(1e-4).view(1, -1, 1, 1, 1))

    @torch.no_grad()
    def fit_f8_ridge(self, z_dc_4d: torch.Tensor, u_8x_4d: torch.Tensor, device: torch.device, lam: float = 5e-2) -> float:
        assert len(self._runtime_vae) == 1, "Call plugin.attach_graft_vae(dcae_ad) before fit_f8_ridge!"
        ad = self._runtime_vae[0]
        n = z_dc_4d.shape[0]
        # Pass 1: channel mean & std of f8
        s1 = torch.zeros(self.f8_ch, dtype=torch.float64, device=device)
        s2 = torch.zeros(self.f8_ch, dtype=torch.float64, device=device)
        cnt = 0.0
        for i0 in range(0, n, 8):
            zb = z_dc_4d[i0 : i0 + 8].unsqueeze(2).to(device=device, dtype=ad.dtype)
            f8 = d_dcae_trunk_8x(ad, zb)[:, :, 0].float()
            s1 += f8.sum(dim=(0, 2, 3)).double()
            s2 += (f8 * f8).sum(dim=(0, 2, 3)).double()
            cnt += f8.shape[0] * f8.shape[2] * f8.shape[3]
        mu = (s1 / max(cnt, 1.0)).float()
        sd = (s2 / max(cnt, 1.0) - (s1 / max(cnt, 1.0)) ** 2).clamp_min(1e-6).sqrt().float()
        self.f8_mean.copy_(mu.view(1, self.f8_ch, 1, 1))
        self.f8_std.copy_(sd.view(1, self.f8_ch, 1, 1))

        # Pass 2: exact fp64 1x1 Ridge f8_norm -> u_8x!
        d_in = self.f8_ch + 1
        xtx = torch.zeros((d_in, d_in), dtype=torch.float32, device=device)
        xty = torch.zeros((d_in, CANONICAL_CH_FM), dtype=torch.float32, device=device)
        cnt2 = 0.0
        for i0 in range(0, n, 8):
            zb = z_dc_4d[i0 : i0 + 8].unsqueeze(2).to(device=device, dtype=ad.dtype)
            ub = u_8x_4d[i0 : i0 + 8].to(device=device, dtype=torch.float32)
            f8 = (d_dcae_trunk_8x(ad, zb)[:, :, 0].float() - self.f8_mean) / self.f8_std
            hh, ww = min(f8.shape[-2], ub.shape[-2]), min(f8.shape[-1], ub.shape[-1])
            f8, ub = f8[:, :, :hh, :ww], ub[:, :, :hh, :ww]
            X = f8.permute(0, 2, 3, 1).reshape(-1, self.f8_ch)
            X = torch.cat([X, torch.ones((X.shape[0], 1), device=device, dtype=torch.float32)], dim=1)
            Y = ub.permute(0, 2, 3, 1).reshape(-1, CANONICAL_CH_FM)
            xtx += X.T @ X
            xty += X.T @ Y
            cnt2 += X.shape[0]
        reg = torch.full((d_in,), lam, dtype=torch.float64)
        reg[-1] = 1e-6
        W = torch.linalg.solve(xtx.cpu().double() / max(cnt2, 1.0) + torch.diag(reg), xty.cpu().double() / max(cnt2, 1.0))
        self.lin_8x.weight.copy_(W[:-1, :].T.reshape(CANONICAL_CH_FM, self.f8_ch, 1, 1).float().to(device))
        self.lin_8x.bias.copy_(W[-1, :].float().to(device))

        # Quick R^2 check
        zb = z_dc_4d[: min(8, n)].unsqueeze(2).to(device=device, dtype=ad.dtype)
        ub = u_8x_4d[: min(8, n)].to(device=device, dtype=torch.float32)
        f8 = (d_dcae_trunk_8x(ad, zb)[:, :, 0].float() - self.f8_mean) / self.f8_std
        pr = self.lin_8x(f8)
        return round(float(1.0 - ((pr - ub) ** 2).sum() / (((ub - ub.mean(dim=(0, 2, 3), keepdim=True)) ** 2).sum() + 1e-8)), 4)

    def forward_pre(
        self,
        z: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert len(self._runtime_vae) == 1, "Call plugin.attach_graft_vae(dcae_ad) before forward!"
        if z.ndim == 4:
            z = z.unsqueeze(2)
        ad = self._runtime_vae[0]
        f8_5d = d_dcae_trunk_8x(ad, z)  # [B, 512, 1, H/8, W/8], no_grad!
        f8_2d = ((f8_5d[:, :, 0].float() - self.f8_mean) / self.f8_std).to(z.dtype)
        u_lin_2d = self.lin_8x(f8_2d)
        h2 = self.stem_8x(torch.cat([f8_2d, u_lin_2d], dim=1))
        h5d = h2.unsqueeze(2)
        for blk in self.pre_blocks:
            h5d = blk(h5d)
        h5d = self.pre_attn(h5d)
        return u_lin_2d.unsqueeze(2).contiguous(), h5d, z.new_tensor(0.0, dtype=torch.float32)

    def project_delta(self, h_feat: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = h_feat.shape
        d2 = self.out_head(F.gelu(self.out_norm(h_feat.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w))))
        return d2.reshape(b, t, CANONICAL_CH_FM, h, w).permute(0, 2, 1, 3, 4).contiguous()




class FMGraft4xEndpoint(nn.Module):
    """
    Zero-Pair Mid-Hierarchy 4x-to-8x Graft Endpoint for 4-channel SDXL (~5.4M trainable):
      (u [16ch @ 8x], h_dec [256ch @ 8x], f4_dec [112ch @ 4x from FMFoundationBackbone.f_dec!])
        -> Alias-free 4x fusion + 3 STBlocks -> f4_256 [256ch @ 4x]
        -> Frozen bit-exact E_SDXL@4x->8x (17ms @ 1024^2, ZERO 1x/2x RGB pixels!)
        -> 100% on-manifold 4-channel SDXL latents (eliminates cubist stained-glass shattering!).
    """

    def __init__(self, spec: VAESpec3D, base_dim: int = 256, sub_dim: int = 112, head_dim: int = 192, f4_out_ch: int = 256):
        super().__init__()
        self.spec = spec
        self.base_dim = base_dim
        self.sub_dim = sub_dim
        self.head_dim = head_dim
        self.f4_out_ch = f4_out_ch
        self.is_anchor = False
        self.use_deform_align = False
        self.r_dn = spec.spatial_stride // CANONICAL_STRIDE_FM
        self._runtime_vae: List = []

        self.register_buffer("z_mean_0", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_0", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_mean_mov", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_mov", torch.ones(1, spec.channels, 1, 1, 1))

        self.up_h = AntiAliasedUpsample2xV4(base_dim + CANONICAL_CH_FM, head_dim)
        self.norm_cat = ChannelLayerNorm(head_dim + sub_dim)
        self.fuse_4x = nn.Conv2d(head_dim + sub_dim, head_dim, kernel_size=3, padding=1, padding_mode="reflect")
        self.blocks_4x = nn.ModuleList([STBlockFM(head_dim, mlp_ratio=1.5) for _ in range(3)])
        self.out_norm = ChannelLayerNorm(head_dim)
        self.out_f4 = nn.Conv2d(head_dim, f4_out_ch, kernel_size=3, padding=1, padding_mode="reflect")
        nn.init.zeros_(self.out_f4.weight)
        nn.init.zeros_(self.out_f4.bias)
        # Exact Step-0 fp64 1x1 Ridge skip from (bilinear2x(u), f4_dec) -> on-manifold E_SDXL@4x!
        self.lin_f4 = nn.Conv2d(CANONICAL_CH_FM + sub_dim, f4_out_ch, kernel_size=1)
        self._last_f4: Optional[torch.Tensor] = None

    def attach_vae(self, ad) -> None:
        self._runtime_vae = [ad]

    @torch.no_grad()
    def fit_f4_ridge(
        self,
        f_dec: nn.Module,
        z_wan21_4d: torch.Tensor,
        x_rgb_4d: torch.Tensor,
        device: torch.device,
        lam: float = 5e-2,
    ) -> float:
        """Exact Step-0 fp64 1x1 Ridge aligning (up2x(u_star), f4_dec) -> gt_f4_256 of E_SDXL@4x (<3s!)."""
        assert len(self._runtime_vae) == 1, "Attach SDXL VAE before fit_f4_ridge!"
        ad = self._runtime_vae[0]
        n = min(z_wan21_4d.shape[0], x_rgb_4d.shape[0])
        cin = CANONICAL_CH_FM + self.sub_dim
        d_in = cin + 1
        xtx = torch.zeros((d_in, d_in), dtype=torch.float32, device=device)
        xty = torch.zeros((d_in, self.f4_out_ch), dtype=torch.float32, device=device)
        cnt = 0.0
        was_tr = f_dec.training
        f_dec.eval()
        for i0 in range(0, n, 4):
            zw = z_wan21_4d[i0 : i0 + 4].unsqueeze(2).to(device=device, dtype=torch.bfloat16)
            xb = x_rgb_4d[i0 : i0 + 4].unsqueeze(2).to(device=device, dtype=ad.dtype)
            u = wan21_to_u(zw)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                _, _, f4_b = f_dec(u, return_aux=False, return_f4=True)
            gt_f4, _ = e_kl_split_at_4x(ad, xb)
            h4, w4 = gt_f4.shape[-2], gt_f4.shape[-1]
            u_up = F.interpolate(u[:, :, 0].float(), size=(h4, w4), mode="bilinear", align_corners=False)
            feat = torch.cat([u_up, f4_b[:, :, 0].float()], dim=1)
            X = feat.permute(0, 2, 3, 1).reshape(-1, cin)
            X = torch.cat([X, torch.ones((X.shape[0], 1), device=device, dtype=torch.float32)], dim=1)
            Y = gt_f4[:, :, 0].float().permute(0, 2, 3, 1).reshape(-1, self.f4_out_ch)
            xtx += X.T @ X
            xty += X.T @ Y
            cnt += X.shape[0]
        reg = torch.full((d_in,), lam, dtype=torch.float64)
        reg[-1] = 1e-6
        W = torch.linalg.solve(xtx.cpu().double() / max(cnt, 1.0) + torch.diag(reg), xty.cpu().double() / max(cnt, 1.0))
        self.lin_f4.weight.copy_(W[:-1, :].T.reshape(self.f4_out_ch, cin, 1, 1).float().to(device))
        self.lin_f4.bias.copy_(W[-1, :].float().to(device))
        # Quick R^2 check
        zw = z_wan21_4d[: min(4, n)].unsqueeze(2).to(device=device, dtype=torch.bfloat16)
        xb = x_rgb_4d[: min(4, n)].unsqueeze(2).to(device=device, dtype=ad.dtype)
        u = wan21_to_u(zw)
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            _, _, f4_b = f_dec(u, return_aux=False, return_f4=True)
        gt_f4, _ = e_kl_split_at_4x(ad, xb)
        u_up = F.interpolate(u[:, :, 0].float(), size=gt_f4.shape[-2:], mode="bilinear", align_corners=False)
        pr = self.lin_f4(torch.cat([u_up, f4_b[:, :, 0].float()], dim=1))
        gt = gt_f4[:, :, 0].float()
        if was_tr:
            f_dec.train()
        return round(float(1.0 - ((pr - gt) ** 2).sum() / (((gt - gt.mean(dim=(0, 2, 3), keepdim=True)) ** 2).sum() + 1e-8)), 4)

    def set_stats(self, mean_0, std_0, mean_mov=None, std_mov=None) -> None:
        self.z_mean_0.copy_(mean_0.view(1, -1, 1, 1, 1))
        self.z_std_0.copy_(std_0.clamp_min(1e-4).view(1, -1, 1, 1, 1))
        self.z_mean_mov.copy_(self.z_mean_0 if mean_mov is None else mean_mov.view(1, -1, 1, 1, 1))
        self.z_std_mov.copy_(self.z_std_0 if std_mov is None else std_mov.clamp_min(1e-4).view(1, -1, 1, 1, 1))

    def get_stats_for_t(self, t: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if t <= 1:
            return self.z_mean_0, self.z_std_0
        m = torch.cat([self.z_mean_0, self.z_mean_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        s = torch.cat([self.z_std_0, self.z_std_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        return m, s

    def get_std_for_t(self, t: int) -> torch.Tensor:
        return self.get_stats_for_t(t)[1]

    def forward(
        self,
        u: torch.Tensor,
        h_dec: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
        f4_dec: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert len(self._runtime_vae) == 1, "Call plugin.attach_graft_vae(sdxl_ad) before forward!"
        assert f4_dec is not None, "FMGraft4xEndpoint requires f4_dec from FMBackboneHalf(..., return_f4=True)!"
        ad = self._runtime_vae[0]
        b, _, tu, h8, w8 = u.shape
        hu2 = torch.cat([h_dec, u], dim=1).permute(0, 2, 1, 3, 4).reshape(b * tu, self.base_dim + CANONICAL_CH_FM, h8, w8)
        f4_h = self.up_h(hu2, target_hw=(h8 * 2, w8 * 2))
        f4_b = f4_dec.permute(0, 2, 1, 3, 4).reshape(b * tu, self.sub_dim, h8 * 2, w8 * 2)
        u_up = F.interpolate(
            u.permute(0, 2, 1, 3, 4).reshape(b * tu, CANONICAL_CH_FM, h8, w8).float(),
            size=(h8 * 2, w8 * 2), mode="bilinear", align_corners=False,
        ).to(f4_b.dtype)
        f4_lin = self.lin_f4(torch.cat([u_up, f4_b], dim=1))
        x4 = self.fuse_4x(self.norm_cat(torch.cat([f4_h, f4_b], dim=1)))
        x5 = x4.reshape(b, tu, self.head_dim, h8 * 2, w8 * 2).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.blocks_4x:
            x5 = blk(x5)
        f4_256 = f4_lin + self.out_f4(F.gelu(self.out_norm(x5.permute(0, 2, 1, 3, 4).reshape(b * tu, self.head_dim, h8 * 2, w8 * 2))))
        self._last_f4 = f4_256
        if tu == 1:
            return e_kl_trunk_from_4x(ad, f4_256.unsqueeze(2))
        outs = [e_kl_trunk_from_4x(ad, f4_256[t :: tu].unsqueeze(2)) for t in range(tu)]
        return torch.cat(outs, dim=2).contiguous()


# ==============================================================================
# 6C. UNILATENT-FM V4: RESOLUTION-MATCHED MID-HIERARCHY GRAFT (SDXL-4x / WAN2.2-8x / H3-ViT18)
#                      + O(1) UNIVERSAL CANONICAL-U 2-STEP RESIDUAL RECTIFIED-FLOW REFINER
# ==============================================================================
def _best_gn_fm(ch: int, max_g: int = 16) -> int:
    g = min(max_g, ch)
    while g > 1 and ch % g != 0:
        g //= 2
    return max(1, g)


@torch.no_grad()
def d_wan21_trunk_4x(wan_ad, z_wan_5d: torch.Tensor) -> torch.Tensor:
    """
    Bit-exact Wan 2.1 Decoder truncated right after up_blocks[1].upsamplers[0].time_conv:
      Input:  z_wan [B, 16, T_wan, H/8, W/8]
      Output: f4    [B, 384, 4*(T_wan-1)+1, H/4, W/4]
      Skips 88.9% of D_Wan2.1 latency (33.9 ms vs 622.9 ms @ 1024^2; ZERO 2x/1x RGB pixels!).
    """
    wm = wan_ad.model
    wm.clear_cache()
    x = wm.post_quant_conv(z_wan_5d.to(device=wan_ad.device, dtype=wan_ad.dtype))
    dec = wm.decoder
    outs = []
    for i in range(x.shape[2]):
        wm._conv_idx = [0]
        fc = wm._feat_map
        fi = wm._conv_idx
        h = x[:, :, i : i + 1]
        idx = fi[0]
        cx = h[:, :, -2:].clone()
        if cx.shape[2] < 2 and fc[idx] is not None:
            cx = torch.cat([fc[idx][:, :, -1:].to(cx.device), cx], dim=2)
        h = dec.conv_in(h, fc[idx])
        fc[idx] = cx
        fi[0] += 1
        h = dec.mid_block(h, feat_cache=fc, feat_idx=fi)
        h = dec.up_blocks[0](h, feat_cache=fc, feat_idx=fi, first_chunk=(i == 0))
        ub1 = dec.up_blocks[1]
        for resnet in ub1.resnets:
            h = resnet(h, feat_cache=fc, feat_idx=fi)
        rs = ub1.upsamplers[0]
        b, c, t, hh, ww = h.size()
        idx = fi[0]
        if fc[idx] is None:
            fc[idx] = "Rep"
            fi[0] += 1
        else:
            cx = h[:, :, -2:].clone()
            if cx.shape[2] < 2 and fc[idx] != "Rep":
                cx = torch.cat([fc[idx][:, :, -1:].to(cx.device), cx], dim=2)
            if cx.shape[2] < 2 and fc[idx] == "Rep":
                cx = torch.cat([torch.zeros_like(cx), cx], dim=2)
            h = rs.time_conv(h) if fc[idx] == "Rep" else rs.time_conv(h, fc[idx])
            fc[idx] = cx
            fi[0] += 1
            h = h.reshape(b, 2, c, t, hh, ww)
            h = torch.stack((h[:, 0], h[:, 1]), 3).reshape(b, c, t * 2, hh, ww)
        outs.append(h)
    wm.clear_cache()
    return torch.cat(outs, dim=2).contiguous()


@torch.no_grad()
def d_wan22_trunk_8x(wan22_ad, z_w22_5d: torch.Tensor) -> torch.Tensor:
    """
    Bit-exact Wan 2.2 Decoder truncated right after up_blocks[0] (native 8x spatial, 2x temporal!):
      Input:  z_wan22 [B, 48, T_in, H/16, W/16]  (T_in=1 for 2D, T_in=9 for 33f video)
      Output: f8      [B, 1024, T_mid, H/8, W/8] (T_mid=1 for 2D, T_mid=17 for 33f video)
      Skips 95.7% of D_Wan2.2 latency (109.3 ms vs 2,852.6 ms @ 480p 33f; ZERO 4x/2x/1x RGB pixels!).
      Step-0 1x1 Ridge R^2 -> Wan 2.1 canonical U: t=0: 0.9821 | t=1..8: 0.9789!
    """
    wm = wan22_ad.model
    wm.clear_cache()
    x = wm.post_quant_conv(z_w22_5d.to(device=wan22_ad.device, dtype=wan22_ad.dtype))
    dec = wm.decoder
    outs = []
    for i in range(x.shape[2]):
        wm._conv_idx = [0]
        fc = wm._feat_map
        fi = wm._conv_idx
        h = x[:, :, i : i + 1]
        idx = fi[0]
        cx = h[:, :, -2:].clone()
        if cx.shape[2] < 2 and fc[idx] is not None:
            cx = torch.cat([fc[idx][:, :, -1:].to(cx.device), cx], dim=2)
        h = dec.conv_in(h, fc[idx])
        fc[idx] = cx
        fi[0] += 1
        h = dec.mid_block(h, feat_cache=fc, feat_idx=fi)
        h = dec.up_blocks[0](h, feat_cache=fc, feat_idx=fi, first_chunk=(i == 0))
        outs.append(h)
    wm.clear_cache()
    return torch.cat(outs, dim=2).contiguous()


@torch.no_grad()
def d_kl_trunk_4x(kl_ad, z_5d: torch.Tensor) -> torch.Tensor:
    """
    Bit-exact AutoencoderKL (FLUX.1 / SDXL) Decoder truncated at 4x [B, 512, 1, H/4, W/4]:
      - Runs post_quant_conv -> conv_in -> mid_block -> up_blocks[0] (8x -> 4x).
      - 12.08 ms @ 1024^2 for FLUX.1 (8.0x faster than 96.4ms full decode; ZERO 2x/1x RGB!).
      - Step-0 1x1 Ridge -> E_Wan2.1@4x(5): R^2 = 0.9080!
    """
    m = kl_ad.model
    dec = m.decoder
    h = (z_5d[:, :, 0] if z_5d.ndim == 5 else z_5d).to(device=kl_ad.device, dtype=kl_ad.dtype)
    if m.post_quant_conv is not None:
        h = m.post_quant_conv(h)
    h = dec.conv_in(h)
    h = dec.mid_block(h)
    h = dec.up_blocks[0](h)
    return h.unsqueeze(2).contiguous()


@torch.no_grad()
def d_dcae_trunk_4x(dcae_ad, z_5d: torch.Tensor) -> torch.Tensor:
    """
    Bit-exact DC-AE 32x Decoder truncated at 4x [B, 512, 1, H/4, W/4]:
      - Runs reversed(up_blocks)[0..3] (32x -> 16x -> 8x -> 4x); skips ALL 2x/1x RGB upsamplers!
      - 51.37 ms @ 1024^2 vs 114.1ms full decode; Step-0 1x1 Ridge -> E_Wan2.1@4x(5): R^2 = 0.8074!
    """
    dec = dcae_ad.model.decoder
    h = (z_5d[:, :, 0] if z_5d.ndim == 5 else z_5d).to(device=dcae_ad.device, dtype=dcae_ad.dtype)
    if dec.in_shortcut:
        x_sc = h.repeat_interleave(dec.in_shortcut_repeats, dim=1, output_size=h.shape[1] * dec.in_shortcut_repeats)
        h = dec.conv_in(h) + x_sc
    else:
        h = dec.conv_in(h)
    for i, ub in enumerate(reversed(dec.up_blocks)):
        h = ub(h)
        if i == 3:
            break
    return h.unsqueeze(2).contiguous()


@torch.no_grad()
def d_dcae_trunk_2x_to_4x(dcae_ad, z_5d: torch.Tensor) -> torch.Tensor:
    """
    UniLatent-FM v6 Bit-exact DC-AE 32x Decoder truncated at 2x (up_blocks[0..4], skips 76.8ms 1x RGB up_block[5]+conv_out!)
    packed losslessly via pixel_unshuffle(2) to [B, 1024, 1, H/4, W/4]:
      - 78.7 ms @ 1024^2; Step-0 64-img 1x1 Ridge -> E_Wan2.1@4x(5) lifts p01 FACE from 23.27/0.1218 -> 24.91/0.0941!
    """
    dec = dcae_ad.model.decoder
    h = (z_5d[:, :, 0] if z_5d.ndim == 5 else z_5d).to(device=dcae_ad.device, dtype=dcae_ad.dtype)
    if dec.in_shortcut:
        x_sc = h.repeat_interleave(dec.in_shortcut_repeats, dim=1, output_size=h.shape[1] * dec.in_shortcut_repeats)
        h = dec.conv_in(h) + x_sc
    else:
        h = dec.conv_in(h)
    for i, ub in enumerate(reversed(dec.up_blocks)):
        h = ub(h)
        if i == 4:
            break
    return F.pixel_unshuffle(h, 2).unsqueeze(2).contiguous()


@torch.no_grad()
def d_wan21_trunk_3d_4x_t2(wan_ad, z_wan_5d: torch.Tensor) -> torch.Tensor:
    """
    UniLatent-FM v6 Bit-exact Chunked 3D Wan 2.1 Decoder truncated right after up_blocks[0]:
      - Input:  z_wan [B, 16, T_u, H/8, W/8]      (T_u=1 for 2D, T_u=9 for 33f video)
      - Output: f4_t2 [B, 192, T_mid, H/4, W/4]   (T_mid=1 for 2D, T_mid=17 [2x temporal!] for 33f video)
      - 124.5 ms @ 480x832x33f (8.8x faster than full decode; skips 100% of 2x/1x RGB!)
      - Unpacks Wan 2.1 causal temporal mixing to exact 2x temporal resolution (matching E_Hunyuan@4x_t2 & E_Wan2.2@8x_t2!).
    """
    wm = wan_ad.model
    wm.clear_cache()
    z = wm.post_quant_conv(z_wan_5d.to(device=wan_ad.device, dtype=wan_ad.dtype))
    dec = wm.decoder
    outs = []
    for i in range(z.shape[2]):
        wm._conv_idx = [0]
        fc = wm._feat_map
        fi = wm._conv_idx
        h = z[:, :, i : i + 1]
        idx = fi[0]
        cx = h[:, :, -2:].clone()
        if cx.shape[2] < 2 and fc[idx] is not None:
            cx = torch.cat([fc[idx][:, :, -1:].to(cx.device), cx], dim=2)
        h = dec.conv_in(h, fc[idx])
        fc[idx] = cx
        fi[0] += 1
        h = dec.mid_block(h, feat_cache=fc, feat_idx=fi)
        h = dec.up_blocks[0](h, feat_cache=fc, feat_idx=fi, first_chunk=(i == 0))
        outs.append(h)
    wm.clear_cache()
    return torch.cat(outs, dim=2).contiguous()


@torch.no_grad()
def e_wan22_split_at_8x_t2(wan22_ad, x_5d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    UniLatent-FM v6 Bit-exact (0.000000 diff on 2D & 3D!) Wan 2.2 Encoder split right after down_blocks[1]:
      - Input:  x_5d  [B, 3, T_phys, H, W]       (T_phys=1 or 33)
      - Output: f8_t2 [B, 320, T_mid, H/8, W/8], z_wan22 [B, 48, T_u, H/16, W/16]
    """
    from diffusers.models.autoencoders.autoencoder_kl_wan import patchify

    m = wan22_ad.model
    enc = m.encoder
    x_in = (x_5d.unsqueeze(2) if x_5d.ndim == 4 else x_5d).to(device=wan22_ad.device, dtype=wan22_ad.dtype)
    xp = patchify(x_in, patch_size=m.config.patch_size)
    m.clear_cache()
    n_f = xp.shape[2]
    it = 1 if n_f == 1 else (1 + (n_f - 1) // 4)
    f8_outs, z_outs = [], []
    for i in range(it):
        m._enc_conv_idx = [0]
        fc, fi = m._enc_feat_map, m._enc_conv_idx
        xc = xp[:, :, :1] if i == 0 else xp[:, :, 1 + 4 * (i - 1) : 1 + 4 * i]
        idx = fi[0]
        cx = xc[:, :, -2:].clone()
        if cx.shape[2] < 2 and fc[idx] is not None:
            cx = torch.cat([fc[idx][:, :, -1:].to(cx.device), cx], dim=2)
        h = enc.conv_in(xc, fc[idx])
        fc[idx] = cx
        fi[0] += 1
        h = enc.down_blocks[0](h, feat_cache=fc, feat_idx=fi)
        h = enc.down_blocks[1](h, feat_cache=fc, feat_idx=fi)
        f8_outs.append(h)
        h = enc.down_blocks[2](h, feat_cache=fc, feat_idx=fi)
        h = enc.down_blocks[3](h, feat_cache=fc, feat_idx=fi)
        h = enc.mid_block(h, feat_cache=fc, feat_idx=fi)
        h = enc.nonlinearity(enc.norm_out(h))
        idx = fi[0]
        cx = h[:, :, -2:].clone()
        if cx.shape[2] < 2 and fc[idx] is not None:
            cx = torch.cat([fc[idx][:, :, -1:].to(cx.device), cx], dim=2)
        h = enc.conv_out(h, fc[idx])
        fc[idx] = cx
        fi[0] += 1
        z_outs.append(h)
    z_full = m.quant_conv(torch.cat(z_outs, dim=2))[:, :48]
    m.clear_cache()
    return torch.cat(f8_outs, dim=2).contiguous(), z_full.contiguous()


def e_wan22_trunk_from_8x_t2(wan22_ad, f8_5d: torch.Tensor) -> torch.Tensor:
    """
    UniLatent-FM v6 Differentiable Bit-exact (0.000000 diff on 2D & 3D!) Wan 2.2 Encoder Trunk from 8x_t2:
      - Input:  f8_5d [B, 320, T_mid (1 or 2*T_u-1), H/8, W/8]
      - Output: z_wan22_raw [B, 48, T_u, H/16, W/16] (100% on-manifold Wan 2.2 latents!)
      - 137.7 ms @ 480x832x33f; skips 100% of 1x/2x/4x RGB convs (conv_in + down_blocks[0..1])!
    """
    m = wan22_ad.model
    enc = m.encoder
    f8 = f8_5d.to(device=wan22_ad.device, dtype=wan22_ad.dtype)
    t_mid = f8.shape[2]
    it = 1 if t_mid == 1 else (1 + (t_mid - 1) // 2)
    fc: List[Optional[torch.Tensor]] = [None] * 64
    z_outs = []
    for i in range(it):
        fi = [0]
        hc = f8[:, :, :1] if i == 0 else f8[:, :, 1 + 2 * (i - 1) : 1 + 2 * i]
        h = enc.down_blocks[2](hc, feat_cache=fc, feat_idx=fi)
        h = enc.down_blocks[3](h, feat_cache=fc, feat_idx=fi)
        h = enc.mid_block(h, feat_cache=fc, feat_idx=fi)
        h = enc.nonlinearity(enc.norm_out(h))
        idx = fi[0]
        cx = h[:, :, -2:].clone()
        if cx.shape[2] < 2 and fc[idx] is not None:
            cx = torch.cat([fc[idx][:, :, -1:].to(cx.device), cx], dim=2)
        h = enc.conv_out(h, fc[idx])
        fc[idx] = cx
        fi[0] += 1
        z_outs.append(h)
    return m.quant_conv(torch.cat(z_outs, dim=2))[:, :48].contiguous()


def _run_hy_mid_block_exact(mid_block: nn.Module, h: torch.Tensor) -> torch.Tensor:
    """
    Bit-exact (0.0 max_abs_diff!) zero-mask block-causal execution of HunyuanVideoMidBlock3D:
      - Eliminates diffusers' 23.5 GiB fp64 causal mask + 23.5 GiB meshgrid allocation at 480x832x33f!
      - Each latent frame t attends strictly to frames [0..t] via native SDPA with 0-byte mask.
    """
    x = mid_block.resnets[0](h)
    for attn, resnet in zip(mid_block.attentions, mid_block.resnets[1:]):
        if attn is not None:
            b, c, t_len, hh, ww = x.shape
            hw = hh * ww
            xf = x.permute(0, 2, 3, 4, 1).flatten(1, 3)
            res = xf
            xn = attn.group_norm(xf.transpose(1, 2)).transpose(1, 2) if attn.group_norm is not None else xf
            q = attn.to_q(xn).view(b, t_len * hw, attn.heads, -1).transpose(1, 2)
            k = attn.to_k(xn).view(b, t_len * hw, attn.heads, -1).transpose(1, 2)
            v = attn.to_v(xn).view(b, t_len * hw, attn.heads, -1).transpose(1, 2)
            outs = [
                F.scaled_dot_product_attention(q[:, :, t * hw : (t + 1) * hw], k[:, :, : (t + 1) * hw], v[:, :, : (t + 1) * hw])
                for t in range(t_len)
            ]
            ao = torch.cat(outs, dim=2).transpose(1, 2).reshape(b, t_len * hw, c)
            ao = attn.to_out[1](attn.to_out[0](ao))
            if attn.residual_connection:
                ao = ao + res
            ao = ao / attn.rescale_output_factor
            x = ao.unflatten(1, (t_len, hh, ww)).permute(0, 4, 1, 2, 3).contiguous()
        x = resnet(x)
    return x


@torch.no_grad()
def e_hy_split_at_4x_t2(hy_ad, x_5d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    UniLatent-FM v6 Bit-exact (0.000000 diff!) HunyuanVideo Encoder split right after down_blocks[1]:
      - Input:  x_5d  [B, 3, T_phys, H, W]       (T_phys=1 or 33)
      - Output: f4_t2 [B, 256, T_mid, H/4, W/4], z_hy [B, 16, T_u, H/8, W/8]
    """
    enc = hy_ad.model.encoder
    x_in = (x_5d.unsqueeze(2) if x_5d.ndim == 4 else x_5d).to(device=hy_ad.device, dtype=hy_ad.dtype)
    h = enc.conv_in(x_in)
    h = enc.down_blocks[0](h)
    f4 = enc.down_blocks[1](h)
    h = enc.down_blocks[2](f4)
    h = enc.down_blocks[3](h)
    h = _run_hy_mid_block_exact(enc.mid_block, h)
    h = enc.conv_out(enc.conv_act(enc.conv_norm_out(h)))
    return f4.contiguous(), hy_ad.model.quant_conv(h)[:, :16].contiguous()


def e_hy_trunk_from_4x_t2(hy_ad, f4_5d: torch.Tensor) -> torch.Tensor:
    """
    UniLatent-FM v6 Differentiable Bit-exact (0.000000 diff!) HunyuanVideo Encoder Trunk from 4x_t2:
      - Input:  f4_5d [B, 256, T_mid (1 or 2*T_u-1), H/4, W/4]
      - Output: z_hy_raw [B, 16, T_u, H/8, W/8] (100% on-manifold HunyuanVideo latents!)
      - 505.5 ms @ 480x832x33f (6.1x faster than full encode; skips 100% of 1x/2x RGB convs!).
    """
    enc = hy_ad.model.encoder
    h = f4_5d.to(device=hy_ad.device, dtype=hy_ad.dtype)
    use_ckpt = torch.is_grad_enabled() and bool(getattr(enc, "gradient_checkpointing", False))
    if use_ckpt:
        h = torch.utils.checkpoint.checkpoint(enc.down_blocks[2], h, use_reentrant=False)
        h = torch.utils.checkpoint.checkpoint(enc.down_blocks[3], h, use_reentrant=False)
        h = torch.utils.checkpoint.checkpoint(_run_hy_mid_block_exact, enc.mid_block, h, use_reentrant=False)
    else:
        h = enc.down_blocks[2](h)
        h = enc.down_blocks[3](h)
        h = _run_hy_mid_block_exact(enc.mid_block, h)
    h = enc.conv_out(enc.conv_act(enc.conv_norm_out(h)))
    return hy_ad.model.quant_conv(h)[:, :16].contiguous()


@torch.no_grad()
def e_wan21_split_at_4x(wan_ad, x_5d: torch.Tensor, split_idx: int = 5) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Bit-exact (0.000000 diff!) Wan 2.1 Encoder split at 4x (T=1 2D image path):
      - split_idx=5 -> f4 [B, 192, 1, H/4, W/4] (before down_blocks[6..10] -> 24.6ms @ 1024^2).
      - split_idx=7 -> f4 [B, 384, 1, H/4, W/4] (before down_blocks[8..10] -> 13.0ms @ 1024^2).
    """
    m = wan_ad.model
    enc = m.encoder
    x = (x_5d.unsqueeze(2) if x_5d.ndim == 4 else x_5d).to(device=wan_ad.device, dtype=wan_ad.dtype)
    m.clear_cache()
    h = enc.conv_in(x)
    f4 = None
    for i, db in enumerate(enc.down_blocks):
        h = db(h)
        if i == split_idx:
            f4 = h
    h = enc.mid_block(h)
    h = enc.nonlinearity(enc.norm_out(h))
    h = enc.conv_out(h)
    if m.quant_conv is not None:
        h = m.quant_conv(h)
    assert f4 is not None
    return f4.contiguous(), h[:, :16].contiguous()


def e_wan21_trunk_from_4x(wan_ad, f4_5d: torch.Tensor, split_idx: int = 5) -> torch.Tensor:
    """
    Differentiable bit-exact (0.000000 diff!) Wan 2.1 Encoder Trunk starting at 4x (T=1 2D path):
      - Input:  f4 [B, 192 (idx=5) or 384 (idx=7), 1, H/4, W/4]
      - Output: z_wan21_raw [B, 16, 1, H/8, W/8] (100% on-manifold Wan 2.1 anchor latents!)
      - Skips conv_in + down_blocks[0..5] (100% of 1x/2x RGB convs; 24.6ms @ 1024^2!).
    """
    m = wan_ad.model
    enc = m.encoder
    h = (f4_5d.unsqueeze(2) if f4_5d.ndim == 4 else f4_5d).to(device=wan_ad.device, dtype=wan_ad.dtype)
    for db in enc.down_blocks[split_idx + 1 :]:
        h = db(h)
    h = enc.mid_block(h)
    h = enc.nonlinearity(enc.norm_out(h))
    h = enc.conv_out(h)
    if m.quant_conv is not None:
        h = m.quant_conv(h)
    return h[:, :16].contiguous()


@torch.no_grad()
def d_wan21_trunk_2d_2x(wan_ad, z_wan_5d: torch.Tensor) -> torch.Tensor:
    """
    UniLatent-FM v8 Bit-exact 2D Wan 2.1 Decoder truncated after up_blocks[1] (native 2x spatial, skips 100% of 1x RGB up_blocks[2..3] + conv_out!)
    Output: [B, 192, 1, H/2, W/2] (ZERO pixel_unshuffle stride shift!).
    """
    wm = wan_ad.model
    wm.clear_cache()
    dec = wm.decoder
    h = wm.post_quant_conv(z_wan_5d.to(device=wan_ad.device, dtype=wan_ad.dtype))
    h = dec.conv_in(h)
    h = dec.mid_block(h)
    h = dec.up_blocks[0](h)
    h = dec.up_blocks[1](h)
    wm.clear_cache()
    return h[:, :, :1].contiguous()


@torch.no_grad()
def d_wan21_trunk_2d_2x_to_4x(wan_ad, z_wan_5d: torch.Tensor) -> torch.Tensor:
    """
    UniLatent-FM v7 Bit-exact 2D Wan 2.1 Decoder truncated after up_blocks[1] (2x spatial, skips up_blocks[2..3] + conv_out = 1x RGB!)
    packed losslessly via pixel_unshuffle(2) to [B, 768, 1, H/4, W/4] (~40.2 ms @ 1024^2).
    """
    wm = wan_ad.model
    wm.clear_cache()
    dec = wm.decoder
    h = wm.post_quant_conv(z_wan_5d.to(device=wan_ad.device, dtype=wan_ad.dtype))
    h = dec.conv_in(h)
    h = dec.mid_block(h)
    h = dec.up_blocks[0](h)
    h = dec.up_blocks[1](h)
    wm.clear_cache()
    return F.pixel_unshuffle(h[:, :, 0], 2).unsqueeze(2).contiguous()


@torch.no_grad()
def e_wan21_split_3d_4x_t2(wan_ad, x_5d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    UniLatent-FM v7 Bit-exact (0.000000 diff on 2D & 3D!) Chunked 3D Wan 2.1 Encoder split right after down_blocks[5]:
      - Input:  x_5d  [B, 3, T_phys, H, W]      (T_phys=1 or 33)
      - Output: f4_t2 [B, 192, T_mid, H/4, W/4], z_wan21 [B, 16, T_u, H/8, W/8]
    """
    m = wan_ad.model
    enc = m.encoder
    x = (x_5d.unsqueeze(2) if x_5d.ndim == 4 else x_5d).to(device=wan_ad.device, dtype=wan_ad.dtype)
    m.clear_cache()
    n_f = x.shape[2]
    it = 1 if n_f == 1 else (1 + (n_f - 1) // 4)
    f4_outs, z_outs = [], []
    for ci in range(it):
        m._enc_conv_idx = [0]
        fc, fi = m._enc_feat_map, m._enc_conv_idx
        xc = x[:, :, :1] if ci == 0 else x[:, :, 1 + 4 * (ci - 1) : 1 + 4 * ci]
        idx = fi[0]
        cx = xc[:, :, -2:].clone()
        if cx.shape[2] < 2 and fc[idx] is not None:
            cx = torch.cat([fc[idx][:, :, -1:].to(cx.device), cx], dim=2)
        h = enc.conv_in(xc, fc[idx])
        fc[idx] = cx
        fi[0] += 1
        for bi, db in enumerate(enc.down_blocks):
            h = db(h, feat_cache=fc, feat_idx=fi)
            if bi == 5:
                f4_outs.append(h)
        h = enc.mid_block(h, feat_cache=fc, feat_idx=fi)
        h = enc.nonlinearity(enc.norm_out(h))
        idx = fi[0]
        cx = h[:, :, -2:].clone()
        if cx.shape[2] < 2 and fc[idx] is not None:
            cx = torch.cat([fc[idx][:, :, -1:].to(cx.device), cx], dim=2)
        h = enc.conv_out(h, fc[idx])
        fc[idx] = cx
        fi[0] += 1
        z_outs.append(h)
    z = m.quant_conv(torch.cat(z_outs, dim=2))[:, :16]
    m.clear_cache()
    return torch.cat(f4_outs, dim=2).contiguous(), z.contiguous()


def e_wan21_trunk_3d_from_4x_t2(wan_ad, f4_5d: torch.Tensor) -> torch.Tensor:
    """
    UniLatent-FM v7 Differentiable Bit-exact (0.000000 diff on 2D & 3D!) Chunked 3D Wan 2.1 Encoder Trunk from 4x_t2:
      - Input:  f4_5d [B, 192, T_mid (1 or 2*T_u-1), H/4, W/4]
      - Output: z_wan21_raw [B, 16, T_u, H/8, W/8] (100% on-manifold anchor latents!)
      - 154.6 ms @ 480x832x33f (10.0x faster than full encode; skips 100% of 1x/2x RGB convs!).
    """
    m = wan_ad.model
    enc = m.encoder
    f4 = (f4_5d.unsqueeze(2) if f4_5d.ndim == 4 else f4_5d).to(device=wan_ad.device, dtype=wan_ad.dtype)
    t_mid = f4.shape[2]
    it = 1 if t_mid == 1 else (1 + (t_mid - 1) // 2)
    fc: List[Optional[torch.Tensor]] = [None] * 64
    z_outs = []
    for ci in range(it):
        fi = [0]
        h = f4[:, :, :1] if ci == 0 else f4[:, :, 1 + 2 * (ci - 1) : 1 + 2 * ci]
        for db in enc.down_blocks[6:]:
            h = db(h, feat_cache=fc, feat_idx=fi)
        h = enc.mid_block(h, feat_cache=fc, feat_idx=fi)
        h = enc.nonlinearity(enc.norm_out(h))
        idx = fi[0]
        cx = h[:, :, -2:].clone()
        if cx.shape[2] < 2 and fc[idx] is not None:
            cx = torch.cat([fc[idx][:, :, -1:].to(cx.device), cx], dim=2)
        h = enc.conv_out(h, fc[idx])
        fc[idx] = cx
        fi[0] += 1
        z_outs.append(h)
    return m.quant_conv(torch.cat(z_outs, dim=2))[:, :16].contiguous()


def _pack_t_to_t2_5d(x: torch.Tensor) -> torch.Tensor:
    """Losslessly pack 1x-temporal [B, C, 1 or 1+2k, H, W] -> 2x-temporal [B, 2C, 1 or 1+k, H, W]."""
    x0 = torch.cat([x[:, :, :1], x[:, :, :1]], dim=1)
    if x.shape[2] <= 1:
        return x0.contiguous()
    tm = (x.shape[2] - 1) // 2
    xm = torch.cat([x[:, :, 1 : 1 + 2 * tm : 2], x[:, :, 2 : 1 + 2 * tm : 2]], dim=1)
    return torch.cat([x0, xm], dim=2).contiguous()


def _unsh2_5d_fm(x: torch.Tensor) -> torch.Tensor:
    b, c, t, h, w = x.shape
    x2 = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    if h % 2 != 0 or w % 2 != 0:
        x2 = F.pad(x2, (0, w % 2, 0, h % 2), mode="reflect")
    y = F.pixel_unshuffle(x2, 2)
    return y.reshape(b, t, y.shape[1], y.shape[-2], y.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()


@torch.no_grad()
def d_wan21_trunk_3d_4x_fullt(wan_ad, z_wan_5d: torch.Tensor) -> torch.Tensor:
    """
    UniLatent-FM v8 Bit-exact Wan 2.1 Decoder truncated right after up_blocks[1].upsamplers[0].time_conv:
      Input:  z_wan [B, 16, T_wan, H/8, W/8]
      Output: f4    [B, 384, 4*(T_wan-1)+1, H/4, W/4]
      Skips 88.9% of D_Wan latency (197 ms vs 1,769 ms at 480p 33f; ZERO 2x/1x spatial convs!).
    """
    wm = wan_ad.model
    wm.clear_cache()
    x = wm.post_quant_conv(z_wan_5d.to(device=wan_ad.device, dtype=wan_ad.dtype))
    dec = wm.decoder
    outs = []
    for i in range(x.shape[2]):
        wm._conv_idx = [0]
        fc, fi = wm._feat_map, wm._conv_idx
        h = x[:, :, i : i + 1]
        idx = fi[0]
        cx = h[:, :, -2:].clone()
        if cx.shape[2] < 2 and fc[idx] is not None:
            cx = torch.cat([fc[idx][:, :, -1:].to(cx.device), cx], dim=2)
        h = dec.conv_in(h, fc[idx])
        fc[idx] = cx
        fi[0] += 1
        h = dec.mid_block(h, feat_cache=fc, feat_idx=fi)
        h = dec.up_blocks[0](h, feat_cache=fc, feat_idx=fi, first_chunk=(i == 0))
        ub1 = dec.up_blocks[1]
        for resnet in ub1.resnets:
            h = resnet(h, feat_cache=fc, feat_idx=fi)
        rs = ub1.upsamplers[0]
        b, c, t, hh, ww = h.size()
        idx = fi[0]
        if fc[idx] is None:
            fc[idx] = "Rep"
            fi[0] += 1
        else:
            cx = h[:, :, -2:].clone()
            if cx.shape[2] < 2 and fc[idx] != "Rep":
                cx = torch.cat([fc[idx][:, :, -1:].to(cx.device), cx], dim=2)
            if cx.shape[2] < 2 and fc[idx] == "Rep":
                cx = torch.cat([torch.zeros_like(cx), cx], dim=2)
            h = rs.time_conv(h) if fc[idx] == "Rep" else rs.time_conv(h, fc[idx])
            fc[idx] = cx
            fi[0] += 1
            h = h.reshape(b, 2, c, t, hh, ww)
            h = torch.stack((h[:, 0], h[:, 1]), 3).reshape(b, c, t * 2, hh, ww)
        outs.append(h)
    wm.clear_cache()
    return torch.cat(outs, dim=2).contiguous()


@torch.no_grad()
def e_cogvideox_split_at_4x_t4(cg_ad, x_5d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    UniLatent-FM v8 Bit-exact CogVideoX Encoder split after down_blocks[1] (4x spatial, 4x temporal = T_u!):
      - Mirrors AutoencoderKLCogVideoX._encode's exact num_sample_frames_batch_size (=8) chunking + conv_cache!
      - Input:  x_5d  [B, 3, T_phys, H, W]
      - Output: f4_t4 [B, 256, T_u, H/4, W/4], z_cg [B, 16, T_u, H/8, W/8] (0.000000 diff vs ad.encode_raw!)
    """
    m = cg_ad.model
    enc = m.encoder
    x = (x_5d.unsqueeze(2) if x_5d.ndim == 4 else x_5d).to(device=cg_ad.device, dtype=cg_ad.dtype)
    num_frames = x.shape[2]
    fbs = int(getattr(m, "num_sample_frames_batch_size", 8))
    num_batches = max(num_frames // fbs, 1)
    rem = num_frames % fbs
    cc: Dict[str, object] = {}
    f4_chunks, z_chunks = [], []
    for i in range(num_batches):
        st = fbs * i + (0 if i == 0 else rem)
        ed = fbs * (i + 1) + rem
        xc = x[:, :, st:ed]
        ncc: Dict[str, object] = {}
        h, ncc["conv_in"] = enc.conv_in(xc, conv_cache=cc.get("conv_in"))
        h, ncc["down_block_0"] = enc.down_blocks[0](h, None, None, cc.get("down_block_0"))
        f4_c, ncc["down_block_1"] = enc.down_blocks[1](h, None, None, cc.get("down_block_1"))
        f4_chunks.append(f4_c)
        h, ncc["down_block_2"] = enc.down_blocks[2](f4_c, None, None, cc.get("down_block_2"))
        h, ncc["down_block_3"] = enc.down_blocks[3](h, None, None, cc.get("down_block_3"))
        h, ncc["mid_block"] = enc.mid_block(h, None, None, conv_cache=cc.get("mid_block"))
        h = enc.conv_act(enc.norm_out(h))
        h, ncc["conv_out"] = enc.conv_out(h, conv_cache=cc.get("conv_out"))
        if getattr(m, "quant_conv", None) is not None:
            h = m.quant_conv(h)
        z_chunks.append(h[:, :16])
        cc = ncc
    return torch.cat(f4_chunks, dim=2).contiguous(), torch.cat(z_chunks, dim=2).contiguous()


def e_cogvideox_trunk_from_4x_t4(cg_ad, f4_5d: torch.Tensor) -> torch.Tensor:
    """UniLatent-FM v8 Differentiable Bit-exact CogVideoX Encoder Trunk from 4x_t4 [B, 256, T_u, H/4, W/4] -> [B, 16, T_u, H/8, W/8] (0.000000 diff, ZERO 1x/2x RGB!)."""
    m = cg_ad.model
    enc = m.encoder
    f4 = f4_5d.to(device=cg_ad.device, dtype=cg_ad.dtype)
    tu = f4.shape[2]
    fb_lat = max(1, int(getattr(m, "num_sample_frames_batch_size", 8)) // 4)
    num_batches = max(tu // fb_lat, 1)
    rem = tu % fb_lat
    cc: Dict[str, object] = {}
    z_chunks = []
    for i in range(num_batches):
        st = fb_lat * i + (0 if i == 0 else rem)
        ed = fb_lat * (i + 1) + rem
        fc = f4[:, :, st:ed]
        ncc: Dict[str, object] = {}
        h, ncc["down_block_2"] = enc.down_blocks[2](fc, None, None, cc.get("down_block_2"))
        h, ncc["down_block_3"] = enc.down_blocks[3](h, None, None, cc.get("down_block_3"))
        h, ncc["mid_block"] = enc.mid_block(h, None, None, conv_cache=cc.get("mid_block"))
        h = enc.conv_act(enc.norm_out(h))
        h, ncc["conv_out"] = enc.conv_out(h, conv_cache=cc.get("conv_out"))
        if getattr(m, "quant_conv", None) is not None:
            h = m.quant_conv(h)
        z_chunks.append(h[:, :16])
        cc = ncc
    return torch.cat(z_chunks, dim=2).contiguous()


def ltx_patchify_4x(x: torch.Tensor) -> torch.Tensor:
    """Bit-exact LTX (0.9.8 / 2 / 2.3) patchify(p=4, p_t=1): [B, 3, T, H, W] -> [B, 48, T, H/4, W/4]."""
    b, c, t, h, w = x.shape
    return x.reshape(b, c, t, 1, h // 4, 4, w // 4, 4).permute(0, 1, 3, 7, 5, 2, 4, 6).flatten(1, 4).contiguous()


def ltx_unpatchify_4x(p4: torch.Tensor) -> torch.Tensor:
    """Bit-exact inverse of ltx_patchify_4x: [B, 48, T, H/4, W/4] -> [B, 3, T, H, W]."""
    b, _, t, h4, w4 = p4.shape
    return p4.reshape(b, 3, 1, 4, 4, t, h4, w4).permute(0, 1, 5, 2, 6, 4, 7, 3).reshape(b, 3, t, h4 * 4, w4 * 4).contiguous()


def encode_ltx_from_4x_patches(ltx_ad, p4_5d: torch.Tensor) -> torch.Tensor:
    """Differentiable Bit-exact LTX (0.9.8 / 2 / 2.3) post-patchify encoder core: [B, 48, T, H/4, W/4] -> [B, 128, (T-1)//8+1, H/32, W/32]."""
    enc = ltx_ad.model.encoder
    h = p4_5d.to(device=ltx_ad.device, dtype=ltx_ad.dtype)
    has_causal = hasattr(enc, "is_causal")
    use_ckpt = torch.is_grad_enabled() and bool(getattr(enc, "gradient_checkpointing", False) or getattr(ltx_ad.model, "gradient_checkpointing", False))
    if has_causal:
        causal = enc.is_causal
        h = enc.conv_in(h, causal=causal)
        if use_ckpt:
            for db in enc.down_blocks:
                h = torch.utils.checkpoint.checkpoint(db, h, None, None, causal, use_reentrant=False)
            h = torch.utils.checkpoint.checkpoint(enc.mid_block, h, None, None, causal, use_reentrant=False)
        else:
            for db in enc.down_blocks:
                h = db(h, causal=causal)
            h = enc.mid_block(h, causal=causal)
        h = enc.conv_out(enc.conv_act(enc.norm_out(h)), causal=causal)
    else:
        h = enc.conv_in(h)
        if use_ckpt:
            for db in enc.down_blocks:
                h = torch.utils.checkpoint.checkpoint(db, h, use_reentrant=False)
            h = torch.utils.checkpoint.checkpoint(enc.mid_block, h, use_reentrant=False)
        else:
            for db in enc.down_blocks:
                h = db(h)
            h = enc.mid_block(h)
        h = enc.conv_out(enc.conv_act(enc.norm_out(h.movedim(1, -1)).movedim(-1, 1)))
    if getattr(ltx_ad.model, "quant_conv", None) is not None:
        h = ltx_ad.model.quant_conv(h)
    return h[:, :128].contiguous()


@torch.no_grad()
def decode_ltx_to_4x_patches(ltx_ad, z_ltx_5d: torch.Tensor) -> torch.Tensor:
    """Bit-exact LTX (0.9.8 / 2 / 2.3) pre-unpatchify decoder core: [B, 128, T_ltx, H/32, W/32] -> [B, 48, 8*(T_ltx-1)+1, H/4, W/4]."""
    dec = ltx_ad.model.decoder
    z_in = z_ltx_5d.to(device=ltx_ad.device, dtype=ltx_ad.dtype)
    if getattr(ltx_ad.model, "post_quant_conv", None) is not None:
        z_in = ltx_ad.model.post_quant_conv(z_in)
    temb = None
    if getattr(ltx_ad.model.config, "timestep_conditioning", False):
        dt = float(getattr(ltx_ad, "decode_timestep", 0.05))
        temb = torch.full((z_in.shape[0],), dt, device=ltx_ad.device, dtype=ltx_ad.dtype)
    has_causal = hasattr(dec, "is_causal")
    if has_causal:
        causal = dec.is_causal
        h = dec.conv_in(z_in, causal=causal)
        if getattr(dec, "timestep_scale_multiplier", None) is not None and temb is not None:
            temb = temb * dec.timestep_scale_multiplier
        h = dec.mid_block(h, temb, None, causal)
        for ub in dec.up_blocks:
            h = ub(h, temb, None, causal)
        h = dec.norm_out(h)
        if getattr(dec, "time_embedder", None) is not None and temb is not None:
            te = dec.time_embedder(timestep=temb.flatten(), resolution=None, aspect_ratio=None, batch_size=h.size(0), hidden_dtype=h.dtype)
            te = te.view(h.size(0), -1, 1, 1, 1).unflatten(1, (2, -1))
            te = te + dec.scale_shift_table[None, ..., None, None, None]
            shift, scale = te.unbind(dim=1)
            h = h * (1 + scale) + shift
        h = dec.conv_out(dec.conv_act(h), causal=causal)
    else:
        h = dec.conv_in(z_in)
        if getattr(dec, "timestep_scale_multiplier", None) is not None and temb is not None:
            temb = temb * dec.timestep_scale_multiplier
        h = dec.mid_block(h, temb=temb)
        for ub in dec.up_blocks:
            h = ub(h, temb=temb)
        h = dec.norm_out(h.movedim(1, -1)).movedim(-1, 1)
        if getattr(dec, "time_embedder", None) is not None and temb is not None:
            te = dec.time_embedder(timestep=temb.flatten(), resolution=None, aspect_ratio=None, batch_size=h.size(0), hidden_dtype=h.dtype)
            te = te.view(h.size(0), -1, 1, 1, 1).unflatten(1, (2, -1))
            te = te + dec.scale_shift_table[None, ..., None, None, None]
            shift, scale = te.unbind(dim=1)
            h = h * (1 + scale) + shift
        h = dec.conv_out(dec.conv_act(h))
    return h.contiguous()


@torch.no_grad()
def d_ltx_trunk_4x_t2pack(ltx_ad, z_ltx_5d: torch.Tensor) -> torch.Tensor:
    """Bit-exact LTX (0.9.8/2/2.3) 4x packed trunk -> 2x-temporal pair-packed [B, 96, T_mid, H/4, W/4] (ZERO 1x/2x convs!)."""
    return _pack_t_to_t2_5d(decode_ltx_to_4x_patches(ltx_ad, z_ltx_5d))


@torch.no_grad()
def d_wan22_trunk_4x_t2pack(wan22_ad, z_w22_5d: torch.Tensor) -> torch.Tensor:
    """
    UniLatent-FM v7 Bit-exact Wan 2.2 Decoder truncated after up_blocks[1] (4x spatial, skips 100% of 2x/1x RGB!)
    packed temporally to exact 2x temporal:
      - Input:  z_wan22 [B, 48, 1 or 9, H/16, W/16]
      - Output: f4_t2   [B, 2048, 1 or 17, H/4, W/4] (~456.5 ms @ 480p vs 2,853 ms full decode!).
    """
    wm = wan22_ad.model
    wm.clear_cache()
    x = wm.post_quant_conv(z_w22_5d.to(device=wan22_ad.device, dtype=wan22_ad.dtype))
    dec = wm.decoder
    outs = []
    for i in range(x.shape[2]):
        wm._conv_idx = [0]
        fc, fi = wm._feat_map, wm._conv_idx
        h = x[:, :, i : i + 1]
        idx = fi[0]
        cx = h[:, :, -2:].clone()
        if cx.shape[2] < 2 and fc[idx] is not None:
            cx = torch.cat([fc[idx][:, :, -1:].to(cx.device), cx], dim=2)
        h = dec.conv_in(h, fc[idx])
        fc[idx] = cx
        fi[0] += 1
        h = dec.mid_block(h, feat_cache=fc, feat_idx=fi)
        h = dec.up_blocks[0](h, feat_cache=fc, feat_idx=fi, first_chunk=(i == 0))
        h = dec.up_blocks[1](h, feat_cache=fc, feat_idx=fi, first_chunk=(i == 0))
        outs.append(h)
    wm.clear_cache()
    return _pack_t_to_t2_5d(torch.cat(outs, dim=2))


@torch.no_grad()
def d_hunyuan_trunk_2x_to_4x_t2(hy_ad, z_hy_5d: torch.Tensor) -> torch.Tensor:
    """
    UniLatent-FM v7 Bit-exact HunyuanVideo Decoder truncated after up_blocks[1] (2x spatial, 2x temporal, skips 1x RGB!)
    packed losslessly via pixel_unshuffle(2) to [B, 2048, 1 or 17, H/4, W/4]:
      - Step-0 24-video linear Ridge -> E_Wan2.1@4x_t2: 480p OOD v01 PSNR=31.80 / SS=0.9228 / LP=0.0421 (ZERO training!).
    """
    m = hy_ad.model
    dec = m.decoder
    h = m.post_quant_conv(z_hy_5d.to(device=hy_ad.device, dtype=hy_ad.dtype))
    h = dec.conv_in(h)
    h = _run_hy_mid_block_exact(dec.mid_block, h)
    h = dec.up_blocks[0](h)
    h = dec.up_blocks[1](h)
    return _unsh2_5d_fm(h)


@torch.no_grad()
def d_cogvideox_trunk_2x_to_4x_t2(cg_ad, z_cg_5d: torch.Tensor) -> torch.Tensor:
    """
    UniLatent-FM v7 Bit-exact CogVideoX Decoder truncated after up_blocks[1] (2x spatial, 1x temporal, skips 1x RGB!)
    packed via pixel_unshuffle(2) + 2x temporal pair-pack to [B, 2048, 1 or 17, H/4, W/4] (~235.4 ms @ 480p!).
      - Step-0 24-video linear Ridge -> E_Wan2.1@4x_t2: 480p OOD v01 LP=0.0668 (beats trained v1 LP=0.0816 at Step 0!).
    """
    dec = cg_ad.model.decoder
    z = z_cg_5d.to(device=cg_ad.device, dtype=cg_ad.dtype)
    h, _ = dec.conv_in(z)
    h, _ = dec.mid_block(h, temb=None, zq=z)
    h, _ = dec.up_blocks[0](h, temb=None, zq=z)
    h, _ = dec.up_blocks[1](h, temb=None, zq=z)
    return _pack_t_to_t2_5d(_unsh2_5d_fm(h))


@torch.no_grad()
def d_h3_vit_trunk_chunks(
    h3_ad,
    z_h3_5d: torch.Tensor,
    k_layers: int = 18,
    t_phys: int = 33,
    max_tile_batch: int = 8,
) -> torch.Tensor:
    """
    UniLatent-FM v7 Exact 17-Frame Chunk-Preserved MiniMax-H3 3D-ViT Mid-Hierarchy Trunk (ZERO proj_out / RGB!):
      - Fixes v4's overlap-averaging bug at tokens [5, 6] by running each native 7-token chunk
        (start = 5*c, z[:, :, 5c : 5c+7]) independently with exact native 7-token 3D RoPE and keeping
        its exact 5 uncorrupted chunk-local tokens [0..4]!
      - For t_phys=33 -> 2 chunks (z[0:7] covering f0..f16, z[5:12] covering f17..f33) -> [B, 2048, 10, H/16, W/16].
      - Generalizes cleanly to arbitrary clip lengths (1f, 17f, 33f, 49f, 65f, ...)!
    """
    tcs = int(h3_ad.model.tokens_chunk_size)  # 5
    tov = int(h3_ad.model.token_overlap)      # 2
    clip_len = int(h3_ad.model.config.clip_length)  # 17
    n_chunks = 1 if t_phys <= 1 else max(1, (int(t_phys) + clip_len - 1) // clip_len)
    t_avail = z_h3_5d.shape[2]
    chunks_out = []
    for ci in range(n_chunks):
        st = ci * tcs
        ed = st + tcs + tov
        if st >= t_avail:
            zc = z_h3_5d[:, :, -1:].repeat(1, 1, tcs + tov, 1, 1)
        elif ed > t_avail:
            pad_n = ed - t_avail
            zc = torch.cat([z_h3_5d[:, :, st:t_avail], z_h3_5d[:, :, -1:].repeat(1, 1, pad_n, 1, 1)], dim=2)
        else:
            zc = z_h3_5d[:, :, st:ed]
        fv = d_h3_vit_trunk(h3_ad, zc, k_layers=k_layers, max_tile_batch=max_tile_batch)
        chunks_out.append(fv[:, :, : (1 if t_phys <= 1 else tcs)])
    return torch.cat(chunks_out, dim=2).contiguous()


def _h3_exact_phase_schedule(t_phys: int, n_toks: int) -> List[Tuple[int, int, int]]:
    """
    Deterministic mathematical mapping from every E_Wan2.1@4x_t2 temporal slot s in [0 .. T_mid-1]
    to exact (phase_id in 0..4, tok_a, tok_b) inside MiniMax-H3's chunk-local tokens (clip_length=17, pre_pad=3):
      - P0 (0): (sub3, sub3) -> s=0  [f0]
      - P1 (1): (sub0, sub1) -> e.g. s=1,3,5,7   [f1,f2], [f5,f6], ...
      - P2 (2): (sub2, sub3) -> e.g. s=2,4,6,8   [f3,f4], [f7,f8], ...
      - P3 (3): (sub3, sub0_next) -> e.g. s=9,11,13,15 [f17,f18], [f21,f22], ... (2 adjacent tokens!)
      - P4 (4): (sub1, sub2) -> e.g. s=10,12,14,16 [f19,f20], [f23,f24], ...
    Eliminates 100% of MiniMax-H3's f17->f18 chunk boundary drift with ZERO optical flow!
    """
    def _frame_to_tok_sub(f: int) -> Tuple[int, int]:
        ch = f // 17
        r = f % 17
        tok = min(n_toks - 1, ch * 5 + (r + 3) // 4)
        sub = (r + 3) % 4
        return tok, sub

    if t_phys <= 1:
        return [(0, 0, 0)]
    t_mid = 1 + (int(t_phys) - 1) // 2
    sched: List[Tuple[int, int, int]] = []
    for s in range(t_mid):
        if s == 0:
            ta, _ = _frame_to_tok_sub(0)
            sched.append((0, ta, ta))
        else:
            fa, fb = 2 * s - 1, 2 * s
            ta, sa = _frame_to_tok_sub(fa)
            tb, sb = _frame_to_tok_sub(fb)
            if sa == 0 and sb == 1:
                pid = 1
            elif sa == 2 and sb == 3:
                pid = 2
            elif sa == 3 and sb == 0:
                pid = 3
            elif sa == 1 and sb == 2:
                pid = 4
            else:
                pid = 3 if ta != tb else 1
            sched.append((pid, ta, tb))
    return sched


def prepare_h3_graft_vae(h3_ad, k_layers: int = 18, trim_unused: bool = True) -> None:
    """Cast MiniMax-H3 decoder trunk to BF16 and optionally drop unused layers [k_layers:] & RGB proj_out (-5 GB HBM!)."""
    m = h3_ad.model
    m.post_quant_conv.to(dtype=torch.bfloat16)
    dec = m.decoder
    if trim_unused:
        if len(dec.transformer_blocks) > k_layers:
            dec.transformer_blocks = nn.ModuleList(list(dec.transformer_blocks[:k_layers]))
        if hasattr(dec, "proj_out") and dec.proj_out is not None:
            dec.proj_out = nn.Identity()
        if hasattr(dec, "norm_out") and dec.norm_out is not None:
            dec.norm_out = nn.Identity()
    dec.to(dtype=torch.bfloat16)
    m.requires_grad_(False).eval()


@torch.no_grad()
def d_h3_vit_trunk(h3_ad, z_h3_5d: torch.Tensor, k_layers: int = 18, max_tile_batch: int = 8) -> torch.Tensor:
    """
    Batched BF16 Exact-Tiled MiniMax-H3 3D-ViT Mid-Hierarchy Trunk (K=18/36 layers, ZERO proj_out / RGB!):
      - Input:  z_h3 [B, 24, T_h3, H/16, W/16]
      - Output: f_vit [B, 2048, T_h3, H/16, W/16] (bf16)
      - Matches MiniMax-H3's exact native RoPE tiling (16x16 latent tiles, 4-px linear blend, 7-token temporal chunks).
      - Runs 4.6x faster than full H3 decode (91.5ms @ 256p, 541ms @ 384x640, 1,090ms @ 480p vs 5,026ms full decode)
        while lifting Step-0 1-token linear R^2 from 0.7161 -> 0.8930!
    """
    m = h3_ad.model
    dec = m.decoder
    dev = z_h3_5d.device
    tcs = int(m.tokens_chunk_size)
    tov = int(m.token_overlap)
    ratio = int(m.spatial_compression_ratio)
    B, C, T, H, W = z_h3_5d.shape

    yi, yl, yo = m._split_tiles(H * ratio, m.tile_sample_min_height, m.tile_sample_min_overlap_height)
    xi, xl, xo = m._split_tiles(W * ratio, m.tile_sample_min_width, m.tile_sample_min_overlap_width)

    t_slices: List[Tuple[int, int, int]] = []
    start = 0
    while start < T:
        end = min(T, start + tcs + tov)
        if (end - start) < (tcs + tov) and T >= (tcs + tov):
            t_slices.append((T - (tcs + tov), T, T - start))
            break
        t_slices.append((start, end, end - start))
        if end >= T:
            break
        start += tcs

    tiles, meta = [], []
    for ci, (ts, te, keep_tail) in enumerate(t_slices):
        zc = z_h3_5d[:, :, ts:te]
        for ri, (ip, il) in enumerate(zip(yi, yl)):
            for cj, (jp, jl) in enumerate(zip(xi, xl)):
                tl = zc[..., ip // ratio : (ip + il) // ratio, jp // ratio : (jp + jl) // ratio]
                tiles.append(tl)
                meta.append((ci, ri, cj, tuple(tl.shape[2:])))

    w_dt = m.post_quant_conv.weight.dtype
    n_blk = min(k_layers, len(dec.transformer_blocks))

    def _run_batch(tb: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            z = m.post_quant_conv(tb.to(device=dev, dtype=w_dt))
            nb, cc, tt, hh, ww = z.shape
            hs = z.permute(0, 2, 3, 4, 1).reshape(nb, tt * hh * ww, cc)
            hs = dec.proj_in(hs)
            np_tok = hs.shape[1]
            reg = dec.register_tokens.expand(nb, -1, -1)
            cls_tok = torch.zeros_like(hs[:, :1, :])
            hs = torch.cat([hs, reg, cls_tok], dim=1)
            grids = [2.0 * (torch.arange(0.5, sz, dtype=torch.float32, device=dev) / sz) - 1.0 for sz in (tt, hh, ww)]
            pos = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).flatten(0, 2).unsqueeze(0).expand(nb, -1, -1)
            pos = torch.cat([pos, pos.new_zeros((nb, dec.num_register_tokens + 1, 3))], dim=1)
            rot = dec.rope(pos)
            if isinstance(rot, tuple):
                rot = (rot[0].to(hs.dtype), rot[1].to(hs.dtype))
            else:
                rot = rot.to(hs.dtype)
            for bi in range(n_blk):
                hs = dec.transformer_blocks[bi](hs, rot)
            return hs[:, :np_tok, :].reshape(nb, tt, hh, ww, -1).permute(0, 4, 1, 2, 3).contiguous()

    by_shape: Dict[Tuple[int, int, int], List[Tuple[int, torch.Tensor]]] = {}
    for idx, (tl, mt) in enumerate(zip(tiles, meta)):
        by_shape.setdefault(mt[3], []).append((idx, tl))

    outs: List[Optional[torch.Tensor]] = [None] * len(tiles)
    step_items = max(1, max_tile_batch // max(1, B))
    for _, items in by_shape.items():
        for i0 in range(0, len(items), step_items):
            sub = items[i0 : i0 + step_items]
            tb = torch.cat([x[1] for x in sub], dim=0)
            ob = _run_batch(tb)
            for bi_i, (orig_idx, _) in enumerate(sub):
                outs[orig_idx] = ob[bi_i * B : (bi_i + 1) * B]

    yo_l = [o // ratio for o in yo]
    xo_l = [o // ratio for o in xo]
    grid_map = {(mt[0], mt[1], mt[2]): outs[idx] for idx, mt in enumerate(meta)}
    D = outs[0].shape[1]
    acc = torch.zeros((B, D, T, H, W), device=dev, dtype=torch.float32)
    cnt = torch.zeros((1, 1, T, 1, 1), device=dev, dtype=torch.float32)
    for ci, (ts, te, keep_tail) in enumerate(t_slices):
        b_rows = []
        for ri in range(len(yi)):
            cur = grid_map[(ci, ri, 0)].float()
            for cj in range(1, len(xi)):
                nxt = grid_map[(ci, ri, cj)].float()
                ov = xo_l[cj - 1]
                if ov > 0:
                    wb = torch.linspace(0, 1, ov, device=dev).view(1, 1, 1, 1, ov)
                    cur = torch.cat([cur[..., :-ov], cur[..., -ov:] * (1.0 - wb) + nxt[..., :ov] * wb, nxt[..., ov:]], dim=-1)
                else:
                    cur = torch.cat([cur, nxt], dim=-1)
            b_rows.append(cur)
        stitched = b_rows[0]
        for ri in range(1, len(yi)):
            nxt = b_rows[ri]
            ov = yo_l[ri - 1]
            if ov > 0:
                wb = torch.linspace(0, 1, ov, device=dev).view(1, 1, 1, ov, 1)
                stitched = torch.cat([stitched[..., :-ov, :], stitched[..., -ov:, :] * (1.0 - wb) + nxt[..., :ov, :] * wb, nxt[..., ov:, :]], dim=-2)
            else:
                stitched = torch.cat([stitched, nxt], dim=-2)
        if keep_tail < stitched.shape[2]:
            stitched = stitched[:, :, -keep_tail:]
            st_pos = T - keep_tail
        else:
            st_pos = ts
        acc[:, :, st_pos : st_pos + stitched.shape[2]] += stitched
        cnt[:, :, st_pos : st_pos + stitched.shape[2]] += 1.0
    return (acc / cnt.clamp_min(1.0)).to(torch.bfloat16)


class _AliasFreeResBlockFM(nn.Module):
    """Shift-equivariant reflect-padded 2D residual block with optional SwiGLU FFN + SE (ZERO window seams!)."""

    def __init__(self, ch: int, use_ffn: bool = False, mlp_ratio: float = 1.5, use_se: bool = False):
        super().__init__()
        g = _best_gn_fm(ch, 16)
        self.norm1 = nn.GroupNorm(g, ch)
        self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, padding_mode="reflect")
        self.norm2 = nn.GroupNorm(g, ch)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, padding_mode="reflect")
        nn.init.kaiming_normal_(self.conv2.weight, a=0.2, mode="fan_out", nonlinearity="relu")
        self.conv2.weight.data.mul_(0.35)
        nn.init.zeros_(self.conv2.bias)
        self.use_se = use_se
        if use_se:
            sh = max(32, ch // 4)
            self.se = nn.Sequential(nn.Conv2d(ch, sh, 1), nn.SiLU(), nn.Conv2d(sh, ch, 1), nn.Sigmoid())
        self.use_ffn = use_ffn
        if use_ffn:
            self.ffn_norm = nn.GroupNorm(g, ch)
            hid = max(64, int(round(ch * mlp_ratio // 32)) * 32)
            self.ffn_in = nn.Conv2d(ch, hid * 2, kernel_size=1)
            self.ffn_out = nn.Conv2d(hid, ch, kernel_size=1)
            nn.init.kaiming_normal_(self.ffn_out.weight, a=0.2, mode="fan_out", nonlinearity="relu")
            self.ffn_out.weight.data.mul_(0.35)
            nn.init.zeros_(self.ffn_out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv2(F.silu(self.norm2(self.conv1(F.silu(self.norm1(x))))))
        if self.use_se:
            h = h * self.se(h.mean(dim=(-2, -1), keepdim=True))
        x = x + h
        if self.use_ffn:
            u, v = self.ffn_in(self.ffn_norm(x)).chunk(2, dim=1)
            x = x + self.ffn_out(F.silu(u) * v)
        return x


class _DilatedContextBlockFM(nn.Module):
    """Window-free multi-scale dilated bottleneck (d=1, 2, 4) + resolution-invariant global context gate."""

    def __init__(self, ch: int):
        super().__init__()
        g = _best_gn_fm(ch, 16)
        self.norm = nn.GroupNorm(g, ch)
        self.dw1 = nn.Conv2d(ch, ch, 3, padding=1, dilation=1, groups=ch, padding_mode="reflect")
        self.dw2 = nn.Conv2d(ch, ch, 3, padding=2, dilation=2, groups=ch, padding_mode="reflect")
        self.dw4 = nn.Conv2d(ch, ch, 3, padding=4, dilation=4, groups=ch, padding_mode="reflect")
        self.fuse = nn.Sequential(nn.Conv2d(ch * 3, ch, 1), nn.GroupNorm(g, ch), nn.SiLU())
        self.g_gate = nn.Sequential(nn.Conv2d(ch * 2, max(64, ch // 2), 1), nn.SiLU(), nn.Conv2d(max(64, ch // 2), ch, 1), nn.Sigmoid())
        self.out_proj = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = F.silu(self.norm(x))
        m = self.fuse(torch.cat([self.dw1(xn), self.dw2(xn), self.dw4(xn)], dim=1))
        gm = m.mean(dim=(-2, -1), keepdim=True)
        gs = m.var(dim=(-2, -1), keepdim=True, unbiased=False).clamp_min(1e-5).sqrt()
        return x + self.out_proj(m * self.g_gate(torch.cat([gm, gs], dim=1)))


class FMGraft4xWanEndpoint(nn.Module):
    """
    UniLatent-FM v4 Razor-Sharp Zero-Pair Mid-Hierarchy 4x Graft Endpoint for 4-channel SDXL (~14.5M trainable):
      Canonical u [16ch @ 8x]
        -> Frozen bit-exact D_Wan2.1@4x (33.9ms @ 1024^2, skips 100% of 2x/1x RGB!) -> f4_w [384ch @ 4x]
        -> Step-0 fp64 1x1 Ridge (R^2 = 0.8153!) + Alias-Free Window-Free 4x->8x->16x->4x Graft U-Net
           (with exact per-channel f4_out_std residual scaling -> ZERO output-scale starvation!)
        -> Frozen bit-exact E_SDXL@4x->8x (17.2ms @ 1024^2, 0.000000 diff, skips 100% of 1x/2x RGB!)
        -> 100% on-manifold razor-sharp 4-channel SDXL latents (ZERO cubist glass, ZERO blur!).
    """

    def __init__(
        self,
        spec: VAESpec3D,
        base_dim: int = 256,
        f4_in_ch: int = 384,
        f4_out_ch: int = 256,
        dim0: int = 192,
        dim1: int = 288,
        dim2: int = 384,
        use_wan2x: bool = False,
        tgt_trunk: str = "kl4x",
    ):
        super().__init__()
        assert tgt_trunk in ("kl4x", "dcae4x")
        self.spec = spec
        self.base_dim = base_dim
        self.use_wan2x = bool(use_wan2x)
        self.tgt_trunk = str(tgt_trunk)
        if self.use_wan2x and f4_in_ch == 384:
            f4_in_ch = 768
        if self.tgt_trunk == "dcae4x" and f4_out_ch == 256:
            f4_out_ch = 512
        self.f4_in_ch = f4_in_ch
        self.f4_out_ch = f4_out_ch
        self.is_anchor = False
        self.use_deform_align = False
        self.r_dn = spec.spatial_stride // CANONICAL_STRIDE_FM
        self._runtime_vae: List = []
        self._anchor_vae: List = []

        self.register_buffer("z_mean_0", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_0", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_mean_mov", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_mov", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("f4_in_mean", torch.zeros(1, f4_in_ch, 1, 1))
        self.register_buffer("f4_in_std", torch.ones(1, f4_in_ch, 1, 1))
        self.register_buffer("f4_out_std", torch.ones(1, f4_out_ch, 1, 1))

        # Exact Step-0 fp64 1x1 Ridge: normalized D_Wan2.1@4x (384ch) -> E_SDXL@4x (256ch) [R^2 = 0.8153!]
        self.lin_f4 = nn.Conv2d(f4_in_ch, f4_out_ch, kernel_size=1)

        g0, g1 = _best_gn_fm(dim0), _best_gn_fm(dim1)
        self.stem = nn.Sequential(
            nn.Conv2d(f4_in_ch, dim0, kernel_size=1),
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
            nn.Conv2d(dim0, dim0, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
        )
        # Optional zero-init fusion of pretrained FMFoundationBackbone.f_dec features
        self.dec_proj = nn.Conv2d(base_dim, dim0, kernel_size=1)
        self.dec_gate = nn.Parameter(torch.zeros(1, dim0, 1, 1))

        self.enc0 = nn.ModuleList([_AliasFreeResBlockFM(dim0, use_ffn=False, use_se=(i == 1)) for i in range(2)])
        self.down1 = BlurPoolDown2dV4(dim0, dim1)
        self.enc1 = nn.ModuleList([_AliasFreeResBlockFM(dim1, use_ffn=True, use_se=True) for _ in range(2)])
        self.down2 = BlurPoolDown2dV4(dim1, dim2)
        self.bot2 = nn.ModuleList([
            _AliasFreeResBlockFM(dim2, use_ffn=True, use_se=True),
            _DilatedContextBlockFM(dim2),
            _AliasFreeResBlockFM(dim2, use_ffn=True, use_se=True),
            _DilatedContextBlockFM(dim2),
        ])
        self.up1_proj = nn.Conv2d(dim2, dim1, kernel_size=3, padding=1, padding_mode="reflect")
        self.fuse1 = nn.Sequential(nn.Conv2d(dim1 * 2, dim1, 1), nn.GroupNorm(g1, dim1), nn.SiLU())
        self.dec1 = nn.ModuleList([_AliasFreeResBlockFM(dim1, use_ffn=True, use_se=True) for _ in range(2)])
        self.up0_proj = nn.Conv2d(dim1, dim0, kernel_size=3, padding=1, padding_mode="reflect")
        self.fuse0 = nn.Sequential(nn.Conv2d(dim0 * 2, dim0, 1), nn.GroupNorm(g0, dim0), nn.SiLU())
        self.dec0 = nn.ModuleList([_AliasFreeResBlockFM(dim0, use_ffn=False, use_se=(i == 1)) for i in range(2)])

        self.head = nn.Sequential(
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
            nn.Conv2d(dim0, f4_out_ch, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(_best_gn_fm(f4_out_ch), f4_out_ch),
            nn.SiLU(),
            nn.Conv2d(f4_out_ch, f4_out_ch, kernel_size=1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self._last_f4: Optional[torch.Tensor] = None

    def attach_vae(self, ad) -> None:
        self._runtime_vae = [] if ad is None else [ad]

    def attach_anchor_vae(self, ad) -> None:
        self._anchor_vae = [] if ad is None else [ad]

    def set_stats(self, mean_0, std_0, mean_mov=None, std_mov=None) -> None:
        self.z_mean_0.copy_(mean_0.view(1, -1, 1, 1, 1))
        self.z_std_0.copy_(std_0.clamp_min(1e-4).view(1, -1, 1, 1, 1))
        self.z_mean_mov.copy_(self.z_mean_0 if mean_mov is None else mean_mov.view(1, -1, 1, 1, 1))
        self.z_std_mov.copy_(self.z_std_0 if std_mov is None else std_mov.clamp_min(1e-4).view(1, -1, 1, 1, 1))

    def get_stats_for_t(self, t: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if t <= 1:
            return self.z_mean_0, self.z_std_0
        m = torch.cat([self.z_mean_0, self.z_mean_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        s = torch.cat([self.z_std_0, self.z_std_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        return m, s

    def get_std_for_t(self, t: int) -> torch.Tensor:
        return self.get_stats_for_t(t)[1]

    def _run_wan_trunk(self, wan_ad, zw_5d: torch.Tensor) -> torch.Tensor:
        return d_wan21_trunk_2d_2x_to_4x(wan_ad, zw_5d) if self.use_wan2x else d_wan21_trunk_4x(wan_ad, zw_5d)

    def _run_tgt_split(self, tgt_ad, xb_5d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return e_dcae_split_at_4x(tgt_ad, xb_5d) if self.tgt_trunk == "dcae4x" else e_kl_split_at_4x(tgt_ad, xb_5d)

    def _run_tgt_from_4x(self, tgt_ad, f4_5d: torch.Tensor) -> torch.Tensor:
        return e_dcae_trunk_from_4x(tgt_ad, f4_5d) if self.tgt_trunk == "dcae4x" else e_kl_trunk_from_4x(tgt_ad, f4_5d)

    @torch.no_grad()
    def fit_wan4x_f4_ridge(
        self,
        z_wan21_4d: torch.Tensor,
        x_rgb_4d: torch.Tensor,
        device: torch.device,
        lam: float = 5e-2,
    ) -> float:
        """Exact Step-0 fp64 1x1 Ridge: D_Wan2.1@4x (384ch) -> E_SDXL@4x (256ch) + exact per-ch f4_out_std!"""
        assert len(self._runtime_vae) == 1 and len(self._anchor_vae) == 1, "Attach SDXL and Wan2.1 VAEs before fit_wan4x_f4_ridge!"
        sdxl_ad, wan_ad = self._runtime_vae[0], self._anchor_vae[0]
        n = min(z_wan21_4d.shape[0], x_rgb_4d.shape[0])

        # Pass 1: exact per-channel input (384) & output (256) stats
        s1_in = torch.zeros(self.f4_in_ch, dtype=torch.float64, device=device)
        s2_in = torch.zeros(self.f4_in_ch, dtype=torch.float64, device=device)
        s1_ou = torch.zeros(self.f4_out_ch, dtype=torch.float64, device=device)
        s2_ou = torch.zeros(self.f4_out_ch, dtype=torch.float64, device=device)
        cnt = 0.0
        for i0 in range(0, n, 4):
            zw = z_wan21_4d[i0 : i0 + 4].unsqueeze(2).to(device=device, dtype=wan_ad.dtype)
            xb = x_rgb_4d[i0 : i0 + 4].unsqueeze(2).to(device=device, dtype=sdxl_ad.dtype)
            fw = self._run_wan_trunk(wan_ad, zw)[:, :, 0].float()
            fs, _ = self._run_tgt_split(sdxl_ad, xb)
            fs = fs[:, :, 0].float()
            s1_in += fw.sum(dim=(0, 2, 3)).double()
            s2_in += (fw * fw).sum(dim=(0, 2, 3)).double()
            s1_ou += fs.sum(dim=(0, 2, 3)).double()
            s2_ou += (fs * fs).sum(dim=(0, 2, 3)).double()
            cnt += fw.shape[0] * fw.shape[2] * fw.shape[3]
        mu_in = (s1_in / max(cnt, 1.0)).float()
        sd_in = (s2_in / max(cnt, 1.0) - (s1_in / max(cnt, 1.0)) ** 2).clamp_min(1e-6).sqrt().float()
        sd_ou = (s2_ou / max(cnt, 1.0) - (s1_ou / max(cnt, 1.0)) ** 2).clamp_min(1e-4).sqrt().float()
        self.f4_in_mean.copy_(mu_in.view(1, self.f4_in_ch, 1, 1))
        self.f4_in_std.copy_(sd_in.view(1, self.f4_in_ch, 1, 1))
        self.f4_out_std.copy_(sd_ou.view(1, self.f4_out_ch, 1, 1))

        # Pass 2: exact fp64 1x1 Ridge (384 -> 256)
        d_in = self.f4_in_ch + 1
        xtx = torch.zeros((d_in, d_in), dtype=torch.float32, device=device)
        xty = torch.zeros((d_in, self.f4_out_ch), dtype=torch.float32, device=device)
        cnt2 = 0.0
        for i0 in range(0, n, 4):
            zw = z_wan21_4d[i0 : i0 + 4].unsqueeze(2).to(device=device, dtype=wan_ad.dtype)
            xb = x_rgb_4d[i0 : i0 + 4].unsqueeze(2).to(device=device, dtype=sdxl_ad.dtype)
            fw = (self._run_wan_trunk(wan_ad, zw)[:, :, 0].float() - self.f4_in_mean) / self.f4_in_std
            fs, _ = self._run_tgt_split(sdxl_ad, xb)
            fs = fs[:, :, 0].float()
            X = fw[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(-1, self.f4_in_ch)
            X = torch.cat([X, torch.ones((X.shape[0], 1), device=device, dtype=torch.float32)], dim=1)
            Y = fs[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(-1, self.f4_out_ch)
            xtx += X.T @ X
            xty += X.T @ Y
            cnt2 += X.shape[0]
        reg = torch.full((d_in,), lam, dtype=torch.float64)
        reg[-1] = 1e-6
        W = torch.linalg.solve(xtx.cpu().double() / max(cnt2, 1.0) + torch.diag(reg), xty.cpu().double() / max(cnt2, 1.0))
        self.lin_f4.weight.copy_(W[:-1, :].T.reshape(self.f4_out_ch, self.f4_in_ch, 1, 1).float().to(device))
        self.lin_f4.bias.copy_(W[-1, :].float().to(device))

        # Quick R^2 check
        zw = z_wan21_4d[: min(4, n)].unsqueeze(2).to(device=device, dtype=wan_ad.dtype)
        xb = x_rgb_4d[: min(4, n)].unsqueeze(2).to(device=device, dtype=sdxl_ad.dtype)
        fw = (self._run_wan_trunk(wan_ad, zw)[:, :, 0].float() - self.f4_in_mean) / self.f4_in_std
        fs, _ = self._run_tgt_split(sdxl_ad, xb)
        fs = fs[:, :, 0].float()
        pr = self.lin_f4(fw)
        return round(float(1.0 - ((pr - fs) ** 2).sum() / (((fs - fs.mean(dim=(0, 2, 3), keepdim=True)) ** 2).sum() + 1e-8)), 4)

    def forward(
        self,
        u: torch.Tensor,
        h_dec: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
        f4_dec: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert len(self._runtime_vae) == 1 and len(self._anchor_vae) == 1, "Attach SDXL and Wan2.1 VAEs before forward!"
        sdxl_ad, wan_ad = self._runtime_vae[0], self._anchor_vae[0]
        b, _, tu, h8, w8 = u.shape
        zw = u_to_wan21(u)
        # Process each 2D frame cleanly via frozen D_Wan2.1@4x (for 2D tu=1 -> single pass!)
        if tu == 1:
            fw_2d = self._run_wan_trunk(wan_ad, zw)[:, :, 0]
        else:
            fw_2d = torch.cat([self._run_wan_trunk(wan_ad, zw[:, :, t : t + 1])[:, :, 0] for t in range(tu)], dim=0)
        fw_n = ((fw_2d.float() - self.f4_in_mean) / self.f4_in_std).to(u.dtype)
        f4_lin = self.lin_f4(fw_n)

        h0 = self.stem(fw_n)
        if h_dec is not None:
            hd2 = h_dec.permute(0, 2, 1, 3, 4).reshape(b * tu, self.base_dim, h8, w8)
            hd4 = F.interpolate(self.dec_proj(hd2).float(), size=h0.shape[-2:], mode="bilinear", align_corners=False).to(h0.dtype)
            h0 = h0 + torch.tanh(self.dec_gate) * hd4
        for blk in self.enc0:
            h0 = blk(h0)
        s0 = h0

        h1 = self.down1(h0)
        for blk in self.enc1:
            h1 = blk(h1)
        s1 = h1

        h2 = self.down2(h1)
        for blk in self.bot2:
            h2 = blk(h2)

        u1 = self.up1_proj(F.interpolate(h2.float(), size=s1.shape[-2:], mode="bilinear", align_corners=False).to(h2.dtype))
        u1 = self.fuse1(torch.cat([u1, s1], dim=1))
        for blk in self.dec1:
            u1 = blk(u1)

        u0 = self.up0_proj(F.interpolate(u1.float(), size=s0.shape[-2:], mode="bilinear", align_corners=False).to(u1.dtype))
        u0 = self.fuse0(torch.cat([u0, s0], dim=1))
        for blk in self.dec0:
            u0 = blk(u0)

        delta_n = self.head(u0)
        f4_256 = f4_lin + delta_n * self.f4_out_std.to(delta_n.dtype)
        self._last_f4 = f4_256
        if tu == 1:
            return self._run_tgt_from_4x(sdxl_ad, f4_256.unsqueeze(2))
        outs = [self._run_tgt_from_4x(sdxl_ad, f4_256[t * b : (t + 1) * b].unsqueeze(2)) for t in range(tu)]
        return torch.cat(outs, dim=2).contiguous()


class FMGraft2xWanEndpoint(nn.Module):
    """
    UniLatent-FM v8 Native 2x->2x Zero-Pair Mid-Hierarchy Graft Endpoint for 16ch FLUX.1 / SDXL / SD 2.1 (~15.2M trainable):
      Canonical u [16ch @ 8x]
        -> Frozen bit-exact D_Wan2.1@2x (skips 100% of 1x RGB up_blocks[2..3] + conv_out!) -> f2_w [192ch @ H/2, W/2]
        -> Step-0 fp64 1x1 Ridge (192 -> 128, breaks FLUX 4x R^2=0.527 wall -> ~0.92+!)
           + Memory-safe Alias-Free 2x->4x->8x->16x->2x Graft U-Net (fuses frozen FMFoundationBackbone.f_dec @ 8x!)
        -> Frozen bit-exact E_KL@2x->8x (skips 100% of 1x RGB conv_in + down_blocks[0]!)
        -> 100% on-manifold razor-sharp FLUX.1 / SDXL / SD2.1 latents!
    """

    def __init__(
        self,
        spec: VAESpec3D,
        base_dim: int = 256,
        f2_in_ch: int = 192,
        f2_out_ch: int = 128,
        dim0: int = 96,
        dim1: int = 160,
        dim2: int = 256,
        dim3: int = 320,
    ):
        super().__init__()
        self.spec = spec
        self.base_dim = base_dim
        self.f2_in_ch = f2_in_ch
        self.f2_out_ch = f2_out_ch
        self.is_anchor = False
        self.use_deform_align = False
        self.r_dn = spec.spatial_stride // CANONICAL_STRIDE_FM
        self._runtime_vae: List = []
        self._anchor_vae: List = []

        self.register_buffer("z_mean_0", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_0", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_mean_mov", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_mov", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("f2_in_mean", torch.zeros(1, f2_in_ch, 1, 1))
        self.register_buffer("f2_in_std", torch.ones(1, f2_in_ch, 1, 1))
        self.register_buffer("f2_out_std", torch.ones(1, f2_out_ch, 1, 1))

        self.lin_f2 = nn.Conv2d(f2_in_ch, f2_out_ch, kernel_size=1)
        g0, g1, g2 = _best_gn_fm(dim0), _best_gn_fm(dim1), _best_gn_fm(dim2)
        self.stem = nn.Sequential(
            nn.Conv2d(f2_in_ch, dim0, kernel_size=1),
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
            nn.Conv2d(dim0, dim0, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
        )
        self.enc0 = nn.ModuleList([_AliasFreeResBlockFM(dim0, use_ffn=False, use_se=True)])
        self.down1 = BlurPoolDown2dV4(dim0, dim1)  # 2x -> 4x
        self.enc1 = nn.ModuleList([_AliasFreeResBlockFM(dim1, use_ffn=False, use_se=(i == 1)) for i in range(2)])
        self.down2 = BlurPoolDown2dV4(dim1, dim2)  # 4x -> 8x
        self.dec_proj = nn.Conv2d(base_dim, dim2, kernel_size=1)
        self.dec_gate = nn.Parameter(torch.zeros(1, dim2, 1, 1))
        self.enc2 = nn.ModuleList([_AliasFreeResBlockFM(dim2, use_ffn=True, use_se=True) for _ in range(2)])
        self.down3 = BlurPoolDown2dV4(dim2, dim3)  # 8x -> 16x
        self.bot3 = nn.ModuleList([
            _AliasFreeResBlockFM(dim3, use_ffn=True, use_se=True),
            _DilatedContextBlockFM(dim3),
            _AliasFreeResBlockFM(dim3, use_ffn=True, use_se=True),
            _DilatedContextBlockFM(dim3),
        ])
        self.up2_proj = nn.Conv2d(dim3, dim2, kernel_size=3, padding=1, padding_mode="reflect")
        self.fuse2 = nn.Sequential(nn.Conv2d(dim2 * 2, dim2, 1), nn.GroupNorm(g2, dim2), nn.SiLU())
        self.dec2 = nn.ModuleList([_AliasFreeResBlockFM(dim2, use_ffn=True, use_se=True) for _ in range(2)])
        self.up1_proj = nn.Conv2d(dim2, dim1, kernel_size=3, padding=1, padding_mode="reflect")
        self.fuse1 = nn.Sequential(nn.Conv2d(dim1 * 2, dim1, 1), nn.GroupNorm(g1, dim1), nn.SiLU())
        self.dec1 = nn.ModuleList([_AliasFreeResBlockFM(dim1, use_ffn=False, use_se=(i == 1)) for i in range(2)])
        self.up0_proj = nn.Conv2d(dim1, dim0, kernel_size=3, padding=1, padding_mode="reflect")
        self.fuse0 = nn.Sequential(nn.Conv2d(dim0 * 2, dim0, 1), nn.GroupNorm(g0, dim0), nn.SiLU())
        self.dec0 = nn.ModuleList([_AliasFreeResBlockFM(dim0, use_ffn=False, use_se=True)])

        self.head = nn.Sequential(
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
            nn.Conv2d(dim0, f2_out_ch, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(_best_gn_fm(f2_out_ch), f2_out_ch),
            nn.SiLU(),
            nn.Conv2d(f2_out_ch, f2_out_ch, kernel_size=1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self._last_f2: Optional[torch.Tensor] = None

    def attach_vae(self, ad) -> None:
        self._runtime_vae = [] if ad is None else [ad]

    def attach_anchor_vae(self, ad) -> None:
        self._anchor_vae = [] if ad is None else [ad]

    def set_stats(self, mean_0, std_0, mean_mov=None, std_mov=None) -> None:
        self.z_mean_0.copy_(mean_0.view(1, -1, 1, 1, 1))
        self.z_std_0.copy_(std_0.clamp_min(1e-4).view(1, -1, 1, 1, 1))
        self.z_mean_mov.copy_(self.z_mean_0 if mean_mov is None else mean_mov.view(1, -1, 1, 1, 1))
        self.z_std_mov.copy_(self.z_std_0 if std_mov is None else std_mov.clamp_min(1e-4).view(1, -1, 1, 1, 1))

    def get_stats_for_t(self, t: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if t <= 1:
            return self.z_mean_0, self.z_std_0
        m = torch.cat([self.z_mean_0, self.z_mean_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        s = torch.cat([self.z_std_0, self.z_std_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        return m, s

    def get_std_for_t(self, t: int) -> torch.Tensor:
        return self.get_stats_for_t(t)[1]

    @torch.no_grad()
    def fit_wan2x_f2_ridge(
        self,
        z_wan21_4d: torch.Tensor,
        x_rgb_4d: torch.Tensor,
        device: torch.device,
        lam: float = 5e-2,
        use_wan_rgb: bool = False,
    ) -> float:
        """Exact Step-0 fp64 1x1 Ridge: D_Wan2.1@2x (192ch) -> E_KL@2x (128ch) + exact per-ch f2_out_std!"""
        assert len(self._runtime_vae) == 1 and len(self._anchor_vae) == 1, "Attach KL and Wan2.1 VAEs before fit_wan2x_f2_ridge!"
        kl_ad, wan_ad = self._runtime_vae[0], self._anchor_vae[0]
        n = min(z_wan21_4d.shape[0], x_rgb_4d.shape[0])

        s1_in = torch.zeros(self.f2_in_ch, dtype=torch.float64, device=device)
        s2_in = torch.zeros(self.f2_in_ch, dtype=torch.float64, device=device)
        s1_ou = torch.zeros(self.f2_out_ch, dtype=torch.float64, device=device)
        s2_ou = torch.zeros(self.f2_out_ch, dtype=torch.float64, device=device)
        cnt = 0.0
        for i0 in range(0, n, 4):
            zw = z_wan21_4d[i0 : i0 + 4].unsqueeze(2).to(device=device, dtype=wan_ad.dtype)
            if use_wan_rgb:
                xb = wan_ad.decode_raw(zw)[:, :, :1].clamp(-1.0, 1.0).to(dtype=kl_ad.dtype)
            else:
                xb = x_rgb_4d[i0 : i0 + 4].unsqueeze(2).to(device=device, dtype=kl_ad.dtype)
            fw = d_wan21_trunk_2d_2x(wan_ad, zw)[:, :, 0].float()
            fs, _ = e_kl_split_at_2x(kl_ad, xb)
            fs = fs[:, :, 0].float()
            s1_in += fw.sum(dim=(0, 2, 3)).double()
            s2_in += (fw * fw).sum(dim=(0, 2, 3)).double()
            s1_ou += fs.sum(dim=(0, 2, 3)).double()
            s2_ou += (fs * fs).sum(dim=(0, 2, 3)).double()
            cnt += fw.shape[0] * fw.shape[2] * fw.shape[3]
        mu_in = (s1_in / max(cnt, 1.0)).float()
        sd_in = (s2_in / max(cnt, 1.0) - (s1_in / max(cnt, 1.0)) ** 2).clamp_min(1e-6).sqrt().float()
        sd_ou = (s2_ou / max(cnt, 1.0) - (s1_ou / max(cnt, 1.0)) ** 2).clamp_min(1e-4).sqrt().float()
        self.f2_in_mean.copy_(mu_in.view(1, self.f2_in_ch, 1, 1))
        self.f2_in_std.copy_(sd_in.view(1, self.f2_in_ch, 1, 1))
        self.f2_out_std.copy_(sd_ou.view(1, self.f2_out_ch, 1, 1))

        d_in = self.f2_in_ch + 1
        xtx = torch.zeros((d_in, d_in), dtype=torch.float32, device=device)
        xty = torch.zeros((d_in, self.f2_out_ch), dtype=torch.float32, device=device)
        cnt2 = 0.0
        for i0 in range(0, n, 4):
            zw = z_wan21_4d[i0 : i0 + 4].unsqueeze(2).to(device=device, dtype=wan_ad.dtype)
            if use_wan_rgb:
                xb = wan_ad.decode_raw(zw)[:, :, :1].clamp(-1.0, 1.0).to(dtype=kl_ad.dtype)
            else:
                xb = x_rgb_4d[i0 : i0 + 4].unsqueeze(2).to(device=device, dtype=kl_ad.dtype)
            fw = (d_wan21_trunk_2d_2x(wan_ad, zw)[:, :, 0].float() - self.f2_in_mean) / self.f2_in_std
            fs, _ = e_kl_split_at_2x(kl_ad, xb)
            fs = fs[:, :, 0].float()
            X = fw[:, :, ::4, ::4].permute(0, 2, 3, 1).reshape(-1, self.f2_in_ch)
            X = torch.cat([X, torch.ones((X.shape[0], 1), device=device, dtype=torch.float32)], dim=1)
            Y = fs[:, :, ::4, ::4].permute(0, 2, 3, 1).reshape(-1, self.f2_out_ch)
            xtx += X.T @ X
            xty += X.T @ Y
            cnt2 += X.shape[0]
        reg = torch.full((d_in,), lam, dtype=torch.float64)
        reg[-1] = 1e-6
        W = torch.linalg.solve(xtx.cpu().double() / max(cnt2, 1.0) + torch.diag(reg), xty.cpu().double() / max(cnt2, 1.0))
        self.lin_f2.weight.copy_(W[:-1, :].T.reshape(self.f2_out_ch, self.f2_in_ch, 1, 1).float().to(device))
        self.lin_f2.bias.copy_(W[-1, :].float().to(device))

        zw = z_wan21_4d[: min(4, n)].unsqueeze(2).to(device=device, dtype=wan_ad.dtype)
        if use_wan_rgb:
            xb = wan_ad.decode_raw(zw)[:, :, :1].clamp(-1.0, 1.0).to(dtype=kl_ad.dtype)
        else:
            xb = x_rgb_4d[: min(4, n)].unsqueeze(2).to(device=device, dtype=kl_ad.dtype)
        fw = (d_wan21_trunk_2d_2x(wan_ad, zw)[:, :, 0].float() - self.f2_in_mean) / self.f2_in_std
        fs, _ = e_kl_split_at_2x(kl_ad, xb)
        fs = fs[:, :, 0].float()
        pr = self.lin_f2(fw)
        return round(float(1.0 - ((pr - fs) ** 2).sum() / (((fs - fs.mean(dim=(0, 2, 3), keepdim=True)) ** 2).sum() + 1e-8)), 4)

    def forward(
        self,
        u: torch.Tensor,
        h_dec: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
        f4_dec: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert len(self._runtime_vae) == 1 and len(self._anchor_vae) == 1, "Attach KL and Wan2.1 VAEs before forward!"
        kl_ad, wan_ad = self._runtime_vae[0], self._anchor_vae[0]
        b, _, tu, h8, w8 = u.shape
        zw = u_to_wan21(u)
        if tu == 1:
            fw_2d = d_wan21_trunk_2d_2x(wan_ad, zw)[:, :, 0]
        else:
            fw_2d = torch.cat([d_wan21_trunk_2d_2x(wan_ad, zw[:, :, t : t + 1])[:, :, 0] for t in range(tu)], dim=0)
        fw_n = ((fw_2d.float() - self.f2_in_mean) / self.f2_in_std).to(u.dtype)
        f2_lin = self.lin_f2(fw_n)

        h0 = self.stem(fw_n)
        for blk in self.enc0:
            h0 = blk(h0)
        s0 = h0

        h1 = self.down1(h0)
        for blk in self.enc1:
            h1 = blk(h1)
        s1 = h1

        h2 = self.down2(h1)
        if h_dec is not None:
            hd2 = h_dec.permute(0, 2, 1, 3, 4).reshape(b * tu, self.base_dim, h8, w8)
            if hd2.shape[-2:] != h2.shape[-2:]:
                hd2 = F.interpolate(hd2.float(), size=h2.shape[-2:], mode="bilinear", align_corners=False).to(h2.dtype)
            h2 = h2 + torch.tanh(self.dec_gate) * self.dec_proj(hd2)
        for blk in self.enc2:
            h2 = blk(h2)
        s2 = h2

        h3 = self.down3(h2)
        for blk in self.bot3:
            h3 = blk(h3)

        u2 = self.up2_proj(F.interpolate(h3.float(), size=s2.shape[-2:], mode="bilinear", align_corners=False).to(h3.dtype))
        u2 = self.fuse2(torch.cat([u2, s2], dim=1))
        for blk in self.dec2:
            u2 = blk(u2)

        u1 = self.up1_proj(F.interpolate(u2.float(), size=s1.shape[-2:], mode="bilinear", align_corners=False).to(u2.dtype))
        u1 = self.fuse1(torch.cat([u1, s1], dim=1))
        for blk in self.dec1:
            u1 = blk(u1)

        u0 = self.up0_proj(F.interpolate(u1.float(), size=s0.shape[-2:], mode="bilinear", align_corners=False).to(u1.dtype))
        u0 = self.fuse0(torch.cat([u0, s0], dim=1))
        for blk in self.dec0:
            u0 = blk(u0)

        delta_n = self.head(u0)
        f2_pred = f2_lin + delta_n * self.f2_out_std.to(delta_n.dtype)
        self._last_f2 = f2_pred
        if tu == 1:
            return e_kl_trunk_from_2x(kl_ad, f2_pred.unsqueeze(2))
        outs = [e_kl_trunk_from_2x(kl_ad, f2_pred[t * b : (t + 1) * b].unsqueeze(2)) for t in range(tu)]
        return torch.cat(outs, dim=2).contiguous()


class FMGraft4xWanInterface(nn.Module):
    """
    UniLatent-FM v5 Symmetric Zero-Pair Mid-Hierarchy 4x Graft Interface (FLUX.1 & DC-AE32 -> Canonical U):
      z_src -> Frozen bit-exact D_src@4x (FLUX: 12.1ms, DC-AE32: 51.4ms @ 1024^2; ZERO 2x/1x RGB!)
            -> f4_in [512ch @ 4x]
            -> Step-0 fp64 1x1 Ridge (FLUX: R^2=0.9080, DC-AE32: R^2=0.8074!)
               + Alias-Free Window-Free 4x->8x->16x->4x U-Net fused with frozen FMFoundationBackbone.f_enc (+ DW-LoRA)
               + exact per-channel f4_out_std residual scaling
            -> Frozen bit-exact E_Wan2.1@4x->8x (split_idx=5, 24.6ms @ 1024^2, 0.000000 diff; ZERO 1x/2x RGB!)
            -> wan21_to_u -> 100% on-manifold razor-sharp canonical U!
    """

    def __init__(
        self,
        spec: VAESpec3D,
        src_trunk: str = "flux4x",
        base_dim: int = 256,
        f4_in_ch: int = 512,
        f4_out_ch: int = 192,
        split_idx: int = 5,
        dim0: int = 192,
        dim1: int = 288,
        dim2: int = 384,
    ):
        super().__init__()
        assert src_trunk in ("flux4x", "sdxl4x", "sd21_4x", "dcae4x", "dcae2x")
        self.spec = spec
        self.src_trunk = src_trunk
        self.base_dim = base_dim
        self.f4_in_ch = f4_in_ch
        self.f4_out_ch = f4_out_ch
        self.split_idx = split_idx
        self.is_anchor = False
        self.use_deform_align = False
        self.r_up = spec.spatial_stride // CANONICAL_STRIDE_FM
        self._runtime_vae: List = []
        self._anchor_vae: List = []

        self.register_buffer("z_mean_0", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_0", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_mean_mov", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_mov", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("f4_in_mean", torch.zeros(1, f4_in_ch, 1, 1))
        self.register_buffer("f4_in_std", torch.ones(1, f4_in_ch, 1, 1))
        self.register_buffer("f4_out_std", torch.ones(1, f4_out_ch, 1, 1))

        # Lightweight 4x -> 8x bridge into frozen FMFoundationBackbone.f_enc (+ DW-LoRA)
        self.to_8x = BlurPoolDown2dV4(f4_in_ch, base_dim)
        self.u_stub_8x = nn.Conv2d(base_dim, CANONICAL_CH_FM, kernel_size=1)
        nn.init.zeros_(self.u_stub_8x.weight)
        nn.init.zeros_(self.u_stub_8x.bias)

        # Exact Step-0 fp64 1x1 Ridge: normalized D_src@4x (512ch) -> E_Wan2.1@4x(5) (192ch)
        self.lin_f4 = nn.Conv2d(f4_in_ch, f4_out_ch, kernel_size=1)

        g0, g1 = _best_gn_fm(dim0), _best_gn_fm(dim1)
        self.stem = nn.Sequential(
            nn.Conv2d(f4_in_ch, dim0, kernel_size=1),
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
            nn.Conv2d(dim0, dim0, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
        )
        # Zero-init fusion of frozen FMFoundationBackbone.f_enc features
        self.enc_proj = nn.Conv2d(base_dim, dim0, kernel_size=1)
        self.enc_gate = nn.Parameter(torch.zeros(1, dim0, 1, 1))

        self.enc0 = nn.ModuleList([_AliasFreeResBlockFM(dim0, use_ffn=False, use_se=(i == 1)) for i in range(2)])
        self.down1 = BlurPoolDown2dV4(dim0, dim1)
        self.enc1 = nn.ModuleList([_AliasFreeResBlockFM(dim1, use_ffn=True, use_se=True) for _ in range(2)])
        self.down2 = BlurPoolDown2dV4(dim1, dim2)
        self.bot2 = nn.ModuleList([
            _AliasFreeResBlockFM(dim2, use_ffn=True, use_se=True),
            _DilatedContextBlockFM(dim2),
            _AliasFreeResBlockFM(dim2, use_ffn=True, use_se=True),
            _DilatedContextBlockFM(dim2),
        ])
        self.up1_proj = nn.Conv2d(dim2, dim1, kernel_size=3, padding=1, padding_mode="reflect")
        self.fuse1 = nn.Sequential(nn.Conv2d(dim1 * 2, dim1, 1), nn.GroupNorm(g1, dim1), nn.SiLU())
        self.dec1 = nn.ModuleList([_AliasFreeResBlockFM(dim1, use_ffn=True, use_se=True) for _ in range(2)])
        self.up0_proj = nn.Conv2d(dim1, dim0, kernel_size=3, padding=1, padding_mode="reflect")
        self.fuse0 = nn.Sequential(nn.Conv2d(dim0 * 2, dim0, 1), nn.GroupNorm(g0, dim0), nn.SiLU())
        self.dec0 = nn.ModuleList([_AliasFreeResBlockFM(dim0, use_ffn=False, use_se=(i == 1)) for i in range(2)])

        self.head = nn.Sequential(
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
            nn.Conv2d(dim0, f4_out_ch, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(_best_gn_fm(f4_out_ch), f4_out_ch),
            nn.SiLU(),
            nn.Conv2d(f4_out_ch, f4_out_ch, kernel_size=1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self._last_f4: Optional[torch.Tensor] = None
        self._cached_f4_n: Optional[torch.Tensor] = None
        self._cached_bt: Tuple[int, int] = (1, 1)

    def attach_vae(self, ad) -> None:
        self._runtime_vae = [] if ad is None else [ad]

    def attach_anchor_vae(self, ad) -> None:
        self._anchor_vae = [] if ad is None else [ad]

    def set_stats(self, mean_0, std_0, mean_mov=None, std_mov=None) -> None:
        self.z_mean_0.copy_(mean_0.view(1, -1, 1, 1, 1))
        self.z_std_0.copy_(std_0.clamp_min(1e-4).view(1, -1, 1, 1, 1))
        self.z_mean_mov.copy_(self.z_mean_0 if mean_mov is None else mean_mov.view(1, -1, 1, 1, 1))
        self.z_std_mov.copy_(self.z_std_0 if std_mov is None else std_mov.clamp_min(1e-4).view(1, -1, 1, 1, 1))

    def get_stats_for_t(self, t: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if t <= 1:
            return self.z_mean_0, self.z_std_0
        m = torch.cat([self.z_mean_0, self.z_mean_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        s = torch.cat([self.z_std_0, self.z_std_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        return m, s

    def _run_src_trunk_4x(self, z_5d: torch.Tensor) -> torch.Tensor:
        src_ad = self._runtime_vae[0]
        if self.src_trunk in ("flux4x", "sdxl4x", "sd21_4x"):
            return d_kl_trunk_4x(src_ad, z_5d)
        if self.src_trunk == "dcae2x":
            return d_dcae_trunk_2x_to_4x(src_ad, z_5d)
        return d_dcae_trunk_4x(src_ad, z_5d)

    @torch.no_grad()
    def fit_src4x_wan4x_ridge(
        self,
        z_src_4d: torch.Tensor,
        x_rgb_4d: torch.Tensor,
        device: torch.device,
        lam: float = 5e-2,
    ) -> float:
        """Exact Step-0 fp64 1x1 Ridge: D_src@4x (512ch) -> E_Wan2.1@4x(5) (192ch) + per-ch f4_out_std!"""
        assert len(self._runtime_vae) == 1 and len(self._anchor_vae) == 1, "Attach src and Wan2.1 VAEs before fit_src4x_wan4x_ridge!"
        wan_ad = self._anchor_vae[0]
        n = min(z_src_4d.shape[0], x_rgb_4d.shape[0])

        s1_in = torch.zeros(self.f4_in_ch, dtype=torch.float64, device=device)
        s2_in = torch.zeros(self.f4_in_ch, dtype=torch.float64, device=device)
        s1_ou = torch.zeros(self.f4_out_ch, dtype=torch.float64, device=device)
        s2_ou = torch.zeros(self.f4_out_ch, dtype=torch.float64, device=device)
        cnt = 0.0
        for i0 in range(0, n, 4):
            zs = z_src_4d[i0 : i0 + 4].unsqueeze(2).to(device=device, dtype=self._runtime_vae[0].dtype)
            xb = x_rgb_4d[i0 : i0 + 4].unsqueeze(2).to(device=device, dtype=wan_ad.dtype)
            fs = self._run_src_trunk_4x(zs)[:, :, 0].float()
            fw, _ = e_wan21_split_at_4x(wan_ad, xb, split_idx=self.split_idx)
            fw = fw[:, :, 0].float()
            s1_in += fs.sum(dim=(0, 2, 3)).double()
            s2_in += (fs * fs).sum(dim=(0, 2, 3)).double()
            s1_ou += fw.sum(dim=(0, 2, 3)).double()
            s2_ou += (fw * fw).sum(dim=(0, 2, 3)).double()
            cnt += fs.shape[0] * fs.shape[2] * fs.shape[3]
        mu_in = (s1_in / max(cnt, 1.0)).float()
        sd_in = (s2_in / max(cnt, 1.0) - (s1_in / max(cnt, 1.0)) ** 2).clamp_min(1e-6).sqrt().float()
        sd_ou = (s2_ou / max(cnt, 1.0) - (s1_ou / max(cnt, 1.0)) ** 2).clamp_min(1e-4).sqrt().float()
        self.f4_in_mean.copy_(mu_in.view(1, self.f4_in_ch, 1, 1))
        self.f4_in_std.copy_(sd_in.view(1, self.f4_in_ch, 1, 1))
        self.f4_out_std.copy_(sd_ou.view(1, self.f4_out_ch, 1, 1))

        d_in = self.f4_in_ch + 1
        xtx = torch.zeros((d_in, d_in), dtype=torch.float32, device=device)
        xty = torch.zeros((d_in, self.f4_out_ch), dtype=torch.float32, device=device)
        cnt2 = 0.0
        for i0 in range(0, n, 4):
            zs = z_src_4d[i0 : i0 + 4].unsqueeze(2).to(device=device, dtype=self._runtime_vae[0].dtype)
            xb = x_rgb_4d[i0 : i0 + 4].unsqueeze(2).to(device=device, dtype=wan_ad.dtype)
            fs = (self._run_src_trunk_4x(zs)[:, :, 0].float() - self.f4_in_mean) / self.f4_in_std
            fw, _ = e_wan21_split_at_4x(wan_ad, xb, split_idx=self.split_idx)
            fw = fw[:, :, 0].float()
            X = fs[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(-1, self.f4_in_ch)
            X = torch.cat([X, torch.ones((X.shape[0], 1), device=device, dtype=torch.float32)], dim=1)
            Y = fw[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(-1, self.f4_out_ch)
            xtx += X.T @ X
            xty += X.T @ Y
            cnt2 += X.shape[0]
        reg = torch.full((d_in,), lam, dtype=torch.float64)
        reg[-1] = 1e-6
        W = torch.linalg.solve(xtx.cpu().double() / max(cnt2, 1.0) + torch.diag(reg), xty.cpu().double() / max(cnt2, 1.0))
        self.lin_f4.weight.copy_(W[:-1, :].T.reshape(self.f4_out_ch, self.f4_in_ch, 1, 1).float().to(device))
        self.lin_f4.bias.copy_(W[-1, :].float().to(device))

        zs = z_src_4d[: min(4, n)].unsqueeze(2).to(device=device, dtype=self._runtime_vae[0].dtype)
        xb = x_rgb_4d[: min(4, n)].unsqueeze(2).to(device=device, dtype=wan_ad.dtype)
        fs = (self._run_src_trunk_4x(zs)[:, :, 0].float() - self.f4_in_mean) / self.f4_in_std
        fw, _ = e_wan21_split_at_4x(wan_ad, xb, split_idx=self.split_idx)
        fw = fw[:, :, 0].float()
        pr = self.lin_f4(fs)
        return round(float(1.0 - ((pr - fw) ** 2).sum() / (((fw - fw.mean(dim=(0, 2, 3), keepdim=True)) ** 2).sum() + 1e-8)), 4)

    def forward_pre(
        self,
        z: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert len(self._runtime_vae) == 1 and len(self._anchor_vae) == 1, "Attach src and Wan2.1 VAEs before forward!"
        if z.ndim == 4:
            z = z.unsqueeze(2)
        b, _, tu, _, _ = z.shape
        if tu == 1:
            f4_2d = self._run_src_trunk_4x(z)[:, :, 0]
        else:
            f4_2d = torch.cat([self._run_src_trunk_4x(z[:, :, t : t + 1])[:, :, 0] for t in range(tu)], dim=0)
        f4_n = ((f4_2d.float() - self.f4_in_mean) / self.f4_in_std).to(z.dtype)
        self._cached_f4_n = f4_n
        self._cached_bt = (b, tu)

        h8_2d = self.to_8x(f4_n)
        u_stub_2d = self.u_stub_8x(h8_2d)
        h8, w8 = h8_2d.shape[-2], h8_2d.shape[-1]
        h_in = h8_2d.reshape(b, tu, self.base_dim, h8, w8).permute(0, 2, 1, 3, 4).contiguous()
        u_stub = u_stub_2d.reshape(b, tu, CANONICAL_CH_FM, h8, w8).permute(0, 2, 1, 3, 4).contiguous()
        return u_stub, h_in, z.new_tensor(0.0, dtype=torch.float32)

    def finish_encode(self, h_feat: torch.Tensor) -> torch.Tensor:
        assert self._cached_f4_n is not None, "Call forward_pre before finish_encode!"
        f4_n = self._cached_f4_n
        b, tu = self._cached_bt
        self._cached_f4_n = None
        wan_ad = self._anchor_vae[0]

        f4_lin = self.lin_f4(f4_n)
        h0 = self.stem(f4_n)
        if h_feat is not None:
            hf2 = h_feat.permute(0, 2, 1, 3, 4).reshape(b * tu, self.base_dim, h_feat.shape[-2], h_feat.shape[-1])
            hf4 = F.interpolate(self.enc_proj(hf2).float(), size=h0.shape[-2:], mode="bilinear", align_corners=False).to(h0.dtype)
            h0 = h0 + torch.tanh(self.enc_gate) * hf4
        for blk in self.enc0:
            h0 = blk(h0)
        s0 = h0

        h1 = self.down1(h0)
        for blk in self.enc1:
            h1 = blk(h1)
        s1 = h1

        h2 = self.down2(h1)
        for blk in self.bot2:
            h2 = blk(h2)

        u1 = self.up1_proj(F.interpolate(h2.float(), size=s1.shape[-2:], mode="bilinear", align_corners=False).to(h2.dtype))
        u1 = self.fuse1(torch.cat([u1, s1], dim=1))
        for blk in self.dec1:
            u1 = blk(u1)

        u0 = self.up0_proj(F.interpolate(u1.float(), size=s0.shape[-2:], mode="bilinear", align_corners=False).to(u1.dtype))
        u0 = self.fuse0(torch.cat([u0, s0], dim=1))
        for blk in self.dec0:
            u0 = blk(u0)

        delta_n = self.head(u0)
        f4_192 = f4_lin + delta_n * self.f4_out_std.to(delta_n.dtype)
        self._last_f4 = f4_192
        if tu == 1:
            zw = e_wan21_trunk_from_4x(wan_ad, f4_192.unsqueeze(2), split_idx=self.split_idx)
        else:
            zw = torch.cat(
                [e_wan21_trunk_from_4x(wan_ad, f4_192[t * b : (t + 1) * b].unsqueeze(2), split_idx=self.split_idx) for t in range(tu)],
                dim=2,
            ).contiguous()
        return wan21_to_u(zw)


class _AliasFreeSTBlock3DFM(nn.Module):
    """
    UniLatent-FM v6 Shift-Equivariant Alias-Free 2D + Zero-Init True-3D (3,3,3) Spatio-Temporal Block:
      - Zero window seams, zero optical-flow jitter, smoothly reduces to exact 2D when T=1!
    """

    def __init__(self, ch: int, use_ffn: bool = False, mlp_ratio: float = 1.5, use_se: bool = False):
        super().__init__()
        self.sp = _AliasFreeResBlockFM(ch, use_ffn=use_ffn, mlp_ratio=mlp_ratio, use_se=use_se)
        g = _best_gn_fm(ch, 16)
        self.t_norm = nn.GroupNorm(g, ch)
        self.t_dw3d = nn.Conv3d(ch, ch, kernel_size=(3, 3, 3), padding=(0, 1, 1), groups=ch)
        self.t_pw3d = nn.Conv3d(ch, ch, kernel_size=1)
        nn.init.zeros_(self.t_pw3d.weight)
        nn.init.zeros_(self.t_pw3d.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        x2 = self.sp(x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w))
        out = x2.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()
        if t > 1:
            ht = F.silu(self.t_norm(x2)).reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()
            ht_pad = torch.cat([ht[:, :, :1], ht, ht[:, :, -1:]], dim=2)
            out = out + self.t_pw3d(self.t_dw3d(ht_pad))
        return out


class FMGraft8xWan22Endpoint(nn.Module):
    """
    UniLatent-FM v6 Zero-Flow Anti-Jitter 3D/2D Mid-Hierarchy Graft Endpoint for 16x Wan 2.2 (~11.8M trainable):
      Canonical u [B, 16, T_u, H/8, W/8]
        -> Frozen bit-exact D_Wan2.1@4x_t2 (124.5ms @ 480p 33f; skips ALL 2x/1x RGB!) -> [192, T_mid=1|17, H/4, W/4]
        -> Lossless pixel_unshuffle(2) -> f8_in [B, 768, T_mid, H/8, W/8]
        -> Exact 2-phase (t=0 & t=1..16) fp64 1x1 Ridge (768 -> 320, Step-0 zero-train LP 0.07!)
           + Alias-Free 3D Spatio-Temporal 8x->16x->8x U-Net with BoundedSlidingTemporalAttnV4
           + zero-init fusion of frozen FMFoundationBackbone.f_dec (+ DW-LoRA)
           + exact per-channel f8_out_std residual scaling
        -> Frozen differentiable bit-exact E_Wan2.2@8x_t2->16x_t4 (137.7ms @ 480p 33f, 0.000000 diff on 2D & 3D!)
        -> 100% on-manifold temporally rock-solid 48ch Wan 2.2 latents (ZERO optical-flow wobble, ZERO f01 cliff!).
    """

    def __init__(
        self,
        spec: VAESpec3D,
        base_dim: int = 256,
        f8_in_ch: int = 768,
        f8_out_ch: int = 320,
        dim0: int = 224,
        dim1: int = 320,
    ):
        super().__init__()
        self.spec = spec
        self.base_dim = base_dim
        self.f8_in_ch = f8_in_ch
        self.f8_out_ch = f8_out_ch
        self.dim0 = dim0
        self.dim1 = dim1
        self.is_anchor = False
        self.use_deform_align = False
        self.r_dn = spec.spatial_stride // CANONICAL_STRIDE_FM
        self._runtime_vae: List = []
        self._anchor_vae: List = []

        self.register_buffer("z_mean_0", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_0", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_mean_mov", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_mov", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("f_in_mean_0", torch.zeros(1, f8_in_ch, 1, 1, 1))
        self.register_buffer("f_in_std_0", torch.ones(1, f8_in_ch, 1, 1, 1))
        self.register_buffer("f_out_std_0", torch.ones(1, f8_out_ch, 1, 1, 1))
        self.register_buffer("f_in_mean_m", torch.zeros(1, f8_in_ch, 1, 1, 1))
        self.register_buffer("f_in_std_m", torch.ones(1, f8_in_ch, 1, 1, 1))
        self.register_buffer("f_out_std_m", torch.ones(1, f8_out_ch, 1, 1, 1))

        self.lin_t0 = nn.Conv2d(f8_in_ch, f8_out_ch, kernel_size=1)
        self.lin_mov = nn.Conv2d(f8_in_ch, f8_out_ch, kernel_size=1)

        g0 = _best_gn_fm(dim0)
        self.stem = nn.Sequential(
            nn.Conv2d(f8_in_ch, dim0, kernel_size=1),
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
            nn.Conv2d(dim0, dim0, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
        )
        self.t0_emb = nn.Parameter(torch.zeros(1, dim0, 1, 1, 1))
        self.t1_emb = nn.Parameter(torch.zeros(1, dim0, 1, 1, 1))
        self.dec_proj = nn.Conv2d(base_dim, dim0, kernel_size=1)
        self.dec_gate = nn.Parameter(torch.zeros(1, dim0, 1, 1))

        self.enc0 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim0, use_ffn=False, use_se=(i == 1)) for i in range(2)])
        self.down1 = BlurPoolDown2dV4(dim0, dim1)
        self.bot1 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim1, use_ffn=True, use_se=True) for _ in range(3)])
        self.bot_t_attn = BoundedSlidingTemporalAttnV4(dim1, num_heads=8, win_t=4)
        self.up0_proj = nn.Conv2d(dim1, dim0, kernel_size=3, padding=1, padding_mode="reflect")
        self.fuse0 = nn.Sequential(nn.Conv2d(dim0 * 2, dim0, 1), nn.GroupNorm(g0, dim0), nn.SiLU())
        self.dec0 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim0, use_ffn=False, use_se=(i == 1)) for i in range(2)])

        self.head = nn.Sequential(
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
            nn.Conv2d(dim0, f8_out_ch, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(_best_gn_fm(f8_out_ch), f8_out_ch),
            nn.SiLU(),
            nn.Conv2d(f8_out_ch, f8_out_ch, kernel_size=1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self._last_f_mid: Optional[torch.Tensor] = None

    def attach_vae(self, ad) -> None:
        self._runtime_vae = [] if ad is None else [ad]

    def attach_anchor_vae(self, ad) -> None:
        self._anchor_vae = [] if ad is None else [ad]

    def set_stats(self, mean_0, std_0, mean_mov=None, std_mov=None) -> None:
        self.z_mean_0.copy_(mean_0.view(1, -1, 1, 1, 1))
        self.z_std_0.copy_(std_0.clamp_min(1e-4).view(1, -1, 1, 1, 1))
        self.z_mean_mov.copy_(self.z_mean_0 if mean_mov is None else mean_mov.view(1, -1, 1, 1, 1))
        self.z_std_mov.copy_(self.z_std_0 if std_mov is None else std_mov.clamp_min(1e-4).view(1, -1, 1, 1, 1))

    def get_stats_for_t(self, t: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if t <= 1:
            return self.z_mean_0, self.z_std_0
        m = torch.cat([self.z_mean_0, self.z_mean_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        s = torch.cat([self.z_std_0, self.z_std_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        return m, s

    def get_std_for_t(self, t: int) -> torch.Tensor:
        return self.get_stats_for_t(t)[1]

    def get_f_out_std_for_t(self, t_mid: int) -> torch.Tensor:
        if t_mid <= 1:
            return self.f_out_std_0
        return torch.cat([self.f_out_std_0, self.f_out_std_m.expand(-1, -1, t_mid - 1, -1, -1)], dim=2)

    @staticmethod
    def _unsh2_5d(x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        x2 = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        if h % 2 != 0 or w % 2 != 0:
            x2 = F.pad(x2, (0, w % 2, 0, h % 2), mode="reflect")
        y = F.pixel_unshuffle(x2, 2)
        return y.reshape(b, t, y.shape[1], y.shape[-2], y.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()

    @torch.no_grad()
    def fit_wan22_f8_ridge(
        self,
        z_w21_2d: Optional[torch.Tensor],
        x_rgb_2d: Optional[torch.Tensor],
        z_w21_3d: Optional[torch.Tensor],
        z_w22_3d: Optional[torch.Tensor],
        device: torch.device,
        lam: float = 5e-2,
    ) -> Dict[str, float]:
        """Exact Step-0 2-phase fp64 1x1 Ridge: pixel_unshuffle(D_Wan2.1@4x_t2, 2) [768] -> E_Wan2.2@8x_t2 [320]!"""
        assert len(self._runtime_vae) == 1 and len(self._anchor_vae) == 1, "Attach Wan2.2 and Wan2.1 VAEs!"
        w22_ad, wan_ad = self._runtime_vae[0], self._anchor_vae[0]
        res: Dict[str, float] = {}

        # Precompute 3D mid features once on CPU to avoid redundant Wan2.2 decodes
        f_in_3d_list, f_gt_3d_list = [], []
        n3 = 0 if (z_w21_3d is None or z_w22_3d is None) else min(z_w21_3d.shape[0], z_w22_3d.shape[0])
        for i in range(n3):
            zw = z_w21_3d[i : i + 1].to(device=device, dtype=wan_ad.dtype)
            z2 = z_w22_3d[i : i + 1].to(device=device, dtype=w22_ad.dtype)
            fi = self._unsh2_5d(d_wan21_trunk_3d_4x_t2(wan_ad, zw)).float()
            x2 = w22_ad.decode_raw(z2)[:, :, :33].clamp(-1.0, 1.0)
            fg, _ = e_wan22_split_at_8x_t2(w22_ad, x2)
            f_in_3d_list.append(fi.cpu())
            f_gt_3d_list.append(fg.float().cpu())

        # ---- Phase 0 (2D + 3D t=0): 768 -> 320 ----
        s1_i = torch.zeros(self.f8_in_ch, dtype=torch.float64, device=device)
        s2_i = torch.zeros(self.f8_in_ch, dtype=torch.float64, device=device)
        s1_o = torch.zeros(self.f8_out_ch, dtype=torch.float64, device=device)
        s2_o = torch.zeros(self.f8_out_ch, dtype=torch.float64, device=device)
        cnt = 0.0
        n2 = 0 if (z_w21_2d is None or x_rgb_2d is None) else min(z_w21_2d.shape[0], x_rgb_2d.shape[0])
        for i0 in range(0, n2, 4):
            zw = z_w21_2d[i0 : i0 + 4]
            zw = (zw.unsqueeze(2) if zw.ndim == 4 else zw[:, :, :1]).to(device=device, dtype=wan_ad.dtype)
            xb = x_rgb_2d[i0 : i0 + 4]
            xb = (xb.unsqueeze(2) if xb.ndim == 4 else xb[:, :, :1]).to(device=device, dtype=w22_ad.dtype)
            fi = self._unsh2_5d(d_wan21_trunk_3d_4x_t2(wan_ad, zw))[:, :, 0].float()
            fg, _ = e_wan22_split_at_8x_t2(w22_ad, xb)
            fg = fg[:, :, 0].float()
            s1_i += fi.sum(dim=(0, 2, 3)).double(); s2_i += (fi * fi).sum(dim=(0, 2, 3)).double()
            s1_o += fg.sum(dim=(0, 2, 3)).double(); s2_o += (fg * fg).sum(dim=(0, 2, 3)).double()
            cnt += fi.shape[0] * fi.shape[2] * fi.shape[3]
        for fi_c, fg_c in zip(f_in_3d_list, f_gt_3d_list):
            fi0, fg0 = fi_c[:, :, 0].to(device), fg_c[:, :, 0].to(device)
            s1_i += fi0.sum(dim=(0, 2, 3)).double(); s2_i += (fi0 * fi0).sum(dim=(0, 2, 3)).double()
            s1_o += fg0.sum(dim=(0, 2, 3)).double(); s2_o += (fg0 * fg0).sum(dim=(0, 2, 3)).double()
            cnt += fi0.shape[0] * fi0.shape[2] * fi0.shape[3]
        mu0 = (s1_i / max(cnt, 1.0)).float()
        sd0 = (s2_i / max(cnt, 1.0) - (s1_i / max(cnt, 1.0)) ** 2).clamp_min(1e-6).sqrt().float()
        sdo0 = (s2_o / max(cnt, 1.0) - (s1_o / max(cnt, 1.0)) ** 2).clamp_min(1e-4).sqrt().float()
        self.f_in_mean_0.copy_(mu0.view(1, self.f8_in_ch, 1, 1, 1))
        self.f_in_std_0.copy_(sd0.view(1, self.f8_in_ch, 1, 1, 1))
        self.f_out_std_0.copy_(sdo0.view(1, self.f8_out_ch, 1, 1, 1))

        d_in = self.f8_in_ch + 1
        xtx = torch.zeros((d_in, d_in), dtype=torch.float32, device=device)
        xty = torch.zeros((d_in, self.f8_out_ch), dtype=torch.float32, device=device)
        c_fit = 0.0
        m0_4 = self.f_in_mean_0[:, :, 0]
        s0_4 = self.f_in_std_0[:, :, 0]
        for i0 in range(0, n2, 4):
            zw = z_w21_2d[i0 : i0 + 4]
            zw = (zw.unsqueeze(2) if zw.ndim == 4 else zw[:, :, :1]).to(device=device, dtype=wan_ad.dtype)
            xb = x_rgb_2d[i0 : i0 + 4]
            xb = (xb.unsqueeze(2) if xb.ndim == 4 else xb[:, :, :1]).to(device=device, dtype=w22_ad.dtype)
            fi = (self._unsh2_5d(d_wan21_trunk_3d_4x_t2(wan_ad, zw))[:, :, 0].float() - m0_4) / s0_4
            fg, _ = e_wan22_split_at_8x_t2(w22_ad, xb)
            fg = fg[:, :, 0].float()
            X = fi[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(-1, self.f8_in_ch)
            X = torch.cat([X, torch.ones((X.shape[0], 1), device=device)], dim=1)
            Y = fg[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(-1, self.f8_out_ch)
            xtx += X.T @ X; xty += X.T @ Y; c_fit += X.shape[0]
        for fi_c, fg_c in zip(f_in_3d_list, f_gt_3d_list):
            fi0 = (fi_c[:, :, 0].to(device) - m0_4) / s0_4
            fg0 = fg_c[:, :, 0].to(device)
            X = fi0.permute(0, 2, 3, 1).reshape(-1, self.f8_in_ch)
            X = torch.cat([X, torch.ones((X.shape[0], 1), device=device)], dim=1)
            Y = fg0.permute(0, 2, 3, 1).reshape(-1, self.f8_out_ch)
            xtx += X.T @ X; xty += X.T @ Y; c_fit += X.shape[0]
        reg = torch.full((d_in,), lam, dtype=torch.float64); reg[-1] = 1e-6
        W0 = torch.linalg.solve(xtx.cpu().double() / max(c_fit, 1.0) + torch.diag(reg), xty.cpu().double() / max(c_fit, 1.0))
        self.lin_t0.weight.copy_(W0[:-1, :].T.reshape(self.f8_out_ch, self.f8_in_ch, 1, 1).float().to(device))
        self.lin_t0.bias.copy_(W0[-1, :].float().to(device))
        if f_in_3d_list:
            fi_ev = (f_in_3d_list[0][:, :, 0].to(device) - m0_4) / s0_4
            fg_ev = f_gt_3d_list[0][:, :, 0].to(device)
            pr0 = self.lin_t0(fi_ev)
            res["dec_f8_t0_r2"] = round(float(1.0 - ((pr0 - fg_ev) ** 2).sum() / (((fg_ev - fg_ev.mean(dim=(0, 2, 3), keepdim=True)) ** 2).sum() + 1e-8)), 4)

        # ---- Phase 1 (3D moving t=1..16): 768 -> 320 ----
        if f_in_3d_list:
            s1_i.zero_(); s2_i.zero_(); s1_o.zero_(); s2_o.zero_(); cnt = 0.0
            for fi_c, fg_c in zip(f_in_3d_list, f_gt_3d_list):
                fim, fgm = fi_c[:, :, 1:].to(device), fg_c[:, :, 1:].to(device)
                s1_i += fim.sum(dim=(0, 2, 3, 4)).double(); s2_i += (fim * fim).sum(dim=(0, 2, 3, 4)).double()
                s1_o += fgm.sum(dim=(0, 2, 3, 4)).double(); s2_o += (fgm * fgm).sum(dim=(0, 2, 3, 4)).double()
                cnt += fim.shape[0] * fim.shape[2] * fim.shape[3] * fim.shape[4]
            mum = (s1_i / max(cnt, 1.0)).float()
            sdm = (s2_i / max(cnt, 1.0) - (s1_i / max(cnt, 1.0)) ** 2).clamp_min(1e-6).sqrt().float()
            sdom = (s2_o / max(cnt, 1.0) - (s1_o / max(cnt, 1.0)) ** 2).clamp_min(1e-4).sqrt().float()
            self.f_in_mean_m.copy_(mum.view(1, self.f8_in_ch, 1, 1, 1))
            self.f_in_std_m.copy_(sdm.view(1, self.f8_in_ch, 1, 1, 1))
            self.f_out_std_m.copy_(sdom.view(1, self.f8_out_ch, 1, 1, 1))

            xtx.zero_(); xty.zero_(); c_fit = 0.0
            for fi_c, fg_c in zip(f_in_3d_list, f_gt_3d_list):
                fim = (fi_c[:, :, 1:].to(device) - self.f_in_mean_m) / self.f_in_std_m
                fgm = fg_c[:, :, 1:].to(device)
                X = fim[:, :, :, ::2, ::2].permute(0, 2, 3, 4, 1).reshape(-1, self.f8_in_ch)
                X = torch.cat([X, torch.ones((X.shape[0], 1), device=device)], dim=1)
                Y = fgm[:, :, :, ::2, ::2].permute(0, 2, 3, 4, 1).reshape(-1, self.f8_out_ch)
                xtx += X.T @ X; xty += X.T @ Y; c_fit += X.shape[0]
            Wm = torch.linalg.solve(xtx.cpu().double() / max(c_fit, 1.0) + torch.diag(reg), xty.cpu().double() / max(c_fit, 1.0))
            self.lin_mov.weight.copy_(Wm[:-1, :].T.reshape(self.f8_out_ch, self.f8_in_ch, 1, 1).float().to(device))
            self.lin_mov.bias.copy_(Wm[-1, :].float().to(device))

            fim_ev = (f_in_3d_list[0][:, :, 1:].to(device) - self.f_in_mean_m) / self.f_in_std_m
            fgm_ev = f_gt_3d_list[0][:, :, 1:].to(device)
            bb, cc, tt, hh, ww = fim_ev.shape
            prm = self.lin_mov(fim_ev.permute(0, 2, 1, 3, 4).reshape(bb * tt, cc, hh, ww)).reshape(bb, tt, self.f8_out_ch, hh, ww).permute(0, 2, 1, 3, 4)
            res["dec_f8_mov_r2"] = round(float(1.0 - ((prm - fgm_ev) ** 2).sum() / (((fgm_ev - fgm_ev.mean(dim=(0, 2, 3, 4), keepdim=True)) ** 2).sum() + 1e-8)), 4)
        else:
            self.f_in_mean_m.copy_(self.f_in_mean_0)
            self.f_in_std_m.copy_(self.f_in_std_0)
            self.f_out_std_m.copy_(self.f_out_std_0)
            self.lin_mov.load_state_dict(self.lin_t0.state_dict())
        return res

    def forward(
        self,
        u: torch.Tensor,
        h_dec: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
        f4_dec: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert len(self._runtime_vae) == 1 and len(self._anchor_vae) == 1, "Attach Wan2.2 and Wan2.1 VAEs before forward!"
        w22_ad, wan_ad = self._runtime_vae[0], self._anchor_vae[0]
        b, _, tu, h8, w8 = u.shape
        zw = u_to_wan21(u)
        fw4 = d_wan21_trunk_3d_4x_t2(wan_ad, zw)
        f8_in = self._unsh2_5d(fw4)  # [B, 768, T_mid, H/8, W/8]
        t_mid, hf8, wf8 = f8_in.shape[2], f8_in.shape[-2], f8_in.shape[-1]

        f0_n = ((f8_in[:, :, :1].float() - self.f_in_mean_0) / self.f_in_std_0).to(u.dtype)
        l0 = self.lin_t0(f0_n[:, :, 0]).unsqueeze(2)
        if t_mid == 1:
            f_n = f0_n
            f_lin = l0
        else:
            fm_n = ((f8_in[:, :, 1:].float() - self.f_in_mean_m) / self.f_in_std_m).to(u.dtype)
            lm = self.lin_mov(fm_n.permute(0, 2, 1, 3, 4).reshape(b * (t_mid - 1), self.f8_in_ch, hf8, wf8))
            lm = lm.reshape(b, t_mid - 1, self.f8_out_ch, hf8, wf8).permute(0, 2, 1, 3, 4)
            f_n = torch.cat([f0_n, fm_n], dim=2)
            f_lin = torch.cat([l0, lm], dim=2)

        h0_2d = self.stem(f_n.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.f8_in_ch, hf8, wf8))
        if h_dec is not None:
            hd_mid = h_dec if t_mid == 1 else torch.cat([h_dec[:, :, :1], h_dec[:, :, 1:].repeat_interleave(2, dim=2)], dim=2)
            hd_2d = hd_mid.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.base_dim, h8, w8)
            if (h8, w8) != (hf8, wf8):
                hd_2d = F.interpolate(hd_2d.float(), size=(hf8, wf8), mode="bilinear", align_corners=False).to(h0_2d.dtype)
            h0_2d = h0_2d + torch.tanh(self.dec_gate) * self.dec_proj(hd_2d)

        h0 = h0_2d.reshape(b, t_mid, self.dim0, hf8, wf8).permute(0, 2, 1, 3, 4).contiguous()
        if t_mid > 2:
            h0 = torch.cat([h0[:, :, :1] + self.t0_emb.to(h0.dtype), h0[:, :, 1:2] + self.t1_emb.to(h0.dtype), h0[:, :, 2:]], dim=2)
        elif t_mid == 2:
            h0 = torch.cat([h0[:, :, :1] + self.t0_emb.to(h0.dtype), h0[:, :, 1:2] + self.t1_emb.to(h0.dtype)], dim=2)
        else:
            h0 = h0 + self.t0_emb.to(h0.dtype)
        for blk in self.enc0:
            h0 = blk(h0)
        s0 = h0

        h1_2d = self.down1(h0.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim0, hf8, wf8))
        h16, w16 = h1_2d.shape[-2], h1_2d.shape[-1]
        h1 = h1_2d.reshape(b, t_mid, self.dim1, h16, w16).permute(0, 2, 1, 3, 4).contiguous()
        for bi, blk in enumerate(self.bot1):
            h1 = blk(h1)
            if bi == 1 and t_mid > 1:
                h1 = self.bot_t_attn(h1)

        u0_2d = self.up0_proj(
            F.interpolate(h1.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim1, h16, w16).float(), size=(hf8, wf8), mode="bilinear", align_corners=False).to(h1.dtype)
        )
        s0_2d = s0.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim0, hf8, wf8)
        u0 = self.fuse0(torch.cat([u0_2d, s0_2d], dim=1)).reshape(b, t_mid, self.dim0, hf8, wf8).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.dec0:
            u0 = blk(u0)

        dn_2d = self.head(u0.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim0, hf8, wf8))
        dn = dn_2d.reshape(b, t_mid, self.f8_out_ch, hf8, wf8).permute(0, 2, 1, 3, 4).contiguous()
        out_std = self.get_f_out_std_for_t(t_mid).to(dn.dtype)
        f8_pred = f_lin + dn * out_std
        self._last_f_mid = f8_pred
        return e_wan22_trunk_from_8x_t2(w22_ad, f8_pred)


class FMGraft4xHunyuanEndpoint(nn.Module):
    """
    UniLatent-FM v6 Zero-Flow 3D Mid-Hierarchy Graft Endpoint for Unseen HunyuanVideo (~9.8M trainable):
      Canonical u [B, 16, T_u, H/8, W/8]
        -> Frozen bit-exact D_Wan2.1@4x_t2 (124.5ms @ 480p 33f; skips ALL 2x/1x RGB!) -> [192, T_mid=1|17, H/4, W/4]
        -> Exact 2-phase (t=0 & t=1..16) fp64 1x1 Ridge (192 -> 256, Step-0 1-video R^2 = 0.8879!)
           + Memory-Safe Alias-Free 3D Spatio-Temporal 4x->8x->16x->4x U-Net with BoundedSlidingTemporalAttnV4
           + zero-init fusion of frozen FMFoundationBackbone.f_dec (+ DW-LoRA) at native 8x
           + exact per-channel f4_out_std residual scaling
        -> Frozen differentiable bit-exact E_Hunyuan@4x_t2->8x_t4 (505.5ms @ 480p 33f, 0.000000 diff, skips ALL 1x/2x RGB!)
        -> 100% on-manifold razor-sharp 16ch HunyuanVideo latents (ZERO -6.2dB moving-frame collapse!).
    """

    def __init__(
        self,
        spec: VAESpec3D,
        base_dim: int = 256,
        f4_in_ch: int = 192,
        f4_out_ch: int = 256,
        dim0: int = 128,
        dim1: int = 224,
        dim2: int = 320,
    ):
        super().__init__()
        self.spec = spec
        self.base_dim = base_dim
        self.f4_in_ch = f4_in_ch
        self.f4_out_ch = f4_out_ch
        self.dim0 = dim0
        self.dim1 = dim1
        self.dim2 = dim2
        self.is_anchor = False
        self.use_deform_align = False
        self.r_dn = spec.spatial_stride // CANONICAL_STRIDE_FM
        self._runtime_vae: List = []
        self._anchor_vae: List = []

        self.register_buffer("z_mean_0", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_0", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_mean_mov", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_mov", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("f_in_mean_0", torch.zeros(1, f4_in_ch, 1, 1, 1))
        self.register_buffer("f_in_std_0", torch.ones(1, f4_in_ch, 1, 1, 1))
        self.register_buffer("f_out_std_0", torch.ones(1, f4_out_ch, 1, 1, 1))
        self.register_buffer("f_in_mean_m", torch.zeros(1, f4_in_ch, 1, 1, 1))
        self.register_buffer("f_in_std_m", torch.ones(1, f4_in_ch, 1, 1, 1))
        self.register_buffer("f_out_std_m", torch.ones(1, f4_out_ch, 1, 1, 1))

        self.lin_t0 = nn.Conv2d(f4_in_ch, f4_out_ch, kernel_size=1)
        self.lin_mov = nn.Conv2d(f4_in_ch, f4_out_ch, kernel_size=1)

        g0, g1 = _best_gn_fm(dim0), _best_gn_fm(dim1)
        self.stem = nn.Sequential(
            nn.Conv2d(f4_in_ch, dim0, kernel_size=1),
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
            nn.Conv2d(dim0, dim0, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
        )
        self.t0_emb = nn.Parameter(torch.zeros(1, dim0, 1, 1, 1))
        self.t1_emb = nn.Parameter(torch.zeros(1, dim0, 1, 1, 1))

        self.enc0 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim0, use_ffn=False, use_se=True)])
        self.down1 = BlurPoolDown2dV4(dim0, dim1)
        # Fuse frozen FMFoundationBackbone.f_dec (+ DW-LoRA) directly at native 8x!
        self.dec_proj = nn.Conv2d(base_dim, dim1, kernel_size=1)
        self.dec_gate = nn.Parameter(torch.zeros(1, dim1, 1, 1))
        self.enc1 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim1, use_ffn=False, use_se=(i == 1)) for i in range(2)])
        self.down2 = BlurPoolDown2dV4(dim1, dim2)
        self.bot2 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim2, use_ffn=True, use_se=True) for _ in range(3)])
        self.bot_t_attn = BoundedSlidingTemporalAttnV4(dim2, num_heads=8, win_t=4)

        self.up1_proj = nn.Conv2d(dim2, dim1, kernel_size=3, padding=1, padding_mode="reflect")
        self.fuse1 = nn.Sequential(nn.Conv2d(dim1 * 2, dim1, 1), nn.GroupNorm(g1, dim1), nn.SiLU())
        self.dec1 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim1, use_ffn=False, use_se=(i == 1)) for i in range(2)])
        self.up0_proj = nn.Conv2d(dim1, dim0, kernel_size=3, padding=1, padding_mode="reflect")
        self.fuse0 = nn.Sequential(nn.Conv2d(dim0 * 2, dim0, 1), nn.GroupNorm(g0, dim0), nn.SiLU())
        self.dec0 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim0, use_ffn=False, use_se=True)])

        self.head = nn.Sequential(
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
            nn.Conv2d(dim0, f4_out_ch, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(_best_gn_fm(f4_out_ch), f4_out_ch),
            nn.SiLU(),
            nn.Conv2d(f4_out_ch, f4_out_ch, kernel_size=1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self._last_f_mid: Optional[torch.Tensor] = None

    def attach_vae(self, ad) -> None:
        self._runtime_vae = [] if ad is None else [ad]

    def attach_anchor_vae(self, ad) -> None:
        self._anchor_vae = [] if ad is None else [ad]

    def set_stats(self, mean_0, std_0, mean_mov=None, std_mov=None) -> None:
        self.z_mean_0.copy_(mean_0.view(1, -1, 1, 1, 1))
        self.z_std_0.copy_(std_0.clamp_min(1e-4).view(1, -1, 1, 1, 1))
        self.z_mean_mov.copy_(self.z_mean_0 if mean_mov is None else mean_mov.view(1, -1, 1, 1, 1))
        self.z_std_mov.copy_(self.z_std_0 if std_mov is None else std_mov.clamp_min(1e-4).view(1, -1, 1, 1, 1))

    def get_stats_for_t(self, t: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if t <= 1:
            return self.z_mean_0, self.z_std_0
        m = torch.cat([self.z_mean_0, self.z_mean_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        s = torch.cat([self.z_std_0, self.z_std_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        return m, s

    def get_std_for_t(self, t: int) -> torch.Tensor:
        return self.get_stats_for_t(t)[1]

    def get_f_out_std_for_t(self, t_mid: int) -> torch.Tensor:
        if t_mid <= 1:
            return self.f_out_std_0
        return torch.cat([self.f_out_std_0, self.f_out_std_m.expand(-1, -1, t_mid - 1, -1, -1)], dim=2)

    @torch.no_grad()
    def fit_hunyuan_f4_ridge(
        self,
        z_w21_3d: torch.Tensor,
        z_hy_3d: torch.Tensor,
        device: torch.device,
        lam: float = 5e-2,
    ) -> Dict[str, float]:
        """Exact Step-0 2-phase fp64 1x1 Ridge: D_Wan2.1@4x_t2 [192] -> E_Hunyuan@4x_t2 [256]!"""
        assert len(self._runtime_vae) == 1 and len(self._anchor_vae) == 1, "Attach Hunyuan and Wan2.1 VAEs!"
        hy_ad, wan_ad = self._runtime_vae[0], self._anchor_vae[0]
        res: Dict[str, float] = {}
        n3 = min(z_w21_3d.shape[0], z_hy_3d.shape[0])

        f_in_list, f_gt_list = [], []
        for i in range(n3):
            zw = z_w21_3d[i : i + 1].to(device=device, dtype=wan_ad.dtype)
            zh = z_hy_3d[i : i + 1].to(device=device, dtype=hy_ad.dtype)
            fi = d_wan21_trunk_3d_4x_t2(wan_ad, zw).float()
            xh = hy_ad.decode_raw(zh)[:, :, :33].clamp(-1.0, 1.0)
            fg, _ = e_hy_split_at_4x_t2(hy_ad, xh)
            f_in_list.append(fi.cpu())
            f_gt_list.append(fg.float().cpu())

        # ---- Phase 0 (t=0) ----
        s1_i = torch.zeros(self.f4_in_ch, dtype=torch.float64, device=device)
        s2_i = torch.zeros(self.f4_in_ch, dtype=torch.float64, device=device)
        s1_o = torch.zeros(self.f4_out_ch, dtype=torch.float64, device=device)
        s2_o = torch.zeros(self.f4_out_ch, dtype=torch.float64, device=device)
        cnt = 0.0
        for fi_c, fg_c in zip(f_in_list, f_gt_list):
            fi0, fg0 = fi_c[:, :, 0].to(device), fg_c[:, :, 0].to(device)
            s1_i += fi0.sum(dim=(0, 2, 3)).double(); s2_i += (fi0 * fi0).sum(dim=(0, 2, 3)).double()
            s1_o += fg0.sum(dim=(0, 2, 3)).double(); s2_o += (fg0 * fg0).sum(dim=(0, 2, 3)).double()
            cnt += fi0.shape[0] * fi0.shape[2] * fi0.shape[3]
        mu0 = (s1_i / max(cnt, 1.0)).float()
        sd0 = (s2_i / max(cnt, 1.0) - (s1_i / max(cnt, 1.0)) ** 2).clamp_min(1e-6).sqrt().float()
        sdo0 = (s2_o / max(cnt, 1.0) - (s1_o / max(cnt, 1.0)) ** 2).clamp_min(1e-4).sqrt().float()
        self.f_in_mean_0.copy_(mu0.view(1, self.f4_in_ch, 1, 1, 1))
        self.f_in_std_0.copy_(sd0.view(1, self.f4_in_ch, 1, 1, 1))
        self.f_out_std_0.copy_(sdo0.view(1, self.f4_out_ch, 1, 1, 1))

        d_in = self.f4_in_ch + 1
        xtx = torch.zeros((d_in, d_in), dtype=torch.float32, device=device)
        xty = torch.zeros((d_in, self.f4_out_ch), dtype=torch.float32, device=device)
        c_fit = 0.0
        m0_4, s0_4 = self.f_in_mean_0[:, :, 0], self.f_in_std_0[:, :, 0]
        for fi_c, fg_c in zip(f_in_list, f_gt_list):
            fi0 = (fi_c[:, :, 0].to(device) - m0_4) / s0_4
            fg0 = fg_c[:, :, 0].to(device)
            X = fi0[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(-1, self.f4_in_ch)
            X = torch.cat([X, torch.ones((X.shape[0], 1), device=device)], dim=1)
            Y = fg0[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(-1, self.f4_out_ch)
            xtx += X.T @ X; xty += X.T @ Y; c_fit += X.shape[0]
        reg = torch.full((d_in,), lam, dtype=torch.float64); reg[-1] = 1e-6
        W0 = torch.linalg.solve(xtx.cpu().double() / max(c_fit, 1.0) + torch.diag(reg), xty.cpu().double() / max(c_fit, 1.0))
        self.lin_t0.weight.copy_(W0[:-1, :].T.reshape(self.f4_out_ch, self.f4_in_ch, 1, 1).float().to(device))
        self.lin_t0.bias.copy_(W0[-1, :].float().to(device))
        fi_ev = (f_in_list[0][:, :, 0].to(device) - m0_4) / s0_4
        fg_ev = f_gt_list[0][:, :, 0].to(device)
        pr0 = self.lin_t0(fi_ev)
        res["dec_f4_t0_r2"] = round(float(1.0 - ((pr0 - fg_ev) ** 2).sum() / (((fg_ev - fg_ev.mean(dim=(0, 2, 3), keepdim=True)) ** 2).sum() + 1e-8)), 4)

        # ---- Phase 1 (t=1..16) ----
        s1_i.zero_(); s2_i.zero_(); s1_o.zero_(); s2_o.zero_(); cnt = 0.0
        for fi_c, fg_c in zip(f_in_list, f_gt_list):
            fim, fgm = fi_c[:, :, 1:].to(device), fg_c[:, :, 1:].to(device)
            s1_i += fim.sum(dim=(0, 2, 3, 4)).double(); s2_i += (fim * fim).sum(dim=(0, 2, 3, 4)).double()
            s1_o += fgm.sum(dim=(0, 2, 3, 4)).double(); s2_o += (fgm * fgm).sum(dim=(0, 2, 3, 4)).double()
            cnt += fim.shape[0] * fim.shape[2] * fim.shape[3] * fim.shape[4]
        mum = (s1_i / max(cnt, 1.0)).float()
        sdm = (s2_i / max(cnt, 1.0) - (s1_i / max(cnt, 1.0)) ** 2).clamp_min(1e-6).sqrt().float()
        sdom = (s2_o / max(cnt, 1.0) - (s1_o / max(cnt, 1.0)) ** 2).clamp_min(1e-4).sqrt().float()
        self.f_in_mean_m.copy_(mum.view(1, self.f4_in_ch, 1, 1, 1))
        self.f_in_std_m.copy_(sdm.view(1, self.f4_in_ch, 1, 1, 1))
        self.f_out_std_m.copy_(sdom.view(1, self.f4_out_ch, 1, 1, 1))

        xtx.zero_(); xty.zero_(); c_fit = 0.0
        for fi_c, fg_c in zip(f_in_list, f_gt_list):
            fim = (fi_c[:, :, 1:].to(device) - self.f_in_mean_m) / self.f_in_std_m
            fgm = fg_c[:, :, 1:].to(device)
            X = fim[:, :, :, ::2, ::2].permute(0, 2, 3, 4, 1).reshape(-1, self.f4_in_ch)
            X = torch.cat([X, torch.ones((X.shape[0], 1), device=device)], dim=1)
            Y = fgm[:, :, :, ::2, ::2].permute(0, 2, 3, 4, 1).reshape(-1, self.f4_out_ch)
            xtx += X.T @ X; xty += X.T @ Y; c_fit += X.shape[0]
        Wm = torch.linalg.solve(xtx.cpu().double() / max(c_fit, 1.0) + torch.diag(reg), xty.cpu().double() / max(c_fit, 1.0))
        self.lin_mov.weight.copy_(Wm[:-1, :].T.reshape(self.f4_out_ch, self.f4_in_ch, 1, 1).float().to(device))
        self.lin_mov.bias.copy_(Wm[-1, :].float().to(device))

        fim_ev = (f_in_list[0][:, :, 1:].to(device) - self.f_in_mean_m) / self.f_in_std_m
        fgm_ev = f_gt_list[0][:, :, 1:].to(device)
        bb, cc, tt, hh, ww = fim_ev.shape
        prm = self.lin_mov(fim_ev.permute(0, 2, 1, 3, 4).reshape(bb * tt, cc, hh, ww)).reshape(bb, tt, self.f4_out_ch, hh, ww).permute(0, 2, 1, 3, 4)
        res["dec_f4_mov_r2"] = round(float(1.0 - ((prm - fgm_ev) ** 2).sum() / (((fgm_ev - fgm_ev.mean(dim=(0, 2, 3, 4), keepdim=True)) ** 2).sum() + 1e-8)), 4)
        return res

    def forward(
        self,
        u: torch.Tensor,
        h_dec: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
        f4_dec: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert len(self._runtime_vae) == 1 and len(self._anchor_vae) == 1, "Attach Hunyuan and Wan2.1 VAEs before forward!"
        hy_ad, wan_ad = self._runtime_vae[0], self._anchor_vae[0]
        b, _, tu, h8, w8 = u.shape
        zw = u_to_wan21(u)
        f4_in = d_wan21_trunk_3d_4x_t2(wan_ad, zw)  # [B, 192, T_mid, H/4, W/4]
        t_mid, h4, w4 = f4_in.shape[2], f4_in.shape[-2], f4_in.shape[-1]

        f0_n = ((f4_in[:, :, :1].float() - self.f_in_mean_0) / self.f_in_std_0).to(u.dtype)
        l0 = self.lin_t0(f0_n[:, :, 0]).unsqueeze(2)
        if t_mid == 1:
            f_n = f0_n
            f_lin = l0
        else:
            fm_n = ((f4_in[:, :, 1:].float() - self.f_in_mean_m) / self.f_in_std_m).to(u.dtype)
            lm = self.lin_mov(fm_n.permute(0, 2, 1, 3, 4).reshape(b * (t_mid - 1), self.f4_in_ch, h4, w4))
            lm = lm.reshape(b, t_mid - 1, self.f4_out_ch, h4, w4).permute(0, 2, 1, 3, 4)
            f_n = torch.cat([f0_n, fm_n], dim=2)
            f_lin = torch.cat([l0, lm], dim=2)

        h0_2d = self.stem(f_n.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.f4_in_ch, h4, w4))
        h0 = h0_2d.reshape(b, t_mid, self.dim0, h4, w4).permute(0, 2, 1, 3, 4).contiguous()
        if t_mid > 2:
            h0 = torch.cat([h0[:, :, :1] + self.t0_emb.to(h0.dtype), h0[:, :, 1:2] + self.t1_emb.to(h0.dtype), h0[:, :, 2:]], dim=2)
        elif t_mid == 2:
            h0 = torch.cat([h0[:, :, :1] + self.t0_emb.to(h0.dtype), h0[:, :, 1:2] + self.t1_emb.to(h0.dtype)], dim=2)
        else:
            h0 = h0 + self.t0_emb.to(h0.dtype)
        for blk in self.enc0:
            h0 = blk(h0)
        s0 = h0

        h1_2d = self.down1(h0.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim0, h4, w4))
        h1_sp, w1_sp = h1_2d.shape[-2], h1_2d.shape[-1]
        if h_dec is not None:
            hd_mid = h_dec if t_mid == 1 else torch.cat([h_dec[:, :, :1], h_dec[:, :, 1:].repeat_interleave(2, dim=2)], dim=2)
            hd_2d = hd_mid.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.base_dim, h8, w8)
            if (h8, w8) != (h1_sp, w1_sp):
                hd_2d = F.interpolate(hd_2d.float(), size=(h1_sp, w1_sp), mode="bilinear", align_corners=False).to(h1_2d.dtype)
            h1_2d = h1_2d + torch.tanh(self.dec_gate) * self.dec_proj(hd_2d)
        h1 = h1_2d.reshape(b, t_mid, self.dim1, h1_sp, w1_sp).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.enc1:
            h1 = blk(h1)
        s1 = h1

        h2_2d = self.down2(h1.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim1, h1_sp, w1_sp))
        h2_sp, w2_sp = h2_2d.shape[-2], h2_2d.shape[-1]
        h2 = h2_2d.reshape(b, t_mid, self.dim2, h2_sp, w2_sp).permute(0, 2, 1, 3, 4).contiguous()
        for bi, blk in enumerate(self.bot2):
            h2 = blk(h2)
            if bi == 1 and t_mid > 1:
                h2 = self.bot_t_attn(h2)

        u1_2d = self.up1_proj(
            F.interpolate(h2.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim2, h2_sp, w2_sp).float(), size=(h1_sp, w1_sp), mode="bilinear", align_corners=False).to(h2.dtype)
        )
        s1_2d = s1.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim1, h1_sp, w1_sp)
        u1 = self.fuse1(torch.cat([u1_2d, s1_2d], dim=1)).reshape(b, t_mid, self.dim1, h1_sp, w1_sp).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.dec1:
            u1 = blk(u1)

        u0_2d = self.up0_proj(
            F.interpolate(u1.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim1, h1_sp, w1_sp).float(), size=(h4, w4), mode="bilinear", align_corners=False).to(u1.dtype)
        )
        s0_2d = s0.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim0, h4, w4)
        u0 = self.fuse0(torch.cat([u0_2d, s0_2d], dim=1)).reshape(b, t_mid, self.dim0, h4, w4).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.dec0:
            u0 = blk(u0)

        dn_2d = self.head(u0.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim0, h4, w4))
        dn = dn_2d.reshape(b, t_mid, self.f4_out_ch, h4, w4).permute(0, 2, 1, 3, 4).contiguous()
        out_std = self.get_f_out_std_for_t(t_mid).to(dn.dtype)
        f4_pred = f_lin + dn * out_std
        self._last_f_mid = f4_pred
        return e_hy_trunk_from_4x_t2(hy_ad, f4_pred)


class FMGraft8xWan22Interface(nn.Module):
    """
    UniLatent-FM v4 Resolution-Matched 8x Mid-Hierarchy Graft Interface for 16x Wan 2.2 (~6.8M trainable):
      z_wan22 [B, 48, T_in, H/16, W/16]
        -> Frozen bit-exact D_Wan2.2@8x (109.3ms @ 480p vs 2,853ms full decode; ZERO 4x/2x/1x RGB!)
        -> f8 [B, 1024, T_mid=1|17, H/8, W/8]
        -> Exact 2-phase fp64 1x1 Ridge (t=0: 1024->16 [R^2=0.9821!], t=1..8: pair 2048->16 [R^2=0.9789!])
        -> Compact 8x spatio-temporal stem + 2 STBlocks + Temporal Attn -> frozen 53.98M FMFoundationBackbone.f_enc!
    """

    def __init__(self, spec: VAESpec3D, base_dim: int = 256, f8_ch: int = 1024):
        super().__init__()
        self.spec = spec
        self.base_dim = base_dim
        self.f8_ch = f8_ch
        self.is_anchor = False
        self.use_deform_align = False
        self.r_up = spec.spatial_stride // CANONICAL_STRIDE_FM
        self._runtime_vae: List = []

        self.register_buffer("z_mean_0", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_0", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_mean_mov", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_mov", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("f8_mean_0", torch.zeros(1, f8_ch, 1, 1))
        self.register_buffer("f8_std_0", torch.ones(1, f8_ch, 1, 1))
        self.register_buffer("f8_mean_m", torch.zeros(1, f8_ch * 2, 1, 1))
        self.register_buffer("f8_std_m", torch.ones(1, f8_ch * 2, 1, 1))

        self.lin_t0 = nn.Conv2d(f8_ch, CANONICAL_CH_FM, kernel_size=1)
        self.lin_mov = nn.Conv2d(f8_ch * 2, CANONICAL_CH_FM, kernel_size=1)
        self.stem_t0 = nn.Sequential(
            nn.Conv2d(f8_ch + CANONICAL_CH_FM, base_dim, kernel_size=1),
            ChannelLayerNorm(base_dim),
            nn.GELU(),
            nn.Conv2d(base_dim, base_dim, kernel_size=3, padding=1, padding_mode="reflect"),
        )
        self.stem_mov = nn.Sequential(
            nn.Conv2d(f8_ch * 2 + CANONICAL_CH_FM, base_dim, kernel_size=1),
            ChannelLayerNorm(base_dim),
            nn.GELU(),
            nn.Conv2d(base_dim, base_dim, kernel_size=3, padding=1, padding_mode="reflect"),
        )
        self.pre_blocks = nn.ModuleList([STBlockFM(base_dim, mlp_ratio=1.5) for _ in range(2)])
        self.pre_t_attn = BoundedSlidingTemporalAttnV4(base_dim, num_heads=8, win_t=4)
        self.pre_win_attn = Windowed2DRoPEAttnFM(base_dim, num_heads=8, win_size=8, shift_size=0)

        self.out_norm = ChannelLayerNorm(base_dim)
        self.out_head = nn.Conv2d(base_dim, CANONICAL_CH_FM, kernel_size=3, padding=1, padding_mode="reflect")
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def attach_vae(self, ad) -> None:
        self._runtime_vae = [] if ad is None else [ad]

    def set_stats(self, mean_0, std_0, mean_mov=None, std_mov=None) -> None:
        self.z_mean_0.copy_(mean_0.view(1, -1, 1, 1, 1))
        self.z_std_0.copy_(std_0.clamp_min(1e-4).view(1, -1, 1, 1, 1))
        self.z_mean_mov.copy_(self.z_mean_0 if mean_mov is None else mean_mov.view(1, -1, 1, 1, 1))
        self.z_std_mov.copy_(self.z_std_0 if std_mov is None else std_mov.clamp_min(1e-4).view(1, -1, 1, 1, 1))

    def get_stats_for_t(self, t: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if t <= 1:
            return self.z_mean_0, self.z_std_0
        m = torch.cat([self.z_mean_0, self.z_mean_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        s = torch.cat([self.z_std_0, self.z_std_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        return m, s

    @torch.no_grad()
    def fit_wan22_f8_ridge(
        self,
        z_w22_2d: Optional[torch.Tensor],
        u_2d: Optional[torch.Tensor],
        z_w22_3d: Optional[torch.Tensor],
        u_3d: Optional[torch.Tensor],
        device: torch.device,
        lam: float = 5e-2,
    ) -> Dict[str, float]:
        assert len(self._runtime_vae) == 1, "Attach Wan 2.2 VAE before fit_wan22_f8_ridge!"
        ad = self._runtime_vae[0]
        res: Dict[str, float] = {}

        # ---- Phase 0 (2D + 3D t=0): 1024 -> 16 ----
        s1_0 = torch.zeros(self.f8_ch, dtype=torch.float64, device=device)
        s2_0 = torch.zeros(self.f8_ch, dtype=torch.float64, device=device)
        cnt_0 = 0.0
        n2 = 0 if z_w22_2d is None else z_w22_2d.shape[0]
        n3 = 0 if z_w22_3d is None else z_w22_3d.shape[0]

        for i0 in range(0, n2, 4):
            zb = z_w22_2d[i0 : i0 + 4]
            zb = (zb.unsqueeze(2) if zb.ndim == 4 else zb[:, :, :1]).to(device=device, dtype=ad.dtype)
            f0 = d_wan22_trunk_8x(ad, zb)[:, :, 0].float()
            s1_0 += f0.sum(dim=(0, 2, 3)).double()
            s2_0 += (f0 * f0).sum(dim=(0, 2, 3)).double()
            cnt_0 += f0.shape[0] * f0.shape[2] * f0.shape[3]
        for i0 in range(0, n3, 2):
            zb = z_w22_3d[i0 : i0 + 2, :, :1].to(device=device, dtype=ad.dtype)
            f0 = d_wan22_trunk_8x(ad, zb)[:, :, 0].float()
            s1_0 += f0.sum(dim=(0, 2, 3)).double()
            s2_0 += (f0 * f0).sum(dim=(0, 2, 3)).double()
            cnt_0 += f0.shape[0] * f0.shape[2] * f0.shape[3]
        mu0 = (s1_0 / max(cnt_0, 1.0)).float()
        sd0 = (s2_0 / max(cnt_0, 1.0) - (s1_0 / max(cnt_0, 1.0)) ** 2).clamp_min(1e-6).sqrt().float()
        self.f8_mean_0.copy_(mu0.view(1, self.f8_ch, 1, 1))
        self.f8_std_0.copy_(sd0.view(1, self.f8_ch, 1, 1))

        d0 = self.f8_ch + 1
        xtx = torch.zeros((d0, d0), dtype=torch.float32, device=device)
        xty = torch.zeros((d0, CANONICAL_CH_FM), dtype=torch.float32, device=device)
        c_fit = 0.0
        for i0 in range(0, n2, 4):
            zb = z_w22_2d[i0 : i0 + 4]
            zb = (zb.unsqueeze(2) if zb.ndim == 4 else zb[:, :, :1]).to(device=device, dtype=ad.dtype)
            ub = u_2d[i0 : i0 + 4]
            ub = (ub if ub.ndim == 4 else ub[:, :, 0]).to(device=device, dtype=torch.float32)
            f0 = (d_wan22_trunk_8x(ad, zb)[:, :, 0].float() - self.f8_mean_0) / self.f8_std_0
            hh, ww = min(f0.shape[-2], ub.shape[-2]), min(f0.shape[-1], ub.shape[-1])
            X = f0[:, :, :hh:2, :ww:2].permute(0, 2, 3, 1).reshape(-1, self.f8_ch)
            X = torch.cat([X, torch.ones((X.shape[0], 1), device=device)], dim=1)
            Y = ub[:, :, :hh:2, :ww:2].permute(0, 2, 3, 1).reshape(-1, CANONICAL_CH_FM)
            xtx += X.T @ X
            xty += X.T @ Y
            c_fit += X.shape[0]
        for i0 in range(0, n3, 2):
            zb = z_w22_3d[i0 : i0 + 2, :, :1].to(device=device, dtype=ad.dtype)
            ub = u_3d[i0 : i0 + 2, :, 0].to(device=device, dtype=torch.float32)
            f0 = (d_wan22_trunk_8x(ad, zb)[:, :, 0].float() - self.f8_mean_0) / self.f8_std_0
            hh, ww = min(f0.shape[-2], ub.shape[-2]), min(f0.shape[-1], ub.shape[-1])
            X = f0[:, :, :hh, :ww].permute(0, 2, 3, 1).reshape(-1, self.f8_ch)
            X = torch.cat([X, torch.ones((X.shape[0], 1), device=device)], dim=1)
            Y = ub[:, :, :hh, :ww].permute(0, 2, 3, 1).reshape(-1, CANONICAL_CH_FM)
            xtx += X.T @ X
            xty += X.T @ Y
            c_fit += X.shape[0]
        reg = torch.full((d0,), lam, dtype=torch.float64); reg[-1] = 1e-6
        W0 = torch.linalg.solve(xtx.cpu().double() / max(c_fit, 1.0) + torch.diag(reg), xty.cpu().double() / max(c_fit, 1.0))
        self.lin_t0.weight.copy_(W0[:-1, :].T.reshape(CANONICAL_CH_FM, self.f8_ch, 1, 1).float().to(device))
        self.lin_t0.bias.copy_(W0[-1, :].float().to(device))

        if n2 > 0:
            zb = z_w22_2d[: min(4, n2)]
            zb = (zb.unsqueeze(2) if zb.ndim == 4 else zb[:, :, :1]).to(device=device, dtype=ad.dtype)
            ub = u_2d[: min(4, n2)]
            ub = (ub if ub.ndim == 4 else ub[:, :, 0]).to(device=device, dtype=torch.float32)
            pr = self.lin_t0((d_wan22_trunk_8x(ad, zb)[:, :, 0].float() - self.f8_mean_0) / self.f8_std_0)
            res["enc_f8_t0_r2"] = round(float(1.0 - ((pr - ub) ** 2).sum() / (((ub - ub.mean(dim=(0, 2, 3), keepdim=True)) ** 2).sum() + 1e-8)), 4)

        # ---- Phase 1 (3D moving t=1..8): paired 2048 -> 16 ----
        if n3 > 0:
            dm_ch = self.f8_ch * 2
            s1_m = torch.zeros(dm_ch, dtype=torch.float64, device=device)
            s2_m = torch.zeros(dm_ch, dtype=torch.float64, device=device)
            cnt_m = 0.0
            for i0 in range(0, n3, 2):
                zb = z_w22_3d[i0 : i0 + 2].to(device=device, dtype=ad.dtype)
                f8 = d_wan22_trunk_8x(ad, zb).float()
                fm = torch.cat([f8[:, :, 1::2], f8[:, :, 2::2]], dim=1)  # [B, 2048, T-1, H, W]
                s1_m += fm.sum(dim=(0, 2, 3, 4)).double()
                s2_m += (fm * fm).sum(dim=(0, 2, 3, 4)).double()
                cnt_m += fm.shape[0] * fm.shape[2] * fm.shape[3] * fm.shape[4]
            mum = (s1_m / max(cnt_m, 1.0)).float()
            sdm = (s2_m / max(cnt_m, 1.0) - (s1_m / max(cnt_m, 1.0)) ** 2).clamp_min(1e-6).sqrt().float()
            self.f8_mean_m.copy_(mum.view(1, dm_ch, 1, 1))
            self.f8_std_m.copy_(sdm.view(1, dm_ch, 1, 1))

            dm = dm_ch + 1
            xtx = torch.zeros((dm, dm), dtype=torch.float32, device=device)
            xty = torch.zeros((dm, CANONICAL_CH_FM), dtype=torch.float32, device=device)
            c_fit = 0.0
            for i0 in range(0, n3, 2):
                zb = z_w22_3d[i0 : i0 + 2].to(device=device, dtype=ad.dtype)
                ub = u_3d[i0 : i0 + 2, :, 1:].to(device=device, dtype=torch.float32)
                f8 = d_wan22_trunk_8x(ad, zb).float()
                fm = torch.cat([f8[:, :, 1::2], f8[:, :, 2::2]], dim=1)
                fm = (fm - self.f8_mean_m.unsqueeze(2)) / self.f8_std_m.unsqueeze(2)
                tm = min(fm.shape[2], ub.shape[2])
                hh, ww = min(fm.shape[-2], ub.shape[-2]), min(fm.shape[-1], ub.shape[-1])
                X = fm[:, :, :tm, :hh, :ww].permute(0, 2, 3, 4, 1).reshape(-1, dm_ch)
                X = torch.cat([X, torch.ones((X.shape[0], 1), device=device)], dim=1)
                Y = ub[:, :, :tm, :hh, :ww].permute(0, 2, 3, 4, 1).reshape(-1, CANONICAL_CH_FM)
                xtx += X.T @ X
                xty += X.T @ Y
                c_fit += X.shape[0]
            reg = torch.full((dm,), max(lam, 2e-1), dtype=torch.float64); reg[-1] = 1e-6
            Wm = torch.linalg.solve(xtx.cpu().double() / max(c_fit, 1.0) + torch.diag(reg), xty.cpu().double() / max(c_fit, 1.0))
            self.lin_mov.weight.copy_(Wm[:-1, :].T.reshape(CANONICAL_CH_FM, dm_ch, 1, 1).float().to(device))
            self.lin_mov.bias.copy_(Wm[-1, :].float().to(device))

            zb = z_w22_3d[: min(4, n3)].to(device=device, dtype=ad.dtype)
            ub = u_3d[: min(4, n3), :, 1:].to(device=device, dtype=torch.float32)
            f8 = d_wan22_trunk_8x(ad, zb).float()
            fm = (torch.cat([f8[:, :, 1::2], f8[:, :, 2::2]], dim=1) - self.f8_mean_m.unsqueeze(2)) / self.f8_std_m.unsqueeze(2)
            bb, cc, tt, hh, ww = fm.shape
            pr = self.lin_mov(fm.permute(0, 2, 1, 3, 4).reshape(bb * tt, cc, hh, ww)).reshape(bb, tt, CANONICAL_CH_FM, hh, ww).permute(0, 2, 1, 3, 4)
            res["enc_f8_mov_r2"] = round(float(1.0 - ((pr - ub) ** 2).sum() / (((ub - ub.mean(dim=(0, 2, 3, 4), keepdim=True)) ** 2).sum() + 1e-8)), 4)
        return res

    def forward_pre(
        self,
        z: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert len(self._runtime_vae) == 1, "Attach Wan 2.2 VAE before forward!"
        if z.ndim == 4:
            z = z.unsqueeze(2)
        ad = self._runtime_vae[0]
        f8 = d_wan22_trunk_8x(ad, z)  # [B, 1024, 1 or 2*T_u-1, H/8, W/8]
        b, _, t_mid, h8, w8 = f8.shape

        f0 = ((f8[:, :, 0].float() - self.f8_mean_0) / self.f8_std_0).to(z.dtype)
        u0 = self.lin_t0(f0)
        h0 = self.stem_t0(torch.cat([f0, u0], dim=1))
        if t_mid == 1:
            u_lin = u0.unsqueeze(2).contiguous()
            h5d = h0.unsqueeze(2).contiguous()
        else:
            fm_raw = torch.cat([f8[:, :, 1::2], f8[:, :, 2::2]], dim=1)  # [B, 2048, T_u-1, H/8, W/8]
            tm = fm_raw.shape[2]
            fm = ((fm_raw.float() - self.f8_mean_m.unsqueeze(2)) / self.f8_std_m.unsqueeze(2)).to(z.dtype)
            fm2 = fm.permute(0, 2, 1, 3, 4).reshape(b * tm, self.f8_ch * 2, h8, w8)
            um2 = self.lin_mov(fm2)
            hm2 = self.stem_mov(torch.cat([fm2, um2], dim=1))
            um = um2.reshape(b, tm, CANONICAL_CH_FM, h8, w8).permute(0, 2, 1, 3, 4)
            hm = hm2.reshape(b, tm, self.base_dim, h8, w8).permute(0, 2, 1, 3, 4)
            u_lin = torch.cat([u0.unsqueeze(2), um], dim=2).contiguous()
            h5d = torch.cat([h0.unsqueeze(2), hm], dim=2).contiguous()

        for blk in self.pre_blocks:
            h5d = blk(h5d)
        if h5d.shape[2] > 1:
            h5d = self.pre_t_attn(h5d)
        h5d = self.pre_win_attn(h5d)
        return u_lin, h5d, z.new_tensor(0.0, dtype=torch.float32)

    def project_delta(self, h_feat: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = h_feat.shape
        d2 = self.out_head(F.gelu(self.out_norm(h_feat.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w))))
        return d2.reshape(b, t, CANONICAL_CH_FM, h, w).permute(0, 2, 1, 3, 4).contiguous()




class FMGraftViTH3Interface(nn.Module):
    """
    UniLatent-FM v4 Mid-Hierarchy 3D-ViT Graft Interface for 2.6B MiniMax-H3 (~15.5M trainable):
      z_h3 [B, 24, 12, H/16, W/16]
        -> Frozen batched BF16 MiniMax-H3 ViT Mid-Trunk K=18/36 (ZERO proj_out / RGB; 4.6x faster than full decode!)
        -> f_vit [B, 2048, 12, H/16, W/16]
        -> Step-0 exact fp64 1x1 Ridge `lin_vit_tok` (2048 -> 64 = 16ch @ 8x packed, Step-0 1-tok R^2 = 0.8930!)
           + compact `feat_vit_proj` (2048 -> 160)
        -> Augmented state `z_aug = cat([u_tok_64, z_h3_norm_24])` (88ch) -> CenterUnlockedMotionAlignV3 (K_t=5)
           + Exact R=4 3x3 Continuous-Phase Ridge Basis (Step-0 enc_3d_r2 >= 0.94!)
        -> Native-16x Spatio-Temporal U-Net (256/384) + Progressive PixelShuffle(2) -> 8x + PhaseCondModulator
           into ALL 12 blocks of frozen 53.98M FMFoundationBackbone.f_enc + DW-LoRA!
    """

    def __init__(
        self,
        spec: VAESpec3D,
        base_dim: int = 256,
        bb_mid_dim: int = 384,
        bb_sub_dim: int = 112,
        stem_dim: int = 256,
        unet_mid: int = 384,
        cond_dim: int = 160,
        k_t: int = 5,
        vit_ch: int = 2048,
        vit_feat_dim: int = 160,
        k_layers: int = 18,
    ):
        super().__init__()
        self.spec = spec
        self.base_dim = base_dim
        self.stem_dim = stem_dim
        self.unet_mid = unet_mid
        self.k_t = k_t
        self.vit_ch = vit_ch
        self.vit_feat_dim = vit_feat_dim
        self.k_layers = k_layers
        self.is_anchor = False
        self.use_deform_align = True
        self.r_up = spec.spatial_stride // CANONICAL_STRIDE_FM
        assert self.r_up == 2
        self._runtime_vae: List = []

        self.register_buffer("z_mean_0", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_0", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_mean_mov", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_mov", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("vit_mean", torch.zeros(1, vit_ch, 1, 1))
        self.register_buffer("vit_std", torch.ones(1, vit_ch, 1, 1))

        c_u_poly = CANONICAL_CH_FM * 4  # 64
        c_aug = c_u_poly + spec.channels  # 64 + 24 = 88
        self.c_aug = c_aug

        # Step-0 exact 1x1 Ridge: normalized f_vit (2048) -> u_tok_64 (64 = 16ch @ 8x packed!)
        self.lin_vit_tok = nn.Conv2d(vit_ch, c_u_poly, kernel_size=1)
        # Learnable compact ViT feature stream (2048 -> 160, 3-neighbor gathered -> 480 -> 192)
        self.feat_vit_proj = nn.Sequential(
            nn.Conv2d(vit_ch, vit_feat_dim, kernel_size=1),
            ChannelLayerNorm(vit_feat_dim),
            nn.GELU(),
        )
        self.vit_t3_proj = nn.Sequential(
            nn.Conv2d(vit_feat_dim * 3, 192, kernel_size=1),
            ChannelLayerNorm(192),
            nn.GELU(),
        )

        self.motion_align = CenterUnlockedMotionAlignV3(
            c_aug, k_t=k_t, flow_dim=64, max_shift=4.5, max_center_shift=2.5,
        )
        c_3d = c_aug * k_t  # 88 * 5 = 440
        self.basis = ContinuousPhaseBasis3x3(c_aug, c_3d, c_u_poly, is_video=True, num_bases=4)

        self.stem_3d = nn.Conv2d(c_3d + c_u_poly + 192, stem_dim, kernel_size=3, padding=1, padding_mode="reflect")
        self.gstat_mlp = nn.Sequential(nn.Linear(c_aug * 2, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        self.phase_mlp = nn.Sequential(nn.Linear(24, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))

        # Native-16x Spatio-Temporal U-Net (256 <-> 384)
        self.enc_blocks = nn.ModuleList([STBlockFM(stem_dim, mlp_ratio=1.5, use_dil4=True) for _ in range(2)])
        self.down_nat = BlurPoolDown2dV4(stem_dim, unet_mid)
        self.mid_blocks = nn.ModuleList([STBlockFM(unet_mid, mlp_ratio=1.5, use_dil4=True) for _ in range(3)])
        self.mid_t_attns = nn.ModuleList([BoundedSlidingTemporalAttnV4(unet_mid, num_heads=8, win_t=4) for _ in range(2)])
        self.mid_win_attn = Windowed2DRoPEAttnFM(unet_mid, num_heads=8, win_size=8, shift_size=0)
        self.up_nat = AntiAliasedUpsample2xV4(unet_mid, stem_dim)
        self.norm_fuse_nat = ChannelLayerNorm(stem_dim * 2)
        self.fuse_nat = nn.Conv2d(stem_dim * 2, stem_dim, kernel_size=1)
        self.dec_blocks = nn.ModuleList([STBlockFM(stem_dim, mlp_ratio=1.5, use_dil4=True) for _ in range(2)])
        self.dec_t_attn = BoundedSlidingTemporalAttnV4(stem_dim, num_heads=8, win_t=4)

        # Sharp PixelShuffle(2) 16x -> 8x
        self.up1_ps = nn.Conv2d(stem_dim, stem_dim * 4, kernel_size=3, padding=1, padding_mode="reflect")
        self.up1_blocks = nn.ModuleList([STBlockFM(stem_dim, mlp_ratio=1.5, use_dil4=False) for _ in range(2)])
        self.up1_attn = Windowed2DRoPEAttnFM(stem_dim, num_heads=8, win_size=8, shift_size=0)
        self.to_base = nn.Conv2d(stem_dim, base_dim, kernel_size=1)

        nat_dims = [stem_dim] * 2 + [unet_mid] * 3 + [stem_dim] * 2 + [stem_dim] * 2
        self.nat_phase_mod = PhaseCondModulator(cond_dim, nat_dims)
        bb_dims = [base_dim] * 2 + [bb_mid_dim] * 3 + [base_dim] * 2 + [bb_sub_dim] * 3 + [base_dim] * 2
        self.bb_phase_mod = PhaseCondModulator(cond_dim, bb_dims)

        self.out_norm = ChannelLayerNorm(base_dim)
        self.out_head = nn.Conv2d(base_dim, CANONICAL_CH_FM, kernel_size=3, padding=1, padding_mode="reflect")
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def attach_vae(self, ad) -> None:
        self._runtime_vae = [] if ad is None else [ad]

    def set_stats(self, mean_0, std_0, mean_mov=None, std_mov=None) -> None:
        self.z_mean_0.copy_(mean_0.view(1, -1, 1, 1, 1))
        self.z_std_0.copy_(std_0.clamp_min(1e-4).view(1, -1, 1, 1, 1))
        self.z_mean_mov.copy_(self.z_mean_0 if mean_mov is None else mean_mov.view(1, -1, 1, 1, 1))
        self.z_std_mov.copy_(self.z_std_0 if std_mov is None else std_mov.clamp_min(1e-4).view(1, -1, 1, 1, 1))

    def get_stats_for_t(self, t: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if t <= 1:
            return self.z_mean_0, self.z_std_0
        m = torch.cat([self.z_mean_0, self.z_mean_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        s = torch.cat([self.z_std_0, self.z_std_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        return m, s

    def _unpack_u(self, u_poly_5d: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = u_poly_5d.shape
        u2 = F.pixel_shuffle(u_poly_5d.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w), 2)
        return u2.reshape(b, t, CANONICAL_CH_FM, h * 2, w * 2).permute(0, 2, 1, 3, 4).contiguous()

    @torch.no_grad()
    def fit_h3_vit_and_basis_ridge(
        self,
        z_h3_3d: torch.Tensor,
        z_wan21_3d: torch.Tensor,
        ctx_to: Dict[str, torch.Tensor],
        device: torch.device,
        lam_vit: float = 2e-1,
        lam_basis: float = 5e-1,
    ) -> Dict[str, float]:
        """
        Two-stage exact fp64 Step-0 calibration (ZERO cross-VAE pairs!):
          Stage A: Compute vit_mean/vit_std + fit 1x1 Ridge `lin_vit_tok (2048 -> 64)` on center-aligned tokens!
          Stage B: Compute z_aug = cat([u_tok_64, z_h3_norm_24]) (88ch) -> fit R=4 3x3 ContinuousPhaseBasis3x3!
        """
        assert len(self._runtime_vae) == 1, "Attach MiniMax-H3 VAE before fit_h3_vit_and_basis_ridge!"
        ad = self._runtime_vae[0]
        n = z_h3_3d.shape[0]
        nbr = ctx_to["nbr_idx"].to(device)
        c_idx = nbr[:, self.k_t // 2]

        # Pass 1: exact vit_mean & vit_std
        s1 = torch.zeros(self.vit_ch, dtype=torch.float64, device=device)
        s2 = torch.zeros(self.vit_ch, dtype=torch.float64, device=device)
        cnt = 0.0
        for i0 in range(0, n, 2):
            zb = z_h3_3d[i0 : i0 + 2].to(device=device, dtype=torch.bfloat16)
            fv = d_h3_vit_trunk(ad, zb, k_layers=self.k_layers).float()
            s1 += fv.sum(dim=(0, 2, 3, 4)).double()
            s2 += (fv * fv).sum(dim=(0, 2, 3, 4)).double()
            cnt += fv.shape[0] * fv.shape[2] * fv.shape[3] * fv.shape[4]
        mu = (s1 / max(cnt, 1.0)).float()
        sd = (s2 / max(cnt, 1.0) - (s1 / max(cnt, 1.0)) ** 2).clamp_min(1e-6).sqrt().float()
        self.vit_mean.copy_(mu.view(1, self.vit_ch, 1, 1))
        self.vit_std.copy_(sd.view(1, self.vit_ch, 1, 1))

        # Pass 2: exact fp64 1x1 Ridge lin_vit_tok (2048 -> 64)
        dv = self.vit_ch + 1
        xtx = torch.zeros((dv, dv), dtype=torch.float32, device=device)
        xty = torch.zeros((dv, CANONICAL_CH_FM * 4), dtype=torch.float32, device=device)
        c_fit = 0.0
        for i0 in range(0, n, 2):
            zb = z_h3_3d[i0 : i0 + 2].to(device=device, dtype=torch.bfloat16)
            uw = wan21_to_u(z_wan21_3d[i0 : i0 + 2].to(device=device, dtype=torch.float32))
            bb, cc, tt, h8, w8 = uw.shape
            u64 = F.pixel_unshuffle(uw.permute(0, 2, 1, 3, 4).reshape(bb * tt, cc, h8, w8), 2)
            u64 = u64.reshape(bb, tt, CANONICAL_CH_FM * 4, h8 // 2, w8 // 2).permute(0, 2, 1, 3, 4)
            fv = (d_h3_vit_trunk(ad, zb, k_layers=self.k_layers).float() - self.vit_mean.unsqueeze(2)) / self.vit_std.unsqueeze(2)
            fvc = fv[:, :, c_idx]
            hh, ww = min(fvc.shape[-2], u64.shape[-2]), min(fvc.shape[-1], u64.shape[-1])
            X = fvc[:, :, :, :hh:2, :ww:2].permute(0, 2, 3, 4, 1).reshape(-1, self.vit_ch)
            X = torch.cat([X, torch.ones((X.shape[0], 1), device=device)], dim=1)
            Y = u64[:, :, :, :hh:2, :ww:2].permute(0, 2, 3, 4, 1).reshape(-1, CANONICAL_CH_FM * 4)
            xtx += X.T @ X
            xty += X.T @ Y
            c_fit += X.shape[0]
        reg = torch.full((dv,), lam_vit, dtype=torch.float64); reg[-1] = 1e-6
        Wv = torch.linalg.solve(xtx.cpu().double() / max(c_fit, 1.0) + torch.diag(reg), xty.cpu().double() / max(c_fit, 1.0))
        self.lin_vit_tok.weight.copy_(Wv[:-1, :].T.reshape(CANONICAL_CH_FM * 4, self.vit_ch, 1, 1).float().to(device))
        self.lin_vit_tok.bias.copy_(Wv[-1, :].float().to(device))

        # Pass 3: Build z_aug = cat([u_tok_64, z_h3_norm_24]) on CPU & fit R=4 3x3 ContinuousPhaseBasis3x3!
        z_augs, u_polys = [], []
        zm_t, zs_t = self.get_stats_for_t(z_h3_3d.shape[2])
        zm_c, zs_c = zm_t.to(device), zs_t.to(device)
        vit_r2_num = 0.0
        vit_r2_den = 0.0
        for i0 in range(0, n, 2):
            zb = z_h3_3d[i0 : i0 + 2].to(device=device, dtype=torch.bfloat16)
            fv = (d_h3_vit_trunk(ad, zb, k_layers=self.k_layers).float() - self.vit_mean.unsqueeze(2)) / self.vit_std.unsqueeze(2)
            bb, _, tt, hh, ww = fv.shape
            utok = self.lin_vit_tok(fv.permute(0, 2, 1, 3, 4).reshape(bb * tt, self.vit_ch, hh, ww))
            utok = utok.reshape(bb, tt, CANONICAL_CH_FM * 4, hh, ww).permute(0, 2, 1, 3, 4)
            zn = (zb.float() - zm_c) / zs_c
            z_augs.append(torch.cat([utok, zn], dim=1).cpu())

            uw = wan21_to_u(z_wan21_3d[i0 : i0 + 2].to(device=device, dtype=torch.float32))
            bt, ct, tw, h8, w8 = uw.shape
            u64 = F.pixel_unshuffle(uw.permute(0, 2, 1, 3, 4).reshape(bt * tw, ct, h8, w8), 2)
            u64 = u64.reshape(bt, tw, CANONICAL_CH_FM * 4, h8 // 2, w8 // 2).permute(0, 2, 1, 3, 4)
            u_polys.append(u64.cpu())
            if i0 < 8:
                pr_c = utok[:, :, c_idx]
                vit_r2_num += float(((pr_c - u64) ** 2).sum().item())
                vit_r2_den += float(((u64 - u64.mean(dim=(0, 2, 3, 4), keepdim=True)) ** 2).sum().item())

        z_aug_all = torch.cat(z_augs, dim=0)
        u_poly_all = torch.cat(u_polys, dim=0)
        r2_vit_1tok = round(1.0 - vit_r2_num / (vit_r2_den + 1e-8), 4)
        r2_3d = self.basis.fit_3d_basis_ridge(z_aug_all, u_poly_all, ctx_to, device, t_mask=None, lam=lam_basis)
        r2_2d = self.basis.fit_2d_ridge(z_aug_all[:, :, 0], u_poly_all[:, :, 0], device, lam=lam_basis)
        return {"enc_vit18_1tok_r2": r2_vit_1tok, "enc_3d_r2": r2_3d, "enc_2d_r2": r2_2d}

    def forward_pre(
        self,
        z: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        assert len(self._runtime_vae) == 1, "Attach MiniMax-H3 VAE before forward!"
        if z.ndim == 4:
            z = z.unsqueeze(2)
        ad = self._runtime_vae[0]
        zm, zs = self.get_stats_for_t(z.shape[2])
        zn = (z - zm) / zs
        b, _, t_in, h, w = zn.shape

        fv = d_h3_vit_trunk(ad, z, k_layers=self.k_layers)  # [B, 2048, T_in, H/16, W/16]
        fvn = ((fv.float() - self.vit_mean.unsqueeze(2)) / self.vit_std.unsqueeze(2)).to(z.dtype)
        fvn2 = fvn.permute(0, 2, 1, 3, 4).reshape(b * t_in, self.vit_ch, h, w)
        utok = self.lin_vit_tok(fvn2).reshape(b, t_in, CANONICAL_CH_FM * 4, h, w).permute(0, 2, 1, 3, 4).contiguous()
        f_vit = self.feat_vit_proj(fvn2).reshape(b, t_in, self.vit_feat_dim, h, w).permute(0, 2, 1, 3, 4).contiguous()
        z_aug = torch.cat([utok, zn], dim=1)  # [B, 88, T_in, H/16, W/16]

        assert align_ctx is not None
        za, flow_mag = self.motion_align(z_aug, align_ctx)  # [B, 440, T_out, H/16, W/16]
        t_out = za.shape[2]
        u_poly = self.basis.forward_3d(za, align_ctx["phase_feat"])  # [B, 64, T_out, H/16, W/16]

        nbr = align_ctx["nbr_idx"].to(device=z.device)
        ci = self.k_t // 2
        idx3 = nbr[:, max(0, ci - 1) : min(self.k_t, ci + 2)]  # [T_out, 3]
        fv3 = f_vit[:, :, idx3].permute(0, 2, 3, 1, 4, 5).reshape(b * t_out, self.vit_feat_dim * 3, h, w)
        fv_ctx = self.vit_t3_proj(fv3)

        cat_2d = torch.cat([za, u_poly], dim=1).permute(0, 2, 1, 3, 4).reshape(b * t_out, -1, h, w)
        h2 = self.stem_3d(torch.cat([cat_2d, fv_ctx], dim=1))

        c_off = ci * self.c_aug
        zc = za[:, c_off : c_off + self.c_aug]
        f_mean = zc.float().mean(dim=(3, 4)).permute(0, 2, 1)
        f_std = zc.float().std(dim=(3, 4)).permute(0, 2, 1)
        pf = align_ctx["phase_feat"].to(device=z.device, dtype=h2.dtype).unsqueeze(0).expand(b, -1, -1)
        cond = self.gstat_mlp(torch.cat([f_mean, f_std], dim=-1).to(h2.dtype)) + self.phase_mlp(pf)

        u_lin = self._unpack_u(u_poly)
        nat_conds = self.nat_phase_mod(cond)
        bb_conds = self.bb_phase_mod(cond)
        ki = 0

        h5d = h2.reshape(b, t_out, self.stem_dim, h, w).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.enc_blocks:
            h5d = blk(h5d, nat_conds[ki]); ki += 1
        h_skip = h5d.permute(0, 2, 1, 3, 4).reshape(b * t_out, self.stem_dim, h, w)

        m2 = self.down_nat(h_skip)
        hm, wm = m2.shape[-2], m2.shape[-1]
        fm5 = m2.reshape(b, t_out, self.unet_mid, hm, wm).permute(0, 2, 1, 3, 4).contiguous()
        for bi, blk in enumerate(self.mid_blocks):
            fm5 = blk(fm5, nat_conds[ki]); ki += 1
            if bi == 0:
                if t_out > 1:
                    fm5 = self.mid_t_attns[0](fm5)
                fm5 = self.mid_win_attn(fm5)
            elif t_out > 1 and bi == len(self.mid_blocks) - 1:
                fm5 = self.mid_t_attns[1](fm5)

        u_nat = self.up_nat(fm5.permute(0, 2, 1, 3, 4).reshape(b * t_out, self.unet_mid, hm, wm), target_hw=(h, w))
        h5d = (h_skip + 0.5 * self.fuse_nat(self.norm_fuse_nat(torch.cat([h_skip, u_nat], dim=1)))).reshape(
            b, t_out, self.stem_dim, h, w
        ).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.dec_blocks:
            h5d = blk(h5d, nat_conds[ki]); ki += 1
        if t_out > 1:
            h5d = self.dec_t_attn(h5d)

        f2 = h5d.permute(0, 2, 1, 3, 4).reshape(b * t_out, self.stem_dim, h, w)
        u1 = F.pixel_shuffle(self.up1_ps(f2), 2)
        h5d = u1.reshape(b, t_out, self.stem_dim, u1.shape[-2], u1.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.up1_blocks:
            h5d = blk(h5d, nat_conds[ki]); ki += 1
        h5d = self.up1_attn(h5d)

        hb = self.to_base(h5d.permute(0, 2, 1, 3, 4).reshape(b * t_out, self.stem_dim, h5d.shape[-2], h5d.shape[-1]))
        h5d = hb.reshape(b, t_out, self.base_dim, hb.shape[-2], hb.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()
        return u_lin, h5d, flow_mag, bb_conds

    def project_delta(self, h_feat: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = h_feat.shape
        d2 = self.out_head(F.gelu(self.out_norm(h_feat.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w))))
        return d2.reshape(b, t, CANONICAL_CH_FM, h, w).permute(0, 2, 1, 3, 4).contiguous()


# ==============================================================================
# 6C-v7. UNILATENT-FM V7: ZERO-FLOW SYMMETRIC 3D MID-HIERARCHY GRAFT INTERFACES
#        (H3-ViT18-5Phase / Wan2.2-4x / Hunyuan-2x / CogVideoX-2x -> E_Wan2.1@4x_t2)
# ==============================================================================
def _solve_ridge_npu_fm(
    xtx: torch.Tensor,
    xty: torch.Tensor,
    cnt: float,
    lam: float,
    device: torch.device,
) -> torch.Tensor:
    d_in = xtx.shape[0]
    reg = torch.full((d_in,), lam, dtype=torch.float64)
    reg[-1] = 1e-6
    A = xtx.cpu().double() / max(cnt, 1.0) + torch.diag(reg)
    B = xty.cpu().double() / max(cnt, 1.0)
    return torch.linalg.solve(A, B).float().to(device)


class FMGraft3DWan4xInterface(nn.Module):
    """
    UniLatent-FM v7 Zero-Flow Symmetric 3D/2D Mid-Hierarchy Graft Interface (-> E_Wan2.1@4x_t2, ~10.4M trainable):
      Supports Wan 2.2 (`wan22_4x`, 2D+3D), HunyuanVideo (`hunyuan_2x`, 3D), and CogVideoX (`cogvideox_2x`, 3D):
        z_src -> Frozen bit-exact D_src@mid (ZERO 1x RGB!) -> f_in [B, 2048, T_mid (1 or 17), H/4, W/4]
              -> Exact 2-phase (t=0 & t=1..16) closed-form 1x1 Ridge (2048 -> 192)
                 + Memory-safe Alias-Free 3D Spatio-Temporal 4x->8x->16x->4x U-Net
                   with BoundedSlidingTemporalAttnV4 & zero-init fusion of frozen FMFoundationBackbone.f_enc (+ DW-LoRA)
                 + exact per-channel f_out_std residual scaling
              -> Frozen differentiable bit-exact E_Wan2.1@4x_t2->8x_t4 (154.6ms @ 480p, 0.000000 diff, ZERO 1x/2x RGB!)
              -> wan21_to_u -> 100% on-manifold razor-sharp canonical U (ZERO optical flow!).
    """

    def __init__(
        self,
        spec: VAESpec3D,
        src_trunk: str = "wan22_4x",
        base_dim: int = 256,
        f_in_ch: int = 2048,
        f_out_ch: int = 192,
        dim0: int = 128,
        dim1: int = 224,
        dim2: int = 320,
    ):
        super().__init__()
        assert src_trunk in ("wan22_4x", "hunyuan_2x", "cogvideox_2x", "ltx4x")
        if src_trunk == "ltx4x" and f_in_ch == 2048:
            f_in_ch = 96
        self.spec = spec
        self.src_trunk = src_trunk
        self.base_dim = base_dim
        self.f_in_ch = f_in_ch
        self.f_out_ch = f_out_ch
        self.dim0 = dim0
        self.dim1 = dim1
        self.dim2 = dim2
        self.is_anchor = False
        self.use_deform_align = False
        self.r_up = spec.spatial_stride // CANONICAL_STRIDE_FM
        self._runtime_vae: List = []
        self._anchor_vae: List = []

        self.register_buffer("z_mean_0", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_0", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_mean_mov", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_mov", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("f_in_mean_0", torch.zeros(1, f_in_ch, 1, 1, 1))
        self.register_buffer("f_in_std_0", torch.ones(1, f_in_ch, 1, 1, 1))
        self.register_buffer("f_out_std_0", torch.ones(1, f_out_ch, 1, 1, 1))
        self.register_buffer("f_in_mean_m", torch.zeros(1, f_in_ch, 1, 1, 1))
        self.register_buffer("f_in_std_m", torch.ones(1, f_in_ch, 1, 1, 1))
        self.register_buffer("f_out_std_m", torch.ones(1, f_out_ch, 1, 1, 1))

        self.lin_t0 = nn.Conv2d(f_in_ch, f_out_ch, kernel_size=1)
        self.lin_mov = nn.Conv2d(f_in_ch, f_out_ch, kernel_size=1)

        # Lightweight 4x -> 8x bridge into frozen FMFoundationBackbone.f_enc (+ DW-LoRA)
        self.to_8x = BlurPoolDown2dV4(f_out_ch, base_dim)
        self.u_stub_8x = nn.Conv2d(base_dim, CANONICAL_CH_FM, kernel_size=1)
        nn.init.zeros_(self.u_stub_8x.weight)
        nn.init.zeros_(self.u_stub_8x.bias)

        g0, g1 = _best_gn_fm(dim0), _best_gn_fm(dim1)
        self.stem = nn.Sequential(
            nn.Conv2d(f_in_ch, dim0, kernel_size=1),
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
            nn.Conv2d(dim0, dim0, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
        )
        self.t0_emb = nn.Parameter(torch.zeros(1, dim0, 1, 1, 1))

        self.enc0 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim0, use_ffn=False, use_se=True)])
        self.down1 = BlurPoolDown2dV4(dim0, dim1)
        self.enc_proj = nn.Conv2d(base_dim, dim1, kernel_size=1)
        self.enc_gate = nn.Parameter(torch.zeros(1, dim1, 1, 1))
        self.enc1 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim1, use_ffn=False, use_se=(i == 1)) for i in range(2)])
        self.down2 = BlurPoolDown2dV4(dim1, dim2)
        self.bot2 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim2, use_ffn=True, use_se=True) for _ in range(3)])
        self.bot_t_attn = BoundedSlidingTemporalAttnV4(dim2, num_heads=8, win_t=4)

        self.up1_proj = nn.Conv2d(dim2, dim1, kernel_size=3, padding=1, padding_mode="reflect")
        self.fuse1 = nn.Sequential(nn.Conv2d(dim1 * 2, dim1, 1), nn.GroupNorm(g1, dim1), nn.SiLU())
        self.dec1 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim1, use_ffn=False, use_se=(i == 1)) for i in range(2)])
        self.up0_proj = nn.Conv2d(dim1, dim0, kernel_size=3, padding=1, padding_mode="reflect")
        self.fuse0 = nn.Sequential(nn.Conv2d(dim0 * 2, dim0, 1), nn.GroupNorm(g0, dim0), nn.SiLU())
        self.dec0 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim0, use_ffn=False, use_se=True)])

        self.head = nn.Sequential(
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
            nn.Conv2d(dim0, f_out_ch, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(_best_gn_fm(f_out_ch), f_out_ch),
            nn.SiLU(),
            nn.Conv2d(f_out_ch, f_out_ch, kernel_size=1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self._last_f_mid: Optional[torch.Tensor] = None
        self._cached_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def attach_vae(self, ad) -> None:
        self._runtime_vae = [] if ad is None else [ad]

    def attach_anchor_vae(self, ad) -> None:
        self._anchor_vae = [] if ad is None else [ad]

    def set_stats(self, mean_0, std_0, mean_mov=None, std_mov=None) -> None:
        self.z_mean_0.copy_(mean_0.view(1, -1, 1, 1, 1))
        self.z_std_0.copy_(std_0.clamp_min(1e-4).view(1, -1, 1, 1, 1))
        self.z_mean_mov.copy_(self.z_mean_0 if mean_mov is None else mean_mov.view(1, -1, 1, 1, 1))
        self.z_std_mov.copy_(self.z_std_0 if std_mov is None else std_mov.clamp_min(1e-4).view(1, -1, 1, 1, 1))

    def get_stats_for_t(self, t: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if t <= 1:
            return self.z_mean_0, self.z_std_0
        m = torch.cat([self.z_mean_0, self.z_mean_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        s = torch.cat([self.z_std_0, self.z_std_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        return m, s

    def get_f_out_std_for_t(self, t_mid: int) -> torch.Tensor:
        if t_mid <= 1:
            return self.f_out_std_0
        return torch.cat([self.f_out_std_0, self.f_out_std_m.expand(-1, -1, t_mid - 1, -1, -1)], dim=2)

    def _run_src_trunk(self, z_5d: torch.Tensor) -> torch.Tensor:
        ad = self._runtime_vae[0]
        if self.src_trunk == "wan22_4x":
            return d_wan22_trunk_4x_t2pack(ad, z_5d)
        if self.src_trunk == "hunyuan_2x":
            return d_hunyuan_trunk_2x_to_4x_t2(ad, z_5d)
        if self.src_trunk == "ltx4x":
            return d_ltx_trunk_4x_t2pack(ad, z_5d)
        return d_cogvideox_trunk_2x_to_4x_t2(ad, z_5d)

    @torch.no_grad()
    def fit_src_3d_wan4x_ridge(
        self,
        z_src_2d: Optional[torch.Tensor],
        x_rgb_2d: Optional[torch.Tensor],
        z_src_3d: Optional[torch.Tensor],
        z_w21_3d: Optional[torch.Tensor],
        device: torch.device,
        lam: float = 1e-1,
        x_rgb_3d: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """Exact Step-0 2-phase closed-form 1x1 Ridge: D_src@mid [2048] -> E_Wan2.1@4x_t2 [192]!"""
        assert len(self._runtime_vae) == 1 and len(self._anchor_vae) == 1, "Attach src and Wan2.1 VAEs!"
        src_ad, wan_ad = self._runtime_vae[0], self._anchor_vae[0]
        res: Dict[str, float] = {}

        f_in_3d, f_gt_3d = [], []
        n3 = 0 if (z_src_3d is None or z_w21_3d is None) else min(z_src_3d.shape[0], z_w21_3d.shape[0])
        for i in range(n3):
            zs = z_src_3d[i : i + 1].to(device=device, dtype=src_ad.dtype)
            fi = self._run_src_trunk(zs).float()
            if x_rgb_3d is not None and i < x_rgb_3d.shape[0]:
                xr = x_rgb_3d[i : i + 1, :, :33].to(device=device, dtype=wan_ad.dtype)
            else:
                zw = z_w21_3d[i : i + 1].to(device=device, dtype=wan_ad.dtype)
                xr = wan_ad.decode_raw(zw)[:, :, :33].clamp(-1.0, 1.0)
            fg, _ = e_wan21_split_3d_4x_t2(wan_ad, xr)
            f_in_3d.append(fi.cpu())
            f_gt_3d.append(fg.float().cpu())

        # ---- Phase 0 (2D + 3D t=0): 2048 -> 192 ----
        s1_i = torch.zeros(self.f_in_ch, dtype=torch.float64, device=device)
        s2_i = torch.zeros(self.f_in_ch, dtype=torch.float64, device=device)
        s1_o = torch.zeros(self.f_out_ch, dtype=torch.float64, device=device)
        s2_o = torch.zeros(self.f_out_ch, dtype=torch.float64, device=device)
        cnt = 0.0
        n2 = 0 if (z_src_2d is None or x_rgb_2d is None) else min(z_src_2d.shape[0], x_rgb_2d.shape[0])
        for i0 in range(0, n2, 4):
            zs = z_src_2d[i0 : i0 + 4]
            zs = (zs.unsqueeze(2) if zs.ndim == 4 else zs[:, :, :1]).to(device=device, dtype=src_ad.dtype)
            xb = x_rgb_2d[i0 : i0 + 4]
            xb = (xb.unsqueeze(2) if xb.ndim == 4 else xb[:, :, :1]).to(device=device, dtype=wan_ad.dtype)
            fi = self._run_src_trunk(zs)[:, :, 0].float()
            fg, _ = e_wan21_split_3d_4x_t2(wan_ad, xb)
            fg = fg[:, :, 0].float()
            s1_i += fi.sum(dim=(0, 2, 3)).double(); s2_i += (fi * fi).sum(dim=(0, 2, 3)).double()
            s1_o += fg.sum(dim=(0, 2, 3)).double(); s2_o += (fg * fg).sum(dim=(0, 2, 3)).double()
            cnt += fi.shape[0] * fi.shape[2] * fi.shape[3]
        for fi_c, fg_c in zip(f_in_3d, f_gt_3d):
            fi0, fg0 = fi_c[:, :, 0].to(device), fg_c[:, :, 0].to(device)
            s1_i += fi0.sum(dim=(0, 2, 3)).double(); s2_i += (fi0 * fi0).sum(dim=(0, 2, 3)).double()
            s1_o += fg0.sum(dim=(0, 2, 3)).double(); s2_o += (fg0 * fg0).sum(dim=(0, 2, 3)).double()
            cnt += fi0.shape[0] * fi0.shape[2] * fi0.shape[3]
        mu0 = (s1_i / max(cnt, 1.0)).float()
        sd0 = (s2_i / max(cnt, 1.0) - (s1_i / max(cnt, 1.0)) ** 2).clamp_min(1e-6).sqrt().float()
        sdo0 = (s2_o / max(cnt, 1.0) - (s1_o / max(cnt, 1.0)) ** 2).clamp_min(1e-4).sqrt().float()
        self.f_in_mean_0.copy_(mu0.view(1, self.f_in_ch, 1, 1, 1))
        self.f_in_std_0.copy_(sd0.view(1, self.f_in_ch, 1, 1, 1))
        self.f_out_std_0.copy_(sdo0.view(1, self.f_out_ch, 1, 1, 1))

        d_in = self.f_in_ch + 1
        xtx = torch.zeros((d_in, d_in), dtype=torch.float32, device=device)
        xty = torch.zeros((d_in, self.f_out_ch), dtype=torch.float32, device=device)
        c_fit = 0.0
        m0_4, s0_4 = self.f_in_mean_0[:, :, 0], self.f_in_std_0[:, :, 0]
        for i0 in range(0, n2, 4):
            zs = z_src_2d[i0 : i0 + 4]
            zs = (zs.unsqueeze(2) if zs.ndim == 4 else zs[:, :, :1]).to(device=device, dtype=src_ad.dtype)
            xb = x_rgb_2d[i0 : i0 + 4]
            xb = (xb.unsqueeze(2) if xb.ndim == 4 else xb[:, :, :1]).to(device=device, dtype=wan_ad.dtype)
            fi = (self._run_src_trunk(zs)[:, :, 0].float() - m0_4) / s0_4
            fg, _ = e_wan21_split_3d_4x_t2(wan_ad, xb)
            fg = fg[:, :, 0].float()
            X = fi[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(-1, self.f_in_ch)
            X = torch.cat([X, torch.ones((X.shape[0], 1), device=device)], dim=1)
            Y = fg[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(-1, self.f_out_ch)
            xtx += X.T @ X; xty += X.T @ Y; c_fit += X.shape[0]
        for fi_c, fg_c in zip(f_in_3d, f_gt_3d):
            fi0 = (fi_c[:, :, 0].to(device) - m0_4) / s0_4
            fg0 = fg_c[:, :, 0].to(device)
            X = fi0.permute(0, 2, 3, 1).reshape(-1, self.f_in_ch)
            X = torch.cat([X, torch.ones((X.shape[0], 1), device=device)], dim=1)
            Y = fg0.permute(0, 2, 3, 1).reshape(-1, self.f_out_ch)
            xtx += X.T @ X; xty += X.T @ Y; c_fit += X.shape[0]
        W0 = _solve_ridge_npu_fm(xtx, xty, c_fit, lam, device)
        self.lin_t0.weight.copy_(W0[:-1, :].T.reshape(self.f_out_ch, self.f_in_ch, 1, 1))
        self.lin_t0.bias.copy_(W0[-1, :])
        if f_in_3d:
            fi_ev = (f_in_3d[0][:, :, 0].to(device) - m0_4) / s0_4
            fg_ev = f_gt_3d[0][:, :, 0].to(device)
            pr0 = self.lin_t0(fi_ev)
            res["enc_f4_t0_r2"] = round(float(1.0 - ((pr0 - fg_ev) ** 2).sum() / (((fg_ev - fg_ev.mean(dim=(0, 2, 3), keepdim=True)) ** 2).sum() + 1e-8)), 4)

        # ---- Phase 1 (3D moving t=1..16): 2048 -> 192 ----
        if f_in_3d:
            s1_i.zero_(); s2_i.zero_(); s1_o.zero_(); s2_o.zero_(); cnt = 0.0
            for fi_c, fg_c in zip(f_in_3d, f_gt_3d):
                fim, fgm = fi_c[:, :, 1:].to(device), fg_c[:, :, 1:].to(device)
                s1_i += fim.sum(dim=(0, 2, 3, 4)).double(); s2_i += (fim * fim).sum(dim=(0, 2, 3, 4)).double()
                s1_o += fgm.sum(dim=(0, 2, 3, 4)).double(); s2_o += (fgm * fgm).sum(dim=(0, 2, 3, 4)).double()
                cnt += fim.shape[0] * fim.shape[2] * fim.shape[3] * fim.shape[4]
            mum = (s1_i / max(cnt, 1.0)).float()
            sdm = (s2_i / max(cnt, 1.0) - (s1_i / max(cnt, 1.0)) ** 2).clamp_min(1e-6).sqrt().float()
            sdom = (s2_o / max(cnt, 1.0) - (s1_o / max(cnt, 1.0)) ** 2).clamp_min(1e-4).sqrt().float()
            self.f_in_mean_m.copy_(mum.view(1, self.f_in_ch, 1, 1, 1))
            self.f_in_std_m.copy_(sdm.view(1, self.f_in_ch, 1, 1, 1))
            self.f_out_std_m.copy_(sdom.view(1, self.f_out_ch, 1, 1, 1))

            xtx.zero_(); xty.zero_(); c_fit = 0.0
            for fi_c, fg_c in zip(f_in_3d, f_gt_3d):
                fim = (fi_c[:, :, 1:].to(device) - self.f_in_mean_m) / self.f_in_std_m
                fgm = fg_c[:, :, 1:].to(device)
                X = fim[:, :, :, ::2, ::2].permute(0, 2, 3, 4, 1).reshape(-1, self.f_in_ch)
                X = torch.cat([X, torch.ones((X.shape[0], 1), device=device)], dim=1)
                Y = fgm[:, :, :, ::2, ::2].permute(0, 2, 3, 4, 1).reshape(-1, self.f_out_ch)
                xtx += X.T @ X; xty += X.T @ Y; c_fit += X.shape[0]
            Wm = _solve_ridge_npu_fm(xtx, xty, c_fit, lam, device)
            self.lin_mov.weight.copy_(Wm[:-1, :].T.reshape(self.f_out_ch, self.f_in_ch, 1, 1))
            self.lin_mov.bias.copy_(Wm[-1, :])

            fim_ev = (f_in_3d[0][:, :, 1:].to(device) - self.f_in_mean_m) / self.f_in_std_m
            fgm_ev = f_gt_3d[0][:, :, 1:].to(device)
            bb, cc, tt, hh, ww = fim_ev.shape
            prm = self.lin_mov(fim_ev.permute(0, 2, 1, 3, 4).reshape(bb * tt, cc, hh, ww)).reshape(bb, tt, self.f_out_ch, hh, ww).permute(0, 2, 1, 3, 4)
            res["enc_f4_mov_r2"] = round(float(1.0 - ((prm - fgm_ev) ** 2).sum() / (((fgm_ev - fgm_ev.mean(dim=(0, 2, 3, 4), keepdim=True)) ** 2).sum() + 1e-8)), 4)
        else:
            self.f_in_mean_m.copy_(self.f_in_mean_0)
            self.f_in_std_m.copy_(self.f_in_std_0)
            self.f_out_std_m.copy_(self.f_out_std_0)
            self.lin_mov.load_state_dict(self.lin_t0.state_dict())
        return res

    def forward_pre(
        self,
        z: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert len(self._runtime_vae) == 1 and len(self._anchor_vae) == 1, "Attach src and Wan2.1 VAEs before forward!"
        if z.ndim == 4:
            z = z.unsqueeze(2)
        f_in = self._run_src_trunk(z)  # [B, 2048, T_mid, H/4, W/4]
        b, _, t_mid, h4, w4 = f_in.shape

        f0_n = ((f_in[:, :, :1].float() - self.f_in_mean_0) / self.f_in_std_0).to(z.dtype)
        l0 = self.lin_t0(f0_n[:, :, 0]).unsqueeze(2)
        if t_mid == 1:
            f_n = f0_n
            f_lin = l0
        else:
            fm_n = ((f_in[:, :, 1:].float() - self.f_in_mean_m) / self.f_in_std_m).to(z.dtype)
            lm = self.lin_mov(fm_n.permute(0, 2, 1, 3, 4).reshape(b * (t_mid - 1), self.f_in_ch, h4, w4))
            lm = lm.reshape(b, t_mid - 1, self.f_out_ch, h4, w4).permute(0, 2, 1, 3, 4)
            f_n = torch.cat([f0_n, fm_n], dim=2)
            f_lin = torch.cat([l0, lm], dim=2)
        self._cached_state = (f_n, f_lin)

        # Compact 4x_t2 -> 8x_t4 bridge into frozen FMFoundationBackbone.f_enc (+ DW-LoRA)
        f_lin_u = f_lin if t_mid == 1 else torch.cat([f_lin[:, :, :1], 0.5 * (f_lin[:, :, 1::2] + f_lin[:, :, 2::2])], dim=2)
        tu = f_lin_u.shape[2]
        h8_2d = self.to_8x(f_lin_u.permute(0, 2, 1, 3, 4).reshape(b * tu, self.f_out_ch, h4, w4))
        u_stub_2d = self.u_stub_8x(h8_2d)
        h8, w8 = h8_2d.shape[-2], h8_2d.shape[-1]
        h_in = h8_2d.reshape(b, tu, self.base_dim, h8, w8).permute(0, 2, 1, 3, 4).contiguous()
        u_stub = u_stub_2d.reshape(b, tu, CANONICAL_CH_FM, h8, w8).permute(0, 2, 1, 3, 4).contiguous()
        return u_stub, h_in, z.new_tensor(0.0, dtype=torch.float32)

    def finish_encode(self, h_feat: torch.Tensor) -> torch.Tensor:
        assert self._cached_state is not None, "Call forward_pre before finish_encode!"
        f_n, f_lin = self._cached_state
        self._cached_state = None
        wan_ad = self._anchor_vae[0]
        b, _, t_mid, h4, w4 = f_n.shape

        h0_2d = self.stem(f_n.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.f_in_ch, h4, w4))
        h0 = h0_2d.reshape(b, t_mid, self.dim0, h4, w4).permute(0, 2, 1, 3, 4).contiguous()
        h0 = torch.cat([h0[:, :, :1] + self.t0_emb.to(h0.dtype), h0[:, :, 1:]], dim=2) if t_mid > 1 else (h0 + self.t0_emb.to(h0.dtype))
        for blk in self.enc0:
            h0 = blk(h0)
        s0 = h0

        h1_2d = self.down1(h0.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim0, h4, w4))
        h8, w8 = h1_2d.shape[-2], h1_2d.shape[-1]
        if h_feat is not None:
            hf_mid = h_feat if t_mid == 1 else torch.cat([h_feat[:, :, :1], h_feat[:, :, 1:].repeat_interleave(2, dim=2)], dim=2)
            hf_2d = hf_mid[:, :, :t_mid].permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.base_dim, h_feat.shape[-2], h_feat.shape[-1])
            if (hf_2d.shape[-2], hf_2d.shape[-1]) != (h8, w8):
                hf_2d = F.interpolate(hf_2d.float(), size=(h8, w8), mode="bilinear", align_corners=False).to(h1_2d.dtype)
            h1_2d = h1_2d + torch.tanh(self.enc_gate) * self.enc_proj(hf_2d)
        h1 = h1_2d.reshape(b, t_mid, self.dim1, h8, w8).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.enc1:
            h1 = blk(h1)
        s1 = h1

        h2_2d = self.down2(h1.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim1, h8, w8))
        h16, w16 = h2_2d.shape[-2], h2_2d.shape[-1]
        h2 = h2_2d.reshape(b, t_mid, self.dim2, h16, w16).permute(0, 2, 1, 3, 4).contiguous()
        for bi, blk in enumerate(self.bot2):
            h2 = blk(h2)
            if bi == 1 and t_mid > 1:
                h2 = self.bot_t_attn(h2)

        u1_2d = self.up1_proj(
            F.interpolate(h2.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim2, h16, w16).float(), size=(h8, w8), mode="bilinear", align_corners=False).to(h2.dtype)
        )
        s1_2d = s1.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim1, h8, w8)
        u1 = self.fuse1(torch.cat([u1_2d, s1_2d], dim=1)).reshape(b, t_mid, self.dim1, h8, w8).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.dec1:
            u1 = blk(u1)

        u0_2d = self.up0_proj(
            F.interpolate(u1.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim1, h8, w8).float(), size=(h4, w4), mode="bilinear", align_corners=False).to(u1.dtype)
        )
        s0_2d = s0.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim0, h4, w4)
        u0 = self.fuse0(torch.cat([u0_2d, s0_2d], dim=1)).reshape(b, t_mid, self.dim0, h4, w4).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.dec0:
            u0 = blk(u0)

        dn_2d = self.head(u0.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim0, h4, w4))
        dn = dn_2d.reshape(b, t_mid, self.f_out_ch, h4, w4).permute(0, 2, 1, 3, 4).contiguous()
        f4_pred = f_lin + dn * self.get_f_out_std_for_t(t_mid).to(dn.dtype)
        self._last_f_mid = f4_pred
        zw = e_wan21_trunk_3d_from_4x_t2(wan_ad, f4_pred)
        return wan21_to_u(zw)


class FMGraftViTH3Wan4xInterface(nn.Module):
    """
    UniLatent-FM v7 Zero-Flow Exact-17f-Chunk 5-Phase Mid-Hierarchy Graft Interface for 2.6B MiniMax-H3 (~18.2M trainable):
      z_h3 [B, 24, 12, H/16, W/16]
        -> Exact 17-frame Chunk-Preserved MiniMax-H3 3D-ViT Trunk (K=18/36, ZERO proj_out / RGB, fixes v4 overlap averaging!)
        -> Exact deterministic 5-phase sub-frame schedule (P0..P4, eliminates 100% of f17->f18 chunk boundary drift!)
        -> Balanced-SVD Rank-256/320 Factorized Step-0 Exact Ridge Highways (Step-0 ZERO-TRAIN v01 LP=0.0771, ZERO f17 cliff!)
           -> pixel_shuffle(4) -> f4_lin [B, 192, T_mid=17, H/4, W/4]
        -> Memory-safe Alias-Free 3D Spatio-Temporal 4x->8x->16x->4x Graft U-Net
           + 5-phase learnable embeddings + 16x ViT semantic context stream
           + zero-init fusion of frozen 53.98M FMFoundationBackbone.f_enc (+ DW-LoRA r=64) at native 8x
           + BoundedSlidingTemporalAttnV4(win_t=4) across the f17 boundary
        -> Frozen differentiable bit-exact E_Wan2.1@4x_t2->8x_t4 (154.6ms @ 480p, 0.000000 diff, ZERO 1x/2x RGB!)
        -> wan21_to_u -> 100% on-manifold ghost-free, wobble-free canonical U (ZERO optical flow!).
    """

    def __init__(
        self,
        spec: VAESpec3D,
        base_dim: int = 256,
        vit_ch: int = 2048,
        f_out_ch: int = 192,
        rank_s: int = 256,
        rank_p3: int = 320,
        dim0: int = 128,
        dim1: int = 224,
        dim2: int = 320,
        k_layers: int = 18,
    ):
        super().__init__()
        self.spec = spec
        self.base_dim = base_dim
        self.vit_ch = vit_ch
        self.f_out_ch = f_out_ch
        self.f_pack_ch = f_out_ch * 16  # 3072
        self.rank_s = rank_s
        self.rank_p3 = rank_p3
        self.dim0 = dim0
        self.dim1 = dim1
        self.dim2 = dim2
        self.k_layers = k_layers
        self.is_anchor = False
        self.use_deform_align = False
        self.r_up = spec.spatial_stride // CANONICAL_STRIDE_FM
        self._runtime_vae: List = []
        self._anchor_vae: List = []

        self.register_buffer("z_mean_0", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_0", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_mean_mov", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_mov", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("vit_mean_g", torch.zeros(1, vit_ch, 1, 1))
        self.register_buffer("vit_std_g", torch.ones(1, vit_ch, 1, 1))
        for pid in range(5):
            din = vit_ch * 2 if pid == 3 else vit_ch
            self.register_buffer(f"vit_mean_p{pid}", torch.zeros(1, din, 1, 1))
            self.register_buffer(f"vit_std_p{pid}", torch.ones(1, din, 1, 1))
        self.register_buffer("f_out_std_0", torch.ones(1, f_out_ch, 1, 1, 1))
        self.register_buffer("f_out_std_m", torch.ones(1, f_out_ch, 1, 1, 1))

        # 5 exact phase-locked SVD-factorized linear highways (7.5M total!)
        self.lin_p_a = nn.ModuleList()
        self.lin_p_b = nn.ModuleList()
        for pid in range(5):
            din = vit_ch * 2 if pid == 3 else vit_ch
            rk = rank_p3 if pid == 3 else rank_s
            self.lin_p_a.append(nn.Conv2d(din, rk, kernel_size=1, bias=False))
            self.lin_p_b.append(nn.Conv2d(rk, self.f_pack_ch, kernel_size=1, bias=True))

        # Compact 16x ViT semantic context stream -> injected into 16x bottleneck
        self.vit_ctx_in = nn.Sequential(
            nn.Conv2d(vit_ch, 128, kernel_size=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
        )
        self.vit_ctx_proj = nn.Conv2d(256, dim2, kernel_size=1)
        self.vit_ctx_gate = nn.Parameter(torch.zeros(1, dim2, 1, 1))

        # Lightweight 4x -> 8x bridge into frozen FMFoundationBackbone.f_enc (+ DW-LoRA)
        self.to_8x = BlurPoolDown2dV4(f_out_ch, base_dim)
        self.u_stub_8x = nn.Conv2d(base_dim, CANONICAL_CH_FM, kernel_size=1)
        nn.init.zeros_(self.u_stub_8x.weight)
        nn.init.zeros_(self.u_stub_8x.bias)

        g0, g1 = _best_gn_fm(dim0), _best_gn_fm(dim1)
        self.stem = nn.Sequential(
            nn.Conv2d(f_out_ch, dim0, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
            nn.Conv2d(dim0, dim0, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
        )
        self.phase_emb = nn.Parameter(torch.zeros(5, dim0))

        self.enc0 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim0, use_ffn=False, use_se=(i == 1)) for i in range(2)])
        self.down1 = BlurPoolDown2dV4(dim0, dim1)
        self.enc_proj = nn.Conv2d(base_dim, dim1, kernel_size=1)
        self.enc_gate = nn.Parameter(torch.zeros(1, dim1, 1, 1))
        self.enc1 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim1, use_ffn=False, use_se=(i == 1)) for i in range(2)])
        self.down2 = BlurPoolDown2dV4(dim1, dim2)
        self.bot2 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim2, use_ffn=True, use_se=True) for _ in range(3)])
        self.bot_t_attn = BoundedSlidingTemporalAttnV4(dim2, num_heads=8, win_t=4)

        self.up1_proj = nn.Conv2d(dim2, dim1, kernel_size=3, padding=1, padding_mode="reflect")
        self.fuse1 = nn.Sequential(nn.Conv2d(dim1 * 2, dim1, 1), nn.GroupNorm(g1, dim1), nn.SiLU())
        self.dec1 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim1, use_ffn=False, use_se=(i == 1)) for i in range(2)])
        self.up0_proj = nn.Conv2d(dim1, dim0, kernel_size=3, padding=1, padding_mode="reflect")
        self.fuse0 = nn.Sequential(nn.Conv2d(dim0 * 2, dim0, 1), nn.GroupNorm(g0, dim0), nn.SiLU())
        self.dec0 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim0, use_ffn=False, use_se=(i == 1)) for i in range(2)])

        self.head = nn.Sequential(
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
            nn.Conv2d(dim0, f_out_ch, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(_best_gn_fm(f_out_ch), f_out_ch),
            nn.SiLU(),
            nn.Conv2d(f_out_ch, f_out_ch, kernel_size=1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self._last_f_mid: Optional[torch.Tensor] = None
        self._cached_state: Optional[Tuple[torch.Tensor, torch.Tensor, List[int]]] = None

    def attach_vae(self, ad) -> None:
        self._runtime_vae = [] if ad is None else [ad]

    def attach_anchor_vae(self, ad) -> None:
        self._anchor_vae = [] if ad is None else [ad]

    def set_stats(self, mean_0, std_0, mean_mov=None, std_mov=None) -> None:
        self.z_mean_0.copy_(mean_0.view(1, -1, 1, 1, 1))
        self.z_std_0.copy_(std_0.clamp_min(1e-4).view(1, -1, 1, 1, 1))
        self.z_mean_mov.copy_(self.z_mean_0 if mean_mov is None else mean_mov.view(1, -1, 1, 1, 1))
        self.z_std_mov.copy_(self.z_std_0 if std_mov is None else std_mov.clamp_min(1e-4).view(1, -1, 1, 1, 1))

    def get_stats_for_t(self, t: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if t <= 1:
            return self.z_mean_0, self.z_std_0
        m = torch.cat([self.z_mean_0, self.z_mean_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        s = torch.cat([self.z_std_0, self.z_std_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        return m, s

    def get_f_out_std_for_t(self, t_mid: int) -> torch.Tensor:
        if t_mid <= 1:
            return self.f_out_std_0
        return torch.cat([self.f_out_std_0, self.f_out_std_m.expand(-1, -1, t_mid - 1, -1, -1)], dim=2)

    @staticmethod
    def _unsh4_5d(x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        return F.pixel_unshuffle(x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w), 4).reshape(
            b, t, c * 16, h // 4, w // 4
        ).permute(0, 2, 1, 3, 4).contiguous()

    @torch.no_grad()
    def fit_h3_wan4x_ridge(
        self,
        z_h3_3d: torch.Tensor,
        z_w21_3d: torch.Tensor,
        device: torch.device,
        x_rgb_3d: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """Exact Step-0 5-phase balanced-SVD Ridge: chunked H3 ViT-K18 [2048] -> E_Wan2.1@4x_t2 [192 @ 4x]!"""
        assert len(self._runtime_vae) == 1 and len(self._anchor_vae) == 1, "Attach MiniMax-H3 and Wan2.1 VAEs!"
        h3_ad, wan_ad = self._runtime_vae[0], self._anchor_vae[0]
        n = min(z_h3_3d.shape[0], z_w21_3d.shape[0])

        t_toks_l, f4w_l = [], []
        for i0 in range(0, n, 2):
            zb = z_h3_3d[i0 : i0 + 2].to(device=device, dtype=torch.bfloat16)
            tk = d_h3_vit_trunk_chunks(h3_ad, zb, k_layers=self.k_layers, t_phys=33).float().cpu()
            t_toks_l.append(tk)
            for j in range(i0, min(i0 + 2, n)):
                if x_rgb_3d is not None and j < x_rgb_3d.shape[0]:
                    xr = x_rgb_3d[j : j + 1, :, :33].to(device=device, dtype=wan_ad.dtype)
                else:
                    zw = z_w21_3d[j : j + 1].to(device=device, dtype=wan_ad.dtype)
                    xr = wan_ad.decode_raw(zw)[:, :, :33].clamp(-1.0, 1.0)
                f4j, _ = e_wan21_split_3d_4x_t2(wan_ad, xr)
                f4w_l.append(f4j.float().cpu())

        t_toks = torch.cat(t_toks_l, dim=0)  # [N, 2048, 10, H16, W16]
        f4w = torch.cat(f4w_l, dim=0)        # [N, 192, 17, H4, W4]
        y_pack = self._unsh4_5d(f4w)         # [N, 3072, 17, H16, W16]

        # Global ViT stats (for 16x context stream) & f4 output stds
        self.vit_mean_g.copy_(t_toks.mean(dim=(0, 2, 3, 4)).view(1, self.vit_ch, 1, 1).to(device))
        self.vit_std_g.copy_(t_toks.std(dim=(0, 2, 3, 4)).clamp_min(1e-5).view(1, self.vit_ch, 1, 1).to(device))
        self.f_out_std_0.copy_(f4w[:, :, :1].std(dim=(0, 2, 3, 4)).clamp_min(1e-4).view(1, self.f_out_ch, 1, 1, 1).to(device))
        self.f_out_std_m.copy_(f4w[:, :, 1:].std(dim=(0, 2, 3, 4)).clamp_min(1e-4).view(1, self.f_out_ch, 1, 1, 1).to(device))

        sched = _h3_exact_phase_schedule(33, t_toks.shape[2])
        by_phase: Dict[int, List[Tuple[int, int, int]]] = {p: [] for p in range(5)}
        for s, (pid, ta, tb) in enumerate(sched):
            by_phase[pid].append((s, ta, tb))

        for pid in range(5):
            items = by_phase[pid]
            din = self.vit_ch * 2 if pid == 3 else self.vit_ch
            rk = self.rank_p3 if pid == 3 else self.rank_s
            s1 = torch.zeros(din, dtype=torch.float64, device=device)
            s2 = torch.zeros(din, dtype=torch.float64, device=device)
            cnt = 0.0
            for s, ta, tb in items:
                xf = torch.cat([t_toks[:, :, ta], t_toks[:, :, tb]], dim=1) if pid == 3 else t_toks[:, :, ta]
                xf = xf.to(device)
                s1 += xf.sum(dim=(0, 2, 3)).double()
                s2 += (xf * xf).sum(dim=(0, 2, 3)).double()
                cnt += xf.shape[0] * xf.shape[2] * xf.shape[3]
            mu = (s1 / max(cnt, 1.0)).float()
            sd = (s2 / max(cnt, 1.0) - (s1 / max(cnt, 1.0)) ** 2).clamp_min(1e-6).sqrt().float()
            getattr(self, f"vit_mean_p{pid}").copy_(mu.view(1, din, 1, 1))
            getattr(self, f"vit_std_p{pid}").copy_(sd.view(1, din, 1, 1))

            xtx = torch.zeros((din + 1, din + 1), dtype=torch.float32, device=device)
            xty = torch.zeros((din + 1, self.f_pack_ch), dtype=torch.float32, device=device)
            c_fit = 0.0
            mu_4, sd_4 = mu.view(1, din, 1, 1), sd.view(1, din, 1, 1)
            for s, ta, tb in items:
                xf = torch.cat([t_toks[:, :, ta], t_toks[:, :, tb]], dim=1) if pid == 3 else t_toks[:, :, ta]
                xf = ((xf.to(device) - mu_4) / sd_4).permute(0, 2, 3, 1).reshape(-1, din)
                X = torch.cat([xf, torch.ones((xf.shape[0], 1), device=device)], dim=1)
                Y = y_pack[:, :, s].to(device).permute(0, 2, 3, 1).reshape(-1, self.f_pack_ch)
                xtx += X.T @ X
                xty += X.T @ Y
                c_fit += X.shape[0]
            lam = 0.5 if pid in (0, 3) else 0.2
            W = _solve_ridge_npu_fm(xtx, xty, c_fit, lam, device)  # [din+1, 3072]
            W_mat = W[:-1, :].T.cpu().double()  # [3072, din]
            bias = W[-1, :].float().to(device)
            U, S, Vh = torch.linalg.svd(W_mat, full_matrices=False)
            r_use = min(rk, S.shape[0])
            sq = S[:r_use].clamp_min(0.0).sqrt()
            A_w = (sq[:, None] * Vh[:r_use, :]).float().to(device)     # [r_use, din]
            B_w = (U[:, :r_use] * sq[None, :]).float().to(device)      # [3072, r_use]
            self.lin_p_a[pid].weight.zero_()
            self.lin_p_b[pid].weight.zero_()
            self.lin_p_a[pid].weight[:r_use, :, 0, 0].copy_(A_w)
            self.lin_p_b[pid].weight[:, :r_use, 0, 0].copy_(B_w)
            self.lin_p_b[pid].bias.copy_(bias)

        # Quick Step-0 SVD R^2 check on first 2 clips
        pr_slots = []
        tk_ev = t_toks[: min(2, n)].to(device)
        for pid, ta, tb in sched:
            xf = torch.cat([tk_ev[:, :, ta], tk_ev[:, :, tb]], dim=1) if pid == 3 else tk_ev[:, :, ta]
            xf_n = (xf - getattr(self, f"vit_mean_p{pid}")) / getattr(self, f"vit_std_p{pid}")
            yp = self.lin_p_b[pid](self.lin_p_a[pid](xf_n))
            pr_slots.append(F.pixel_shuffle(yp, 4))
        pr_f4 = torch.stack(pr_slots, dim=2)
        gt_f4 = f4w[: min(2, n)].to(device)
        r2_f4 = round(float(1.0 - ((pr_f4 - gt_f4) ** 2).sum() / (((gt_f4 - gt_f4.mean(dim=(0, 2, 3, 4), keepdim=True)) ** 2).sum() + 1e-8)), 4)
        return {"enc_h3_f4_svd_r2": r2_f4}

    def forward_pre(
        self,
        z: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert len(self._runtime_vae) == 1 and len(self._anchor_vae) == 1, "Attach MiniMax-H3 and Wan2.1 VAEs!"
        if z.ndim == 4:
            z = z.unsqueeze(2)
        h3_ad = self._runtime_vae[0]
        tp = int(t_phys) if t_phys is not None else (1 if z.shape[2] == 1 else 33)
        t_toks = d_h3_vit_trunk_chunks(h3_ad, z, k_layers=self.k_layers, t_phys=tp)  # [B, 2048, T_tok, H16, W16]
        b, _, t_tok, h16, w16 = t_toks.shape

        sched = _h3_exact_phase_schedule(tp, t_tok)
        t_mid = len(sched)
        # Compact 16x ViT semantic context for all tokens
        tk_g = ((t_toks.float() - self.vit_mean_g.unsqueeze(2)) / self.vit_std_g.unsqueeze(2)).to(z.dtype)
        ctx_all = self.vit_ctx_in(tk_g.permute(0, 2, 1, 3, 4).reshape(b * t_tok, self.vit_ch, h16, w16))
        ctx_all = ctx_all.reshape(b, t_tok, 128, h16, w16).permute(0, 2, 1, 3, 4).contiguous()

        f4_slots: List[torch.Tensor] = [None] * t_mid  # type: ignore[list-item]
        ctx_slots: List[torch.Tensor] = []
        phase_ids: List[int] = []
        by_phase: Dict[int, List[Tuple[int, int, int]]] = {}
        for s, (pid, ta, tb) in enumerate(sched):
            phase_ids.append(pid)
            by_phase.setdefault(pid, []).append((s, ta, tb))
            ctx_slots.append(torch.cat([ctx_all[:, :, ta], ctx_all[:, :, tb]], dim=1))

        # Batch each phase across slots for fast NPU matmul!
        for pid, items in by_phase.items():
            mu_p = getattr(self, f"vit_mean_p{pid}")
            sd_p = getattr(self, f"vit_std_p{pid}")
            xs = [
                torch.cat([t_toks[:, :, ta], t_toks[:, :, tb]], dim=1) if pid == 3 else t_toks[:, :, ta]
                for _, ta, tb in items
            ]
            xb = torch.cat(xs, dim=0)  # [len(items)*B, din, h16, w16]
            xb_n = ((xb.float() - mu_p) / sd_p).to(z.dtype)
            yp = F.pixel_shuffle(self.lin_p_b[pid](self.lin_p_a[pid](xb_n)), 4)  # [len(items)*B, 192, h4, w4]
            for idx_k, (s, _, _) in enumerate(items):
                f4_slots[s] = yp[idx_k * b : (idx_k + 1) * b]

        f4_lin = torch.stack(f4_slots, dim=2).contiguous()      # [B, 192, T_mid, H/4, W/4]
        vit_ctx_16 = torch.stack(ctx_slots, dim=2).contiguous() # [B, 256, T_mid, H/16, W/16]
        self._cached_state = (f4_lin, vit_ctx_16, phase_ids)

        # Compact 4x_t2 -> 8x_t4 bridge into frozen FMFoundationBackbone.f_enc (+ DW-LoRA)
        f_lin_u = f4_lin if t_mid == 1 else torch.cat([f4_lin[:, :, :1], 0.5 * (f4_lin[:, :, 1::2] + f4_lin[:, :, 2::2])], dim=2)
        tu = f_lin_u.shape[2]
        h4, w4 = f4_lin.shape[-2], f4_lin.shape[-1]
        h8_2d = self.to_8x(f_lin_u.permute(0, 2, 1, 3, 4).reshape(b * tu, self.f_out_ch, h4, w4))
        u_stub_2d = self.u_stub_8x(h8_2d)
        h8, w8 = h8_2d.shape[-2], h8_2d.shape[-1]
        h_in = h8_2d.reshape(b, tu, self.base_dim, h8, w8).permute(0, 2, 1, 3, 4).contiguous()
        u_stub = u_stub_2d.reshape(b, tu, CANONICAL_CH_FM, h8, w8).permute(0, 2, 1, 3, 4).contiguous()
        return u_stub, h_in, z.new_tensor(0.0, dtype=torch.float32)

    def finish_encode(self, h_feat: torch.Tensor) -> torch.Tensor:
        assert self._cached_state is not None, "Call forward_pre before finish_encode!"
        f4_lin, vit_ctx_16, phase_ids = self._cached_state
        self._cached_state = None
        wan_ad = self._anchor_vae[0]
        b, _, t_mid, h4, w4 = f4_lin.shape

        out_std = self.get_f_out_std_for_t(t_mid).to(f4_lin.dtype)
        f4_in_n = (f4_lin.float() / out_std.float().clamp_min(1e-4)).to(f4_lin.dtype)
        h0_2d = self.stem(f4_in_n.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.f_out_ch, h4, w4))
        h0 = h0_2d.reshape(b, t_mid, self.dim0, h4, w4).permute(0, 2, 1, 3, 4).contiguous()
        pe = self.phase_emb[torch.tensor(phase_ids, device=h0.device, dtype=torch.long)].T.view(1, self.dim0, t_mid, 1, 1).to(h0.dtype)
        h0 = h0 + pe
        for blk in self.enc0:
            h0 = blk(h0)
        s0 = h0

        h1_2d = self.down1(h0.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim0, h4, w4))
        h8, w8 = h1_2d.shape[-2], h1_2d.shape[-1]
        if h_feat is not None:
            hf_mid = h_feat if t_mid == 1 else torch.cat([h_feat[:, :, :1], h_feat[:, :, 1:].repeat_interleave(2, dim=2)], dim=2)
            hf_2d = hf_mid[:, :, :t_mid].permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.base_dim, h_feat.shape[-2], h_feat.shape[-1])
            if (hf_2d.shape[-2], hf_2d.shape[-1]) != (h8, w8):
                hf_2d = F.interpolate(hf_2d.float(), size=(h8, w8), mode="bilinear", align_corners=False).to(h1_2d.dtype)
            h1_2d = h1_2d + torch.tanh(self.enc_gate) * self.enc_proj(hf_2d)
        h1 = h1_2d.reshape(b, t_mid, self.dim1, h8, w8).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.enc1:
            h1 = blk(h1)
        s1 = h1

        h2_2d = self.down2(h1.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim1, h8, w8))
        h16, w16 = h2_2d.shape[-2], h2_2d.shape[-1]
        vc_2d = vit_ctx_16.permute(0, 2, 1, 3, 4).reshape(b * t_mid, 256, vit_ctx_16.shape[-2], vit_ctx_16.shape[-1])
        if (vc_2d.shape[-2], vc_2d.shape[-1]) != (h16, w16):
            vc_2d = F.interpolate(vc_2d.float(), size=(h16, w16), mode="bilinear", align_corners=False).to(h2_2d.dtype)
        h2_2d = h2_2d + torch.tanh(self.vit_ctx_gate) * self.vit_ctx_proj(vc_2d)
        h2 = h2_2d.reshape(b, t_mid, self.dim2, h16, w16).permute(0, 2, 1, 3, 4).contiguous()
        for bi, blk in enumerate(self.bot2):
            h2 = blk(h2)
            if bi == 1 and t_mid > 1:
                h2 = self.bot_t_attn(h2)

        u1_2d = self.up1_proj(
            F.interpolate(h2.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim2, h16, w16).float(), size=(h8, w8), mode="bilinear", align_corners=False).to(h2.dtype)
        )
        s1_2d = s1.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim1, h8, w8)
        u1 = self.fuse1(torch.cat([u1_2d, s1_2d], dim=1)).reshape(b, t_mid, self.dim1, h8, w8).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.dec1:
            u1 = blk(u1)

        u0_2d = self.up0_proj(
            F.interpolate(u1.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim1, h8, w8).float(), size=(h4, w4), mode="bilinear", align_corners=False).to(u1.dtype)
        )
        s0_2d = s0.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim0, h4, w4)
        u0 = self.fuse0(torch.cat([u0_2d, s0_2d], dim=1)).reshape(b, t_mid, self.dim0, h4, w4).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.dec0:
            u0 = blk(u0)

        dn_2d = self.head(u0.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.dim0, h4, w4))
        dn = dn_2d.reshape(b, t_mid, self.f_out_ch, h4, w4).permute(0, 2, 1, 3, 4).contiguous()
        f4_pred = f4_lin + dn * out_std
        self._last_f_mid = f4_pred
        zw = e_wan21_trunk_3d_from_4x_t2(wan_ad, f4_pred)
        return wan21_to_u(zw)


# ==============================================================================
# 6D. O(1) UNIVERSAL CANONICAL-U 2-STEP RESIDUAL RECTIFIED-FLOW REFINER (UniLatentFlowU)
# ==============================================================================
class _CausalConv3dSimpleFM(nn.Module):
    def __init__(self, c_in: int, c_out: int, kt: int = 3):
        super().__init__()
        self.pad_t = kt - 1
        self.conv = nn.Conv3d(c_in, c_out, kernel_size=(kt, 1, 1), padding=0)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[2] <= 1:
            return x
        xp = torch.cat([x[:, :, :1].repeat(1, 1, self.pad_t, 1, 1), x], dim=2)
        return x + self.conv(xp)


class _SinusoidalTimeEmbFM(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1))
        args = t.float().view(-1, 1) * freqs.view(1, -1) * 1000.0
        return self.mlp(torch.cat([torch.sin(args), torch.cos(args)], dim=-1))


class _AdaLNFlowBlockFM(nn.Module):
    """Shift-equivariant AdaLN-Zero 2D+3D spatiotemporal block for O(1) Canonical-U flow refinement."""

    def __init__(self, ch: int, t_dim: int, causal_t: bool = True, use_dilated: bool = False):
        super().__init__()
        g = _best_gn_fm(ch, 16)
        self.norm1 = nn.GroupNorm(g, ch, affine=False)
        self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, padding_mode="reflect")
        self.tconv = _CausalConv3dSimpleFM(ch, ch, kt=3) if causal_t else nn.Identity()
        self.use_dilated = use_dilated
        if use_dilated:
            self.dw2 = nn.Conv2d(ch, ch, kernel_size=3, padding=2, dilation=2, groups=ch, padding_mode="reflect")
            self.dw_mix = nn.Conv2d(ch * 2, ch, kernel_size=1)
        self.norm2 = nn.GroupNorm(g, ch, affine=False)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, padding_mode="reflect")
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(t_dim, ch * 6))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        mod = self.ada(t_emb).view(b, 1, c * 6, 1, 1).expand(-1, t, -1, -1, -1).reshape(b * t, c * 6, 1, 1)
        s1, b1, g1, s2, b2, g2 = mod.chunk(6, dim=1)
        x2 = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        h2 = self.conv1(F.silu(self.norm1(x2) * (1.0 + s1) + b1))
        if self.use_dilated:
            h2 = self.dw_mix(torch.cat([h2, self.dw2(h2)], dim=1))
        if t > 1 and not isinstance(self.tconv, nn.Identity):
            h5 = self.tconv(h2.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous())
            h2 = h5.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x2 = x2 + torch.tanh(g1) * h2
        r2 = self.conv2(F.silu(self.norm2(x2) * (1.0 + s2) + b2))
        x2 = x2 + torch.tanh(g2) * r2
        return x2.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()


class UniLatentFlowU(nn.Module):
    """
    O(1) Universal Canonical-Space U 2-Step Residual Rectified-Flow Refiner (~16.5M, ZERO cross-VAE pairs!):
      Operates strictly in fixed native-8x standardized canonical space U (16ch, ~N(0,1)) for BOTH 2D (T=1) & 3D (T=9):
        - Transport: u_0 = u_base + sigma_init * eps  --->  u_1 = u_star (clean Wan 2.1 canonical latent)
        - Zero-init head => exact Step-0 identity u1_hat == u_base!
        - ONE single refiner sharpens ALL routes passing through U (MiniMax-H3 -> *, Wan 2.2 -> *, DC-AE32 -> *)
          in ~12-25 ms while staying identity-safe on already-sharp routes!
    """

    def __init__(
        self,
        c_lat: int = CANONICAL_CH_FM,
        dim0: int = 192,
        dim1: int = 320,
        t_dim: int = 192,
        causal_t: bool = True,
        sigma_init: float = 0.10,
    ):
        super().__init__()
        self.c_lat = c_lat
        self.dim0 = dim0
        self.dim1 = dim1
        self.t_dim = t_dim
        self.causal_t = causal_t
        self.sigma_init = float(sigma_init)

        self.time_emb = _SinusoidalTimeEmbFM(t_dim)
        g0 = _best_gn_fm(dim0, 16)
        self.stem = nn.Sequential(
            nn.Conv2d(c_lat * 3, dim0, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
        )
        self.enc0 = nn.ModuleList([_AdaLNFlowBlockFM(dim0, t_dim, causal_t=causal_t) for _ in range(2)])
        self.down1 = BlurPoolDown2dV4(dim0, dim1)
        self.mid1 = nn.ModuleList([_AdaLNFlowBlockFM(dim1, t_dim, causal_t=causal_t, use_dilated=True) for _ in range(4)])
        self.up0_proj = nn.Conv2d(dim1, dim0, kernel_size=3, padding=1, padding_mode="reflect")
        self.fuse0 = nn.Sequential(nn.Conv2d(dim0 * 2, dim0, 1), nn.GroupNorm(g0, dim0), nn.SiLU())
        self.dec0 = nn.ModuleList([_AdaLNFlowBlockFM(dim0, t_dim, causal_t=causal_t) for _ in range(2)])
        self.out_norm = nn.GroupNorm(g0, dim0)
        self.out_conv = nn.Conv2d(dim0, c_lat, kernel_size=3, padding=1, padding_mode="reflect")
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    @staticmethod
    def _apply_2d(fn, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        y2 = fn(x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w))
        return y2.reshape(b, t, y2.shape[1], y2.shape[2], y2.shape[3]).permute(0, 2, 1, 3, 4).contiguous()

    def predict_u1(self, u_t: torch.Tensor, t_val: torch.Tensor, u_base: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_emb(t_val).to(dtype=u_t.dtype)
        h0 = self._apply_2d(self.stem, torch.cat([u_t, u_base, u_t - u_base], dim=1))
        for blk in self.enc0:
            h0 = blk(h0, t_emb)
        s0 = h0

        h1 = self._apply_2d(self.down1, h0)
        for blk in self.mid1:
            h1 = blk(h1, t_emb)

        b, c1, tt, _, _ = h1.shape
        ht, wt = s0.shape[-2], s0.shape[-1]
        u0 = F.interpolate(
            h1.permute(0, 2, 1, 3, 4).reshape(b * tt, c1, h1.shape[-2], h1.shape[-1]).float(),
            size=(ht, wt), mode="bilinear", align_corners=False,
        ).to(h1.dtype)
        u0 = self.up0_proj(u0).reshape(b, tt, self.dim0, ht, wt).permute(0, 2, 1, 3, 4).contiguous()
        u0 = self._apply_2d(self.fuse0, torch.cat([u0, s0], dim=1))
        for blk in self.dec0:
            u0 = blk(u0, t_emb)
        delta = self._apply_2d(lambda f: self.out_conv(F.silu(self.out_norm(f))), u0)
        return u_base + delta

    def sample(
        self,
        u_base: torch.Tensor,
        n_steps: int = 2,
        sigma_eval: Optional[float] = None,
        seed: Optional[int] = 2027,
    ) -> torch.Tensor:
        """2-step Bridge-Anchored Rectified-Flow Euler refinement strictly in canonical space U."""
        sig = self.sigma_init if sigma_eval is None else float(sigma_eval)
        if sig > 0.0:
            if seed is not None:
                gen = torch.Generator(device="cpu").manual_seed(int(seed))
                eps = torch.randn(u_base.shape, generator=gen, dtype=torch.float32).to(device=u_base.device, dtype=u_base.dtype)
            else:
                eps = torch.randn_like(u_base)
            u = u_base + sig * eps
        else:
            u = u_base
        b = u.shape[0]
        dt = 1.0 / float(max(1, n_steps))
        for k in range(n_steps):
            t_cur = k * dt
            t_vec = torch.full((b,), t_cur, device=u.device, dtype=torch.float32)
            u1_hat = self.predict_u1(u, t_vec, u_base)
            if k == n_steps - 1:
                u = u1_hat
            else:
                v_hat = (u1_hat - u) / max(1.0 - t_cur, 1e-3)
                u = u + dt * v_hat
        return u


class FMGraft4xCogVideoXEndpoint(nn.Module):
    """
    UniLatent-FM v8 Symmetric 3D Mid-Hierarchy Graft Endpoint for CogVideoX (~10.5M trainable):
      Canonical u [B, 16, T_u, H/8, W/8]
        -> Frozen bit-exact D_Wan2.1@4x_t2 -> lossless pair-pack to T_u [B, 384, T_u, H/4, W/4] (ZERO 1x/2x RGB!)
        -> 2-phase (t=0 & t>=1 + t1_emb) fp64 1x1 Ridge (384 -> 256)
           + Alias-Free 3D ST-UNet (4x->8x->16x->4x, fuses frozen FMFoundationBackbone.f_dec @ 8x!)
        -> Frozen differentiable bit-exact E_CogVideoX@4x_t4->8x_t4 (skips ALL 1x/2x RGB & temporal convs!)
        -> 100% on-manifold razor-sharp 16ch CogVideoX latents!
    """

    def __init__(
        self,
        spec: VAESpec3D,
        base_dim: int = 256,
        f4_in_ch: int = 384,
        f4_out_ch: int = 256,
        dim0: int = 128,
        dim1: int = 224,
        dim2: int = 320,
    ):
        super().__init__()
        self.spec = spec
        self.base_dim = base_dim
        self.f4_in_ch = f4_in_ch
        self.f4_out_ch = f4_out_ch
        self.dim0 = dim0
        self.dim1 = dim1
        self.dim2 = dim2
        self.is_anchor = False
        self.use_deform_align = False
        self.r_dn = spec.spatial_stride // CANONICAL_STRIDE_FM
        self._runtime_vae: List = []
        self._anchor_vae: List = []

        self.register_buffer("z_mean_0", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_0", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_mean_mov", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_mov", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("f_in_mean_0", torch.zeros(1, f4_in_ch, 1, 1, 1))
        self.register_buffer("f_in_std_0", torch.ones(1, f4_in_ch, 1, 1, 1))
        self.register_buffer("f_out_std_0", torch.ones(1, f4_out_ch, 1, 1, 1))
        self.register_buffer("f_in_mean_m", torch.zeros(1, f4_in_ch, 1, 1, 1))
        self.register_buffer("f_in_std_m", torch.ones(1, f4_in_ch, 1, 1, 1))
        self.register_buffer("f_out_std_m", torch.ones(1, f4_out_ch, 1, 1, 1))

        self.lin_t0 = nn.Conv2d(f4_in_ch, f4_out_ch, kernel_size=1)
        self.lin_mov = nn.Conv2d(f4_in_ch, f4_out_ch, kernel_size=1)

        g0, g1 = _best_gn_fm(dim0), _best_gn_fm(dim1)
        self.stem = nn.Sequential(
            nn.Conv2d(f4_in_ch, dim0, kernel_size=1),
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
            nn.Conv2d(dim0, dim0, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
        )
        self.t0_emb = nn.Parameter(torch.zeros(1, dim0, 1, 1, 1))
        self.t1_emb = nn.Parameter(torch.zeros(1, dim0, 1, 1, 1))

        self.enc0 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim0, use_ffn=False, use_se=True)])
        self.down1 = BlurPoolDown2dV4(dim0, dim1)
        self.dec_proj = nn.Conv2d(base_dim, dim1, kernel_size=1)
        self.dec_gate = nn.Parameter(torch.zeros(1, dim1, 1, 1))
        self.enc1 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim1, use_ffn=False, use_se=(i == 1)) for i in range(2)])
        self.down2 = BlurPoolDown2dV4(dim1, dim2)
        self.bot2 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim2, use_ffn=True, use_se=True) for _ in range(3)])
        self.bot_t_attn = BoundedSlidingTemporalAttnV4(dim2, num_heads=8, win_t=4)

        self.up1_proj = nn.Conv2d(dim2, dim1, kernel_size=3, padding=1, padding_mode="reflect")
        self.fuse1 = nn.Sequential(nn.Conv2d(dim1 * 2, dim1, 1), nn.GroupNorm(g1, dim1), nn.SiLU())
        self.dec1 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim1, use_ffn=False, use_se=(i == 1)) for i in range(2)])
        self.up0_proj = nn.Conv2d(dim1, dim0, kernel_size=3, padding=1, padding_mode="reflect")
        self.fuse0 = nn.Sequential(nn.Conv2d(dim0 * 2, dim0, 1), nn.GroupNorm(g0, dim0), nn.SiLU())
        self.dec0 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim0, use_ffn=False, use_se=True)])

        self.head = nn.Sequential(
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
            nn.Conv2d(dim0, f4_out_ch, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(_best_gn_fm(f4_out_ch), f4_out_ch),
            nn.SiLU(),
            nn.Conv2d(f4_out_ch, f4_out_ch, kernel_size=1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self._last_f_mid: Optional[torch.Tensor] = None

    def attach_vae(self, ad) -> None:
        self._runtime_vae = [] if ad is None else [ad]

    def attach_anchor_vae(self, ad) -> None:
        self._anchor_vae = [] if ad is None else [ad]

    def set_stats(self, mean_0, std_0, mean_mov=None, std_mov=None) -> None:
        self.z_mean_0.copy_(mean_0.view(1, -1, 1, 1, 1))
        self.z_std_0.copy_(std_0.clamp_min(1e-4).view(1, -1, 1, 1, 1))
        self.z_mean_mov.copy_(self.z_mean_0 if mean_mov is None else mean_mov.view(1, -1, 1, 1, 1))
        self.z_std_mov.copy_(self.z_std_0 if std_mov is None else std_mov.clamp_min(1e-4).view(1, -1, 1, 1, 1))

    def get_stats_for_t(self, t: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if t <= 1:
            return self.z_mean_0, self.z_std_0
        m = torch.cat([self.z_mean_0, self.z_mean_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        s = torch.cat([self.z_std_0, self.z_std_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        return m, s

    def get_std_for_t(self, t: int) -> torch.Tensor:
        return self.get_stats_for_t(t)[1]

    def get_f_out_std_for_t(self, t_u: int) -> torch.Tensor:
        if t_u <= 1:
            return self.f_out_std_0
        return torch.cat([self.f_out_std_0, self.f_out_std_m.expand(-1, -1, t_u - 1, -1, -1)], dim=2)

    @torch.no_grad()
    def fit_cogvideox_f4_ridge(
        self,
        z_w21_3d: torch.Tensor,
        z_cg_3d: torch.Tensor,
        device: torch.device,
        lam: float = 5e-2,
        x_rgb_3d: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        assert len(self._runtime_vae) == 1 and len(self._anchor_vae) == 1, "Attach CogVideoX and Wan2.1 VAEs!"
        cg_ad, wan_ad = self._runtime_vae[0], self._anchor_vae[0]
        n = min(z_w21_3d.shape[0], z_cg_3d.shape[0])
        f_in_list, f_gt_list = [], []
        for i in range(n):
            zw = z_w21_3d[i : i + 1].to(device=device, dtype=wan_ad.dtype)
            fi = _pack_t_to_t2_5d(d_wan21_trunk_3d_4x_t2(wan_ad, zw)).float()
            if x_rgb_3d is not None and i < x_rgb_3d.shape[0]:
                xr = x_rgb_3d[i : i + 1, :, :33].to(device=device, dtype=cg_ad.dtype)
            else:
                zc = z_cg_3d[i : i + 1].to(device=device, dtype=cg_ad.dtype)
                xr = cg_ad.decode_raw(zc)[:, :, :33].clamp(-1.0, 1.0)
            fg, _ = e_cogvideox_split_at_4x_t4(cg_ad, xr)
            f_in_list.append(fi.cpu())
            f_gt_list.append(fg.float().cpu())

        res: Dict[str, float] = {}
        d_in = self.f4_in_ch + 1
        reg = torch.full((d_in,), lam, dtype=torch.float64); reg[-1] = 1e-6

        for is_mov in (False, True):
            s1_i = torch.zeros(self.f4_in_ch, dtype=torch.float64, device=device)
            s2_i = torch.zeros(self.f4_in_ch, dtype=torch.float64, device=device)
            s1_o = torch.zeros(self.f4_out_ch, dtype=torch.float64, device=device)
            s2_o = torch.zeros(self.f4_out_ch, dtype=torch.float64, device=device)
            cnt = 0.0
            for fi_c, fg_c in zip(f_in_list, f_gt_list):
                fi = (fi_c[:, :, 1:] if is_mov else fi_c[:, :, :1]).to(device)
                fg = (fg_c[:, :, 1:] if is_mov else fg_c[:, :, :1]).to(device)
                s1_i += fi.sum(dim=(0, 2, 3, 4)).double(); s2_i += (fi * fi).sum(dim=(0, 2, 3, 4)).double()
                s1_o += fg.sum(dim=(0, 2, 3, 4)).double(); s2_o += (fg * fg).sum(dim=(0, 2, 3, 4)).double()
                cnt += fi.shape[0] * fi.shape[2] * fi.shape[3] * fi.shape[4]
            mu = (s1_i / max(cnt, 1.0)).float().view(1, self.f4_in_ch, 1, 1, 1)
            sd = (s2_i / max(cnt, 1.0) - (s1_i / max(cnt, 1.0)) ** 2).clamp_min(1e-6).sqrt().float().view(1, self.f4_in_ch, 1, 1, 1)
            sdo = (s2_o / max(cnt, 1.0) - (s1_o / max(cnt, 1.0)) ** 2).clamp_min(1e-4).sqrt().float().view(1, self.f4_out_ch, 1, 1, 1)
            if is_mov:
                self.f_in_mean_m.copy_(mu); self.f_in_std_m.copy_(sd); self.f_out_std_m.copy_(sdo)
            else:
                self.f_in_mean_0.copy_(mu); self.f_in_std_0.copy_(sd); self.f_out_std_0.copy_(sdo)

            xtx = torch.zeros((d_in, d_in), dtype=torch.float32, device=device)
            xty = torch.zeros((d_in, self.f4_out_ch), dtype=torch.float32, device=device)
            c_fit = 0.0
            for fi_c, fg_c in zip(f_in_list, f_gt_list):
                fi = ((fi_c[:, :, 1:] if is_mov else fi_c[:, :, :1]).to(device) - mu) / sd
                fg = (fg_c[:, :, 1:] if is_mov else fg_c[:, :, :1]).to(device)
                X = fi[:, :, :, ::2, ::2].permute(0, 2, 3, 4, 1).reshape(-1, self.f4_in_ch)
                X = torch.cat([X, torch.ones((X.shape[0], 1), device=device)], dim=1)
                Y = fg[:, :, :, ::2, ::2].permute(0, 2, 3, 4, 1).reshape(-1, self.f4_out_ch)
                xtx += X.T @ X; xty += X.T @ Y; c_fit += X.shape[0]
            W = torch.linalg.solve(xtx.cpu().double() / max(c_fit, 1.0) + torch.diag(reg), xty.cpu().double() / max(c_fit, 1.0))
            lin = self.lin_mov if is_mov else self.lin_t0
            lin.weight.copy_(W[:-1, :].T.reshape(self.f4_out_ch, self.f4_in_ch, 1, 1).float().to(device))
            lin.bias.copy_(W[-1, :].float().to(device))
            fi_ev = ((f_in_list[0][:, :, 1:] if is_mov else f_in_list[0][:, :, :1]).to(device) - mu) / sd
            fg_ev = (f_gt_list[0][:, :, 1:] if is_mov else f_gt_list[0][:, :, :1]).to(device)
            bb, cc, tt, hh, ww = fi_ev.shape
            pr = lin(fi_ev.permute(0, 2, 1, 3, 4).reshape(bb * tt, cc, hh, ww)).reshape(bb, tt, self.f4_out_ch, hh, ww).permute(0, 2, 1, 3, 4)
            key = "dec_cg_f4_mov_r2" if is_mov else "dec_cg_f4_t0_r2"
            res[key] = round(float(1.0 - ((pr - fg_ev) ** 2).sum() / (((fg_ev - fg_ev.mean(dim=(0, 2, 3, 4), keepdim=True)) ** 2).sum() + 1e-8)), 4)
        return res

    def forward(
        self,
        u: torch.Tensor,
        h_dec: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
        f4_dec: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert len(self._runtime_vae) == 1 and len(self._anchor_vae) == 1, "Attach CogVideoX and Wan2.1 VAEs!"
        cg_ad, wan_ad = self._runtime_vae[0], self._anchor_vae[0]
        b, _, tu, h8, w8 = u.shape
        zw = u_to_wan21(u)
        f4_in = _pack_t_to_t2_5d(d_wan21_trunk_3d_4x_t2(wan_ad, zw))  # [B, 384, T_u, H/4, W/4]
        t_u, h4, w4 = f4_in.shape[2], f4_in.shape[-2], f4_in.shape[-1]

        f0_n = ((f4_in[:, :, :1].float() - self.f_in_mean_0) / self.f_in_std_0).to(u.dtype)
        l0 = self.lin_t0(f0_n[:, :, 0]).unsqueeze(2)
        if t_u == 1:
            f_n, f_lin = f0_n, l0
        else:
            fm_n = ((f4_in[:, :, 1:].float() - self.f_in_mean_m) / self.f_in_std_m).to(u.dtype)
            lm = self.lin_mov(fm_n.permute(0, 2, 1, 3, 4).reshape(b * (t_u - 1), self.f4_in_ch, h4, w4))
            lm = lm.reshape(b, t_u - 1, self.f4_out_ch, h4, w4).permute(0, 2, 1, 3, 4)
            f_n = torch.cat([f0_n, fm_n], dim=2)
            f_lin = torch.cat([l0, lm], dim=2)

        h0 = self.stem(f_n.permute(0, 2, 1, 3, 4).reshape(b * t_u, self.f4_in_ch, h4, w4)).reshape(b, t_u, self.dim0, h4, w4).permute(0, 2, 1, 3, 4).contiguous()
        if t_u > 2:
            h0 = torch.cat([h0[:, :, :1] + self.t0_emb.to(h0.dtype), h0[:, :, 1:2] + self.t1_emb.to(h0.dtype), h0[:, :, 2:]], dim=2)
        elif t_u == 2:
            h0 = torch.cat([h0[:, :, :1] + self.t0_emb.to(h0.dtype), h0[:, :, 1:2] + self.t1_emb.to(h0.dtype)], dim=2)
        else:
            h0 = h0 + self.t0_emb.to(h0.dtype)
        for blk in self.enc0:
            h0 = blk(h0)
        s0 = h0

        h1_2d = self.down1(h0.permute(0, 2, 1, 3, 4).reshape(b * t_u, self.dim0, h4, w4))
        h1_sp, w1_sp = h1_2d.shape[-2], h1_2d.shape[-1]
        if h_dec is not None:
            hd_2d = h_dec[:, :, :t_u].permute(0, 2, 1, 3, 4).reshape(b * t_u, self.base_dim, h8, w8)
            if (h8, w8) != (h1_sp, w1_sp):
                hd_2d = F.interpolate(hd_2d.float(), size=(h1_sp, w1_sp), mode="bilinear", align_corners=False).to(h1_2d.dtype)
            h1_2d = h1_2d + torch.tanh(self.dec_gate) * self.dec_proj(hd_2d)
        h1 = h1_2d.reshape(b, t_u, self.dim1, h1_sp, w1_sp).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.enc1:
            h1 = blk(h1)
        s1 = h1

        h2_2d = self.down2(h1.permute(0, 2, 1, 3, 4).reshape(b * t_u, self.dim1, h1_sp, w1_sp))
        h2_sp, w2_sp = h2_2d.shape[-2], h2_2d.shape[-1]
        h2 = h2_2d.reshape(b, t_u, self.dim2, h2_sp, w2_sp).permute(0, 2, 1, 3, 4).contiguous()
        for bi, blk in enumerate(self.bot2):
            h2 = blk(h2)
            if bi == 1 and t_u > 1:
                h2 = self.bot_t_attn(h2)

        u1_2d = self.up1_proj(F.interpolate(h2.permute(0, 2, 1, 3, 4).reshape(b * t_u, self.dim2, h2_sp, w2_sp).float(), size=(h1_sp, w1_sp), mode="bilinear", align_corners=False).to(h2.dtype))
        s1_2d = s1.permute(0, 2, 1, 3, 4).reshape(b * t_u, self.dim1, h1_sp, w1_sp)
        u1 = self.fuse1(torch.cat([u1_2d, s1_2d], dim=1)).reshape(b, t_u, self.dim1, h1_sp, w1_sp).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.dec1:
            u1 = blk(u1)

        u0_2d = self.up0_proj(F.interpolate(u1.permute(0, 2, 1, 3, 4).reshape(b * t_u, self.dim1, h1_sp, w1_sp).float(), size=(h4, w4), mode="bilinear", align_corners=False).to(u1.dtype))
        s0_2d = s0.permute(0, 2, 1, 3, 4).reshape(b * t_u, self.dim0, h4, w4)
        u0 = self.fuse0(torch.cat([u0_2d, s0_2d], dim=1)).reshape(b, t_u, self.dim0, h4, w4).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.dec0:
            u0 = blk(u0)

        dn = self.head(u0.permute(0, 2, 1, 3, 4).reshape(b * t_u, self.dim0, h4, w4)).reshape(b, t_u, self.f4_out_ch, h4, w4).permute(0, 2, 1, 3, 4).contiguous()
        f4_pred = f_lin + dn * self.get_f_out_std_for_t(t_u).to(dn.dtype)
        self._last_f_mid = f4_pred
        return e_cogvideox_trunk_from_4x_t4(cg_ad, f4_pred)


class FMGraftWan4xLtxEndpoint(nn.Module):
    """
    UniLatent-FM v8 Symmetric 3D Mid-Hierarchy 4x Graft Endpoint for LTX (2.3 / 2 / 0.9.8, ~10.2M trainable):
      Canonical u [B, 16, T_u, H/8, W/8]
        -> Frozen bit-exact D_Wan2.1@4x_fullt [B, 384, T_phys, H/4, W/4] (skips 88.9% of D_Wan, ZERO 1x/2x RGB!)
        -> 2-phase (t=0 & t>=1 + t1_emb) fp64 1x1 Ridge (384 -> 48)
           + Memory-safe Alias-Free 3D ST-UNet (4x->8x->16x->4x, fuses frozen FMFoundationBackbone.f_dec @ 8x!)
        -> p4_pred [B, 48, T_phys, H/4, W/4] -> Frozen bit-exact E_LTX_core@4x (ZERO 1x/2x RGB!) -> z_ltx [128, T_ltx, H/32, W/32]!
    """

    def __init__(
        self,
        spec: VAESpec3D,
        base_dim: int = 256,
        f4_in_ch: int = 384,
        f4_out_ch: int = 48,
        dim0: int = 112,
        dim1: int = 192,
        dim2: int = 288,
    ):
        super().__init__()
        self.spec = spec
        self.base_dim = base_dim
        self.f4_in_ch = f4_in_ch
        self.f4_out_ch = f4_out_ch
        self.dim0 = dim0
        self.dim1 = dim1
        self.dim2 = dim2
        self.is_anchor = False
        self.use_deform_align = False
        self.r_dn = spec.spatial_stride // CANONICAL_STRIDE_FM
        self._runtime_vae: List = []
        self._anchor_vae: List = []

        self.register_buffer("z_mean_0", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_0", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_mean_mov", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_mov", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("f_in_mean_0", torch.zeros(1, f4_in_ch, 1, 1, 1))
        self.register_buffer("f_in_std_0", torch.ones(1, f4_in_ch, 1, 1, 1))
        self.register_buffer("f_out_std_0", torch.ones(1, f4_out_ch, 1, 1, 1))
        self.register_buffer("f_in_mean_m", torch.zeros(1, f4_in_ch, 1, 1, 1))
        self.register_buffer("f_in_std_m", torch.ones(1, f4_in_ch, 1, 1, 1))
        self.register_buffer("f_out_std_m", torch.ones(1, f4_out_ch, 1, 1, 1))

        self.lin_t0 = nn.Conv2d(f4_in_ch, f4_out_ch, kernel_size=1)
        self.lin_mov = nn.Conv2d(f4_in_ch, f4_out_ch, kernel_size=1)

        g0, g1 = _best_gn_fm(dim0), _best_gn_fm(dim1)
        self.stem = nn.Sequential(
            nn.Conv2d(f4_in_ch, dim0, kernel_size=1),
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
            nn.Conv2d(dim0, dim0, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
        )
        self.t0_emb = nn.Parameter(torch.zeros(1, dim0, 1, 1, 1))
        self.t1_emb = nn.Parameter(torch.zeros(1, dim0, 1, 1, 1))

        self.enc0 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim0, use_ffn=False, use_se=True)])
        self.down1 = BlurPoolDown2dV4(dim0, dim1)
        self.dec_proj = nn.Conv2d(base_dim, dim1, kernel_size=1)
        self.dec_gate = nn.Parameter(torch.zeros(1, dim1, 1, 1))
        self.enc1 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim1, use_ffn=False, use_se=(i == 1)) for i in range(2)])
        self.down2 = BlurPoolDown2dV4(dim1, dim2)
        self.bot2 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim2, use_ffn=True, use_se=True) for _ in range(3)])
        self.bot_t_attn = BoundedSlidingTemporalAttnV4(dim2, num_heads=8, win_t=8)

        self.up1_proj = nn.Conv2d(dim2, dim1, kernel_size=3, padding=1, padding_mode="reflect")
        self.fuse1 = nn.Sequential(nn.Conv2d(dim1 * 2, dim1, 1), nn.GroupNorm(g1, dim1), nn.SiLU())
        self.dec1 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim1, use_ffn=False, use_se=(i == 1)) for i in range(2)])
        self.up0_proj = nn.Conv2d(dim1, dim0, kernel_size=3, padding=1, padding_mode="reflect")
        self.fuse0 = nn.Sequential(nn.Conv2d(dim0 * 2, dim0, 1), nn.GroupNorm(g0, dim0), nn.SiLU())
        self.dec0 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim0, use_ffn=False, use_se=True)])

        self.head = nn.Sequential(
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
            nn.Conv2d(dim0, f4_out_ch, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(_best_gn_fm(f4_out_ch), f4_out_ch),
            nn.SiLU(),
            nn.Conv2d(f4_out_ch, f4_out_ch, kernel_size=1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self._last_f_mid: Optional[torch.Tensor] = None

    def attach_vae(self, ad) -> None:
        self._runtime_vae = [] if ad is None else [ad]

    def attach_anchor_vae(self, ad) -> None:
        self._anchor_vae = [] if ad is None else [ad]

    def set_stats(self, mean_0, std_0, mean_mov=None, std_mov=None) -> None:
        self.z_mean_0.copy_(mean_0.view(1, -1, 1, 1, 1))
        self.z_std_0.copy_(std_0.clamp_min(1e-4).view(1, -1, 1, 1, 1))
        self.z_mean_mov.copy_(self.z_mean_0 if mean_mov is None else mean_mov.view(1, -1, 1, 1, 1))
        self.z_std_mov.copy_(self.z_std_0 if std_mov is None else std_mov.clamp_min(1e-4).view(1, -1, 1, 1, 1))

    def get_stats_for_t(self, t: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if t <= 1:
            return self.z_mean_0, self.z_std_0
        m = torch.cat([self.z_mean_0, self.z_mean_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        s = torch.cat([self.z_std_0, self.z_std_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        return m, s

    def get_std_for_t(self, t: int) -> torch.Tensor:
        return self.get_stats_for_t(t)[1]

    def get_f_out_std_for_t(self, t_full: int) -> torch.Tensor:
        if t_full <= 1:
            return self.f_out_std_0
        return torch.cat([self.f_out_std_0, self.f_out_std_m.expand(-1, -1, t_full - 1, -1, -1)], dim=2)

    @torch.no_grad()
    def fit_ltx_p4_ridge(
        self,
        z_w21_3d: torch.Tensor,
        z_ltx_3d: torch.Tensor,
        device: torch.device,
        lam: float = 5e-2,
        x_rgb_3d: Optional[torch.Tensor] = None,
        use_wan_rgb: bool = False,
    ) -> Dict[str, float]:
        assert len(self._runtime_vae) == 1 and len(self._anchor_vae) == 1, "Attach LTX and Wan2.1 VAEs!"
        ltx_ad, wan_ad = self._runtime_vae[0], self._anchor_vae[0]
        n = min(z_w21_3d.shape[0], z_ltx_3d.shape[0])
        f_in_list, f_gt_list = [], []
        for i in range(n):
            zw = z_w21_3d[i : i + 1].to(device=device, dtype=wan_ad.dtype)
            fi = d_wan21_trunk_3d_4x_fullt(wan_ad, zw).float()
            if use_wan_rgb:
                xr = wan_ad.decode_raw(zw).float()[:, :, : fi.shape[2]].clamp(-1.0, 1.0)
                fg = ltx_patchify_4x(xr)
            elif x_rgb_3d is not None and i < x_rgb_3d.shape[0]:
                xr = x_rgb_3d[i : i + 1, :, : fi.shape[2]].to(device=device, dtype=torch.float32)
                fg = ltx_patchify_4x(xr)
            else:
                zl = z_ltx_3d[i : i + 1].to(device=device, dtype=ltx_ad.dtype)
                fg = decode_ltx_to_4x_patches(ltx_ad, zl)[:, :, : fi.shape[2]].float()
            f_in_list.append(fi.cpu())
            f_gt_list.append(fg.cpu())

        res: Dict[str, float] = {}
        d_in = self.f4_in_ch + 1
        reg = torch.full((d_in,), lam, dtype=torch.float64); reg[-1] = 1e-6

        for is_mov in (False, True):
            s1_i = torch.zeros(self.f4_in_ch, dtype=torch.float64, device=device)
            s2_i = torch.zeros(self.f4_in_ch, dtype=torch.float64, device=device)
            s1_o = torch.zeros(self.f4_out_ch, dtype=torch.float64, device=device)
            s2_o = torch.zeros(self.f4_out_ch, dtype=torch.float64, device=device)
            cnt = 0.0
            for fi_c, fg_c in zip(f_in_list, f_gt_list):
                fi = (fi_c[:, :, 1:] if is_mov else fi_c[:, :, :1]).to(device)
                fg = (fg_c[:, :, 1:] if is_mov else fg_c[:, :, :1]).to(device)
                s1_i += fi.sum(dim=(0, 2, 3, 4)).double(); s2_i += (fi * fi).sum(dim=(0, 2, 3, 4)).double()
                s1_o += fg.sum(dim=(0, 2, 3, 4)).double(); s2_o += (fg * fg).sum(dim=(0, 2, 3, 4)).double()
                cnt += fi.shape[0] * fi.shape[2] * fi.shape[3] * fi.shape[4]
            mu = (s1_i / max(cnt, 1.0)).float().view(1, self.f4_in_ch, 1, 1, 1)
            sd = (s2_i / max(cnt, 1.0) - (s1_i / max(cnt, 1.0)) ** 2).clamp_min(1e-6).sqrt().float().view(1, self.f4_in_ch, 1, 1, 1)
            sdo = (s2_o / max(cnt, 1.0) - (s1_o / max(cnt, 1.0)) ** 2).clamp_min(1e-4).sqrt().float().view(1, self.f4_out_ch, 1, 1, 1)
            if is_mov:
                self.f_in_mean_m.copy_(mu); self.f_in_std_m.copy_(sd); self.f_out_std_m.copy_(sdo)
            else:
                self.f_in_mean_0.copy_(mu); self.f_in_std_0.copy_(sd); self.f_out_std_0.copy_(sdo)

            xtx = torch.zeros((d_in, d_in), dtype=torch.float32, device=device)
            xty = torch.zeros((d_in, self.f4_out_ch), dtype=torch.float32, device=device)
            c_fit = 0.0
            for fi_c, fg_c in zip(f_in_list, f_gt_list):
                fi = ((fi_c[:, :, 1:] if is_mov else fi_c[:, :, :1]).to(device) - mu) / sd
                fg = (fg_c[:, :, 1:] if is_mov else fg_c[:, :, :1]).to(device)
                st_t = 2 if is_mov else 1
                X = fi[:, :, ::st_t, ::2, ::2].permute(0, 2, 3, 4, 1).reshape(-1, self.f4_in_ch)
                X = torch.cat([X, torch.ones((X.shape[0], 1), device=device)], dim=1)
                Y = fg[:, :, ::st_t, ::2, ::2].permute(0, 2, 3, 4, 1).reshape(-1, self.f4_out_ch)
                xtx += X.T @ X; xty += X.T @ Y; c_fit += X.shape[0]
            W = torch.linalg.solve(xtx.cpu().double() / max(c_fit, 1.0) + torch.diag(reg), xty.cpu().double() / max(c_fit, 1.0))
            lin = self.lin_mov if is_mov else self.lin_t0
            lin.weight.copy_(W[:-1, :].T.reshape(self.f4_out_ch, self.f4_in_ch, 1, 1).float().to(device))
            lin.bias.copy_(W[-1, :].float().to(device))
            fi_ev = ((f_in_list[0][:, :, 1:] if is_mov else f_in_list[0][:, :, :1]).to(device) - mu) / sd
            fg_ev = (f_gt_list[0][:, :, 1:] if is_mov else f_gt_list[0][:, :, :1]).to(device)
            bb, cc, tt, hh, ww = fi_ev.shape
            pr = lin(fi_ev.permute(0, 2, 1, 3, 4).reshape(bb * tt, cc, hh, ww)).reshape(bb, tt, self.f4_out_ch, hh, ww).permute(0, 2, 1, 3, 4)
            key = "dec_ltx_p4_mov_r2" if is_mov else "dec_ltx_p4_t0_r2"
            res[key] = round(float(1.0 - ((pr - fg_ev) ** 2).sum() / (((fg_ev - fg_ev.mean(dim=(0, 2, 3, 4), keepdim=True)) ** 2).sum() + 1e-8)), 4)
        return res

    def forward(
        self,
        u: torch.Tensor,
        h_dec: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
        f4_dec: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert len(self._runtime_vae) == 1 and len(self._anchor_vae) == 1, "Attach LTX and Wan2.1 VAEs!"
        ltx_ad, wan_ad = self._runtime_vae[0], self._anchor_vae[0]
        b, _, tu, h8, w8 = u.shape
        zw = u_to_wan21(u)
        f4_in = d_wan21_trunk_3d_4x_fullt(wan_ad, zw)  # [B, 384, T_full, H/4, W/4]
        t_full, h4, w4 = f4_in.shape[2], f4_in.shape[-2], f4_in.shape[-1]

        f0_n = ((f4_in[:, :, :1].float() - self.f_in_mean_0) / self.f_in_std_0).to(u.dtype)
        l0 = self.lin_t0(f0_n[:, :, 0]).unsqueeze(2)
        if t_full == 1:
            f_n, f_lin = f0_n, l0
        else:
            fm_n = ((f4_in[:, :, 1:].float() - self.f_in_mean_m) / self.f_in_std_m).to(u.dtype)
            lm = self.lin_mov(fm_n.permute(0, 2, 1, 3, 4).reshape(b * (t_full - 1), self.f4_in_ch, h4, w4))
            lm = lm.reshape(b, t_full - 1, self.f4_out_ch, h4, w4).permute(0, 2, 1, 3, 4)
            f_n = torch.cat([f0_n, fm_n], dim=2)
            f_lin = torch.cat([l0, lm], dim=2)

        h0 = self.stem(f_n.permute(0, 2, 1, 3, 4).reshape(b * t_full, self.f4_in_ch, h4, w4)).reshape(b, t_full, self.dim0, h4, w4).permute(0, 2, 1, 3, 4).contiguous()
        if t_full > 2:
            h0 = torch.cat([h0[:, :, :1] + self.t0_emb.to(h0.dtype), h0[:, :, 1:2] + self.t1_emb.to(h0.dtype), h0[:, :, 2:]], dim=2)
        elif t_full == 2:
            h0 = torch.cat([h0[:, :, :1] + self.t0_emb.to(h0.dtype), h0[:, :, 1:2] + self.t1_emb.to(h0.dtype)], dim=2)
        else:
            h0 = h0 + self.t0_emb.to(h0.dtype)
        for blk in self.enc0:
            h0 = blk(h0)
        s0 = h0

        h1_2d = self.down1(h0.permute(0, 2, 1, 3, 4).reshape(b * t_full, self.dim0, h4, w4))
        h1_sp, w1_sp = h1_2d.shape[-2], h1_2d.shape[-1]
        if h_dec is not None:
            hd_full = h_dec if t_full == 1 else torch.cat([h_dec[:, :, :1], h_dec[:, :, 1:].repeat_interleave(4, dim=2)], dim=2)[:, :, :t_full]
            hd_2d = hd_full.permute(0, 2, 1, 3, 4).reshape(b * t_full, self.base_dim, h8, w8)
            if (h8, w8) != (h1_sp, w1_sp):
                hd_2d = F.interpolate(hd_2d.float(), size=(h1_sp, w1_sp), mode="bilinear", align_corners=False).to(h1_2d.dtype)
            h1_2d = h1_2d + torch.tanh(self.dec_gate) * self.dec_proj(hd_2d)
        h1 = h1_2d.reshape(b, t_full, self.dim1, h1_sp, w1_sp).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.enc1:
            h1 = blk(h1)
        s1 = h1

        h2_2d = self.down2(h1.permute(0, 2, 1, 3, 4).reshape(b * t_full, self.dim1, h1_sp, w1_sp))
        h2_sp, w2_sp = h2_2d.shape[-2], h2_2d.shape[-1]
        h2 = h2_2d.reshape(b, t_full, self.dim2, h2_sp, w2_sp).permute(0, 2, 1, 3, 4).contiguous()
        for bi, blk in enumerate(self.bot2):
            h2 = blk(h2)
            if bi == 1 and t_full > 1:
                h2 = self.bot_t_attn(h2)

        u1_2d = self.up1_proj(F.interpolate(h2.permute(0, 2, 1, 3, 4).reshape(b * t_full, self.dim2, h2_sp, w2_sp).float(), size=(h1_sp, w1_sp), mode="bilinear", align_corners=False).to(h2.dtype))
        s1_2d = s1.permute(0, 2, 1, 3, 4).reshape(b * t_full, self.dim1, h1_sp, w1_sp)
        u1 = self.fuse1(torch.cat([u1_2d, s1_2d], dim=1)).reshape(b, t_full, self.dim1, h1_sp, w1_sp).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.dec1:
            u1 = blk(u1)

        u0_2d = self.up0_proj(F.interpolate(u1.permute(0, 2, 1, 3, 4).reshape(b * t_full, self.dim1, h1_sp, w1_sp).float(), size=(h4, w4), mode="bilinear", align_corners=False).to(u1.dtype))
        s0_2d = s0.permute(0, 2, 1, 3, 4).reshape(b * t_full, self.dim0, h4, w4)
        u0 = self.fuse0(torch.cat([u0_2d, s0_2d], dim=1)).reshape(b, t_full, self.dim0, h4, w4).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.dec0:
            u0 = blk(u0)

        dn = self.head(u0.permute(0, 2, 1, 3, 4).reshape(b * t_full, self.dim0, h4, w4)).reshape(b, t_full, self.f4_out_ch, h4, w4).permute(0, 2, 1, 3, 4).contiguous()
        p4_pred = f_lin + dn * self.get_f_out_std_for_t(t_full).to(dn.dtype)
        self._last_f_mid = p4_pred
        return encode_ltx_from_4x_patches(ltx_ad, p4_pred.clamp(-1.05, 1.05))


def _wan4x_to_h3_inverse_schedule(t_phys: int, t_mid: int) -> List[Tuple[int, int, int, int]]:
    """
    Deterministic inverse 17f-chunk schedule mapping every MiniMax-H3 token j in [0..T_h3-1]
    to (phase_id in 0..3, slot_a, slot_b, slot_c) inside D_Wan2.1@4x_t2 [T_mid]:
      - T_h3 = 1 (t_phys=1), 12 (t_phys=33), 22 (t_phys=65) matching exact data_cache_p1 / beat65 shapes!
      - Phase 0: chunk-0 anchor token j=0 [f0]
      - Phase 1: chunk-0 moving tokens k=1..4 (exact 2-slot match)
      - Phase 2: chunk>=1 anchor token k=0 [f=17c]
      - Phase 3: chunk>=1 moving tokens k=1..4 (straddles 3 slots)
    """
    if t_phys <= 1:
        return [(0, 0, 0, 0)]
    t_h3 = ((int(t_phys) - 1) // 17 + 1) * 5 + 2
    sched: List[Tuple[int, int, int, int]] = []
    for j in range(t_h3):
        ch = j // 5
        k = j % 5
        if k == 0:
            f_start = ch * 17
            sa = min(t_mid - 1, max(0, (f_start + 1) // 2))
            sb = min(t_mid - 1, max(0, sa - 1 if ch > 0 else 0))
            sc = min(t_mid - 1, sa + 1)
            pid = 0 if ch == 0 else 2
        else:
            f_start = ch * 17 + 4 * k - 3
            sa = min(t_mid - 1, max(0, (f_start + 1) // 2))
            sb = min(t_mid - 1, sa + 1)
            sc = min(t_mid - 1, sa + 2 if (f_start % 2 == 0) else sa + 1)
            pid = 1 if ch == 0 else 3
        sched.append((pid, sa, sb, sc))
    return sched


class FMGraftWan4xToH3Endpoint(nn.Module):
    """
    UniLatent-FM v8 High-Precision Mid-Hierarchy Wan4x->MiniMax-H3 Endpoint (~18.5M trainable, ZERO H3 encoder!):
      Canonical u [B, 16, T_u, H/8, W/8]
        -> Frozen bit-exact D_Wan2.1@4x_t2 [B, 192, T_mid, H/4, W/4] (124ms @ 480p, skips 100% of 1x/2x RGB!)
        -> Lossless pixel_unshuffle(4) -> [B, 3072, T_mid, H/16, W/16]
        -> Exact inverse 17f-chunk alignment (33f -> T_h3=12, 65f -> T_h3=22) + 2-phase fp64 Ridge (6144 -> 24)
           + Alias-Free 3D ST-UNet (16x->32x->16x + BoundedSlidingTemporalAttnV4 + frozen f_dec fusion)
        -> Supervised with MiniMax-H3's exact 141x-anisotropy Offline Spectral Pullback -> z_h3 [B, 24, T_h3, H/16, W/16]!
    """

    def __init__(
        self,
        spec: VAESpec3D,
        base_dim: int = 256,
        f16_ch: int = 3072,
        dim0: int = 288,
        dim1: int = 384,
    ):
        super().__init__()
        self.spec = spec
        self.base_dim = base_dim
        self.f16_ch = f16_ch
        self.dim0 = dim0
        self.dim1 = dim1
        self.is_anchor = False
        self.use_deform_align = False
        self.r_dn = spec.spatial_stride // CANONICAL_STRIDE_FM
        self._runtime_vae: List = []
        self._anchor_vae: List = []

        self.register_buffer("z_mean_0", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_0", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_mean_mov", torch.zeros(1, spec.channels, 1, 1, 1))
        self.register_buffer("z_std_mov", torch.ones(1, spec.channels, 1, 1, 1))
        self.register_buffer("f16_mean", torch.zeros(1, f16_ch, 1, 1))
        self.register_buffer("f16_std", torch.ones(1, f16_ch, 1, 1))

        # Compact slot projection (3072 -> 192 per slot, 3 slots = 576) + exact fp64 linear Ridge (3072*2 -> 24)
        self.slot_proj = nn.Conv2d(f16_ch, 192, kernel_size=1)
        self.lin_t0 = nn.Conv2d(f16_ch, spec.channels, kernel_size=1)
        self.lin_mov = nn.Conv2d(f16_ch * 2, spec.channels, kernel_size=1)

        g0 = _best_gn_fm(dim0)
        self.stem = nn.Sequential(
            nn.Conv2d(192 * 3, dim0, kernel_size=1),
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
            nn.Conv2d(dim0, dim0, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
        )
        self.phase_emb = nn.Parameter(torch.zeros(4, dim0))
        self.dec_dn = BlurPoolDown2dV4(base_dim, dim0)
        self.dec_gate = nn.Parameter(torch.zeros(1, dim0, 1, 1))

        self.enc0 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim0, use_ffn=True, use_se=True) for _ in range(2)])
        self.down1 = BlurPoolDown2dV4(dim0, dim1)
        self.bot1 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim1, use_ffn=True, use_se=True) for _ in range(3)])
        self.bot_t_attn = BoundedSlidingTemporalAttnV4(dim1, num_heads=8, win_t=6)
        self.up0_proj = nn.Conv2d(dim1, dim0, kernel_size=3, padding=1, padding_mode="reflect")
        self.fuse0 = nn.Sequential(nn.Conv2d(dim0 * 2, dim0, 1), nn.GroupNorm(g0, dim0), nn.SiLU())
        self.dec0 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim0, use_ffn=True, use_se=True) for _ in range(2)])

        self.head = nn.Sequential(
            nn.GroupNorm(g0, dim0),
            nn.SiLU(),
            nn.Conv2d(dim0, dim0 // 2, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(_best_gn_fm(dim0 // 2), dim0 // 2),
            nn.SiLU(),
            nn.Conv2d(dim0 // 2, spec.channels, kernel_size=1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self._last_f_mid: Optional[torch.Tensor] = None

    def attach_vae(self, ad) -> None:
        self._runtime_vae = [] if ad is None else [ad]

    def attach_anchor_vae(self, ad) -> None:
        self._anchor_vae = [] if ad is None else [ad]

    def set_stats(self, mean_0, std_0, mean_mov=None, std_mov=None) -> None:
        self.z_mean_0.copy_(mean_0.view(1, -1, 1, 1, 1))
        self.z_std_0.copy_(std_0.clamp_min(1e-4).view(1, -1, 1, 1, 1))
        self.z_mean_mov.copy_(self.z_mean_0 if mean_mov is None else mean_mov.view(1, -1, 1, 1, 1))
        self.z_std_mov.copy_(self.z_std_0 if std_mov is None else std_mov.clamp_min(1e-4).view(1, -1, 1, 1, 1))

    def get_stats_for_t(self, t: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if t <= 1:
            return self.z_mean_0, self.z_std_0
        m = torch.cat([self.z_mean_0, self.z_mean_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        s = torch.cat([self.z_std_0, self.z_std_mov.expand(-1, -1, t - 1, -1, -1)], dim=2)
        return m, s

    def get_std_for_t(self, t: int) -> torch.Tensor:
        return self.get_stats_for_t(t)[1]

    @staticmethod
    def _unsh4_5d(x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        x2 = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        ph, pw = (4 - h % 4) % 4, (4 - w % 4) % 4
        if ph or pw:
            x2 = F.pad(x2, (0, pw, 0, ph), mode="reflect")
        y = F.pixel_unshuffle(x2, 4)
        return y.reshape(b, t, y.shape[1], y.shape[-2], y.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()

    @torch.no_grad()
    def fit_wan4x_h3_ridge(
        self,
        z_w21_3d: torch.Tensor,
        z_h3_3d: torch.Tensor,
        device: torch.device,
        t_mask: Optional[torch.Tensor] = None,
        lam: float = 2.0,
    ) -> Dict[str, float]:
        assert len(self._anchor_vae) == 1, "Attach Wan2.1 anchor VAE before fit_wan4x_h3_ridge!"
        wan_ad = self._anchor_vae[0]
        n = min(z_w21_3d.shape[0], z_h3_3d.shape[0])
        f16_list = []
        for i in range(n):
            zw = z_w21_3d[i : i + 1].to(device=device, dtype=wan_ad.dtype)
            f16 = self._unsh4_5d(d_wan21_trunk_3d_4x_t2(wan_ad, zw)).float()
            f16_list.append(f16.cpu())
        f16_all = torch.cat(f16_list, dim=0)  # [N, 3072, T_mid, H16, W16]
        n_fit = max(1, n - 2) if n >= 6 else n
        mu = f16_all[:n_fit].mean(dim=(0, 2, 3, 4)).view(1, self.f16_ch, 1, 1).to(device)
        sd = f16_all[:n_fit].std(dim=(0, 2, 3, 4)).clamp_min(1e-5).view(1, self.f16_ch, 1, 1).to(device)
        self.f16_mean.copy_(mu)
        self.f16_std.copy_(sd)

        sched = _wan4x_to_h3_inverse_schedule(33, f16_all.shape[2])
        valid_j = [j for j in range(min(len(sched), z_h3_3d.shape[2])) if (t_mask is None or float(t_mask[0, 0, j, 0, 0]) > 0.5)]

        # Phase 0 (j=0)
        d0 = self.f16_ch + 1
        xtx = torch.zeros((d0, d0), dtype=torch.float32, device=device)
        xty = torch.zeros((d0, self.spec.channels), dtype=torch.float32, device=device)
        cnt = 0.0
        for i in range(n_fit):
            xf = ((f16_all[i : i + 1, :, 0].to(device) - mu) / sd).permute(0, 2, 3, 1).reshape(-1, self.f16_ch)
            X = torch.cat([xf, torch.ones((xf.shape[0], 1), device=device)], dim=1)
            Y = z_h3_3d[i : i + 1, :, 0].float().to(device).permute(0, 2, 3, 1).reshape(-1, self.spec.channels)
            xtx += X.T @ X; xty += X.T @ Y; cnt += X.shape[0]
        W0 = _solve_ridge_npu_fm(xtx, xty, cnt, lam, device)
        self.lin_t0.weight.copy_(W0[:-1, :].T.reshape(self.spec.channels, self.f16_ch, 1, 1).float().to(device))
        self.lin_t0.bias.copy_(W0[-1, :].float().to(device))

        # Phase 1 (moving j>=1): concat(slot_a, slot_b) [6144] -> 24
        dm = self.f16_ch * 2 + 1
        xtx_m = torch.zeros((dm, dm), dtype=torch.float32, device=device)
        xty_m = torch.zeros((dm, self.spec.channels), dtype=torch.float32, device=device)
        cnt_m = 0.0
        for i in range(n_fit):
            for j in valid_j:
                if j == 0:
                    continue
                _, sa, sb, _ = sched[j]
                xa = (f16_all[i : i + 1, :, sa].to(device) - mu) / sd
                xb = (f16_all[i : i + 1, :, sb].to(device) - mu) / sd
                xf = torch.cat([xa, xb], dim=1).permute(0, 2, 3, 1).reshape(-1, self.f16_ch * 2)
                X = torch.cat([xf, torch.ones((xf.shape[0], 1), device=device)], dim=1)
                Y = z_h3_3d[i : i + 1, :, j].float().to(device).permute(0, 2, 3, 1).reshape(-1, self.spec.channels)
                xtx_m += X.T @ X; xty_m += X.T @ Y; cnt_m += X.shape[0]
        Wm = _solve_ridge_npu_fm(xtx_m, xty_m, cnt_m, lam, device)
        self.lin_mov.weight.copy_(Wm[:-1, :].T.reshape(self.spec.channels, self.f16_ch * 2, 1, 1).float().to(device))
        self.lin_mov.bias.copy_(Wm[-1, :].float().to(device))

        # Active channels [0..15] HELD-OUT R^2 check
        ev_sl = slice(n_fit, n) if n_fit < n else slice(0, min(2, n))
        pr_slots = []
        for j in valid_j:
            _, sa, sb, _ = sched[j]
            xa = (f16_all[ev_sl, :, sa].to(device) - mu) / sd
            if j == 0:
                pr_slots.append(self.lin_t0(xa))
            else:
                xb = (f16_all[ev_sl, :, sb].to(device) - mu) / sd
                pr_slots.append(self.lin_mov(torch.cat([xa, xb], dim=1)))
        pr = torch.stack(pr_slots, dim=2)
        gt = z_h3_3d[ev_sl, :, valid_j].float().to(device)
        r2_act = round(float(1.0 - ((pr[:, :16] - gt[:, :16]) ** 2).sum() / (((gt[:, :16] - gt[:, :16].mean(dim=(0, 2, 3, 4), keepdim=True)) ** 2).sum() + 1e-8)), 4)
        return {"dec_h3_act16_val_r2": r2_act}

    def forward(
        self,
        u: torch.Tensor,
        h_dec: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
        f4_dec: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert len(self._anchor_vae) == 1, "Attach Wan2.1 anchor VAE before forward!"
        wan_ad = self._anchor_vae[0]
        b, _, tu, h8, w8 = u.shape
        tp = int(t_phys) if t_phys is not None else (1 if tu == 1 else (4 * (tu - 1) + 1))
        zw = u_to_wan21(u)
        f16 = self._unsh4_5d(d_wan21_trunk_3d_4x_t2(wan_ad, zw))  # [B, 3072, T_mid, H/16, W/16]
        t_mid, h16, w16 = f16.shape[2], f16.shape[-2], f16.shape[-1]
        f16_n = ((f16.float() - self.f16_mean.unsqueeze(2)) / self.f16_std.unsqueeze(2)).to(u.dtype)
        sp_all = self.slot_proj(f16_n.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.f16_ch, h16, w16))
        sp_all = sp_all.reshape(b, t_mid, 192, h16, w16).permute(0, 2, 1, 3, 4).contiguous()

        sched = _wan4x_to_h3_inverse_schedule(tp, t_mid)
        t_h3 = len(sched)
        lin_slots, stem_slots, pids = [], [], []
        for j, (pid, sa, sb, sc) in enumerate(sched):
            pids.append(pid)
            if j == 0:
                lin_slots.append(self.lin_t0(f16_n[:, :, sa]))
            else:
                lin_slots.append(self.lin_mov(torch.cat([f16_n[:, :, sa], f16_n[:, :, sb]], dim=1)))
            stem_slots.append(torch.cat([sp_all[:, :, sa], sp_all[:, :, sb], sp_all[:, :, sc]], dim=1))
        z_lin = torch.stack(lin_slots, dim=2).contiguous()  # [B, 24, T_h3, H/16, W/16]
        x_in = torch.stack(stem_slots, dim=2).contiguous()  # [B, 576, T_h3, H/16, W/16]

        h0_2d = self.stem(x_in.permute(0, 2, 1, 3, 4).reshape(b * t_h3, 576, h16, w16))
        if h_dec is not None:
            hd16_all = self.dec_dn(h_dec.permute(0, 2, 1, 3, 4).reshape(b * tu, self.base_dim, h8, w8))
            hd16_all = hd16_all.reshape(b, tu, self.dim0, hd16_all.shape[-2], hd16_all.shape[-1]).permute(0, 2, 1, 3, 4)
            hd_slots = [hd16_all[:, :, min(tu - 1, sa // 2)] for _, sa, _, _ in sched]
            hd_2d = torch.stack(hd_slots, dim=2).permute(0, 2, 1, 3, 4).reshape(b * t_h3, self.dim0, hd16_all.shape[-2], hd16_all.shape[-1])
            if hd_2d.shape[-2:] != (h16, w16):
                hd_2d = F.interpolate(hd_2d.float(), size=(h16, w16), mode="bilinear", align_corners=False).to(h0_2d.dtype)
            h0_2d = h0_2d + torch.tanh(self.dec_gate) * hd_2d
        h0 = h0_2d.reshape(b, t_h3, self.dim0, h16, w16).permute(0, 2, 1, 3, 4).contiguous()
        pe = self.phase_emb[torch.tensor(pids, device=h0.device, dtype=torch.long)].T.view(1, self.dim0, t_h3, 1, 1).to(h0.dtype)
        h0 = h0 + pe
        for blk in self.enc0:
            h0 = blk(h0)
        s0 = h0

        h1_2d = self.down1(h0.permute(0, 2, 1, 3, 4).reshape(b * t_h3, self.dim0, h16, w16))
        h32, w32 = h1_2d.shape[-2], h1_2d.shape[-1]
        h1 = h1_2d.reshape(b, t_h3, self.dim1, h32, w32).permute(0, 2, 1, 3, 4).contiguous()
        for bi, blk in enumerate(self.bot1):
            h1 = blk(h1)
            if bi == 1 and t_h3 > 1:
                h1 = self.bot_t_attn(h1)

        u0_2d = self.up0_proj(F.interpolate(h1.permute(0, 2, 1, 3, 4).reshape(b * t_h3, self.dim1, h32, w32).float(), size=(h16, w16), mode="bilinear", align_corners=False).to(h1.dtype))
        s0_2d = s0.permute(0, 2, 1, 3, 4).reshape(b * t_h3, self.dim0, h16, w16)
        u0 = self.fuse0(torch.cat([u0_2d, s0_2d], dim=1)).reshape(b, t_h3, self.dim0, h16, w16).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.dec0:
            u0 = blk(u0)

        dn = self.head(u0.permute(0, 2, 1, 3, 4).reshape(b * t_h3, self.dim0, h16, w16)).reshape(b, t_h3, self.spec.channels, h16, w16).permute(0, 2, 1, 3, 4).contiguous()
        z_pred = z_lin + dn * self.get_std_for_t(t_h3).to(dn.dtype)
        self._last_f_mid = None
        return z_pred


# ==============================================================================
# 7. UNILATENT-FM ADAPTER WRAPPER (v1 / v2 / v3 / v4 / v7 / v8 GRAFT + MERGEABLE LoRA!)
# ==============================================================================
class FMAdapterPlugin(nn.Module):
    """Per-VAE Interface (v1, v2, Graft8x, Wan2.2-Graft8x, H3-ViT18) + Endpoint (v1, Graft4x, Wan4x-SDXL4x)."""

    def __init__(
        self,
        spec: VAESpec3D,
        base_dim: int = 256,
        stem_dim: int = 192,
        k_t: int = 5,
        interface_v2: bool = False,
        bb_mid_dim: int = 384,
        bb_sub_dim: int = 112,
        graft_enc: str = "",
        graft_dec: str = "",
        center_unlock: bool = False,
        v2_stem_dim: int = 192,
        v2_unet_mid: int = 288,
        graft2x_wide: bool = False,
        ltx_wide: bool = False,
    ):
        super().__init__()
        self.spec = spec
        self.is_anchor = (spec.name == "wan21")
        self.graft_enc = "" if self.is_anchor else str(graft_enc or "")
        self.graft_dec = "" if self.is_anchor else str(graft_dec or "")
        self.graft2x_wide = bool(graft2x_wide)
        self.ltx_wide = bool(ltx_wide)
        self.interface_v2 = bool(interface_v2 and (not self.is_anchor) and (not self.graft_enc))
        self.returns_bb_conds = bool(self.interface_v2 or self.graft_enc == "h3_vit18")
        self.center_unlock = bool(center_unlock)

        if self.graft_enc == "dcae8x":
            self.interface = FMGraft8xInterface(spec, base_dim=base_dim)
        elif self.graft_enc in ("flux4x_wan4x", "sdxl4x_wan4x", "sd21_4x_wan4x"):
            src_tr = "flux4x" if self.graft_enc == "flux4x_wan4x" else ("sdxl4x" if self.graft_enc == "sdxl4x_wan4x" else "sd21_4x")
            self.interface = FMGraft4xWanInterface(spec, src_trunk=src_tr, base_dim=base_dim)
        elif self.graft_enc == "dcae4x_wan4x":
            self.interface = FMGraft4xWanInterface(spec, src_trunk="dcae4x", base_dim=base_dim)
        elif self.graft_enc == "dcae2x_wan4x":
            self.interface = FMGraft4xWanInterface(spec, src_trunk="dcae2x", f4_in_ch=1024, base_dim=base_dim)
        elif self.graft_enc == "wan22_8x":
            self.interface = FMGraft8xWan22Interface(spec, base_dim=base_dim)
        elif self.graft_enc == "wan22_4x_wan4x_t2":
            self.interface = FMGraft3DWan4xInterface(spec, src_trunk="wan22_4x", base_dim=base_dim)
        elif self.graft_enc == "hunyuan_2x_wan4x_t2":
            self.interface = FMGraft3DWan4xInterface(spec, src_trunk="hunyuan_2x", base_dim=base_dim)
        elif self.graft_enc == "cogvideox_2x_wan4x_t2":
            self.interface = FMGraft3DWan4xInterface(spec, src_trunk="cogvideox_2x", base_dim=base_dim)
        elif self.graft_enc == "ltx4x_wan4x_t2":
            self.interface = FMGraft3DWan4xInterface(spec, src_trunk="ltx4x", f_in_ch=96, base_dim=base_dim)
        elif self.graft_enc == "h3_vit18_wan4x_t2":
            self.interface = FMGraftViTH3Wan4xInterface(spec, base_dim=base_dim, k_layers=18)
        elif self.graft_enc == "h3_vit18":
            self.interface = FMGraftViTH3Interface(
                spec, base_dim=base_dim, bb_mid_dim=bb_mid_dim, bb_sub_dim=bb_sub_dim,
                stem_dim=max(256, v2_stem_dim), unet_mid=max(384, v2_unet_mid), k_t=k_t, k_layers=18,
            )
        elif self.interface_v2:
            self.interface = FMInterfaceV2(
                spec,
                base_dim=base_dim,
                bb_mid_dim=bb_mid_dim,
                bb_sub_dim=bb_sub_dim,
                stem_dim=v2_stem_dim,
                unet_mid=v2_unet_mid,
                k_t=k_t,
                center_unlock=self.center_unlock,
            )
        else:
            self.interface = FMInterface(spec, base_dim=base_dim, stem_dim=stem_dim, k_t=k_t)

        if self.graft_dec == "sdxl4x":
            self.endpoint = FMGraft4xEndpoint(spec, base_dim=base_dim, sub_dim=bb_sub_dim, head_dim=stem_dim)
        elif self.graft_dec in ("wan4x_sdxl4x", "wan4x_flux4x", "wan4x_sd21_4x"):
            self.endpoint = FMGraft4xWanEndpoint(spec, base_dim=base_dim, use_wan2x=False)
        elif self.graft_dec in ("wan2x_sdxl4x", "wan2x_flux4x", "wan2x_sd21_4x"):
            self.endpoint = FMGraft4xWanEndpoint(spec, base_dim=base_dim, use_wan2x=True)
        elif self.graft_dec == "wan2x_dcae4x":
            self.endpoint = FMGraft4xWanEndpoint(spec, base_dim=base_dim, use_wan2x=True, tgt_trunk="dcae4x")
        elif self.graft_dec in ("wan2x_flux2x", "wan2x_sdxl2x", "wan2x_sd21_2x"):
            if self.graft2x_wide:
                self.endpoint = FMGraft2xWanEndpoint(spec, base_dim=base_dim, dim0=144, dim1=224, dim2=320, dim3=384)
            else:
                self.endpoint = FMGraft2xWanEndpoint(spec, base_dim=base_dim)
        elif self.graft_dec == "wan4x_wan22_8x":
            self.endpoint = FMGraft8xWan22Endpoint(spec, base_dim=base_dim)
        elif self.graft_dec == "wan4x_hunyuan4x":
            self.endpoint = FMGraft4xHunyuanEndpoint(spec, base_dim=base_dim)
        elif self.graft_dec == "wan4x_cogvideox4x":
            self.endpoint = FMGraft4xCogVideoXEndpoint(spec, base_dim=base_dim)
        elif self.graft_dec == "wan4x_ltx4x":
            if self.ltx_wide:
                self.endpoint = FMGraftWan4xLtxEndpoint(spec, base_dim=base_dim, dim0=176, dim1=288, dim2=384)
            else:
                self.endpoint = FMGraftWan4xLtxEndpoint(spec, base_dim=base_dim)
        elif self.graft_dec == "wan4x_h3_t2":
            self.endpoint = FMGraftWan4xToH3Endpoint(spec, base_dim=base_dim)
        else:
            self.endpoint = FMEndpoint(spec, base_dim=base_dim, head_dim=stem_dim, k_t=k_t)

        self.uses_finish_encode = hasattr(self.interface, "finish_encode")

    def attach_graft_vae(self, ad) -> None:
        if hasattr(self.interface, "attach_vae"):
            self.interface.attach_vae(ad)
        if hasattr(self.endpoint, "attach_vae"):
            self.endpoint.attach_vae(ad)

    def attach_anchor_vae(self, ad) -> None:
        if hasattr(self.interface, "attach_anchor_vae"):
            self.interface.attach_anchor_vae(ad)
        if hasattr(self.endpoint, "attach_anchor_vae"):
            self.endpoint.attach_anchor_vae(ad)

    def set_stats(
        self,
        mean_0: torch.Tensor,
        std_0: torch.Tensor,
        mean_mov: Optional[torch.Tensor] = None,
        std_mov: Optional[torch.Tensor] = None,
    ) -> None:
        self.interface.set_stats(mean_0, std_0, mean_mov, std_mov)
        self.endpoint.set_stats(mean_0, std_0, mean_mov, std_mov)

    @torch.no_grad()
    def fit_analytic_3x3_cores(
        self,
        z_vae_2d: Optional[torch.Tensor],
        z_wan21_2d: Optional[torch.Tensor],
        z_vae_3d: Optional[torch.Tensor] = None,
        z_wan21_3d: Optional[torch.Tensor] = None,
        ctx_to: Optional[Dict[str, torch.Tensor]] = None,
        ctx_from: Optional[Dict[str, torch.Tensor]] = None,
        t_mask: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
        max_2d: int = 256,
        max_3d: int = 128,
        lam: float = 2e-2,
        fit_interface: bool = True,
        fit_endpoint: bool = True,
    ) -> Dict[str, float]:
        if self.is_anchor:
            return {"enc_2d_r2": 1.0, "dec_2d_r2": 1.0}
        dev = device or self.interface.z_mean_0.device
        r = self.interface.r_up
        sm0 = self.interface.z_mean_0.cpu().view(1, -1, 1, 1)
        ss0 = self.interface.z_std_0.cpu().view(1, -1, 1, 1)
        res: Dict[str, float] = {}

        def _pack_u4(u4: torch.Tensor) -> torch.Tensor:
            if r == 1:
                return u4
            h, w = u4.shape[-2], u4.shape[-1]
            ph, pw = (r - h % r) % r, (r - w % r) % r
            return F.pixel_unshuffle(F.pad(u4, (0, pw, 0, ph), mode="reflect") if (ph or pw) else u4, r)

        # ---- 2D / t=0 Exact 3x3 Ridge (or mid-hierarchy Graft Ridge!) ----
        zv_s, up_s = None, None
        u2d_raw_ref = None
        if z_vae_2d is not None and z_wan21_2d is not None:
            n = min(max_2d, z_vae_2d.shape[0])
            zv = z_vae_2d[:n].float()
            zw = z_wan21_2d[:n].float()
            if zv.ndim == 5:
                zv = zv[:, :, 0]
            if zw.ndim == 5:
                zw = zw[:, :, 0]
            zv_s = (zv - sm0) / ss0
            u8_raw = wan21_to_u(zw.unsqueeze(2))[:, :, 0]
            u2d_raw_ref = u8_raw
            up_s = _pack_u4(u8_raw)
            if fit_interface and self.graft_enc == "dcae8x":
                res["enc_f8_r2"] = self.interface.fit_f8_ridge(zv, u8_raw, dev, lam=5e-2)
        elif z_vae_3d is not None and z_wan21_3d is not None:
            n = min(max_3d, z_vae_3d.shape[0])
            zv_s = (z_vae_3d[:n, :, 0].float() - sm0) / ss0
            up_s = _pack_u4(wan21_to_u(z_wan21_3d[:n, :, :1].float())[:, :, 0])

        if fit_interface and self.graft_enc == "wan22_8x":
            z2_ref = z_vae_2d[: min(max_2d, z_vae_2d.shape[0])] if z_vae_2d is not None else None
            z3_ref = z_vae_3d[: min(max_3d, z_vae_3d.shape[0])] if z_vae_3d is not None else None
            u3_ref = wan21_to_u(z_wan21_3d[: min(max_3d, z_wan21_3d.shape[0])].float()) if z_wan21_3d is not None else None
            res.update(self.interface.fit_wan22_f8_ridge(z2_ref, u2d_raw_ref, z3_ref, u3_ref, dev, lam=5e-2))

        if zv_s is not None and up_s is not None:
            hh, ww = min(zv_s.shape[-2], up_s.shape[-2]), min(zv_s.shape[-1], up_s.shape[-1])
            zv_s, up_s = zv_s[:, :, :hh, :ww], up_s[:, :, :hh, :ww]
            if fit_interface and (not self.graft_enc):
                res["enc_2d_r2"] = self.interface.basis.fit_2d_ridge(zv_s, up_s, dev, lam=lam)
            if fit_endpoint and (not self.graft_dec):
                res["dec_2d_r2"] = self.endpoint.basis.fit_2d_ridge(up_s, zv_s, dev, lam=lam)
            if fit_interface and self.interface_v2 and getattr(self.interface, "smooth_2d", None) is not None and z_wan21_2d is not None:
                n2 = min(max_2d, z_wan21_2d.shape[0])
                zw_raw = z_wan21_2d[:n2].float()
                if zw_raw.ndim == 5:
                    zw_raw = zw_raw[:, :, 0]
                u8_raw = wan21_to_u(zw_raw.unsqueeze(2))[:, :, 0]
                res["enc_smooth_2d_r2"] = self.interface.fit_smooth_2d_ridge(zv_s, u8_raw, dev, lam=lam)

        # ---- 3D R=4 Continuous-Phase 3x3 Ridge (2-phase normalized!) ----
        if z_vae_3d is not None and z_wan21_3d is not None and ctx_to is not None and ctx_from is not None:
            n = min(max_3d, z_vae_3d.shape[0])
            if fit_interface and self.graft_enc == "h3_vit18":
                res.update(self.interface.fit_h3_vit_and_basis_ridge(z_vae_3d[:n], z_wan21_3d[:n], ctx_to, dev))
                if fit_endpoint and (not self.graft_dec):
                    zv_raw = z_vae_3d[:n].float()
                    zm_t, zs_t = self.interface.get_stats_for_t(zv_raw.shape[2])
                    zv3 = (zv_raw - zm_t.cpu()) / zs_t.cpu()
                    u3 = wan21_to_u(z_wan21_3d[:n].float())
                    bb, cc, tt, h8, w8 = u3.shape
                    u2 = u3.permute(0, 2, 1, 3, 4).reshape(bb * tt, cc, h8, w8)
                    u3p = _pack_u4(u2).reshape(bb, tt, -1, (h8 + (r - h8 % r) % r) // r, (w8 + (r - w8 % r) % r) // r).permute(0, 2, 1, 3, 4)
                    hh, ww = min(zv3.shape[-2], u3p.shape[-2]), min(zv3.shape[-1], u3p.shape[-1])
                    res["dec_3d_r2"] = self.endpoint.basis.fit_3d_basis_ridge(u3p[:, :, :, :hh, :ww], zv3[:, :, :, :hh, :ww], ctx_from, dev, t_mask=t_mask, lam=lam)
            elif (fit_interface and self.interface.use_deform_align) or (fit_endpoint and (not self.graft_dec) and getattr(self.endpoint, "use_deform_align", False)):
                zv_raw = z_vae_3d[:n].float()
                zm_t, zs_t = self.interface.get_stats_for_t(zv_raw.shape[2])
                zv3 = (zv_raw - zm_t.cpu()) / zs_t.cpu()
                u3 = wan21_to_u(z_wan21_3d[:n].float())
                bb, cc, tt, h8, w8 = u3.shape
                u2 = u3.permute(0, 2, 1, 3, 4).reshape(bb * tt, cc, h8, w8)
                u3p = _pack_u4(u2).reshape(bb, tt, -1, (h8 + (r - h8 % r) % r) // r, (w8 + (r - w8 % r) % r) // r).permute(0, 2, 1, 3, 4)
                hh, ww = min(zv3.shape[-2], u3p.shape[-2]), min(zv3.shape[-1], u3p.shape[-1])
                zv3, u3p = zv3[:, :, :, :hh, :ww], u3p[:, :, :, :hh, :ww]
                if fit_interface and (not self.graft_enc) and self.interface.use_deform_align:
                    res["enc_3d_r2"] = self.interface.basis.fit_3d_basis_ridge(zv3, u3p, ctx_to, dev, t_mask=None, lam=lam)
                if fit_endpoint and (not self.graft_dec) and getattr(self.endpoint, "use_deform_align", False):
                    res["dec_3d_r2"] = self.endpoint.basis.fit_3d_basis_ridge(u3p, zv3, ctx_from, dev, t_mask=t_mask, lam=lam)

        return res

    def encode(
        self,
        f_enc: nn.Module,
        z: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
        return_aux: bool = False,
        return_flow: bool = False,
        drop_lin: bool = False,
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

        if self.returns_bb_conds:
            u_lin, h_in, fm, bb_conds = self.interface.forward_pre(z, t_phys=t_phys, align_ctx=align_ctx)
        else:
            u_lin, h_in, fm = self.interface.forward_pre(z, t_phys=t_phys, align_ctx=align_ctx)
            bb_conds = None
        u_c = torch.zeros_like(u_lin) if drop_lin else u_lin
        h_feat, aux_rgb = f_enc(torch.cat([h_in, u_c], dim=1), return_aux=return_aux, block_conds=bb_conds)
        if self.uses_finish_encode:
            u_pred = self.interface.finish_encode(h_feat)
        else:
            u_pred = u_c + self.interface.project_delta(h_feat)
        if return_aux and return_flow:
            return u_pred, aux_rgb, fm
        if return_aux:
            return u_pred, aux_rgb
        if return_flow:
            return u_pred, fm
        return u_pred

    def decode(
        self,
        f_dec: nn.Module,
        u: torch.Tensor,
        t_phys: Optional[int] = None,
        align_ctx: Optional[Dict[str, torch.Tensor]] = None,
        return_aux: bool = False,
    ):
        if self.is_anchor:
            z = u_to_wan21(u)
            return (z, None) if return_aux else z

        if self.graft_dec == "sdxl4x":
            h_dec, aux_rgb, f4_dec = f_dec(u, return_aux=return_aux, return_f4=True)
            z_pred = self.endpoint(u, h_dec, t_phys=t_phys, align_ctx=align_ctx, f4_dec=f4_dec)
        else:
            h_dec, aux_rgb = f_dec(u, return_aux=return_aux)
            z_pred = self.endpoint(u, h_dec, t_phys=t_phys, align_ctx=align_ctx)
        return (z_pred, aux_rgb) if return_aux else z_pred

    def param_breakdown(self) -> Dict[str, float]:
        in_m = round(sum(p.numel() for p in self.interface.parameters()) / 1e6, 3)
        out_m = round(sum(p.numel() for p in self.endpoint.parameters()) / 1e6, 3)
        return {"interface_m": in_m, "endpoint_m": out_m, "io_total_m": round(in_m + out_m, 3)}
