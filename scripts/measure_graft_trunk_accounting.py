#!/usr/bin/env python3
"""
Exact Automated Truncated Graft Trunk Accounting (Answers Colleague W2 / Q2!).
Uses PyTorch forward leaf-module hooks + torch.utils.flop_counter.FlopCounterMode
on NVIDIA A800-SXM4-80GB to measure, for EVERY grafted VAE in Table 8:
  1. Full host VAE parameters (M, enc + dec) & bf16 weight MB
  2. Exact executed truncated-trunk parameters (M) & bf16 weight MB (dec trunk + enc trunk)
  3. Exact FLOPs (GFLOPs) of truncated graft trunk vs full host VAE (enc / dec / total %)
  4. Exact latency (ms) of truncated graft trunk vs full host VAE (enc / dec / total %)
"""
from __future__ import annotations

import json
import sys
import time
import types
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

BENCH = Path("/root/zihaohe_unilatent_bench")
sys.path.insert(0, str(BENCH / "src"))
sys.path.insert(0, str(BENCH))

_lp = types.ModuleType("lpips")
_lp.LPIPS = object
sys.modules["lpips"] = _lp

from autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
from diffusers import (
    AutoencoderDC,
    AutoencoderKL,
    AutoencoderKLCogVideoX,
    AutoencoderKLHunyuanVideo,
    AutoencoderKLLTX2Video,
    AutoencoderKLLTXVideo,
    AutoencoderKLWan,
)
from unilatent.model_fm import (
    d_cogvideox_trunk_2x_to_4x_t2,
    d_dcae_trunk_2x_to_4x,
    d_h3_vit_trunk,
    d_hunyuan_trunk_2x_to_4x_t2,
    d_kl_trunk_4x,
    d_ltx_trunk_4x_t2pack,
    d_wan21_trunk_2d_2x_to_4x,
    d_wan21_trunk_3d_4x_t2,
    d_wan22_trunk_4x_t2pack,
    e_cogvideox_trunk_from_4x_t4,
    e_dcae_trunk_from_4x,
    e_hy_trunk_from_4x_t2,
    e_kl_trunk_from_2x,
    e_wan21_trunk_3d_from_4x_t2,
    e_wan21_trunk_from_4x,
    e_wan22_trunk_from_8x_t2,
    encode_ltx_from_4x_patches,
    prepare_h3_graft_vae,
)

HUNYUAN_CFG = {
    "act_fn": "silu",
    "block_out_channels": [128, 256, 512, 512],
    "down_block_types": ["HunyuanVideoDownBlock3D"] * 4,
    "in_channels": 3,
    "latent_channels": 16,
    "layers_per_block": 2,
    "mid_block_add_attention": True,
    "norm_num_groups": 32,
    "out_channels": 3,
    "scaling_factor": 0.476986,
    "spatial_compression_ratio": 8,
    "temporal_compression_ratio": 4,
    "up_block_types": ["HunyuanVideoUpBlock3D"] * 4,
}

COGVIDEOX_CFG = {
    "act_fn": "silu",
    "block_out_channels": [128, 256, 256, 512],
    "down_block_types": ["CogVideoXDownBlock3D"] * 4,
    "in_channels": 3,
    "invert_scale_latents": False,
    "latent_channels": 16,
    "layers_per_block": 3,
    "norm_eps": 1e-6,
    "norm_num_groups": 32,
    "out_channels": 3,
    "sample_height": 480,
    "sample_width": 720,
    "scaling_factor": 0.7,
    "temporal_compression_ratio": 4,
    "up_block_types": ["CogVideoXUpBlock3D"] * 4,
    "use_post_quant_conv": False,
    "use_quant_conv": False,
}

DCAE32_CFG = {
    "attention_head_dim": 32,
    "decoder_act_fns": "silu",
    "decoder_block_out_channels": [128, 256, 512, 512, 1024, 1024],
    "decoder_block_types": ["ResBlock", "ResBlock", "ResBlock", "EfficientViTBlock", "EfficientViTBlock", "EfficientViTBlock"],
    "decoder_layers_per_block": [3, 3, 3, 3, 3, 3],
    "decoder_norm_types": "rms_norm",
    "decoder_qkv_multiscales": [[], [], [], [5], [5], [5]],
    "downsample_block_type": "Conv",
    "encoder_block_out_channels": [128, 256, 512, 512, 1024, 1024],
    "encoder_block_types": ["ResBlock", "ResBlock", "ResBlock", "EfficientViTBlock", "EfficientViTBlock", "EfficientViTBlock"],
    "encoder_layers_per_block": [2, 2, 2, 3, 3, 3],
    "encoder_qkv_multiscales": [[], [], [], [5], [5], [5]],
    "in_channels": 3,
    "latent_channels": 32,
    "scaling_factor": 0.41407,
    "upsample_block_type": "interpolate",
}

LTX_VID_CFG = {
    "block_out_channels": [128, 256, 512, 512],
    "decoder_block_out_channels": [128, 256, 512, 512],
    "decoder_inject_noise": [False, False, False, False, False],
    "decoder_layers_per_block": [5, 5, 5, 5, 5],
    "decoder_spatio_temporal_scaling": [True, True, True, False],
    "decoder_upsample_factor": [2, 2, 2, 1],
    "decoder_upsample_residual": [False, False, False, False],
    "in_channels": 3,
    "latent_channels": 128,
    "layers_per_block": [4, 3, 3, 3, 4],
    "out_channels": 3,
    "patch_size": 4,
    "patch_size_t": 1,
    "resnet_norm_eps": 1e-6,
    "scaling_factor": 1.0,
    "spatio_temporal_scaling": [True, True, True, False],
    "timestep_conditioning": True,
    "upsample_factor": [2, 2, 2, 1],
    "upsample_residual": [False, False, False, False],
}


class _SimpleAdapter:
    def __init__(self, model, device, dtype):
        self.model = model
        self.device = device
        self.dtype = dtype


@torch.no_grad()
def measure_fn(model, fn, warmup=1, iters=3):
    """Return (active_params_m, gflops, median_ms) for fn()."""
    seen_params = set()
    hooks = []
    for mod in model.modules():
        if len(list(mod.children())) == 0:
            def _h(m, inp, out):
                for p in m.parameters(recurse=False):
                    seen_params.add(id(p))
            hooks.append(mod.register_forward_hook(_h))

    param_map = {id(p): p.numel() for p in model.parameters()}

    # 1. Parameter trace + FLOPs trace
    with FlopCounterMode(display=False) as fc:
        out = fn()
    gflops = fc.get_total_flops() / 1e9
    for h in hooks:
        h.remove()
    active_params_m = sum(param_map[pid] for pid in seen_params if pid in param_map) / 1e6

    # 2. Latency trace
    for _ in range(warmup):
        _ = fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return round(active_params_m, 2), round(gflops, 1), round(float(np.median(ts)), 2), out


def audit_vae(name, model, z_in, x_in, full_dec_fn, full_enc_fn, graft_dec_fn, graft_enc_fn):
    total_m = sum(p.numel() for p in model.parameters()) / 1e6
    dec_full_m, dec_full_gf, dec_full_ms, _ = measure_fn(model, full_dec_fn)
    enc_full_m, enc_full_gf, enc_full_ms, _ = measure_fn(model, full_enc_fn)

    if graft_dec_fn is not None:
        dec_gr_m, dec_gr_gf, dec_gr_ms, _ = measure_fn(model, graft_dec_fn)
    else:
        dec_gr_m, dec_gr_gf, dec_gr_ms = 0.0, 0.0, 0.0

    if graft_enc_fn is not None:
        enc_gr_m, enc_gr_gf, enc_gr_ms, _ = measure_fn(model, graft_enc_fn)
    else:
        enc_gr_m, enc_gr_gf, enc_gr_ms = 0.0, 0.0, 0.0

    full_tot_gf = max(dec_full_gf + enc_full_gf, 1e-6)
    gr_tot_gf = dec_gr_gf + enc_gr_gf
    full_tot_ms = max(dec_full_ms + enc_full_ms, 1e-6)
    gr_tot_ms = dec_gr_ms + enc_gr_ms
    gr_tot_m = round(dec_gr_m + enc_gr_m, 2)

    entry = {
        "full_total_params_m": round(total_m, 2),
        "full_dec_params_m": dec_full_m,
        "full_enc_params_m": enc_full_m,
        "graft_dec_params_m": dec_gr_m,
        "graft_enc_params_m": enc_gr_m,
        "graft_total_params_m": gr_tot_m,
        "graft_param_pct": round(100.0 * gr_tot_m / max(total_m, 1e-6), 1),
        "graft_bf16_mb": round(gr_tot_m * 2.0, 1),
        "full_bf16_mb": round(total_m * 2.0, 1),
        "dec_full_gflops": dec_full_gf,
        "dec_graft_gflops": dec_gr_gf,
        "dec_flops_pct": round(100.0 * dec_gr_gf / max(dec_full_gf, 1e-6), 1),
        "enc_full_gflops": enc_full_gf,
        "enc_graft_gflops": enc_gr_gf,
        "enc_flops_pct": round(100.0 * enc_gr_gf / max(enc_full_gf, 1e-6), 1),
        "total_flops_pct": round(100.0 * gr_tot_gf / full_tot_gf, 1),
        "dec_full_ms": dec_full_ms,
        "dec_graft_ms": dec_gr_ms,
        "enc_full_ms": enc_full_ms,
        "enc_graft_ms": enc_gr_ms,
        "total_ms_pct": round(100.0 * gr_tot_ms / full_tot_ms, 1),
    }
    print(
        f"[{name:14s}] Params: {gr_tot_m:6.1f}M / {total_m:6.1f}M ({entry['graft_param_pct']:4.1f}%) | "
        f"FLOPs Dec={entry['dec_flops_pct']:4.1f}% Enc={entry['enc_flops_pct']:4.1f}% Tot={entry['total_flops_pct']:4.1f}% | "
        f"ms Dec {dec_gr_ms:.1f}/{dec_full_ms:.1f} Enc {enc_gr_ms:.1f}/{enc_full_ms:.1f} ({entry['total_ms_pct']:.1f}%)",
        flush=True,
    )
    return entry


@torch.no_grad()
def main():
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    results = {"gpu": torch.cuda.get_device_name(0), "vaes": {}}

    # 1. 2D 1024^2 VAEs: FLUX.1, SDXL/SD 2.1, DC-AE 32x
    x_2d = torch.randn(1, 3, 1024, 1024, device=device, dtype=dtype)
    for name, cfg_file, zch in [("flux1", "flux_config.json", 16), ("sdxl_sd21", "sdxl_config.json", 4)]:
        m = AutoencoderKL.from_config(json.loads((BENCH / cfg_file).read_text())).to(device, dtype).eval()
        ad = _SimpleAdapter(m, device, dtype)
        z4 = torch.randn(1, zch, 128, 128, device=device, dtype=dtype)
        z5 = z4.unsqueeze(2)
        f2 = torch.randn(1, 128, 1, 512, 512, device=device, dtype=dtype)
        results["vaes"][name] = audit_vae(
            name, m, z5, x_2d,
            lambda: m.decode(z4).sample,
            lambda: m.encode(x_2d).latent_dist.mean,
            lambda: d_kl_trunk_4x(ad, z5),
            lambda: e_kl_trunk_from_2x(ad, f2),
        )
        del m; torch.cuda.empty_cache()

    m = AutoencoderDC.from_config(DCAE32_CFG).to(device, dtype).eval()
    ad = _SimpleAdapter(m, device, dtype)
    z4 = torch.randn(1, 32, 32, 32, device=device, dtype=dtype)
    z5 = z4.unsqueeze(2)
    f4 = torch.randn(1, 512, 1, 256, 256, device=device, dtype=dtype)
    results["vaes"]["dcae32"] = audit_vae(
        "dcae32", m, z5, x_2d,
        lambda: m.decode(z4).sample,
        lambda: m.encode(x_2d).latent_dist.mean if hasattr(m.encode(x_2d), "latent_dist") else m.encode(x_2d).latent,
        lambda: d_dcae_trunk_2x_to_4x(ad, z5),
        lambda: e_dcae_trunk_from_4x(ad, f4),
    )
    del m; torch.cuda.empty_cache()

    # 2. 3D 480x832x33f VAEs (use 17f for FlopCounterMode speed where temporal scaling is exact linear, measure ms on 33f? No, use 33f directly on A800!)
    x_3d = torch.randn(1, 3, 33, 480, 832, device=device, dtype=dtype)

    # Wan 2.1 (Anchor: 3D 4x-t2 + 2D 2x/4x)
    m = AutoencoderKLWan(
        base_dim=96, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=2,
        attn_scales=[], temperal_downsample=[False, True, True], dropout=0.0,
    ).to(device, dtype).eval()
    ad = _SimpleAdapter(m, device, dtype)
    z_w21 = torch.randn(1, 16, 9, 60, 104, device=device, dtype=dtype)
    f4_w21 = d_wan21_trunk_3d_4x_t2(ad, z_w21)
    results["vaes"]["wan21_3d"] = audit_vae(
        "wan21_3d", m, z_w21, x_3d,
        lambda: m.decode(z_w21).sample,
        lambda: m.encode(x_3d).latent_dist.mean,
        lambda: d_wan21_trunk_3d_4x_t2(ad, z_w21),
        lambda: e_wan21_trunk_3d_from_4x_t2(ad, f4_w21),
    )
    del m, f4_w21; torch.cuda.empty_cache()

    # Wan 2.2 (3D 4x-t2 dec trunk + 8x enc trunk)
    m = AutoencoderKLWan(
        base_dim=160, decoder_base_dim=256, z_dim=48, dim_mult=[1, 2, 4, 4], num_res_blocks=2,
        attn_scales=[], temperal_downsample=[False, True, True], is_residual=True,
        in_channels=12, out_channels=12, patch_size=2, scale_factor_temporal=4, scale_factor_spatial=16,
        latents_mean=[0.0] * 48, latents_std=[1.0] * 48,
    ).to(device, dtype).eval()
    ad = _SimpleAdapter(m, device, dtype)
    z_w22 = torch.randn(1, 48, 9, 30, 52, device=device, dtype=dtype)
    f8_w22 = torch.randn(1, 320, 17, 60, 104, device=device, dtype=dtype)
    results["vaes"]["wan22"] = audit_vae(
        "wan22", m, z_w22, x_3d,
        lambda: m.decode(z_w22).sample,
        lambda: m.encode(x_3d).latent_dist.mean,
        lambda: d_wan22_trunk_4x_t2pack(ad, z_w22),
        lambda: e_wan22_trunk_from_8x_t2(ad, f8_w22),
    )
    del m, f8_w22; torch.cuda.empty_cache()

    # HunyuanVideo (2x->4x dec trunk + 4x enc trunk)
    m = AutoencoderKLHunyuanVideo.from_config(HUNYUAN_CFG).to(device, dtype).eval()
    ad = _SimpleAdapter(m, device, dtype)
    z_hy = torch.randn(1, 16, 9, 60, 104, device=device, dtype=dtype)
    f4_hy = torch.randn(1, 256, 17, 120, 208, device=device, dtype=dtype)
    results["vaes"]["hunyuan"] = audit_vae(
        "hunyuan", m, z_hy, x_3d,
        lambda: m.decode(z_hy).sample,
        lambda: m.encode(x_3d).latent_dist.mean,
        lambda: d_hunyuan_trunk_2x_to_4x_t2(ad, z_hy),
        lambda: e_hy_trunk_from_4x_t2(ad, f4_hy),
    )
    del m, f4_hy; torch.cuda.empty_cache()

    # CogVideoX (2x->4x dec trunk + 4x enc trunk)
    m = AutoencoderKLCogVideoX.from_config(COGVIDEOX_CFG).to(device, dtype).eval()
    ad = _SimpleAdapter(m, device, dtype)
    z_cg = torch.randn(1, 16, 9, 60, 104, device=device, dtype=dtype)
    f4_cg = torch.randn(1, 256, 9, 120, 208, device=device, dtype=dtype)
    results["vaes"]["cogvideox"] = audit_vae(
        "cogvideox", m, z_cg, x_3d,
        lambda: m.decode(z_cg).sample,
        lambda: m.encode(x_3d).latent_dist.mean,
        lambda: d_cogvideox_trunk_2x_to_4x_t2(ad, z_cg),
        lambda: e_cogvideox_trunk_from_4x_t4(ad, f4_cg),
    )
    del m, f4_cg; torch.cuda.empty_cache()

    # LTX-2.3 (4x-t2 dec trunk + 4x enc trunk)
    m = AutoencoderKLLTX2Video.from_config(json.loads((BENCH / "ltx23_config.json").read_text())).to(device, dtype).eval()
    ad = _SimpleAdapter(m, device, dtype)
    z_ltx = torch.randn(1, 128, 5, 15, 26, device=device, dtype=dtype)
    p4_ltx = torch.randn(1, 48, 33, 120, 208, device=device, dtype=dtype)
    results["vaes"]["ltx23"] = audit_vae(
        "ltx23", m, z_ltx, x_3d,
        lambda: m.decode(z_ltx).sample,
        lambda: m.encode(x_3d).latent_dist.mean,
        lambda: d_ltx_trunk_4x_t2pack(ad, z_ltx),
        lambda: encode_ltx_from_4x_patches(ad, p4_ltx),
    )
    del m, p4_ltx; torch.cuda.empty_cache()

    # MiniMax-H3 (ViT-18 dec trunk ONLY; enc direction uses anchor trunk, no H3 encoder trunk!)
    m = AutoencoderKLMiniMaxH3.from_config(json.loads((BENCH / "h3_config.json").read_text())).to(device, dtype).eval()
    ad = _SimpleAdapter(m, device, dtype)
    z_h3 = torch.randn(1, 24, 12, 30, 52, device=device, dtype=dtype)
    x_h3 = torch.randn(1, 3, 49, 480, 832, device=device, dtype=dtype)
    # Full decode + encode BEFORE trimming
    total_m = sum(p.numel() for p in m.parameters()) / 1e6
    dec_full_m, dec_full_gf, dec_full_ms, _ = measure_fn(m, lambda: m.decode(z_h3).sample)
    enc_full_m, enc_full_gf, enc_full_ms, _ = measure_fn(m, lambda: m.encode(x_h3).latent_dist.mean)
    dec_gr_m, dec_gr_gf, dec_gr_ms, _ = measure_fn(m, lambda: d_h3_vit_trunk(ad, z_h3, k_layers=18))
    results["vaes"]["minimax_h3"] = {
        "full_total_params_m": round(total_m, 2),
        "full_dec_params_m": dec_full_m,
        "full_enc_params_m": enc_full_m,
        "graft_dec_params_m": dec_gr_m,
        "graft_enc_params_m": 0.0,
        "graft_total_params_m": dec_gr_m,
        "graft_param_pct": round(100.0 * dec_gr_m / max(total_m, 1e-6), 1),
        "graft_bf16_mb": round(dec_gr_m * 2.0, 1),
        "full_bf16_mb": round(total_m * 2.0, 1),
        "dec_full_gflops": dec_full_gf,
        "dec_graft_gflops": dec_gr_gf,
        "dec_flops_pct": round(100.0 * dec_gr_gf / max(dec_full_gf, 1e-6), 1),
        "enc_full_gflops": enc_full_gf,
        "enc_graft_gflops": 0.0,
        "enc_flops_pct": 0.0,
        "total_flops_pct": round(100.0 * dec_gr_gf / max(dec_full_gf + enc_full_gf, 1e-6), 1),
        "dec_full_ms": dec_full_ms,
        "dec_graft_ms": dec_gr_ms,
        "enc_full_ms": enc_full_ms,
        "enc_graft_ms": 0.0,
        "total_ms_pct": round(100.0 * dec_gr_ms / max(dec_full_ms + enc_full_ms, 1e-6), 1),
    }
    print(
        f"[{'minimax_h3':14s}] Params: {dec_gr_m:6.1f}M / {total_m:6.1f}M ({results['vaes']['minimax_h3']['graft_param_pct']:4.1f}%) | "
        f"FLOPs Dec={results['vaes']['minimax_h3']['dec_flops_pct']:4.1f}% Enc= 0.0% Tot={results['vaes']['minimax_h3']['total_flops_pct']:4.1f}% | "
        f"ms Dec {dec_gr_ms:.1f}/{dec_full_ms:.1f}",
        flush=True,
    )

    outp = BENCH / "graft_trunk_accounting.json"
    outp.write_text(json.dumps(results, indent=2))
    print(f"[DONE] Saved -> {outp}", flush=True)


if __name__ == "__main__":
    main()
