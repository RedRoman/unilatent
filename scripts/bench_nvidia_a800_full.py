#!/usr/bin/env python3
"""
Complete NVIDIA A800-SXM4-80GB Cross-Hardware Latency & Peak Memory Benchmark (Table 9 Full Parity).
Covers ALL 3D 480p (33f) and 2D 1024^2 routes in Table 9 under identical bf16 configuration:
  - LoRA 91-layer dynamic hot-swap (r=48, r=64)
  - 3D 480p 33f: H3->W21 (Pure-IO & Full Graft), H3->W22 (2-hop), H3->HY (2-hop),
                 LTX-2.3->W21 (Full Graft), W21->LTX-2.3 (Full Graft Wide)
  - 2D 1024^2:   FLUX->W21 (Pure-IO & Full Graft), FLUX->SDXL (Pure-IO & Full Graft),
                 DC-AE 32x->FLUX (Pure-IO & Full Graft)
"""
from __future__ import annotations

import copy
import json
import sys
import time
import types
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import torch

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
    AutoencoderKLHunyuanVideo,
    AutoencoderKLLTX2Video,
    AutoencoderKLWan,
)
from unilatent.data_3d import VAE_SPECS_3D
from unilatent.model_fm import (
    FMAdapterPlugin,
    FMFoundationBackbone,
    inject_lora_into_module,
    prepare_h3_graft_vae,
)
from unilatent.model_v4_sharp import get_v4_temporal_align_ctx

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


class _SimpleAdapter:
    def __init__(self, model, device, dtype):
        self.model = model
        self.device = device
        self.dtype = dtype

    @torch.no_grad()
    def encode_raw(self, x):
        out = self.model.encode(x)
        if hasattr(out, "latent_dist"):
            return out.latent_dist.mean
        if hasattr(out, "latent"):
            return out.latent
        return out[0]

    @torch.no_grad()
    def decode_raw(self, z):
        out = self.model.decode(z)
        return out.sample if hasattr(out, "sample") else out[0]


def bench_cuda(fn, warmup=2, iters=5):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        _ = fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    return round(float(np.median(ts)), 2), round(float(peak_gb), 2)


@torch.no_grad()
def main():
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== COMPLETE NVIDIA A800 Benchmark on {gpu_name} (CUDA {torch.version.cuda}, PyTorch {torch.__version__}) ===", flush=True)
    res = {
        "gpu": gpu_name,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "lora_hotswap_ms": {},
        "routes_3d_480p_33f": {},
        "routes_2d_1024": {},
    }

    bb = FMFoundationBackbone(base_dim=256, mid_dim=384, sub_dim=112, canonical_ch=16).to(device=device, dtype=dtype).eval()

    # 1. LoRA Dynamic Hot-Swap (91 layers/half)
    for rank in (48, 64):
        f_enc_copy = copy.deepcopy(bb.f_enc)
        inject_lora_into_module(f_enc_copy, rank=rank)
        lora_triplets = []
        for m in f_enc_copy.modules():
            if hasattr(m, "lora_a") and hasattr(m, "lora_b") and hasattr(m, "base"):
                lora_triplets.append((m.base.weight, m.lora_b.weight.detach().to(device, dtype), m.lora_a.weight.detach().to(device, dtype), float(m.scale)))

        def _swap_half():
            for w, b, a, sc in lora_triplets:
                delta = ((b @ a) if w.ndim == 2 else (b.reshape(b.shape[0], -1) @ a.reshape(a.shape[0], -1)).reshape_as(w)) * sc
                w.data.add_(delta)
                w.data.sub_(delta)

        rt_ms, _ = bench_cuda(_swap_half, warmup=3, iters=12)
        res["lora_hotswap_ms"][f"r{rank}_half_ms"] = round(rt_ms / 2.0, 2)
        res["lora_hotswap_ms"][f"r{rank}_both_ms"] = round(rt_ms, 2)
        res["lora_hotswap_ms"][f"r{rank}_n_layers"] = len(lora_triplets)
        print(f"  [LoRA Hot-Swap r={rank}] {len(lora_triplets)} layers: {rt_ms/2.0:.2f} ms/half ({rt_ms:.2f} ms both)", flush=True)
        del f_enc_copy
        torch.cuda.empty_cache()

    # Anchor Wan 2.1 VAE
    wan21_m = AutoencoderKLWan(
        base_dim=96, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=2,
        attn_scales=[], temperal_downsample=[False, True, True], dropout=0.0,
    ).to(device=device, dtype=dtype).eval()
    ad_w21 = _SimpleAdapter(wan21_m, device, dtype)

    # =========================================================================
    # 2. ALL 2D 1024x1024 Routes: FLUX->W21, FLUX->SDXL, DC-AE 32x->FLUX
    # =========================================================================
    flux_m = AutoencoderKL.from_config(json.loads((BENCH / "flux_config.json").read_text())).to(device=device, dtype=dtype).eval()
    sdxl_m = AutoencoderKL.from_config(json.loads((BENCH / "sdxl_config.json").read_text())).to(device=device, dtype=dtype).eval()
    dcae_m = AutoencoderDC.from_config(DCAE32_CFG).to(device=device, dtype=dtype).eval()
    ad_fl = _SimpleAdapter(flux_m, device, dtype)
    ad_sx = _SimpleAdapter(sdxl_m, device, dtype)
    ad_dc = _SimpleAdapter(dcae_m, device, dtype)

    z_fl_4d = torch.randn(1, 16, 128, 128, device=device, dtype=dtype)
    z_fl_5d = z_fl_4d.unsqueeze(2)
    z_dc_4d = torch.randn(1, 32, 32, 32, device=device, dtype=dtype)
    z_dc_5d = z_dc_4d.unsqueeze(2)

    t_prt_fl_w21, h_prt_fl_w21 = bench_cuda(lambda: wan21_m.encode(flux_m.decode(z_fl_4d).sample.unsqueeze(2)).latent_dist.mean)
    t_prt_fl_sx, h_prt_fl_sx = bench_cuda(lambda: sdxl_m.encode(flux_m.decode(z_fl_4d).sample).latent_dist.mean)
    t_prt_dc_fl, h_prt_dc_fl = bench_cuda(lambda: flux_m.encode(dcae_m.decode(z_dc_4d).sample).latent_dist.mean)

    pl_fl_pio = FMAdapterPlugin(VAE_SPECS_3D["flux1"], base_dim=256, stem_dim=192, k_t=5).to(device=device, dtype=dtype).eval()
    pl_sx_pio = FMAdapterPlugin(VAE_SPECS_3D["sdxl"], base_dim=256, stem_dim=192, k_t=5).to(device=device, dtype=dtype).eval()
    pl_dc_pio = FMAdapterPlugin(VAE_SPECS_3D["dcae32"], base_dim=256, stem_dim=192, k_t=5).to(device=device, dtype=dtype).eval()

    t_pio_fl_w21, h_pio_fl_w21 = bench_cuda(lambda: pl_fl_pio.encode(bb.f_enc, z_fl_5d, t_phys=1))
    t_pio_fl_sx, h_pio_fl_sx = bench_cuda(lambda: pl_sx_pio.decode(bb.f_dec, pl_fl_pio.encode(bb.f_enc, z_fl_5d, t_phys=1), t_phys=1))
    t_pio_dc_fl, h_pio_dc_fl = bench_cuda(lambda: pl_fl_pio.decode(bb.f_dec, pl_dc_pio.encode(bb.f_enc, z_dc_5d, t_phys=1), t_phys=1))

    pl_fl_gr = FMAdapterPlugin(VAE_SPECS_3D["flux1"], base_dim=256, stem_dim=192, k_t=5, graft_enc="flux4x_wan4x", graft_dec="wan2x_flux2x", graft2x_wide=True).to(device=device, dtype=dtype).eval()
    pl_fl_gr.attach_graft_vae(ad_fl); pl_fl_gr.attach_anchor_vae(ad_w21)
    pl_sx_gr = FMAdapterPlugin(VAE_SPECS_3D["sdxl"], base_dim=256, stem_dim=192, k_t=5, graft_dec="wan2x_sdxl2x").to(device=device, dtype=dtype).eval()
    pl_sx_gr.attach_graft_vae(ad_sx); pl_sx_gr.attach_anchor_vae(ad_w21)
    pl_dc_gr = FMAdapterPlugin(VAE_SPECS_3D["dcae32"], base_dim=256, stem_dim=192, k_t=5, graft_enc="dcae2x_wan4x").to(device=device, dtype=dtype).eval()
    pl_dc_gr.attach_graft_vae(ad_dc); pl_dc_gr.attach_anchor_vae(ad_w21)

    t_gr_fl_w21, h_gr_fl_w21 = bench_cuda(lambda: pl_fl_gr.encode(bb.f_enc, z_fl_5d, t_phys=1))
    t_gr_fl_sx, h_gr_fl_sx = bench_cuda(lambda: pl_sx_gr.decode(bb.f_dec, pl_fl_gr.encode(bb.f_enc, z_fl_5d, t_phys=1), t_phys=1))
    t_gr_dc_fl, h_gr_dc_fl = bench_cuda(lambda: pl_fl_gr.decode(bb.f_dec, pl_dc_gr.encode(bb.f_enc, z_dc_5d, t_phys=1), t_phys=1))

    res["routes_2d_1024"] = {
        "flux->wan21_pixelrt": {"ms": t_prt_fl_w21, "peak_gb": h_prt_fl_w21},
        "flux->wan21_pureio": {"ms": t_pio_fl_w21, "speedup_x": round(t_prt_fl_w21 / t_pio_fl_w21, 2), "peak_gb": h_pio_fl_w21},
        "flux->wan21_fullgraft": {"ms": t_gr_fl_w21, "speedup_x": round(t_prt_fl_w21 / t_gr_fl_w21, 2), "peak_gb": h_gr_fl_w21},
        "flux->sdxl_pixelrt": {"ms": t_prt_fl_sx, "peak_gb": h_prt_fl_sx},
        "flux->sdxl_pureio": {"ms": t_pio_fl_sx, "speedup_x": round(t_prt_fl_sx / t_pio_fl_sx, 2), "peak_gb": h_pio_fl_sx},
        "flux->sdxl_fullgraft": {"ms": t_gr_fl_sx, "speedup_x": round(t_prt_fl_sx / t_gr_fl_sx, 2), "peak_gb": h_gr_fl_sx},
        "dcae32->flux_pixelrt": {"ms": t_prt_dc_fl, "peak_gb": h_prt_dc_fl},
        "dcae32->flux_pureio": {"ms": t_pio_dc_fl, "speedup_x": round(t_prt_dc_fl / t_pio_dc_fl, 2), "peak_gb": h_pio_dc_fl},
        "dcae32->flux_fullgraft": {"ms": t_gr_dc_fl, "speedup_x": round(t_prt_dc_fl / t_gr_dc_fl, 2), "peak_gb": h_gr_dc_fl},
    }
    print("  [2D 1024^2 A800]:", json.dumps(res["routes_2d_1024"], indent=2), flush=True)
    del flux_m, sdxl_m, dcae_m, pl_fl_pio, pl_sx_pio, pl_dc_pio, pl_fl_gr, pl_sx_gr, pl_dc_gr, ad_fl, ad_sx, ad_dc
    torch.cuda.empty_cache()

    # =========================================================================
    # 3. ALL 3D 480x832x33f Routes:
    #    H3->W21 (IO & Graft), H3->W22 (2-hop), H3->HY (2-hop),
    #    LTX-2.3->W21 (Graft), W21->LTX-2.3 (Graft Wide)
    # =========================================================================
    h3_m = AutoencoderKLMiniMaxH3.from_config(json.loads((BENCH / "h3_config.json").read_text())).to(device=device, dtype=dtype).eval()
    wan22_m = AutoencoderKLWan(
        base_dim=160, decoder_base_dim=256, z_dim=48, dim_mult=[1, 2, 4, 4], num_res_blocks=2,
        attn_scales=[], temperal_downsample=[False, True, True], is_residual=True,
        in_channels=12, out_channels=12, patch_size=2, scale_factor_temporal=4, scale_factor_spatial=16,
        latents_mean=[0.0] * 48, latents_std=[1.0] * 48,
    ).to(device=device, dtype=dtype).eval()
    hy_m = AutoencoderKLHunyuanVideo.from_config(HUNYUAN_CFG).to(device=device, dtype=dtype).eval()

    z_h3 = torch.randn(1, 24, 12, 30, 52, device=device, dtype=dtype)
    t_prt_h3_w21, h_prt_h3_w21 = bench_cuda(lambda: wan21_m.encode(h3_m.decode(z_h3).sample[:, :, :33]).latent_dist.mean, warmup=1, iters=4)
    t_prt_h3_w22, h_prt_h3_w22 = bench_cuda(lambda: wan22_m.encode(h3_m.decode(z_h3).sample[:, :, :33]).latent_dist.mean, warmup=1, iters=4)
    t_prt_h3_hy, h_prt_h3_hy = bench_cuda(lambda: hy_m.encode(h3_m.decode(z_h3).sample[:, :, :33]).latent_dist.mean, warmup=1, iters=4)

    ad_h3 = _SimpleAdapter(h3_m, device, dtype)
    prepare_h3_graft_vae(ad_h3, k_layers=18, trim_unused=True)
    ad_w22 = _SimpleAdapter(wan22_m, device, dtype)
    ad_hy = _SimpleAdapter(hy_m, device, dtype)

    pl_h3_pio = FMAdapterPlugin(VAE_SPECS_3D["minimax_h3"], base_dim=256, stem_dim=192, k_t=5, interface_v2=True).to(device=device).eval()
    ctx_pio = get_v4_temporal_align_ctx("minimax_h3", "to_canon", t_phys=33, device=device, k_t=5)
    t_pio_h3_w21, h_pio_h3_w21 = bench_cuda(lambda: torch.amp.autocast("cuda", dtype=dtype).__enter__() or pl_h3_pio.encode(bb.f_enc, z_h3, t_phys=33, align_ctx=ctx_pio), warmup=2, iters=4)

    pl_h3_gr = FMAdapterPlugin(VAE_SPECS_3D["minimax_h3"], base_dim=256, stem_dim=192, k_t=5, graft_enc="h3_vit18_wan4x_t2").to(device=device, dtype=dtype).eval()
    pl_h3_gr.attach_graft_vae(ad_h3); pl_h3_gr.attach_anchor_vae(ad_w21)
    pl_w22_gr = FMAdapterPlugin(VAE_SPECS_3D["wan22"], base_dim=256, stem_dim=192, k_t=5, graft_dec="wan4x_wan22_8x").to(device=device, dtype=dtype).eval()
    pl_w22_gr.attach_graft_vae(ad_w22); pl_w22_gr.attach_anchor_vae(ad_w21)
    pl_hy_gr = FMAdapterPlugin(VAE_SPECS_3D["hunyuan"], base_dim=256, stem_dim=192, k_t=5, graft_dec="wan4x_hunyuan4x").to(device=device, dtype=dtype).eval()
    pl_hy_gr.attach_graft_vae(ad_hy); pl_hy_gr.attach_anchor_vae(ad_w21)

    def _run_h3_w21_gr():
        with torch.amp.autocast("cuda", dtype=dtype):
            return pl_h3_gr.encode(bb.f_enc, z_h3, t_phys=33)

    def _run_h3_w22_gr():
        with torch.amp.autocast("cuda", dtype=dtype):
            u = pl_h3_gr.encode(bb.f_enc, z_h3, t_phys=33)
            return pl_w22_gr.decode(bb.f_dec, u, t_phys=33)

    def _run_h3_hy_gr():
        with torch.amp.autocast("cuda", dtype=dtype):
            u = pl_h3_gr.encode(bb.f_enc, z_h3, t_phys=33)
            return pl_hy_gr.decode(bb.f_dec, u, t_phys=33)

    t_gr_h3_w21, h_gr_h3_w21 = bench_cuda(_run_h3_w21_gr, warmup=1, iters=4)
    t_gr_h3_w22, h_gr_h3_w22 = bench_cuda(_run_h3_w22_gr, warmup=1, iters=4)
    t_gr_h3_hy, h_gr_h3_hy = bench_cuda(_run_h3_hy_gr, warmup=1, iters=4)

    del h3_m, wan22_m, hy_m, ad_h3, ad_w22, ad_hy, pl_h3_pio, pl_h3_gr, pl_w22_gr, pl_hy_gr
    torch.cuda.empty_cache()

    # LTX-2.3 <-> Wan 2.1 (32x, 8f)
    ltx_m = AutoencoderKLLTX2Video.from_config(json.loads((BENCH / "ltx23_config.json").read_text())).to(device=device, dtype=dtype).eval()
    ad_ltx = _SimpleAdapter(ltx_m, device, dtype)
    z_ltx = torch.randn(1, 128, 5, 15, 26, device=device, dtype=dtype)
    z_w21 = torch.randn(1, 16, 9, 60, 104, device=device, dtype=dtype)

    t_prt_ltx_w21, h_prt_ltx_w21 = bench_cuda(lambda: wan21_m.encode(ltx_m.decode(z_ltx).sample[:, :, :33]).latent_dist.mean, warmup=1, iters=4)
    t_prt_w21_ltx, h_prt_w21_ltx = bench_cuda(lambda: ltx_m.encode(wan21_m.decode(z_w21).sample[:, :, :33]).latent_dist.mean, warmup=1, iters=4)

    pl_ltx_gr = FMAdapterPlugin(VAE_SPECS_3D["ltx23"], base_dim=256, stem_dim=192, k_t=5, graft_enc="ltx4x_wan4x_t2", graft_dec="wan4x_ltx4x", ltx_wide=True).to(device=device, dtype=dtype).eval()
    pl_ltx_gr.attach_graft_vae(ad_ltx); pl_ltx_gr.attach_anchor_vae(ad_w21)
    ctx_ltx_e = get_v4_temporal_align_ctx("ltx23", "to_canon", t_phys=33, device=device, k_t=5)
    ctx_ltx_d = get_v4_temporal_align_ctx("ltx23", "from_canon", t_phys=33, device=device, k_t=5)

    def _run_ltx_w21_gr():
        with torch.amp.autocast("cuda", dtype=dtype):
            return pl_ltx_gr.encode(bb.f_enc, z_ltx, t_phys=33, align_ctx=ctx_ltx_e)

    def _run_w21_ltx_gr():
        with torch.amp.autocast("cuda", dtype=dtype):
            return pl_ltx_gr.decode(bb.f_dec, z_w21, t_phys=33, align_ctx=ctx_ltx_d)

    t_gr_ltx_w21, h_gr_ltx_w21 = bench_cuda(_run_ltx_w21_gr, warmup=1, iters=4)
    t_gr_w21_ltx, h_gr_w21_ltx = bench_cuda(_run_w21_ltx_gr, warmup=1, iters=4)

    res["routes_3d_480p_33f"] = {
        "h3->wan21_pixelrt": {"ms": t_prt_h3_w21, "peak_gb": h_prt_h3_w21},
        "h3->wan21_pureio": {"ms": t_pio_h3_w21, "speedup_x": round(t_prt_h3_w21 / t_pio_h3_w21, 2), "peak_gb": h_pio_h3_w21},
        "h3->wan21_fullgraft": {"ms": t_gr_h3_w21, "speedup_x": round(t_prt_h3_w21 / t_gr_h3_w21, 2), "peak_gb": h_gr_h3_w21},
        "h3->wan22_pixelrt": {"ms": t_prt_h3_w22, "peak_gb": h_prt_h3_w22},
        "h3->wan22_fullgraft": {"ms": t_gr_h3_w22, "speedup_x": round(t_prt_h3_w22 / t_gr_h3_w22, 2), "peak_gb": h_gr_h3_w22},
        "h3->hunyuan_pixelrt": {"ms": t_prt_h3_hy, "peak_gb": h_prt_h3_hy},
        "h3->hunyuan_fullgraft": {"ms": t_gr_h3_hy, "speedup_x": round(t_prt_h3_hy / t_gr_h3_hy, 2), "peak_gb": h_gr_h3_hy},
        "ltx23->wan21_pixelrt": {"ms": t_prt_ltx_w21, "peak_gb": h_prt_ltx_w21},
        "ltx23->wan21_fullgraft": {"ms": t_gr_ltx_w21, "speedup_x": round(t_prt_ltx_w21 / t_gr_ltx_w21, 2), "peak_gb": h_gr_ltx_w21},
        "wan21->ltx23_pixelrt": {"ms": t_prt_w21_ltx, "peak_gb": h_prt_w21_ltx},
        "wan21->ltx23_fullgraft": {"ms": t_gr_w21_ltx, "speedup_x": round(t_prt_w21_ltx / t_gr_w21_ltx, 2), "peak_gb": h_gr_w21_ltx},
    }
    print("  [ALL 3D 480p 33f A800]:", json.dumps(res["routes_3d_480p_33f"], indent=2), flush=True)
    out_p = BENCH / "nvidia_a800_benchmark_full.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"COMPLETE NVIDIA A800 BENCHMARK SAVED -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
