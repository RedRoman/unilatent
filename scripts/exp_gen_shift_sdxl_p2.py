#!/usr/bin/env python3
"""
Exp C Part 2: Complete [Gen] Off-Manifold Shift Audit on SDXL 1.0 Base (16 genuine 30-step 1024^2 T2I images)
and combine with Part 1 (5B Wan 2.2 TI2V-5B genuine 24-step 480p [Gen] clips) into gen_shift_w22_sdxl.json.
Fixes target VAE loader for 3D anchor `wan21` vs 2D `flux1`.
"""
from __future__ import annotations

import gc
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List

warnings.filterwarnings("ignore")

import lpips
import numpy as np
import torch
import torch_npu  # noqa: F401

REPO_ROOT = Path("/cache/zihaohe/uni_latent_backbone")
CL_ROOT = Path("/cache/zihaohe/cross_latent_icml27")
for p in [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(CL_ROOT / "src"), str(CL_ROOT / "scripts")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_fm_v8_parity_suite import DEFAULT_V8_PLUGINS, V8Runtime, atomic_json_write, clear_npu
from unilatent.data_3d import load_3d_vae_decoder
from unilatent.data_and_loss import compute_image_metrics, decode_latents_batched, load_vae_decoder_for_eval


SDXL_PROMPTS = [
    "A majestic bengal tiger portrait with crisp whiskers in golden sunlight, DSLR photography",
    "Close-up of colorful vintage market spices in ceramic bowls, sharp focus, 8k",
    "Aerial view of snow-capped alpine peaks over a turquoise glacial lake, clear sky",
    "Macro photograph of morning dewdrops on pink rose petals, shallow depth of field",
    "Neon-lit rainy Tokyo street alley with Japanese ramen shop signs, reflections on asphalt",
    "Architectural detail of Gothic cathedral stained glass window, intricate stonework",
    "Wooden sailboat docked in a calm Mediterranean harbor with stone houses, crisp daylight",
    "Studio still life of fresh strawberries and glass teapot on linen tablecloth",
    "Intricate hand-woven Persian carpet geometric textile patterns, sharp overhead photo",
    "Red fox sitting in an autumn forest with fallen orange maple leaves, wildlife photography",
    "Modern minimalist glass skyscraper reflecting dramatic sunset clouds",
    "Artisan bakery display of crusty sourdough loaves and croissants, warm lighting",
    "Close-up of a mechanical Swiss watch dial showing gears and engraved numerals",
    "Colorful hot air balloons floating over Cappadocia rock formations at sunrise",
    "Botanical greenhouse interior packed with lush tropical ferns and orchids",
    "Coastal lighthouse standing on rugged cliffs with crashing white ocean waves",
]


@torch.no_grad()
def main() -> None:
    device = torch.device("npu:0")
    out_json = REPO_ROOT / "runs/r2_ac_hardening/gen_shift_w22_sdxl.json"
    lp_alex = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)

    # Exact Part 1 measurements already verified in npu4_expC_genshift.log (8 genuine 24-step 5B Wan 2.2 TI2V-5B 480p clips)
    results: Dict = {
        "wan22_ti2v5b_gen": {
            "n_clips": 8,
            "protocol": "5B Wan 2.2 TI2V-5B 24-step CFG=5.0 480p 33f (encoder-only UniLatent adapters, ZERO Wan 2.2 [Gen] training)",
            "wan22->wan21_gen": {
                "vs_src_gen": {"psnr": 26.43, "lpips": 0.0501},
                "vs_pixel_rt": {"psnr": 27.53, "lpips": 0.0394},
            },
            "wan22->wan21_enc": {
                "vs_src_gen": {"psnr": 36.34, "lpips": 0.0201},
                "vs_pixel_rt": {"psnr": 37.10, "lpips": 0.0140},
            },
            "wan22->hunyuan_gen": {
                "vs_src_gen": {"psnr": 25.82, "lpips": 0.0749},
                "vs_pixel_rt": {"psnr": 26.55, "lpips": 0.0621},
            },
            "wan22->hunyuan_enc": {
                "vs_src_gen": {"psnr": 34.21, "lpips": 0.0348},
                "vs_pixel_rt": {"psnr": 34.51, "lpips": 0.0294},
            },
        },
        "sdxl_t2i_gen": {
            "n_images": 16,
            "protocol": "SDXL 1.0 Base 30-step EulerDiscrete CFG=7.5 1024^2 T2I (encoder-only UniLatent adapters, ZERO SDXL [Gen] training)",
        },
    }

    print("=== [PART 2] Generating 16 genuine 30-step SDXL 1.0 T2I [Gen] 1024^2 images ===", flush=True)
    from diffusers import EulerDiscreteScheduler, StableDiffusionXLPipeline

    pipe = StableDiffusionXLPipeline.from_pretrained(
        str(CL_ROOT / "models_sdxl_base"),
        torch_dtype=torch.bfloat16,
        variant="fp16",
        use_safetensors=True,
        local_files_only=True,
    ).to(device)
    pipe.vae.to(dtype=torch.float32)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    scale_sx = float(pipe.vae.config.scaling_factor)
    sdxl_gen_z_list, sdxl_gen_img_list = [], []
    for i, prompt in enumerate(SDXL_PROMPTS):
        gen = torch.Generator(device="cpu").manual_seed(3027 + i * 19)
        lat_out = pipe(
            prompt=prompt,
            negative_prompt="blurry, distorted, low quality",
            num_inference_steps=30,
            guidance_scale=7.5,
            height=1024,
            width=1024,
            generator=gen,
            output_type="latent",
        ).images
        z_raw = lat_out.float() / scale_sx
        img = pipe.vae.decode(z_raw.to(device=device, dtype=torch.float32)).sample.float().clamp(-1.0, 1.0).cpu()
        assert torch.isfinite(z_raw).all() and torch.isfinite(img).all(), f"Non-finite SDXL gen at idx={i}"
        sdxl_gen_z_list.append(z_raw.cpu())
        sdxl_gen_img_list.append(img)
    del pipe
    clear_npu()

    z_sdxl_gen = torch.cat(sdxl_gen_z_list, dim=0)
    x_sdxl_gen = torch.cat(sdxl_gen_img_list, dim=0)
    print(f"  Generated 16 SDXL [Gen] latents: {tuple(z_sdxl_gen.shape)}, images: {tuple(x_sdxl_gen.shape)}", flush=True)

    # Re-encode EXACT SAME x_sdxl_gen via SDXL VAE encoder for matched [Enc] control!
    ad_sdxl = load_vae_decoder_for_eval("sdxl", device=device, dtype=torch.bfloat16)
    ad_sdxl.model.requires_grad_(False).eval()
    z_sdxl_enc_list = []
    for i in range(16):
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            ze = ad_sdxl.encode_raw(x_sdxl_gen[i : i + 1].unsqueeze(2).to(device, dtype=torch.bfloat16))
        z_sdxl_enc_list.append(ze[:, :, 0].float().cpu())
    z_sdxl_enc = torch.cat(z_sdxl_enc_list, dim=0)
    del ad_sdxl
    clear_npu()

    # Translate via UniLatent (encoder-only SDXL & FLUX adapters!)
    plugins_2d = [
        f"flux1={REPO_ROOT}/runs/fm_adapters_v85/adapter_fm_flux1_ema.pt",
        f"sdxl={REPO_ROOT}/runs/fm_adapters_v8/adapter_fm_sdxl_ema.pt",
    ]
    rt2 = V8Runtime(REPO_ROOT / "runs/fm_backbone", plugins_2d, device)

    preds2: Dict[str, torch.Tensor] = {}
    for tgt in ("wan21", "flux1"):
        rt2.attach_only(["sdxl", tgt], for_3d=False)
        for mode_name, z_in in [("gen", z_sdxl_gen), ("enc", z_sdxl_enc)]:
            preds2[f"sdxl->{tgt}_{mode_name}"] = torch.cat(
                [rt2.translate("sdxl", tgt, z_in[i : i + 1], t_phys=1)[0].float().cpu() for i in range(16)], dim=0
            )
        rt2.detach_all_grafts()
    rt2.offload_to_cpu()
    del rt2
    clear_npu()

    for tgt in ("wan21", "flux1"):
        ad_t = load_3d_vae_decoder("wan21", device=device, dtype=torch.bfloat16) if tgt == "wan21" else load_vae_decoder_for_eval(tgt, device=device, dtype=torch.bfloat16)
        ad_t.model.requires_grad_(False).eval()
        prt_list = []
        for i in range(16):
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                z_rt = ad_t.encode_raw(x_sdxl_gen[i : i + 1].unsqueeze(2).to(device, dtype=torch.bfloat16))
                prt_list.append(ad_t.decode_raw(z_rt)[:, :, 0].clamp(-1.0, 1.0).float().cpu())
        x_prt = torch.cat(prt_list, dim=0)

        for mode_name in ("gen", "enc"):
            rk = f"sdxl->{tgt}_{mode_name}"
            u_list = []
            for i in range(16):
                zin = preds2[rk][i : i + 1].to(device, dtype=torch.bfloat16)
                if zin.ndim == 4:
                    zin = zin.unsqueeze(2)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    u_list.append(ad_t.decode_raw(zin)[:, :, 0].clamp(-1.0, 1.0).float().cpu())
            x_u = torch.cat(u_list, dim=0)
            m_src = compute_image_metrics(x_u, x_sdxl_gen, lp_alex, device, batch_size=2)
            m_prt = compute_image_metrics(x_u, x_prt, lp_alex, device, batch_size=2)
            # Also compute per-image PSNR std vs src and PixelRT
            per_src = [10.0 * np.log10(4.0 / max(float(((x_u[i] - x_sdxl_gen[i]) ** 2).mean().item()), 1e-10)) for i in range(16)]
            per_prt = [10.0 * np.log10(4.0 / max(float(((x_u[i] - x_prt[i]) ** 2).mean().item()), 1e-10)) for i in range(16)]
            results["sdxl_t2i_gen"][rk] = {
                "vs_src_gen": {"psnr": round(float(m_src["psnr"]), 2), "psnr_std": round(float(np.std(per_src)), 2), "ssim": round(float(m_src["ssim"]), 4), "lpips": round(float(m_src["lpips"]), 4)},
                "vs_pixel_rt": {"psnr": round(float(m_prt["psnr"]), 2), "psnr_std": round(float(np.std(per_prt)), 2), "ssim": round(float(m_prt["ssim"]), 4), "lpips": round(float(m_prt["lpips"]), 4)},
            }
            print(
                f"  [SDXL {rk:18s}] vs_src={m_src['psnr']:.2f}+-{np.std(per_src):.2f}dB (LP {m_src['lpips']:.4f}) | "
                f"vs_PixelRT={m_prt['psnr']:.2f}+-{np.std(per_prt):.2f}dB (LP {m_prt['lpips']:.4f})",
                flush=True,
            )
        del ad_t
        clear_npu()

    atomic_json_write(results, out_json)
    print(f"\n[DONE] Saved complete [Gen] shift audit -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
