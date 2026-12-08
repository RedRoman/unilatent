"""
UniLatent Phase-2 Killer Applications Suite (ALL powered by ONE single frozen 2D+3D Backbone):

  App A: Cloud-to-Edge 452x 23 MB `FlashDecoder` Hot-Swap for Unseen 2.6B `MiniMax-H3`
         (and Known `Wan 2.2` / `CogVideoX`) at 480x832x33f OOD!
  App B: Zero-Decode Spatiotemporal Latent Compositing in Canonical Space U:
         - B1: Unseen 3D `MiniMax-H3` (16x, 17f) + 3D `Wan 2.1` (8x, 4t) -> `Wan 2.1` (480x832 video!)
         - B2: Cross-Modal **Unseen 2D `FLUX.1` (T=1) + 3D `Wan 2.1` (T=33) -> `Wan 2.1`**!
               (Static 2D foreground from unseen 2D VAE composited onto a moving 3D video in U!)
  App C: Zero-Decode Unseen 2D `FLUX.1` -> Frozen `SDXL Base` SDEdit at 1024x1024
         (verifying the unified 2D+3D backbone retains full 2D generative-ecosystem bridge fidelity!).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import lpips
import numpy as np
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from unilatent.data_3d import (
    CL_ROOT,
    VAE_SPECS_3D,
    compute_video_metrics,
    decode_video_latents_bs1,
    get_temporal_align_ctx,
    get_temporal_centers,
    load_3d_vae_decoder,
    load_video_cache,
)
from unilatent.data_and_loss import (
    compute_image_metrics,
    decode_latents_batched,
    load_aligned_cache,
    load_vae_decoder_for_eval,
)
from unilatent.model_3d import VAEPlugin3D

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from run_phase2_unified import load_frozen_backbone_and_known


def save_jpg_strip(frames_chw: List[torch.Tensor], out_path: Path, max_w: int = 1600, quality: int = 88) -> None:
    imgs = []
    for f in frames_chw:
        arr = ((f.float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        imgs.append(arr)
    cat = np.concatenate(imgs, axis=1)
    im = Image.fromarray(cat)
    if im.width > max_w:
        scale = max_w / im.width
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.Resampling.LANCZOS)
    tmp = out_path.with_suffix(".jpg.partial")
    im.save(tmp, format="JPEG", quality=quality, optimize=True)
    tmp.rename(out_path)


def load_onboarded_plugin(ckpt_path: Path, backbone, device: torch.device) -> VAEPlugin3D:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    vae = ck["vae"]
    pl = VAEPlugin3D(VAE_SPECS_3D[vae], backbone, stem_dim=ck["config"]["stem_dim"]).to(device)
    pl.load_state_dict(ck["state"])
    pl.eval().requires_grad_(False)
    return pl


@torch.no_grad()
def run_app_a_flash_hotswap(
    backbone,
    plugins: Dict[str, VAEPlugin3D],
    src_vaes: List[str],
    out_dir: Path,
    device: torch.device,
    lpips_fn: lpips.LPIPS,
) -> Dict:
    """452x Edge 23 MB FlashDecoder Hot-Swap for Unseen MiniMax-H3 & Known 3D VAEs at 480x832x33f."""
    if str(CL_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(CL_ROOT / "scripts"))
    if str(CL_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(CL_ROOT / "src"))
    from cross_latent.adapters import load_vae_adapter
    from phase1b_part1_real_sr import WEIGHTS_PIPE, FlashDecoder, WanVAE

    cache = load_video_cache(sorted(set(src_vaes + ["wan21"])), split="ood_hr", load_pixels=True)
    gt_pix = cache["pixels"].float()
    c_wan = get_temporal_centers("wan21", 33, device)

    wan_vae = WanVAE(vae_pth=str(WEIGHTS_PIPE / "Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"), dtype=torch.bfloat16, device=device)
    wan_vae.model.eval().requires_grad_(False)
    wan_ad = load_vae_adapter("wan21", device=device, dtype=torch.bfloat16)
    wan_mean = torch.tensor(wan_ad.model.config.latents_mean, dtype=torch.float32, device=device).view(1, 16, 1, 1, 1)
    wan_std = torch.tensor(wan_ad.model.config.latents_std, dtype=torch.float32, device=device).view(1, 16, 1, 1, 1)

    flash_dec = FlashDecoder.__new__(FlashDecoder)
    FlashDecoder.__init__(flash_dec, wan_vae, segment=2, weights=WEIGHTS_PIPE / "Flash-VAED/Flash_VAED_Wan.pth")
    flash_dec = flash_dec.to(device).eval().requires_grad_(False)

    def decode_flash(z_raw: torch.Tensor) -> torch.Tensor:
        z_norm = ((z_raw - wan_mean) / wan_std).to(torch.bfloat16)
        if z_norm.shape[2] % 2 == 1:
            z_norm = torch.cat([z_norm, z_norm[:, :, -1:]], dim=2)
        memory, chunks = None, []
        for off in range(0, z_norm.shape[2], 2):
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                rgb, memory = flash_dec(z_norm[:, :, off : off + 2].float(), memory, first=(off == 0))
            chunks.append(rgb.float().cpu())
        return torch.cat(chunks, dim=2)[:, :, :33].clamp(0.0, 1.0) * 2.0 - 1.0

    # Measure FlashDecoder parameter count (23 MB fp32 / 11.5 MB bf16)
    flash_params_m = round(sum(p.numel() for p in flash_dec.parameters()) / 1e6, 2)

    # Oracle Wan2.1 -> FlashDecoder ceiling
    oracle_fl = torch.cat([decode_flash(cache["wan21"][i : i + 1].to(device).float()) for i in range(gt_pix.shape[0])], dim=0)
    results = {
        "flash_decoder_params_m": flash_params_m,
        "wan21_native_flash_ceiling_vs_gt": compute_video_metrics(oracle_fl, gt_pix, lpips_fn),
    }

    for src in src_vaes:
        c_src = get_temporal_centers(src, 33, device)
        ctx_src = get_temporal_align_ctx(src, "to_canon", 33, device)
        recs, ms_bridge, ms_flash = [], [], []
        for i in range(gt_pix.shape[0]):
            zs = cache[src][i : i + 1].to(device, dtype=torch.bfloat16)
            torch.npu.synchronize()
            t0 = time.time()
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u = plugins[src].encode(backbone, zs, src_centers=c_src, t_phys=33, align_ctx=ctx_src)
                zw = plugins["wan21"].decode(backbone, u, tgt_centers=c_wan, t_phys=33)
            torch.npu.synchronize()
            t1 = time.time()
            vf = decode_flash(zw.float())
            torch.npu.synchronize()
            t2 = time.time()
            if i > 0:
                ms_bridge.append((t1 - t0) * 1000.0)
                ms_flash.append((t2 - t1) * 1000.0)
            recs.append(vf)
        rec_all = torch.cat(recs, dim=0)
        m_gt = compute_video_metrics(rec_all, gt_pix, lpips_fn)
        m_or = compute_video_metrics(rec_all, oracle_fl, lpips_fn)
        total_ms = round(float(np.mean(ms_bridge) + np.mean(ms_flash)), 1)
        results[f"{src}->U->wan21_flash"] = {
            "vs_gt": m_gt,
            "vs_wan21_flash_oracle": m_or,
            "bridge_ms": round(float(np.mean(ms_bridge)), 1),
            "flash_decode_ms": round(float(np.mean(ms_flash)), 1),
            "total_ms_33f_480p": total_ms,
        }
        print(
            f"[AppA:FlashHotSwap] {src}->U->FlashDec | vs_GT: PSNR={m_gt['psnr']:.2f} SSIM={m_gt['ssim']:.4f} "
            f"tPSNR={m_gt['tpsnr']:.2f} LP={m_gt['lpips']:.4f} | total={total_ms}ms",
            flush=True,
        )
        # Save visual QC strip (clip 0, frames 0, 16: [GT | Ours FlashHotSwap | Wan2.1 Flash Oracle])
        for f_idx in [0, 16]:
            save_jpg_strip(
                [gt_pix[0, :, f_idx], rec_all[0, :, f_idx], oracle_fl[0, :, f_idx]],
                out_dir / f"appa_flash_{src}_clip0_f{f_idx}.jpg",
            )

    del flash_dec, wan_vae, wan_ad
    gc.collect()
    torch.npu.empty_cache()

    # Benchmark native full decoder latency & param count for honest edge-deployment speedup comparison
    for src in src_vaes:
        try:
            ad_src = load_3d_vae_decoder(src, device=device, dtype=torch.bfloat16)
            dec_mod = getattr(ad_src.model, "decoder", ad_src.model)
            src_dec_params_m = round(sum(p.numel() for p in dec_mod.parameters()) / 1e6, 2)
            src_full_params_m = round(sum(p.numel() for p in ad_src.model.parameters()) / 1e6, 2)
            ms_nat = []
            for i in range(min(4, gt_pix.shape[0])):
                zs = cache[src][i : i + 1].to(device)
                torch.npu.synchronize()
                t0 = time.time()
                _ = ad_src.decode_raw(zs)
                torch.npu.synchronize()
                if i > 0:
                    ms_nat.append((time.time() - t0) * 1000.0)
            nat_ms = round(float(np.mean(ms_nat)), 1)
            entry = results[f"{src}->U->wan21_flash"]
            entry["native_decode_ms_33f_480p"] = nat_ms
            entry["native_decoder_params_m"] = src_dec_params_m
            entry["native_full_vae_params_m"] = src_full_params_m
            entry["end_to_end_speedup_x"] = round(nat_ms / max(entry["total_ms_33f_480p"], 1e-3), 2)
            entry["decoder_param_reduction_x"] = round(src_dec_params_m / max(flash_params_m, 1e-3), 1)
            print(
                f"[AppA:NativeBench] {src}: native_dec={nat_ms}ms ({src_dec_params_m}M dec / {src_full_params_m}M full) "
                f"vs FlashHotSwap={entry['total_ms_33f_480p']}ms ({flash_params_m}M) -> {entry['end_to_end_speedup_x']}x faster, "
                f"{entry['decoder_param_reduction_x']}x smaller!",
                flush=True,
            )
            del ad_src
            gc.collect()
            torch.npu.empty_cache()
        except Exception as e:
            print(f"[AppA:NativeBench] Skipping {src} native timing due to: {e}", flush=True)

    return results


@torch.no_grad()
def run_app_b_3d_and_crossmodal_compositing(
    backbone,
    plugins: Dict[str, VAEPlugin3D],
    out_dir: Path,
    device: torch.device,
    lpips_fn: lpips.LPIPS,
) -> Dict:
    """
    B1: 3D Unseen MiniMax-H3 (16x, 17f) + 3D Wan 2.1 (8x, 4t) -> Wan 2.1 (480x832x33f video!)
    B2: Cross-Modal 2D Unseen FLUX.1 (T=1) + 3D Wan 2.1 (T=33) -> Wan 2.1 (256x256x33f video!)
    """
    results: Dict = {}
    ad_wan = load_3d_vae_decoder("wan21", device=device, dtype=torch.bfloat16)
    c_wan = get_temporal_centers("wan21", 33, device)

    # ---- B1: 3D Unseen MiniMax-H3 + 3D Wan 2.1 -> Wan 2.1 (480x832, 6 pairs) ----
    if "minimax_h3" in plugins:
        cache = load_video_cache(["minimax_h3", "wan21"], split="ood_hr", load_pixels=True)
        gt_pix = cache["pixels"].float()
        c_h3 = get_temporal_centers("minimax_h3", 33, device)
        ctx_h3 = get_temporal_align_ctx("minimax_h3", "to_canon", 33, device)
        h_lat, w_lat = 60, 104
        xx = torch.linspace(0.0, 1.0, w_lat, device=device).view(1, 1, 1, 1, w_lat)
        m_lat = torch.sigmoid((xx - 0.5) * 14.0).expand(1, 1, 9, h_lat, w_lat)
        m_px = F.interpolate(m_lat[:, :, 0], size=(480, 832), mode="bilinear", align_corners=False).unsqueeze(2).cpu()

        preds, gts, times = [], [], []
        for i in range(6):
            j = (i + 3) % gt_pix.shape[0]
            zh3 = cache["minimax_h3"][i : i + 1].to(device, dtype=torch.bfloat16)
            zw2 = cache["wan21"][j : j + 1].to(device, dtype=torch.bfloat16)
            torch.npu.synchronize()
            t0 = time.time()
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u_a = plugins["minimax_h3"].encode(backbone, zh3, src_centers=c_h3, t_phys=33, align_ctx=ctx_h3)
                u_b = plugins["wan21"].encode(backbone, zw2, src_centers=c_wan, t_phys=33)
                u_mix = m_lat.to(u_a.dtype) * u_a + (1.0 - m_lat.to(u_a.dtype)) * u_b
                z_mix = plugins["wan21"].decode(backbone, u_mix, tgt_centers=c_wan, t_phys=33)
            torch.npu.synchronize()
            times.append((time.time() - t0) * 1000.0)
            rec = decode_video_latents_bs1(ad_wan, z_mix.float().cpu(), t_phys=33)
            gt_comp = m_px * gt_pix[i : i + 1] + (1.0 - m_px) * gt_pix[j : j + 1]
            preds.append(rec)
            gts.append(gt_comp)
            if i == 0:
                for f_idx in [0, 16]:
                    save_jpg_strip(
                        [gt_pix[i, :, f_idx], gt_pix[j, :, f_idx], rec[0, :, f_idx], gt_comp[0, :, f_idx]],
                        out_dir / f"appb1_3dcomp_h3_wan21_f{f_idx}.jpg",
                    )
        m_b1 = compute_video_metrics(torch.cat(preds, dim=0), torch.cat(gts, dim=0), lpips_fn)
        m_b1["bridge_ms"] = round(float(np.mean(times[1:])), 1)
        results["b1_3d_unseen_h3_plus_wan21_to_wan21_480p"] = m_b1
        print(f"[AppB1:3DComp] H3+Wan2.1->Wan2.1 (480p,33f): {m_b1}", flush=True)

    # ---- B2: Cross-Modal 2D Unseen FLUX.1 (T=1) + 3D Wan 2.1 (T=33) -> Wan 2.1 (480x832 OOD-HR, 6 distinct pairs!) ----
    if "flux1" in plugins:
        c2d = load_aligned_cache(["flux1"], split="ood", load_pixels=True)
        c3d = load_video_cache(["wan21"], split="ood_hr", load_pixels=True)
        ad_fl = load_vae_decoder_for_eval("flux1", device=device, dtype=torch.bfloat16)
        n_b2 = min(6, c3d["pixels"].shape[0], c2d["pixels"].shape[0])
        x2d_hr = F.interpolate(c2d["pixels"][:n_b2].float(), size=(480, 832), mode="bicubic", align_corners=False).clamp(-1, 1)
        z_fl_hr = torch.cat([ad_fl.encode_raw(x2d_hr[k : k + 1].unsqueeze(2).to(device))[:, :, 0].cpu() for k in range(n_b2)], dim=0)
        del ad_fl
        gc.collect()
        torch.npu.empty_cache()

        h_lat, w_lat = 60, 104
        # Two distinct masks at 480x832: (a) Split-screen 2D FLUX.1 left + 3D Wan 2.1 right, (b) Center picture-in-picture box
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, h_lat, device=device),
            torch.linspace(0.0, 1.0, w_lat, device=device),
            indexing="ij",
        )
        m_split = torch.sigmoid((0.5 - xx) * 14.0)[None, None, None, :, :].expand(1, 1, 9, h_lat, w_lat)
        m_box = (
            torch.sigmoid((xx - 0.25) * 18.0) * torch.sigmoid((0.75 - xx) * 18.0)
            * torch.sigmoid((yy - 0.20) * 18.0) * torch.sigmoid((0.80 - yy) * 18.0)
        )[None, None, None, :, :].expand(1, 1, 9, h_lat, w_lat)

        for m_name, m_lat in [("split", m_split), ("box", m_box)]:
            m_px = F.interpolate(m_lat[:, :, 0], size=(480, 832), mode="bilinear", align_corners=False).unsqueeze(2).cpu()
            preds, gts, times = [], [], []
            for i in range(n_b2):
                j = (i + 1) % c3d["pixels"].shape[0]
                zfl = z_fl_hr[i : i + 1].unsqueeze(2).to(device, dtype=torch.bfloat16)  # T=1 unseen 2D FLUX.1!
                zw = c3d["wan21"][j : j + 1].to(device, dtype=torch.bfloat16)           # T=9 (33f) 3D Wan 2.1!
                torch.npu.synchronize()
                t0 = time.time()
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    u_2d = plugins["flux1"].encode(backbone, zfl, t_phys=1)             # [1, 64, 1, 60, 104]
                    u_2d_rep = u_2d.repeat(1, 1, 9, 1, 1)                               # Static 2D -> 3D in U!
                    u_3d = plugins["wan21"].encode(backbone, zw, src_centers=c_wan, t_phys=33)
                    u_mix = m_lat.to(u_3d.dtype) * u_2d_rep + (1.0 - m_lat.to(u_3d.dtype)) * u_3d
                    z_mix = plugins["wan21"].decode(backbone, u_mix, tgt_centers=c_wan, t_phys=33)
                torch.npu.synchronize()
                times.append((time.time() - t0) * 1000.0)
                rec = decode_video_latents_bs1(ad_wan, z_mix.float().cpu(), t_phys=33)
                fg_vid = x2d_hr[i : i + 1].unsqueeze(2).repeat(1, 1, 33, 1, 1)
                bg_vid = c3d["pixels"][j : j + 1].float()
                gt_comp = m_px * fg_vid + (1.0 - m_px) * bg_vid
                preds.append(rec)
                gts.append(gt_comp)
                if i == 0:
                    for f_idx in [0, 16, 32]:
                        save_jpg_strip(
                            [x2d_hr[i], bg_vid[0, :, f_idx], rec[0, :, f_idx], gt_comp[0, :, f_idx]],
                            out_dir / f"appb2_2dflux_on_3dwan21_{m_name}_f{f_idx}.jpg",
                        )
            m_b2 = compute_video_metrics(torch.cat(preds, dim=0), torch.cat(gts, dim=0), lpips_fn)
            m_b2["bridge_ms"] = round(float(np.mean(times[1:])), 1)
            results[f"b2_crossmodal_2d_flux1_on_3d_wan21_480p_{m_name}"] = m_b2
            print(f"[AppB2:2D-on-3D {m_name}] 2D FLUX.1 + 3D Wan2.1 -> Wan2.1 (480p, 33f): {m_b2}", flush=True)

    del ad_wan
    gc.collect()
    torch.npu.empty_cache()
    return results


@torch.no_grad()
def run_app_c_2d_sdedit(
    backbone,
    plugins: Dict[str, VAEPlugin3D],
    out_dir: Path,
    device: torch.device,
    lpips_fn: lpips.LPIPS,
) -> Dict:
    """Zero-Decode Unseen 2D FLUX.1 -> Frozen SDXL Base SDEdit at 1024x1024 via the Unified 2D+3D Backbone."""
    from diffusers import DDIMScheduler, StableDiffusionXLImg2ImgPipeline

    c2d = load_aligned_cache(["flux1", "sdxl"], split="ood", load_pixels=True)
    n_scenes = 6
    z_fl = c2d["flux1"][:n_scenes]
    gt_px = c2d["pixels"][:n_scenes].float()

    # Translate unseen FLUX.1 -> SDXL in U (zero decode!)
    z_sdxl_ours, ms_ours = [], []
    for i in range(n_scenes):
        zf = z_fl[i : i + 1].unsqueeze(2).to(device, dtype=torch.bfloat16)
        torch.npu.synchronize()
        t0 = time.time()
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            u = plugins["flux1"].encode(backbone, zf, t_phys=1)
            zs = plugins["sdxl"].decode(backbone, u, t_phys=1)
        torch.npu.synchronize()
        if i > 0:
            ms_ours.append((time.time() - t0) * 1000.0)
        z_sdxl_ours.append(zs[:, :, 0].float().cpu())
    z_sdxl_ours = torch.cat(z_sdxl_ours, dim=0)

    # PixelRT baseline: FLUX.1 decode -> SDXL encode
    ad_fl = load_vae_decoder_for_eval("flux1", device=device, dtype=torch.bfloat16)
    ad_sx = load_vae_decoder_for_eval("sdxl", device=device, dtype=torch.bfloat16)
    z_sdxl_prt, ms_prt = [], []
    for i in range(n_scenes):
        torch.npu.synchronize()
        t0 = time.time()
        rgb = ad_fl.decode_raw(z_fl[i : i + 1].unsqueeze(2).to(device))
        zs = ad_sx.encode_raw(rgb)[:, :, 0].float().cpu()
        torch.npu.synchronize()
        if i > 0:
            ms_prt.append((time.time() - t0) * 1000.0)
        z_sdxl_prt.append(zs)
    z_sdxl_prt = torch.cat(z_sdxl_prt, dim=0)
    del ad_fl, ad_sx
    gc.collect()
    torch.npu.empty_cache()

    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        str(CL_ROOT / "models_sdxl_base"),
        torch_dtype=torch.bfloat16,
        variant="fp16",
        use_safetensors=True,
        local_files_only=True,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    scale = pipe.vae.config.scaling_factor

    prompts = [
        "watercolor painting, soft pastel brushstrokes, artistic illustration",
        "cinematic cyberpunk neon lighting at night, rain reflections, moody",
        "vintage 1970s kodachrome film photography, warm golden sunlight",
        "japanese ukiyo-e woodblock print style, crisp outlines, artistic",
        "winter snowstorm scene, frosty atmosphere, crisp cold daylight",
        "oil painting in the style of impressionism, rich textured canvas",
    ]

    def run_sdedit(z_init: torch.Tensor, prompt: str, seed: int) -> torch.Tensor:
        pipe.scheduler.set_timesteps(25, device=device)
        start_idx = int(25 * (1.0 - 0.45))
        timesteps = pipe.scheduler.timesteps[start_idx:]
        g = torch.Generator(device=device).manual_seed(seed)
        noise = torch.randn(z_init.shape, generator=g, device=device, dtype=torch.bfloat16)
        lat = pipe.scheduler.add_noise(z_init.to(device, dtype=torch.bfloat16) * scale, noise, timesteps[:1])
        prompt_embeds, neg_embeds, pooled, neg_pooled = pipe.encode_prompt(
            prompt=prompt, device=device, num_images_per_prompt=1, do_classifier_free_guidance=True,
            negative_prompt="blurry, distorted, low quality",
        )
        cat_embeds = torch.cat([neg_embeds, prompt_embeds], dim=0)
        cat_pooled = torch.cat([neg_pooled, pooled], dim=0)
        add_time_ids = torch.tensor([[1024.0, 1024.0, 0.0, 0.0, 1024.0, 1024.0]], device=device, dtype=torch.bfloat16)
        cat_time_ids = torch.cat([add_time_ids, add_time_ids], dim=0)
        for t in timesteps:
            inp = pipe.scheduler.scale_model_input(torch.cat([lat, lat], dim=0), t)
            pred = pipe.unet(
                inp, t, encoder_hidden_states=cat_embeds,
                added_cond_kwargs={"text_embeds": cat_pooled, "time_ids": cat_time_ids}, return_dict=False,
            )[0]
            u_p, c_p = pred.chunk(2)
            lat = pipe.scheduler.step(u_p + 7.5 * (c_p - u_p), t, lat, return_dict=False)[0]
        img = pipe.vae.decode((lat / scale).to(torch.bfloat16), return_dict=False)[0].float().cpu()
        return img.clamp(-1.0, 1.0)

    ours_imgs, prt_imgs = [], []
    for i in range(n_scenes):
        o = run_sdedit(z_sdxl_ours[i : i + 1], prompt=prompts[i], seed=1234 + i)
        p = run_sdedit(z_sdxl_prt[i : i + 1], prompt=prompts[i], seed=1234 + i)
        ours_imgs.append(o)
        prt_imgs.append(p)
        if i < 3:
            save_jpg_strip([gt_px[i], o[0], p[0]], out_dir / f"appc_unified_sdedit_flux1_to_sdxl_{i}.jpg")

    del pipe
    gc.collect()
    torch.npu.empty_cache()

    m = compute_image_metrics(torch.cat(ours_imgs, dim=0), torch.cat(prt_imgs, dim=0), lpips_fn, device, batch_size=2)
    m["ours_bridge_ms"] = round(float(np.mean(ms_ours)), 1)
    m["pixelrt_ms"] = round(float(np.mean(ms_prt)), 1)
    m["speedup_x"] = round(float(np.mean(ms_prt) / max(np.mean(ms_ours), 1e-3)), 2)
    print(f"[AppC:UnifiedSDEdit] Unseen FLUX.1 -> Frozen SDXL Base (1024^2): {m}", flush=True)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrain-dir", required=True)
    ap.add_argument("--h3-plugin", default="")
    ap.add_argument("--flux-plugin", default="")
    ap.add_argument("--ltx-plugin", default="")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    device = torch.device("npu:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    backbone, plugins, _ = load_frozen_backbone_and_known(Path(args.pretrain_dir), device)
    if args.h3_plugin and Path(args.h3_plugin).exists():
        plugins["minimax_h3"] = load_onboarded_plugin(Path(args.h3_plugin), backbone, device)
    if args.flux_plugin and Path(args.flux_plugin).exists():
        plugins["flux1"] = load_onboarded_plugin(Path(args.flux_plugin), backbone, device)
    if args.ltx_plugin and Path(args.ltx_plugin).exists():
        plugins["ltx23"] = load_onboarded_plugin(Path(args.ltx_plugin), backbone, device)

    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    src_flash = [v for v in ["minimax_h3", "ltx23", "wan22", "cogvideox"] if v in plugins]
    summary = {
        "app_a_flash_hotswap": run_app_a_flash_hotswap(backbone, plugins, src_flash, out_dir, device, lpips_fn),
        "app_b_compositing": run_app_b_3d_and_crossmodal_compositing(backbone, plugins, out_dir, device, lpips_fn),
    }
    if "flux1" in plugins:
        summary["app_c_2d_sdedit"] = run_app_c_2d_sdedit(backbone, plugins, out_dir, device, lpips_fn)

    tmp = out_dir / "phase2_apps_summary.json.partial"
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.rename(out_dir / "phase2_apps_summary.json")
    print("[Phase-2 Apps] ALL DONE! Summary saved.", flush=True)


if __name__ == "__main__":
    main()
