#!/usr/bin/env python3
"""Render rich, diverse, borderless high-aesthetic visual showcase PNGs from exact frozen UniLatent v8.5.

Strictly inference-only using the exact v8.5 merged-LoRA checkpoints.
Outputs clean borderless PNGs + exact per-tile PSNR/LPIPS JSON metadata under --out-dir.

Lanes:
  --lane 2d : 6 brand-new curated 1024^2 domains (6x6 routes) + App 4A SDXL SDEdit
              (Cappadocia Balloons + Red Bridge) + App 4B SDXL Inpaint (Fjord Bridge)
              + App 5A 8x 2D Compression (Camel Caravan + Blue Glacier)
  --lane 3d : 6 brand-new dynamic curated 480p videos (5-frame temporal strips t=0,8,16,24,32)
              + InsAVE-4 multi-clip (00052, 00208, 00256)
              + App 1 23MB FlashDecoder (Harbor Boats + Fashion Floral)
              + App 2 UltraFlash 1K SR [Enc] (Artisan Crafts + City Cranes)
              + App 4C 3D->2D Cross-Frame V2V SD 2.1 (Fashion Floral)
              + App 5B 4x 3D Compression (Highway Clouds)
              + App 6 Native U-Compositing (3D+3D & Cross-Modal 2D+3D on vibrant scenes!)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import eval_fm_v8_parity_suite as ps  # noqa: E402
from eval_fm_v8_parity_suite import (  # noqa: E402
    CL_ROOT,
    CURATED_DIR,
    INSAVE_DIR,
    V8Runtime,
    atomic_json_write,
    clear_npu,
    compute_image_metrics,
    compute_video_metrics,
    decode_latents_batched,
    decode_video_latents_bs1,
    load_3d_vae_decoder,
    load_curated_image,
    load_curated_video,
    load_vae_decoder_for_eval,
)
import lpips  # noqa: E402


def save_png(chw: torch.Tensor, path: Path, max_w: int | None = None) -> None:
    """Save [-1, 1] CHW tensor as crisp borderless RGB PNG atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    x = ((chw.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
    arr = x.permute(1, 2, 0).numpy()
    im = Image.fromarray(arr)
    if max_w is not None and im.width > max_w:
        nh = int(round(im.height * (max_w / im.width)))
        im = im.resize((max_w, nh), Image.Resampling.LANCZOS)
    tmp = path.with_suffix(".png.partial")
    im.save(tmp, format="PNG")
    tmp.replace(path)


def crop_highest_detail(chw_gt: torch.Tensor, crop_sz: int = 384) -> Tuple[int, int]:
    """Locate a crisp high-gradient 1:1 patch avoiding border edges."""
    _, h, w = chw_gt.shape
    gray = chw_gt.float().mean(dim=0)
    gx = (gray[:, 1:] - gray[:, :-1]).abs()
    gy = (gray[1:, :] - gray[:-1, :]).abs()
    grad = gx[:-1, :] + gy[:, :-1]
    best_s, best_yx = -1.0, ((h - crop_sz) // 2, (w - crop_sz) // 2)
    margin = 48
    step = 64
    for y in range(margin, max(margin + 1, h - crop_sz - margin), step):
        for x in range(margin, max(margin + 1, w - crop_sz - margin), step):
            s = float(grad[y : y + crop_sz, x : x + crop_sz].mean().item())
            if s > best_s:
                best_s = s
                best_yx = (y, x)
    return best_yx


@torch.no_grad()
def run_lane_2d(rt: V8Runtime, out_dir: Path, lp_alex: lpips.LPIPS) -> None:
    meta: Dict = {"gallery_2d_1024": {}, "app5a_8x_2d": {}, "app4a_sdxl_sdedit": {}, "app4b_sdxl_inpaint": {}}
    img_dir = CURATED_DIR / "images"

    # 1. Six brand-new high-aesthetic 1024^2 curated scenes + 3 scenes for App 4B/5A
    gal_names = [
        "p07_rainbow_parrots",
        "p03_red_bridge",
        "p05_wave_surfer",
        "p02_embroidered_dress",
        "p09_orange_tulips",
        "p15_cappadocia_balloons",
    ]
    extra_names = ["p04_fjord_bridge", "p06_camel_caravan", "p10_blue_glacier"]
    all_names = [n for n in gal_names + extra_names if (img_dir / f"{n}.jpg").exists()]
    print(f"[Lane-2D] Loading {len(all_names)} curated 1024^2 images: {all_names}", flush=True)
    imgs = {n: load_curated_image(img_dir / f"{n}.jpg", (1024, 1024)) for n in all_names}

    # Encode all needed 2D VAEs once
    vaes_2d = ["flux1", "dcae32", "sdxl", "sd21", "wan21"]
    z2d: Dict[str, Dict[str, torch.Tensor]] = {v: {} for v in vaes_2d}
    ora2d: Dict[str, Dict[str, torch.Tensor]] = {v: {} for v in ["flux1"]}
    for v in vaes_2d:
        ad = load_3d_vae_decoder("wan21", device=rt.device, dtype=torch.bfloat16) if v == "wan21" else load_vae_decoder_for_eval(v, device=rt.device, dtype=torch.bfloat16)
        for n in all_names:
            x5 = imgs[n].unsqueeze(2).to(rt.device, dtype=torch.bfloat16)
            z = ad.encode_raw(x5)[:, :, 0].float().cpu()
            z2d[v][n] = z
            if v == "flux1" and n in ("p06_camel_caravan", "p10_blue_glacier"):
                ora2d["flux1"][n] = ad.decode_raw(z.unsqueeze(2).to(rt.device, dtype=torch.bfloat16))[:, :, 0].float().clamp(-1, 1).cpu()
        del ad
        clear_npu()

    # Save GT full & 1:1 high-detail crops
    g2_dir = out_dir / "gallery_2d"
    crop_boxes: Dict[str, Tuple[int, int]] = {}
    for n in gal_names:
        y0, x0 = crop_highest_detail(imgs[n][0], 384)
        crop_boxes[n] = (y0, x0)
        save_png(imgs[n][0], g2_dir / f"{n}_gt_full.png", max_w=640)
        save_png(imgs[n][0, :, y0 : y0 + 384, x0 : x0 + 384], g2_dir / f"{n}_gt_crop.png")
        meta["gallery_2d_1024"][n] = {"crop_yx": [y0, x0], "routes": {}}

    # Translate gallery routes
    routes_2d = [
        ("flux1", "wan21"),
        ("flux1", "dcae32"),
        ("flux1", "sdxl"),
        ("dcae32", "flux1"),
        ("sd21", "flux1"),
    ]
    for src, tgt in routes_2d:
        rt.attach_only([src, tgt], for_3d=False)
        preds = {}
        for n in gal_names:
            zp, _ = rt.translate(src, tgt, z2d[src][n], t_phys=1)
            preds[n] = zp.float().cpu()
        ad_t = (
            rt.attached_vaes.get("__anchor_wan21__")
            if tgt == "wan21"
            else rt.attached_vaes.get(tgt)
        )
        need_del = False
        if ad_t is None:
            ad_t = load_3d_vae_decoder("wan21", device=rt.device, dtype=torch.bfloat16) if tgt == "wan21" else load_vae_decoder_for_eval(tgt, device=rt.device, dtype=torch.bfloat16)
            need_del = True
        for n in gal_names:
            rec = ad_t.decode_raw(preds[n].unsqueeze(2).to(rt.device, dtype=torch.bfloat16))[:, :, 0].float().clamp(-1, 1).cpu()
            m = compute_image_metrics(rec, imgs[n], lp_alex, rt.device, batch_size=1)
            meta["gallery_2d_1024"][n]["routes"][f"{src}->{tgt}"] = m
            y0, x0 = crop_boxes[n]
            save_png(rec[0], g2_dir / f"{n}_{src}_to_{tgt}_full.png", max_w=640)
            save_png(rec[0, :, y0 : y0 + 384, x0 : x0 + 384], g2_dir / f"{n}_{src}_to_{tgt}_crop.png")
            print(f"  [2D-Gal] {n:24s} {src}->{tgt}: PSNR={m['psnr']:.2f} LP={m['lpips']:.4f}", flush=True)
        if need_del:
            del ad_t
        rt.detach_all_grafts()

    # 2. App 5A: 8x 2D Zero-Decode Compression on p06_camel_caravan & p10_blue_glacier
    a5_dir = out_dir / "app5a_2d"
    rt.attach_only(["flux1", "dcae32"], for_3d=False)
    ad_fl = rt.attached_vaes.get("flux1") or load_vae_decoder_for_eval("flux1", device=rt.device, dtype=torch.bfloat16)
    for n in ["p06_camel_caravan", "p10_blue_glacier"]:
        if n not in imgs:
            continue
        zd, _ = rt.translate("flux1", "dcae32", z2d["flux1"][n], t_phys=1)
        zf_back, _ = rt.translate("dcae32", "flux1", zd, t_phys=1)
        rec = ad_fl.decode_raw(zf_back.unsqueeze(2).to(rt.device, dtype=torch.bfloat16))[:, :, 0].float().clamp(-1, 1).cpu()
        m_gt = compute_image_metrics(rec, imgs[n], lp_alex, rt.device, batch_size=1)
        m_or = compute_image_metrics(rec, ora2d["flux1"][n], lp_alex, rt.device, batch_size=1)
        meta["app5a_8x_2d"][n] = {"vs_gt": m_gt, "vs_oracle": m_or}
        save_png(imgs[n][0], a5_dir / f"{n}_gt.png", max_w=640)
        save_png(rec[0], a5_dir / f"{n}_ours_8x.png", max_w=640)
        save_png(ora2d["flux1"][n][0], a5_dir / f"{n}_oracle.png", max_w=640)
        print(f"  [App5A] {n}: GT={m_gt['psnr']:.2f}/LP={m_gt['lpips']:.4f}", flush=True)
    rt.detach_all_grafts()

    # 3. App 4A & 4B: Frozen SDXL 1024^2 SDEdit (p15_cappadocia_balloons, p03_red_bridge) & Inpaint (p04_fjord_bridge)
    ed_scenes = [
        ("p15_cappadocia_balloons", "Studio Ghibli inspired hand-painted anime scenery, vivid crisp colors, clean linework", 2027),
        ("p03_red_bridge", "Oil painting style, rich impasto brushwork, warm dramatic museum lighting, masterpiece", 2044),
    ]
    inp_scene = ("p04_fjord_bridge", "A classic red wooden sailing yacht gliding smoothly across the calm blue fjord water, photorealistic, matching reflections", 3027)

    # Pre-translate FLUX->SDXL & DC-AE->SDXL + PixelRT references
    rt.attach_only(["flux1", "dcae32", "sdxl"], for_3d=False)
    z_fl2sx, z_dc2sx = {}, {}
    for n in [s[0] for s in ed_scenes] + [inp_scene[0]]:
        z_fl2sx[n] = rt.translate("flux1", "sdxl", z2d["flux1"][n], t_phys=1)[0].float().cpu()
        z_dc2sx[n] = rt.translate("dcae32", "sdxl", z2d["dcae32"][n], t_phys=1)[0].float().cpu()
    rt.offload_to_cpu()

    ad_fl = load_vae_decoder_for_eval("flux1", device=rt.device, dtype=torch.bfloat16)
    ad_dc = load_vae_decoder_for_eval("dcae32", device=rt.device, dtype=torch.bfloat16)
    ad_sx = load_vae_decoder_for_eval("sdxl", device=rt.device, dtype=torch.bfloat16)
    z_fl2sx_rt, z_dc2sx_rt = {}, {}
    for n in [s[0] for s in ed_scenes] + [inp_scene[0]]:
        z_fl2sx_rt[n] = ad_sx.encode_raw(ad_fl.decode_raw(z2d["flux1"][n].unsqueeze(2).to(rt.device, dtype=torch.bfloat16)).clamp(-1, 1))[:, :, 0].float().cpu()
        z_dc2sx_rt[n] = ad_sx.encode_raw(ad_dc.decode_raw(z2d["dcae32"][n].unsqueeze(2).to(rt.device, dtype=torch.bfloat16)).clamp(-1, 1))[:, :, 0].float().cpu()
    del ad_fl, ad_dc, ad_sx
    clear_npu()

    sdxl_candidates = [
        CL_ROOT / "models_sdxl_base",
        Path("/cache/zihaohe/temporal_face_illusion/models_sdxl_base"),
        Path("/cache/zihaohe/models_sdxl_base"),
    ]
    sdxl_path = next((p for p in sdxl_candidates if p.exists()), None)
    if sdxl_path is not None:
        from diffusers import EulerDiscreteScheduler, StableDiffusionXLImg2ImgPipeline

        print(f"[Lane-2D] Loading Frozen SDXL 1.0 Base from {sdxl_path}...", flush=True)
        pipe_xl = StableDiffusionXLImg2ImgPipeline.from_pretrained(
            str(sdxl_path), torch_dtype=torch.bfloat16, variant="fp16", use_safetensors=True, local_files_only=True
        ).to(rt.device)
        pipe_xl.scheduler = EulerDiscreteScheduler.from_config(pipe_xl.scheduler.config)
        pipe_xl.vae.to(dtype=torch.float32)
        sf_xl = float(pipe_xl.vae.config.scaling_factor)

        def _sdedit_xl(z_raw4: torch.Tensor, prompt: str, strength: float, steps: int, seed: int) -> torch.Tensor:
            pipe_xl.scheduler.set_timesteps(steps, device=rt.device)
            t_st = max(steps - min(int(steps * strength), steps), 0)
            t_steps = pipe_xl.scheduler.timesteps[t_st:]
            pe, npe, pp, npp = pipe_xl.encode_prompt(
                prompt=prompt, device=rt.device, num_images_per_prompt=1,
                do_classifier_free_guidance=True, negative_prompt="blurry, low quality, distorted, artifacts"
            )
            add_t = torch.tensor([[1024, 1024, 0, 0, 1024, 1024]], device=rt.device, dtype=pe.dtype)
            added = {"text_embeds": torch.cat([npp, pp], dim=0), "time_ids": torch.cat([add_t, add_t], dim=0)}
            emb = torch.cat([npe, pe], dim=0)
            gen = torch.Generator(device="cpu").manual_seed(seed)
            noise = torch.randn(z_raw4.shape, generator=gen, dtype=torch.float32).to(rt.device, dtype=torch.bfloat16)
            lat = pipe_xl.scheduler.add_noise((z_raw4.to(rt.device) * sf_xl).to(torch.bfloat16), noise, t_steps[:1])
            for t in t_steps:
                inp = pipe_xl.scheduler.scale_model_input(torch.cat([lat, lat], dim=0), t)
                np_out = pipe_xl.unet(inp, t, encoder_hidden_states=emb, added_cond_kwargs=added).sample
                u_p, c_p = np_out.chunk(2)
                lat = pipe_xl.scheduler.step(u_p + 7.5 * (c_p - u_p), t, lat).prev_sample
            return pipe_xl.vae.decode(lat.float() / sf_xl).sample.clamp(-1.0, 1.0).cpu()

        def _inpaint_xl(z_raw4: torch.Tensor, mask128: torch.Tensor, prompt: str, steps: int, seed: int) -> torch.Tensor:
            pipe_xl.scheduler.set_timesteps(steps, device=rt.device)
            t_steps = pipe_xl.scheduler.timesteps
            pe, npe, pp, npp = pipe_xl.encode_prompt(
                prompt=prompt, device=rt.device, num_images_per_prompt=1,
                do_classifier_free_guidance=True, negative_prompt="blurry, low quality, distorted, artifacts"
            )
            add_t = torch.tensor([[1024, 1024, 0, 0, 1024, 1024]], device=rt.device, dtype=pe.dtype)
            added = {"text_embeds": torch.cat([npp, pp], dim=0), "time_ids": torch.cat([add_t, add_t], dim=0)}
            emb = torch.cat([npe, pe], dim=0)
            gen = torch.Generator(device="cpu").manual_seed(seed)
            z0_s = (z_raw4.to(rt.device) * sf_xl).to(torch.bfloat16)
            noise = torch.randn(z0_s.shape, generator=gen, dtype=torch.float32).to(rt.device, dtype=torch.bfloat16)
            lat = noise * pipe_xl.scheduler.init_noise_sigma
            m = mask128.to(rt.device, dtype=torch.bfloat16)
            for i_t, t in enumerate(t_steps):
                inp = pipe_xl.scheduler.scale_model_input(torch.cat([lat, lat], dim=0), t)
                np_out = pipe_xl.unet(inp, t, encoder_hidden_states=emb, added_cond_kwargs=added).sample
                u_p, c_p = np_out.chunk(2)
                lat = pipe_xl.scheduler.step(u_p + 8.0 * (c_p - u_p), t, lat).prev_sample
                if i_t < len(t_steps) - 1:
                    z_bg = pipe_xl.scheduler.add_noise(z0_s, noise, t_steps[i_t + 1 : i_t + 2])
                    lat = m * lat + (1.0 - m) * z_bg
                else:
                    lat = m * lat + (1.0 - m) * z0_s
            return pipe_xl.vae.decode(lat.float() / sf_xl).sample.clamp(-1.0, 1.0).cpu()

        a4_dir = out_dir / "app4_sdxl"
        for n, pr, sd in ed_scenes:
            ou_fl = _sdedit_xl(z_fl2sx[n], pr, 0.45, 30, sd)
            rt_fl = _sdedit_xl(z_fl2sx_rt[n], pr, 0.45, 30, sd)
            ou_dc = _sdedit_xl(z_dc2sx[n], pr, 0.45, 30, sd)
            m_fl = compute_image_metrics(ou_fl, rt_fl, lp_alex, rt.device, batch_size=1)
            meta["app4a_sdxl_sdedit"][n] = {"flux_vs_pixelrt": m_fl, "prompt": pr}
            save_png(imgs[n][0], a4_dir / f"{n}_gt.png", max_w=640)
            save_png(rt_fl[0], a4_dir / f"{n}_pixelrt_sdedit.png", max_w=640)
            save_png(ou_fl[0], a4_dir / f"{n}_flux_to_sdxl_sdedit.png", max_w=640)
            save_png(ou_dc[0], a4_dir / f"{n}_dcae_to_sdxl_sdedit.png", max_w=640)
            print(f"  [App4A] {n} FLUX->SDXL SDEdit vs PixelRT: PSNR={m_fl['psnr']:.2f} LP={m_fl['lpips']:.4f}", flush=True)

        # Inpainting on lower-center fjord water (y=68..120, x=36..92 in 128x128 latent!)
        n, pr, sd = inp_scene
        mask128 = torch.zeros((1, 1, 128, 128), dtype=torch.float32)
        mask128[:, :, 64:118, 34:94] = 1.0
        ou_in = _inpaint_xl(z_fl2sx[n], mask128, pr, 30, sd)
        rt_in = _inpaint_xl(z_fl2sx_rt[n], mask128, pr, 30, sd)
        m_in = compute_image_metrics(ou_in, rt_in, lp_alex, rt.device, batch_size=1)
        meta["app4b_sdxl_inpaint"][n] = {"flux_vs_pixelrt": m_in, "prompt": pr}
        save_png(imgs[n][0], a4_dir / f"{n}_gt.png", max_w=640)
        save_png(rt_in[0], a4_dir / f"{n}_pixelrt_inpaint.png", max_w=640)
        save_png(ou_in[0], a4_dir / f"{n}_flux_to_sdxl_inpaint.png", max_w=640)
        print(f"  [App4B] {n} FLUX->SDXL Inpaint vs PixelRT: PSNR={m_in['psnr']:.2f} LP={m_in['lpips']:.4f}", flush=True)
        del pipe_xl
        clear_npu()

    atomic_json_write(meta, out_dir / "meta_2d.json")
    print("[Lane-2D] DONE!", flush=True)


@torch.no_grad()
def run_lane_3d(rt: V8Runtime, out_dir: Path, lp_alex: lpips.LPIPS) -> None:
    meta: Dict = {
        "temporal_3d": {},
        "insave4_multi": {},
        "app1_flash": {},
        "app2_1ksr": {},
        "app4c_3d2d": {},
        "app5b_4x_3d": {},
        "app6_u_comp": {},
    }
    vid_dir = CURATED_DIR / "videos"
    img_dir = CURATED_DIR / "images"

    # Brand-new dynamic curated videos (ZERO overlap with Fig 1 v03/v05 or Fig 5 v01!)
    temporal_specs = [
        ("v06_desert_moto", "minimax_h3", "wan21"),
        ("v09_playful_puppy", "minimax_h3", "hunyuan"),
        ("v08_track_athletes", "minimax_h3", "wan22"),
        ("v10_reef_shark", "ltx23", "wan21"),
        ("v13_harbor_boats", "wan21", "ltx23"),
        ("v11_ocean_waves", "cogvideox", "wan21"),
    ]
    extra_vids = ["v02_fashion_floral", "v04_city_cranes", "v07_highway_clouds", "v12_artisan_crafts", "v14_coastal_beach"]
    all_vids = sorted(set([s[0] for s in temporal_specs] + extra_vids))
    all_vids = [v for v in all_vids if (vid_dir / f"{v}.mp4").exists()]
    print(f"[Lane-3D] Loading {len(all_vids)} curated 480p videos: {all_vids}", flush=True)
    vids49 = {v: load_curated_video(vid_dir / f"{v}.mp4", 49, (480, 832)) for v in all_vids}
    vids33 = {v: x[:, :, :33] for v, x in vids49.items()}

    # InsAVE-4 extra daylight clips (00052, 00208, 00256)
    ins_ids = [cid for cid in ["00052", "00208", "00256"] if (INSAVE_DIR / f"{cid}_original.mp4").exists()]
    for cid in ins_ids:
        k = f"insave_{cid}"
        vids49[k] = load_curated_video(INSAVE_DIR / f"{cid}_original.mp4", 49, (480, 832))
        vids33[k] = vids49[k][:, :, :33]

    # Decide which VAEs need encoding per clip
    need_enc: Dict[str, set] = {v: set() for v in ["wan21", "wan22", "hunyuan", "cogvideox", "minimax_h3", "ltx23"]}
    for cname, src, tgt in temporal_specs:
        need_enc[src].add(cname)
        need_enc[tgt].add(cname)
    for cid in ins_ids:
        k = f"insave_{cid}"
        for v in ["minimax_h3", "ltx23", "wan21"]:
            need_enc[v].add(k)
    for cname in ["v13_harbor_boats", "v02_fashion_floral"]:
        for v in ["minimax_h3", "hunyuan", "ltx23", "wan21"]:
            need_enc[v].add(cname)
    for cname in ["v12_artisan_crafts", "v04_city_cranes"]:
        for v in ["hunyuan", "minimax_h3", "ltx23", "wan21"]:
            need_enc[v].add(cname)
    need_enc["wan21"].add("v07_highway_clouds")
    need_enc["minimax_h3"].add("v14_coastal_beach")
    need_enc["wan21"].add("v14_coastal_beach")
    need_enc["wan21"].add("v06_desert_moto")
    need_enc["hunyuan"].add("v10_reef_shark")
    need_enc["ltx23"].add("v02_fashion_floral")

    z3d: Dict[str, Dict[str, torch.Tensor]] = {v: {} for v in need_enc}
    ora_t: Dict[Tuple[str, str], torch.Tensor] = {}
    ora_pairs = set((tgt, cname) for cname, _, tgt in temporal_specs)
    ora_pairs.update([("wan21", f"insave_{cid}") for cid in ins_ids])
    ora_pairs.add(("ltx23", f"insave_{ins_ids[0]}") if ins_ids else ("wan21", "v07_highway_clouds"))
    ora_pairs.add(("wan21", "v07_highway_clouds"))

    for v, clip_set in need_enc.items():
        if not clip_set:
            continue
        ad = load_3d_vae_decoder(v, device=rt.device, dtype=torch.bfloat16)
        for cname in sorted(clip_set):
            xin = vids49[cname] if v == "minimax_h3" else vids33[cname]
            z = ad.encode_raw(xin.to(rt.device, dtype=torch.bfloat16)).float().cpu()
            z3d[v][cname] = z
            if (v, cname) in ora_pairs:
                ora_t[(v, cname)] = decode_video_latents_bs1(ad, z, t_phys=33)
        del ad
        clear_npu()

    # ---- 1. Multi-Frame Temporal 3D Gallery (6 clips x 5 frames) ----
    t_dir = out_dir / "temporal_3d"
    f_idxs = [0, 8, 16, 24, 32]
    for cname, src, tgt in temporal_specs:
        rt.attach_only([src, tgt], for_3d=True)
        zp, _ = rt.translate(src, tgt, z3d[src][cname], t_phys=33)
        zp = zp.float().cpu()
        ad_c = rt.attached_vaes.get("__anchor_wan21__") if tgt == "wan21" else rt.attached_vaes.get(tgt)
        ad_t = ad_c if ad_c is not None else load_3d_vae_decoder(tgt, device=rt.device, dtype=torch.bfloat16)
        rec = rt.run_lowmem_decode(ad_t, lambda: decode_video_latents_bs1(ad_t, zp, t_phys=33))
        if ad_c is None:
            del ad_t
        m_gt = compute_video_metrics(rec, vids33[cname], lp_alex)
        m_or = compute_video_metrics(rec, ora_t[(tgt, cname)], lp_alex)
        meta["temporal_3d"][f"{cname}__{src}_to_{tgt}"] = {"vs_gt": m_gt, "vs_oracle": m_or}
        for fi in f_idxs:
            save_png(rec[0, :, fi], t_dir / f"{cname}_{src}_to_{tgt}_f{fi:02d}.png", max_w=560)
        save_png(vids33[cname][0, :, 16], t_dir / f"{cname}_gt_f16.png", max_w=560)
        save_png(ora_t[(tgt, cname)][0, :, 16], t_dir / f"{cname}_{tgt}_ora_f16.png", max_w=560)
        print(f"  [3D-Temp] {cname:20s} {src}->{tgt}: GT={m_gt['psnr']:.2f} tP={m_gt['tpsnr']:.2f} LP={m_gt['lpips']:.4f}", flush=True)
        rt.detach_all_grafts()

    # ---- 2. InsAVE-4 Multi-Clip Bright-Daylight ----
    ins_dir = out_dir / "insave4_multi"
    for cid, src, tgt in [
        ("00052", "minimax_h3", "wan21"),
        ("00208", "ltx23", "wan21"),
        ("00256", "minimax_h3", "wan21"),
    ]:
        k = f"insave_{cid}"
        if k not in vids33:
            continue
        rt.attach_only([src, tgt], for_3d=True)
        zp = rt.translate(src, tgt, z3d[src][k], t_phys=33)[0].float().cpu()
        ad_c = rt.attached_vaes.get("__anchor_wan21__")
        ad_t = ad_c if ad_c is not None else load_3d_vae_decoder(tgt, device=rt.device, dtype=torch.bfloat16)
        rec = rt.run_lowmem_decode(ad_t, lambda: decode_video_latents_bs1(ad_t, zp, t_phys=33))
        if ad_c is None:
            del ad_t
        m_gt = compute_video_metrics(rec, vids33[k], lp_alex)
        meta["insave4_multi"][f"{cid}_{src}_to_{tgt}"] = m_gt
        save_png(vids33[k][0, :, 16], ins_dir / f"{cid}_gt_f16.png", max_w=560)
        save_png(rec[0, :, 16], ins_dir / f"{cid}_{src}_to_{tgt}_ours_f16.png", max_w=560)
        save_png(ora_t[(tgt, k)][0, :, 16], ins_dir / f"{cid}_{tgt}_ora_f16.png", max_w=560)
        print(f"  [InsAVE ] {cid} {src}->{tgt}: GT={m_gt['psnr']:.2f} LP={m_gt['lpips']:.4f}", flush=True)
        rt.detach_all_grafts()

    # ---- 3. App 5B: 4x 3D Compression on v07_highway_clouds ----
    a5b_dir = out_dir / "app5b_3d"
    rt.attach_only(["wan21", "ltx23"], for_3d=True)
    zl, _ = rt.translate("wan21", "ltx23", z3d["wan21"]["v07_highway_clouds"], t_phys=33)
    zw_back, _ = rt.translate("ltx23", "wan21", zl, t_phys=33)
    zw_back = zw_back.float().cpu()
    ad_w = rt.attached_vaes.get("__anchor_wan21__") or load_3d_vae_decoder("wan21", device=rt.device, dtype=torch.bfloat16)
    rec_c3 = rt.run_lowmem_decode(ad_w, lambda: decode_video_latents_bs1(ad_w, zw_back, t_phys=33))
    m_c3 = compute_video_metrics(rec_c3, vids33["v07_highway_clouds"], lp_alex)
    meta["app5b_4x_3d"]["v07_highway_clouds"] = m_c3
    save_png(vids33["v07_highway_clouds"][0, :, 16], a5b_dir / "v07_gt_f16.png", max_w=560)
    save_png(rec_c3[0, :, 16], a5b_dir / "v07_ours_4x_f16.png", max_w=560)
    save_png(ora_t[("wan21", "v07_highway_clouds")][0, :, 16], a5b_dir / "v07_ora_f16.png", max_w=560)
    print(f"  [App5B ] v07_highway_clouds 4x 3D Comp: GT={m_c3['psnr']:.2f} LP={m_c3['lpips']:.4f}", flush=True)
    rt.detach_all_grafts()

    # ---- 4. App 6: Native U-Compositing (3D+3D & Cross-Modal 2D+3D on VIBRANT SCENES!) ----
    a6_dir = out_dir / "app6_u_comp"
    h_lat, w_lat = 60, 104
    yy, xx = torch.meshgrid(torch.linspace(0.0, 1.0, h_lat, device=rt.device), torch.linspace(0.0, 1.0, w_lat, device=rt.device), indexing="ij")
    m_split = torch.sigmoid((0.5 - xx) * 14.0)[None, None, None, :, :].expand(1, 1, 9, h_lat, w_lat)
    m_box = (torch.sigmoid((xx - 0.25) * 18.0) * torch.sigmoid((0.75 - xx) * 18.0) * torch.sigmoid((yy - 0.20) * 18.0) * torch.sigmoid((0.80 - yy) * 18.0))[None, None, None, :, :].expand(1, 1, 9, h_lat, w_lat)
    m_split_px = F.interpolate(m_split[:, :, 0], size=(480, 832), mode="bilinear", align_corners=False).unsqueeze(2).cpu()
    m_box_px = F.interpolate(m_box[:, :, 0], size=(480, 832), mode="bilinear", align_corners=False).unsqueeze(2).cpu()

    for tag, va, ca, vb, cb in [
        ("3d_h3_beach_plus_w21_moto", "minimax_h3", "v14_coastal_beach", "wan21", "v06_desert_moto"),
        ("3d_hy_shark_plus_ltx_floral", "hunyuan", "v10_reef_shark", "ltx23", "v02_fashion_floral"),
    ]:
        rt.attach_only([va, vb, "wan21"], for_3d=True)
        ua = rt.encode_u(va, z3d[va][ca], t_phys=33)
        ub = rt.encode_u(vb, z3d[vb][cb], t_phys=33)
        um = m_split.to(ua.dtype) * ua + (1.0 - m_split.to(ua.dtype)) * ub
        zm = rt.decode_u("wan21", um, t_phys=33).float().cpu()
        ad_w = rt.attached_vaes.get("__anchor_wan21__") or load_3d_vae_decoder("wan21", device=rt.device, dtype=torch.bfloat16)
        rec = rt.run_lowmem_decode(ad_w, lambda: decode_video_latents_bs1(ad_w, zm, t_phys=33))
        gt_b = m_split_px * vids33[ca] + (1.0 - m_split_px) * vids33[cb]
        m_u = compute_video_metrics(rec, gt_b, lp_alex)
        meta["app6_u_comp"][tag] = m_u
        save_png(vids33[ca][0, :, 16], a6_dir / f"{tag}_srcA.png", max_w=560)
        save_png(vids33[cb][0, :, 16], a6_dir / f"{tag}_srcB.png", max_w=560)
        save_png(rec[0, :, 16], a6_dir / f"{tag}_ours_u.png", max_w=560)
        save_png(gt_b[0, :, 16], a6_dir / f"{tag}_pixel_ref.png", max_w=560)
        print(f"  [App6-3D] {tag}: PSNR={m_u['psnr']:.2f} SS={m_u['ssim']:.4f} LP={m_u['lpips']:.4f}", flush=True)
        rt.detach_all_grafts()

    # Cross-Modal 2D FLUX.1 + 3D Wan 2.1 inside U (2 vibrant pairs!)
    ad_fl = load_vae_decoder_for_eval("flux1", device=rt.device, dtype=torch.bfloat16)
    cm_pairs = [
        ("cm_balloons_on_beach", "p15_cappadocia_balloons", "v14_coastal_beach"),
        ("cm_parrots_on_highway", "p07_rainbow_parrots", "v07_highway_clouds"),
    ]
    x2_hr_map, z_fl_map = {}, {}
    for tag, iname, _ in cm_pairs:
        im_raw = load_curated_image(img_dir / f"{iname}.jpg", (1024, 1024))
        x2_hr = F.interpolate(im_raw, size=(480, 832), mode="bicubic", align_corners=False).clamp(-1.0, 1.0)
        x2_hr_map[tag] = x2_hr
        z_fl_map[tag] = ad_fl.encode_raw(x2_hr.unsqueeze(2).to(rt.device, dtype=torch.bfloat16))[:, :, 0].float().cpu()
    del ad_fl
    clear_npu()

    rt.attach_only(["flux1", "wan21"], for_3d=False)
    u2_map = {tag: rt.encode_u("flux1", z_fl_map[tag], t_phys=1).repeat(1, 1, 9, 1, 1).float().cpu() for tag, _, _ in cm_pairs}
    rt.detach_all_grafts()

    ad_w = load_3d_vae_decoder("wan21", device=rt.device, dtype=torch.bfloat16)
    for tag, _, vname in cm_pairs:
        u3 = rt.encode_u("wan21", z3d["wan21"][vname], t_phys=33)
        u2 = u2_map[tag].to(rt.device, dtype=u3.dtype)
        um = m_box.to(u3.dtype) * u2 + (1.0 - m_box.to(u3.dtype)) * u3
        zm = rt.decode_u("wan21", um, t_phys=33).float().cpu()
        rec = decode_video_latents_bs1(ad_w, zm, t_phys=33)
        fg_v = x2_hr_map[tag].unsqueeze(2).repeat(1, 1, 33, 1, 1)
        gt_b = m_box_px * fg_v + (1.0 - m_box_px) * vids33[vname]
        m_cm = compute_video_metrics(rec, gt_b, lp_alex)
        meta["app6_u_comp"][tag] = m_cm
        save_png(x2_hr_map[tag][0], a6_dir / f"{tag}_src2d.png", max_w=560)
        save_png(vids33[vname][0, :, 16], a6_dir / f"{tag}_src3d.png", max_w=560)
        save_png(rec[0, :, 16], a6_dir / f"{tag}_ours_u.png", max_w=560)
        save_png(gt_b[0, :, 16], a6_dir / f"{tag}_pixel_ref.png", max_w=560)
        print(f"  [App6-CM] {tag}: PSNR={m_cm['psnr']:.2f} SS={m_cm['ssim']:.4f} LP={m_cm['lpips']:.4f}", flush=True)
    del ad_w
    clear_npu()

    # ---- 5. Pre-translate for App 1 (FlashDecoder) & App 2 (UltraFlash 1K SR) ----
    z_wan_fl: Dict[Tuple[str, str], torch.Tensor] = {}
    for src in ["minimax_h3", "hunyuan", "ltx23"]:
        rt.attach_only([src, "wan21"], for_3d=True)
        for cname in ["v13_harbor_boats", "v02_fashion_floral", "v12_artisan_crafts", "v04_city_cranes"]:
            z_wan_fl[(src, cname)] = rt.translate(src, "wan21", z3d[src][cname], t_phys=33)[0].float().cpu()
        rt.detach_all_grafts()

    # Also pre-translate App 4C (3D->2D SD 2.1 on v02_fashion_floral)
    from unilatent.model_fm import e_kl_trunk_from_2x, u_to_wan21
    rt.attach_only(["minimax_h3", "wan21"], for_3d=True)
    u_floral = rt.encode_u("minimax_h3", z3d["minimax_h3"]["v02_fashion_floral"], t_phys=33).float().cpu()
    rt.detach_all_grafts()

    rt.attach_only(["sd21"], for_3d=False)
    ep = rt.plugins["sd21"].endpoint
    kl_ad, wan_ad = ep._runtime_vae[0], ep._anchor_vae[0]
    u_dev = u_floral.to(rt.device, dtype=torch.bfloat16)
    zw = u_to_wan21(u_dev)
    wm = wan_ad.model
    wm.clear_cache()
    x_w = wm.post_quant_conv(zw.to(device=wan_ad.device, dtype=wan_ad.dtype))
    dec = wm.decoder
    f2_chunks = []
    for ci in range(x_w.shape[2]):
        wm._conv_idx = [0]
        fc, fi_idx = wm._feat_map, wm._conv_idx
        h = x_w[:, :, ci : ci + 1]
        idx = fi_idx[0]
        cx = h[:, :, -2:].clone()
        if cx.shape[2] < 2 and fc[idx] is not None:
            cx = torch.cat([fc[idx][:, :, -1:].to(cx.device), cx], dim=2)
        h = dec.conv_in(h, fc[idx])
        fc[idx] = cx
        fi_idx[0] += 1
        h = dec.mid_block(h, feat_cache=fc, feat_idx=fi_idx)
        h = dec.up_blocks[0](h, feat_cache=fc, feat_idx=fi_idx, first_chunk=(ci == 0))
        h = dec.up_blocks[1](h, feat_cache=fc, feat_idx=fi_idx, first_chunk=(ci == 0))
        f2_chunks.append(h)
    wm.clear_cache()
    f2_all = torch.cat(f2_chunks, dim=2)
    key_f_ids = list(range(0, 33, 4))
    with torch.amp.autocast("npu", dtype=torch.bfloat16):
        h_dec_all, _ = rt.f_decs["sd21"](u_dev, return_aux=False)
        z_list = []
        for kf in key_f_ids:
            k_slot = 0 if kf == 0 else min(1 + (kf - 1) // 4, h_dec_all.shape[2] - 1)
            fw_n = ((f2_all[:, :, kf].float() - ep.f2_in_mean) / ep.f2_in_std).to(u_dev.dtype)
            f2_lin = ep.lin_f2(fw_n)
            h0 = ep.stem(fw_n)
            for blk in ep.enc0: h0 = blk(h0)
            s0 = h0; h1 = ep.down1(h0)
            for blk in ep.enc1: h1 = blk(h1)
            s1 = h1; h2 = ep.down2(h1)
            hd2 = h_dec_all[:, :, k_slot]
            if hd2.shape[-2:] != h2.shape[-2:]:
                hd2 = F.interpolate(hd2.float(), size=h2.shape[-2:], mode="bilinear", align_corners=False).to(h2.dtype)
            h2 = h2 + torch.tanh(ep.dec_gate) * ep.dec_proj(hd2)
            for blk in ep.enc2: h2 = blk(h2)
            s2 = h2; h3 = ep.down3(h2)
            for blk in ep.bot3: h3 = blk(h3)
            u2 = ep.up2_proj(F.interpolate(h3.float(), size=s2.shape[-2:], mode="bilinear", align_corners=False).to(h3.dtype))
            u2 = ep.fuse2(torch.cat([u2, s2], dim=1))
            for blk in ep.dec2: u2 = blk(u2)
            u1 = ep.up1_proj(F.interpolate(u2.float(), size=s1.shape[-2:], mode="bilinear", align_corners=False).to(u2.dtype))
            u1 = ep.fuse1(torch.cat([u1, s1], dim=1))
            for blk in ep.dec1: u1 = blk(u1)
            u0 = ep.up0_proj(F.interpolate(u1.float(), size=s0.shape[-2:], mode="bilinear", align_corners=False).to(u1.dtype))
            u0 = ep.fuse0(torch.cat([u0, s0], dim=1))
            for blk in ep.dec0: u0 = blk(u0)
            f2_pred = f2_lin + ep.head(u0) * ep.f2_out_std.to(u0.dtype)
            z_list.append(e_kl_trunk_from_2x(kl_ad, f2_pred.unsqueeze(2))[:, :, 0, 2:58, 4:100].float().cpu())
    z_sd21_floral_ou = torch.cat(z_list, dim=0)
    rt.offload_to_cpu()

    # ---- Run App 1 FlashDecoder ----
    from cross_latent.adapters import load_vae_adapter
    from phase1b_part1_real_sr import WEIGHTS_PIPE, FlashDecoder, WanVAE, build_ultraflash_1k, run_ultraflash_1k_from_wan_norm

    a1_dir = out_dir / "app1_flash"
    wan_vae = WanVAE(vae_pth=str(WEIGHTS_PIPE / "Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"), dtype=torch.bfloat16, device=rt.device)
    wan_vae.model.eval().requires_grad_(False)
    wan_ad = load_vae_adapter("wan21", device=rt.device, dtype=torch.bfloat16)
    wan_mean = torch.tensor(wan_ad.model.config.latents_mean, dtype=torch.float32, device=rt.device).view(1, 16, 1, 1, 1)
    wan_std = torch.tensor(wan_ad.model.config.latents_std, dtype=torch.float32, device=rt.device).view(1, 16, 1, 1, 1)
    flash_dec = FlashDecoder.__new__(FlashDecoder)
    FlashDecoder.__init__(flash_dec, wan_vae, segment=2, weights=WEIGHTS_PIPE / "Flash-VAED/Flash_VAED_Wan.pth")
    flash_dec = flash_dec.to(rt.device).eval().requires_grad_(False)

    def _dec_fl(z_raw: torch.Tensor) -> torch.Tensor:
        zn = ((z_raw.to(rt.device).float() - wan_mean) / wan_std).to(torch.bfloat16)
        if zn.shape[2] % 2 == 1:
            zn = torch.cat([zn, zn[:, :, -1:]], dim=2)
        mem, ch = None, []
        for off in range(0, zn.shape[2], 2):
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                rgb, mem = flash_dec(zn[:, :, off : off + 2].float(), mem, first=(off == 0))
            ch.append(rgb.float().cpu())
        return torch.cat(ch, dim=2)[:, :, :33].clamp(0.0, 1.0) * 2.0 - 1.0

    for cname in ["v13_harbor_boats", "v02_fashion_floral"]:
        ora_v = _dec_fl(z3d["wan21"][cname])
        save_png(vids33[cname][0, :, 16], a1_dir / f"{cname}_gt_f16.png", max_w=560)
        save_png(ora_v[0, :, 16], a1_dir / f"{cname}_flash_ora_f16.png", max_w=560)
        for src in ["minimax_h3", "hunyuan", "ltx23"]:
            rec_v = _dec_fl(z_wan_fl[(src, cname)])
            m = compute_video_metrics(rec_v, vids33[cname], lp_alex)
            meta["app1_flash"][f"{cname}_{src}"] = m
            save_png(rec_v[0, :, 16], a1_dir / f"{cname}_{src}_flash_f16.png", max_w=560)
            print(f"  [App1  ] {cname} {src}->Flash23MB: PSNR={m['psnr']:.2f} LP={m['lpips']:.4f}", flush=True)
    del flash_dec, wan_vae, wan_ad
    clear_npu()

    # ---- Run App 2 UltraFlash 1K SR [Enc] ----
    a2_dir = out_dir / "app2_1ksr"
    wan_vae_sr, up_sr, sr_net, flash_sr = build_ultraflash_1k(rt.device)
    wan_ad2 = load_vae_adapter("wan21", device=rt.device, dtype=torch.bfloat16)
    wm2 = torch.tensor(wan_ad2.model.config.latents_mean, dtype=torch.float32, device=rt.device).view(1, 16, 1, 1, 1)
    ws2 = torch.tensor(wan_ad2.model.config.latents_std, dtype=torch.float32, device=rt.device).view(1, 16, 1, 1, 1)
    del wan_ad2
    clear_npu()
    prompt_p = CL_ROOT / "runs/p1b/prompt_empty.pt"
    if not prompt_p.exists():
        prompt_p = WEIGHTS_PIPE / "prompt_empty.pt"
    prompt_emb = torch.load(prompt_p, map_location=rt.device, weights_only=False)
    if isinstance(prompt_emb, dict):
        prompt_emb = next(iter(prompt_emb.values()))
    prompt_emb = prompt_emb.to(device=rt.device, dtype=torch.bfloat16)

    def _run_1k(z_wan_raw: torch.Tensor, seed: int) -> torch.Tensor:
        zn = ((z_wan_raw.to(rt.device).float() - wm2) / ws2).to(torch.bfloat16)
        out_vid, _ = run_ultraflash_1k_from_wan_norm(zn, up_sr, sr_net, flash_sr, prompt_emb, t_eval=33, seed=seed)
        return out_vid.float().cpu()

    for idx_c, cname in enumerate(["v12_artisan_crafts", "v04_city_cranes"]):
        ora_1k = _run_1k(z3d["wan21"][cname], seed=101 + idx_c)
        save_png(ora_1k[0, :, 16], a2_dir / f"{cname}_ora_1k_f16.png", max_w=640)
        for src in ["hunyuan", "minimax_h3", "ltx23"]:
            ou_1k = _run_1k(z_wan_fl[(src, cname)], seed=101 + idx_c)
            m = compute_video_metrics(ou_1k, ora_1k, lp_alex)
            meta["app2_1ksr"][f"{cname}_{src}"] = m
            save_png(ou_1k[0, :, 16], a2_dir / f"{cname}_{src}_1k_f16.png", max_w=640)
            print(f"  [App2  ] {cname} {src}->1K SR: vs Ora PSNR={m['psnr']:.2f} LP={m['lpips']:.4f}", flush=True)
    del up_sr, sr_net, flash_sr, wan_vae_sr
    clear_npu()

    # ---- Run App 4C 3D->2D SD 2.1 Cross-Frame V2V on v02_fashion_floral ----
    sd21_candidates = [
        Path("/cache/cici/insave_benchmark/models/stable-diffusion-2-1-base"),
        Path("/cache/zihaohe/stable-diffusion-2-1-base"),
    ]
    sd21_path = next((p for p in sd21_candidates if p.exists()), None)
    if sd21_path is not None:
        from diffusers import DDIMScheduler, StableDiffusionImg2ImgPipeline

        ad_s21 = load_vae_decoder_for_eval("sd21", device=rt.device, dtype=torch.bfloat16)
        ad_h3 = load_3d_vae_decoder("minimax_h3", device=rt.device, dtype=torch.bfloat16)
        xv = ad_h3.decode_raw(z3d["minimax_h3"]["v02_fashion_floral"].to(rt.device, dtype=torch.bfloat16)).clamp(-1.0, 1.0)[:, :, 0:33:4, 16:464, 32:800]
        xf = xv[0].permute(1, 0, 2, 3)
        z_sd21_floral_rt = torch.cat([ad_s21.encode_raw(xf[t : t + 1].unsqueeze(2))[:, :, 0].float().cpu() for t in range(xf.shape[0])], dim=0)
        del ad_h3, ad_s21
        clear_npu()

        class CrossFrameAttnProcessor:
            def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None):
                residual = hidden_states
                is_cross = encoder_hidden_states is not None
                if attn.spatial_norm is not None:
                    hidden_states = attn.spatial_norm(hidden_states, temb)
                inp_ndim = hidden_states.ndim
                if inp_ndim == 4:
                    b, c, h, w = hidden_states.shape
                    hidden_states = hidden_states.view(b, c, h * w).transpose(1, 2)
                b, seq_len, _ = hidden_states.shape
                if attn.group_norm is not None:
                    hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
                q = attn.to_q(hidden_states)
                enc_s = hidden_states if not is_cross else (attn.norm_encoder_hidden_states(encoder_hidden_states) if attn.norm_cross else encoder_hidden_states)
                k = attn.to_k(enc_s)
                v = attn.to_v(enc_s)
                if not is_cross and b >= 4 and (b % 2 == 0):
                    nf_h = b // 2
                    def _cf(t):
                        u_p, c_p = t[:nf_h], t[nf_h:]
                        p0 = torch.cat([u_p[0:1].expand(nf_h, -1, -1), u_p[torch.clamp(torch.arange(nf_h, device=t.device) - 1, min=0)]], dim=1)
                        p1 = torch.cat([c_p[0:1].expand(nf_h, -1, -1), c_p[torch.clamp(torch.arange(nf_h, device=t.device) - 1, min=0)]], dim=1)
                        return torch.cat([p0, p1], dim=0)
                    k, v = _cf(k), _cf(v)
                q, k, v = attn.head_to_batch_dim(q), attn.head_to_batch_dim(k), attn.head_to_batch_dim(v)
                probs = attn.get_attention_scores(q, k, attention_mask)
                out_h = attn.to_out[1](attn.to_out[0](attn.batch_to_head_dim(torch.bmm(probs, v))))
                if inp_ndim == 4:
                    out_h = out_h.transpose(-1, -2).reshape(b, c, h, w)
                if attn.residual_connection:
                    out_h = out_h + residual
                return out_h / attn.rescale_output_factor

        pipe21 = StableDiffusionImg2ImgPipeline.from_pretrained(str(sd21_path), torch_dtype=torch.bfloat16, safety_checker=None)
        pipe21.scheduler = DDIMScheduler.from_config(pipe21.scheduler.config)
        pipe21.unet.set_attn_processor(CrossFrameAttnProcessor())
        pipe21 = pipe21.to(rt.device)
        sf21 = float(pipe21.vae.config.scaling_factor)

        def _cf21(z_fchw: torch.Tensor) -> torch.Tensor:
            nf = z_fchw.shape[0]
            pipe21.scheduler.set_timesteps(25, device=rt.device)
            t_steps = pipe21.scheduler.timesteps[25 - int(25 * 0.45) :]
            pe, npe = pipe21.encode_prompt(
                "Cinematic watercolor painting, vivid crisp lighting, cohesive artistic brushwork",
                device=rt.device, num_images_per_prompt=nf, do_classifier_free_guidance=True,
                negative_prompt="blurry, flickering, low quality, distorted",
            )
            emb = torch.cat([npe, pe], dim=0)
            gen = torch.Generator(device="cpu").manual_seed(2027)
            n_shared = torch.randn((1,) + tuple(z_fchw.shape[1:]), generator=gen, dtype=torch.float32)
            n_ind = torch.randn(z_fchw.shape, generator=gen, dtype=torch.float32)
            noise = (0.90 * n_shared + math.sqrt(1.0 - 0.81) * n_ind).to(rt.device, dtype=torch.bfloat16)
            lat = pipe21.scheduler.add_noise((z_fchw.to(rt.device) * sf21).to(torch.bfloat16), noise, t_steps[:1])
            for t in t_steps:
                inp = pipe21.scheduler.scale_model_input(torch.cat([lat, lat], dim=0), t)
                out = pipe21.unet(inp, t, encoder_hidden_states=emb, return_dict=False)[0]
                u_p, c_p = out.chunk(2)
                lat = pipe21.scheduler.step(u_p + 7.5 * (c_p - u_p), t, lat, return_dict=False)[0]
            frames = [pipe21.vae.decode(lat[k : k + 1] / sf21, return_dict=False)[0].float().clamp(-1.0, 1.0).cpu() for k in range(nf)]
            return torch.stack(frames, dim=2).squeeze(0).unsqueeze(0)

        ou_v = _cf21(z_sd21_floral_ou)
        rt_v = _cf21(z_sd21_floral_rt)
        m_cf = compute_video_metrics(ou_v, rt_v, lp_alex)
        meta["app4c_3d2d"]["v02_fashion_floral_h3_to_sd21"] = m_cf
        a4c_dir = out_dir / "app4c_3d2d"
        save_png(vids33["v02_fashion_floral"][0, :, 16, 16:464, 32:800], a4c_dir / "v02_input_f16.png", max_w=560)
        save_png(rt_v[0, :, 4], a4c_dir / "v02_pixelrt_sd21_f4.png", max_w=560)
        save_png(ou_v[0, :, 4], a4c_dir / "v02_ours_h3_to_sd21_f4.png", max_w=560)
        print(f"  [App4C ] v02_fashion_floral H3->SD2.1: SS={m_cf['ssim']:.4f} LP={m_cf['lpips']:.4f}", flush=True)
        del pipe21
        clear_npu()

    atomic_json_write(meta, out_dir / "meta_3d.json")
    print("[Lane-3D] DONE!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", required=True, choices=["2d", "3d"])
    ap.add_argument("--pretrain-dir", default="runs/fm_backbone")
    ap.add_argument("--out-dir", default="runs/paper_visual_gallery_v85")
    ap.add_argument("--plugins", nargs="+", required=True)
    args = ap.parse_args()

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    lp_alex = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    rt = V8Runtime(Path(args.pretrain_dir), args.plugins, device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if args.lane == "2d":
        run_lane_2d(rt, out_dir, lp_alex)
    else:
        run_lane_3d(rt, out_dir, lp_alex)
    print(f"[render_paper_gallery_v85] Lane {args.lane} finished in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
