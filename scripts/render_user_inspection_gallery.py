"""
UniLatent Phase-3 Curated Bright Daylight Personal Visual Inspection Gallery:
Renders high-clarity, title-annotated side-by-side comparison strips & MP4 video demos
on vivid `curated_v8` scenes across:
  1. Multi-VAE Transcoding Gallery (including STRICTLY UNSEEN-TO-UNSEEN: H3->Hunyuan, Hunyuan->Mochi1, H3->Wan2.1, FLUX->Wan2.2/SDXL)
  2. App A (23 MB FlashDecoder Hot-Swap on bright portrait/architecture/harbor videos + MP4!)
  3. App B1/B2/B3 (3D+3D, Cross-Modal 2D FLUX.1 on 3D Moving Video + MP4!, Triple-Heterogeneous 2D 1024^2!)
  4. App C (Unseen FLUX.1 -> Frozen SDXL Base SDEdit on bright curated 1024^2 photos!)

Also includes `--build-html <local_gallery_dir>` to generate a single-click local HTML inspection dashboard
showing all annotated JPEGs & embedded side-by-side MP4 videos grouped by task!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))


def build_local_html_dashboard(gallery_dir: Path) -> None:
    """Scan local gallery_dir for all .jpg strips and .mp4 demos and write a clean local index.html."""
    sections = [
        ("gallery_transcode", "1. 13-VAE Cross-Backbone & Unseen-to-Unseen Transcoding (Bright Curated Scenes)"),
        ("app_a_flash", "2. App A: Cloud-to-Edge 23 MB FlashDecoder Hot-Swap (up to 414x Smaller / 8.1x Faster)"),
        ("app_b_compositing", "3. App B: Zero-Decode Native Spatiotemporal & Cross-Modal 2D-on-3D Compositing in U"),
        ("app_c_sdedit", "4. App C: Zero-Decode Unseen FLUX.1 -> Frozen SDXL Base SDEdit (1024^2)"),
        ("app_d_ultraflash_1k_sr", "5. App D: Flagship E2E 1K Video SR (UltraFlash 1K SR) + Genuine H3-Base Turbo8 DiT"),
        ("app_e_wan22_ti2v_5b", "6. App E: Zero-Decode Cross-Modal 5B DiT I2V (FLUX->Wan2.2-5B) & 3D V2V (H3->Wan2.2-5B)"),
        ("app_f_latent_inpaint", "7. App F: Zero-Decode Masked Latent Inpainting (FLUX / DC-AE 32x -> Frozen SD 2.1)"),
        ("app_g_3d_to_2d_v2v", "8. App G: Zero-Decode 3D-to-2D Cross-Frame Video-to-Video Editing (H3 / Hunyuan / Cog -> SD 2.1)"),
        ("app_h_latent_compression", "9. App H: Zero-Decode 8.0x 2D & 4.0x 3D Latent Storage Compression Round-Trip"),
    ]

    html_parts = [
        """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>UniLatent Personal Visual Inspection Gallery (13 VAEs & 8 Apps)</title>
<style>
  body { background: #0f1218; color: #e6edf5; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; padding: 24px 32px; }
  h1 { font-size: 24px; margin: 0 0 8px 0; color: #ffffff; }
  .sub { color: #9fb0c7; margin-bottom: 24px; font-size: 14px; }
  nav { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 28px; padding: 12px; background: #171c26; border-radius: 10px; border: 1px solid #263042; }
  nav a { color: #8dc5ff; text-decoration: none; font-size: 13px; padding: 5px 10px; background: #1e2636; border-radius: 6px; }
  nav a:hover { background: #2b3850; color: #fff; }
  section { margin-bottom: 42px; padding: 18px 20px; background: #151a23; border-radius: 12px; border: 1px solid #242d3d; }
  h2 { font-size: 18px; margin: 0 0 16px 0; color: #dbe9ff; border-bottom: 1px solid #242d3d; padding-bottom: 8px; }
  .card { margin-bottom: 20px; background: #10141c; padding: 12px; border-radius: 8px; border: 1px solid #202838; }
  .fname { font-family: ui-monospace, Menlo, monospace; font-size: 12px; color: #8ea1bb; margin-bottom: 8px; }
  img { width: 100%; height: auto; border-radius: 4px; display: block; }
  video { width: 100%; max-width: 1360px; border-radius: 4px; display: block; background: #000; }
</style>
</head>
<body>
<h1>UniLatent 个人目视质检画廊（13-VAE 统一主干与全套 8 大下游应用）</h1>
<div class="sub">所有图像与视频均由同一冻结 63.65M 统一 2D+3D 不变域主干生成（严守零跨 VAE 配对接入原则），可直接逐图放大及播放 MP4 对比视频。</div>
<nav>
"""
    ]
    for sec_id, sec_title in sections:
        if (gallery_dir / sec_id).exists():
            html_parts.append(f'  <a href="#{sec_id}">{sec_title.split(":")[0]}</a>\n')
    html_parts.append("</nav>\n")

    for sec_id, sec_title in sections:
        sdir = gallery_dir / sec_id
        if not sdir.exists():
            continue
        jpgs = sorted(sdir.glob("*.jpg"))
        mp4s = sorted(sdir.glob("*.mp4"))
        if not jpgs and not mp4s:
            continue
        html_parts.append(f'<section id="{sec_id}">\n<h2>{sec_title}</h2>\n')
        for vp in mp4s:
            rel = f"{sec_id}/{vp.name}"
            html_parts.append(
                f'<div class="card"><div class="fname">[MP4 VIDEO] {rel}</div>'
                f'<video controls loop muted playsinline preload="metadata"><source src="{rel}" type="video/mp4" /></video></div>\n'
            )
        for jp in jpgs:
            rel = f"{sec_id}/{jp.name}"
            html_parts.append(
                f'<div class="card"><div class="fname">[IMAGE STRIP] {rel}</div>'
                f'<a href="{rel}" target="_blank"><img src="{rel}" loading="lazy" /></a></div>\n'
            )
        html_parts.append("</section>\n")

    html_parts.append("</body></html>\n")
    out_html = gallery_dir / "index.html"
    out_html.write_text("".join(html_parts), encoding="utf-8")
    print(f"[Dashboard] Built local HTML gallery: {out_html}")


def render_remote_gallery(args: argparse.Namespace) -> None:
    import lpips
    import numpy as np
    import torch
    import torch.nn.functional as F
    import torch_npu  # noqa: F401
    torch.set_grad_enabled(False)
    from unilatent.data_3d import (
        CL_ROOT,
        compute_video_metrics,
        decode_video_latents_bs1,
        get_temporal_align_ctx,
        get_temporal_centers,
        load_3d_vae_decoder,
    )
    from unilatent.data_and_loss import compute_image_metrics, load_vae_decoder_for_eval
    from eval_phase2_apps import load_onboarded_plugin
    from eval_phase3_apps_dh import (
        CURATED_DIR,
        load_curated_image,
        load_curated_video,
        save_annotated_strip,
        save_side_by_side_mp4,
    )
    from eval_phase3_full_matrix import parse_plugin_specs
    from run_phase2_unified import load_frozen_backbone_and_known

    device = torch.device("npu:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    backbone, plugins, _ = load_frozen_backbone_and_known(Path(args.pretrain_dir), device)
    for name, ckpt in parse_plugin_specs(args.plugins).items():
        plugins[name] = load_onboarded_plugin(ckpt, backbone, device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    summary: Dict = {"curated_transcode": {}, "curated_app_a": {}, "curated_app_b": {}, "curated_app_c": {}}

    # Load 4 diverse bright curated videos at 480x832x33f
    vid_keys = ["v01_girl_eggs", "v02_fashion_floral", "v05_alpine_train", "v12_artisan_crafts"]
    vids = {k: load_curated_video(CURATED_DIR / "videos" / f"{k}.mp4", 33, (480, 832)) for k in vid_keys if (CURATED_DIR / "videos" / f"{k}.mp4").exists()}
    img_keys = ["p08_bengal_tiger", "p01_meadow_woman", "p13_shinjuku_signs", "p14_bakery_menu"]
    imgs_1024 = {k: load_curated_image(CURATED_DIR / "images" / f"{k}.jpg", (1024, 1024)) for k in img_keys if (CURATED_DIR / "images" / f"{k}.jpg").exists()}
    imgs_480 = {k: load_curated_image(CURATED_DIR / "images" / f"{k}.jpg", (480, 832)) for k in img_keys if (CURATED_DIR / "images" / f"{k}.jpg").exists()}

    # 1. Curated Multi-VAE Transcoding Gallery (incl. UNSEEN-to-UNSEEN!)
    t_dir = out_dir / "gallery_transcode"
    t_dir.mkdir(parents=True, exist_ok=True)
    vid_routes = [
        ("minimax_h3", "wan21", "Unseen 2.6B H3 -> Wan 2.1"),
        ("hunyuan", "wan21", "Unseen Hunyuan -> Wan 2.1"),
        ("minimax_h3", "hunyuan", "UNSEEN-to-UNSEEN: H3 -> Hunyuan"),
        ("hunyuan", "mochi1", "UNSEEN-to-UNSEEN: Hunyuan -> Mochi-1 (6t)"),
        ("cogvideox", "wan21", "Known CogVideoX -> Wan 2.1"),
        ("wan22", "wan21", "Known Wan 2.2 (16x) -> Wan 2.1 (8x)"),
    ]
    vid_routes = [(s, t, lbl) for s, t, lbl in vid_routes if s in plugins and t in plugins]
    v_needed = sorted(set([s for s, _, _ in vid_routes] + [t for _, t, _ in vid_routes]))
    z_cur_vid: Dict[str, Dict[str, torch.Tensor]] = {v: {} for v in v_needed}
    ora_cur_vid: Dict[str, Dict[str, torch.Tensor]] = {}
    for v in v_needed:
        ad = load_3d_vae_decoder(v, device=device, dtype=torch.bfloat16)
        for k, clip in vids.items():
            if v == "minimax_h3":
                x_in = torch.cat([clip, clip[:, :, -1:].repeat(1, 1, 16, 1, 1)], dim=2)
            elif v == "mochi1":
                x_in = clip[:, :, :31]
            else:
                x_in = clip
            z_cur_vid[v][k] = ad.encode_raw(x_in.to(device, dtype=torch.bfloat16)).half().cpu()
        if v in set(t for _, t, _ in vid_routes):
            ora_cur_vid[v] = {k: decode_video_latents_bs1(ad, z_cur_vid[v][k].float(), 33) for k in vids}
        del ad
        gc.collect()
        torch.npu.empty_cache()

    for tgt in sorted(set(t for _, t, _ in vid_routes)):
        ad_t = load_3d_vae_decoder(tgt, device=device, dtype=torch.bfloat16)
        c_t = get_temporal_centers(tgt, 33, device)
        ctx_t = get_temporal_align_ctx(tgt, "from_canon", 33, device)
        for src, t_cur, desc in [r for r in vid_routes if r[1] == tgt]:
            c_s = get_temporal_centers(src, 33, device)
            ctx_s = get_temporal_align_ctx(src, "to_canon", 33, device)
            ms = []
            for ci, k in enumerate(vids.keys()):
                zs = z_cur_vid[src][k].to(device, dtype=torch.bfloat16)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    u = plugins[src].encode(backbone, zs, src_centers=c_s, t_phys=33, align_ctx=ctx_s)
                    zt = plugins[tgt].decode(backbone, u, tgt_centers=c_t, t_phys=33, align_ctx=ctx_t)
                rec = decode_video_latents_bs1(ad_t, zt.float().cpu(), 33)
                m = compute_video_metrics(rec, ora_cur_vid[tgt][k], lpips_fn)
                ms.append(m)
                if ci < 2:
                    save_annotated_strip(
                        [
                            ("Ground Truth 480p", vids[k][0, :, 16]),
                            (f"UniLatent ({m['psnr']:.2f}dB / SS {m['ssim']:.3f} / LP {m['lpips']:.3f})", rec[0, :, 16]),
                            (f"{tgt} Oracle", ora_cur_vid[tgt][k][0, :, 16]),
                        ],
                        t_dir / f"vid_{src}_to_{tgt}_{k}_f16.jpg",
                        banner=f"{desc} | Bright Scene: {k}",
                    )
                if ci == 0 and (src, tgt) in [("minimax_h3", "wan21"), ("minimax_h3", "hunyuan"), ("hunyuan", "mochi1")]:
                    save_side_by_side_mp4(
                        [("Ground Truth", vids[k]), (f"UniLatent {src}->{tgt} ({m['psnr']:.1f}dB)", rec), (f"{tgt} Oracle", ora_cur_vid[tgt][k])],
                        t_dir / f"vid_{src}_to_{tgt}_{k}.mp4",
                        banner=f"{desc} | {k}",
                    )
            summary["curated_transcode"][f"{src}->{tgt}"] = {
                "mean_psnr": round(float(np.mean([x["psnr"] for x in ms])), 2),
                "mean_ssim": round(float(np.mean([x["ssim"] for x in ms])), 4),
                "mean_lpips": round(float(np.mean([x["lpips"] for x in ms])), 4),
            }
            print(f"[CuratedTranscode] {src}->{tgt}: {summary['curated_transcode'][f'{src}->{tgt}']}", flush=True)
        del ad_t
        gc.collect()
        torch.npu.empty_cache()

    # 2D 1024^2 Bright Curated Transcoding (Unseen FLUX.1 -> Wan 2.2 / SDXL / SD 2.1 & DC-AE 32x -> FLUX.1)
    if "flux1" in plugins and imgs_1024:
        ad_fl = load_vae_decoder_for_eval("flux1", device=device, dtype=torch.bfloat16)
        ad_w22 = load_3d_vae_decoder("wan22", device=device, dtype=torch.bfloat16)
        ad_dc = load_vae_decoder_for_eval("dcae32", device=device, dtype=torch.bfloat16)
        for k in ["p08_bengal_tiger", "p13_shinjuku_signs", "p14_bakery_menu"]:
            if k not in imgs_1024:
                continue
            im = imgs_1024[k]
            zf = ad_fl.encode_raw(im.unsqueeze(2).to(device, dtype=torch.bfloat16))
            zd = ad_dc.encode_raw(im.unsqueeze(2).to(device, dtype=torch.bfloat16))
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                zw_p = plugins["wan22"].decode(backbone, plugins["flux1"].encode(backbone, zf, t_phys=1), t_phys=1)
                zf_p = plugins["flux1"].decode(backbone, plugins["dcae32"].encode(backbone, zd, t_phys=1), t_phys=1)
            rec_w = ad_w22.decode_raw(zw_p)[:, :, 0].float().clamp(-1.0, 1.0).cpu()
            rec_f = ad_fl.decode_raw(zf_p)[:, :, 0].float().clamp(-1.0, 1.0).cpu()
            mw = compute_image_metrics(rec_w, im, lpips_fn, device, batch_size=1)
            mf = compute_image_metrics(rec_f, im, lpips_fn, device, batch_size=1)
            save_annotated_strip(
                [
                    ("Ground Truth 1024^2", im[0]),
                    (f"Unseen FLUX->Wan2.2 ({mw['psnr']:.2f}dB / LP {mw['lpips']:.3f})", rec_w[0]),
                    (f"DC-AE32->Unseen FLUX ({mf['psnr']:.2f}dB / LP {mf['lpips']:.3f})", rec_f[0]),
                ],
                t_dir / f"img1024_flux_wan22_dcae_{k}.jpg",
                banner=f"1024x1024 Bright Photo Cross-VAE Transcoding (Zero-Pair Unseen FLUX.1) | {k}",
            )
        del ad_fl, ad_w22, ad_dc
        gc.collect()
        torch.npu.empty_cache()

    # 2. Bright Curated App A: 23 MB FlashDecoder Hot-Swap + MP4
    if str(CL_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(CL_ROOT / "scripts"))
    from cross_latent.adapters import load_vae_adapter
    from phase1b_part1_real_sr import WEIGHTS_PIPE, FlashDecoder, WanVAE

    a_dir = out_dir / "app_a_flash"
    a_dir.mkdir(parents=True, exist_ok=True)
    wan_vae = WanVAE(vae_pth=str(WEIGHTS_PIPE / "Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"), dtype=torch.bfloat16, device=device)
    wan_vae.model.eval().requires_grad_(False)
    wan_ad = load_vae_adapter("wan21", device=device, dtype=torch.bfloat16)
    wan_mean = torch.tensor(wan_ad.model.config.latents_mean, dtype=torch.float32, device=device).view(1, 16, 1, 1, 1)
    wan_std = torch.tensor(wan_ad.model.config.latents_std, dtype=torch.float32, device=device).view(1, 16, 1, 1, 1)
    flash_dec = FlashDecoder.__new__(FlashDecoder)
    FlashDecoder.__init__(flash_dec, wan_vae, segment=2, weights=WEIGHTS_PIPE / "Flash-VAED/Flash_VAED_Wan.pth")
    flash_dec = flash_dec.to(device).eval().requires_grad_(False)

    def dec_fl(z_raw):
        zn = ((z_raw.float() - wan_mean) / wan_std).to(torch.bfloat16)
        if zn.shape[2] % 2 == 1:
            zn = torch.cat([zn, zn[:, :, -1:]], dim=2)
        mem, ch = None, []
        for off in range(0, zn.shape[2], 2):
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                rgb, mem = flash_dec(zn[:, :, off : off + 2].float(), mem, first=(off == 0))
            ch.append(rgb.float().cpu())
        return torch.cat(ch, dim=2)[:, :, :33].clamp(0.0, 1.0) * 2.0 - 1.0

    c_wan = get_temporal_centers("wan21", 33, device)
    for k in ["v01_girl_eggs", "v05_alpine_train"]:
        if k not in vids:
            continue
        fl_ora = dec_fl(z_cur_vid["wan21"][k].to(device))
        for src in [v for v in ["minimax_h3", "hunyuan", "cogvideox", "wan22"] if v in z_cur_vid]:
            c_s = get_temporal_centers(src, 33, device)
            ctx_s = get_temporal_align_ctx(src, "to_canon", 33, device)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u = plugins[src].encode(backbone, z_cur_vid[src][k].to(device, dtype=torch.bfloat16), src_centers=c_s, t_phys=33, align_ctx=ctx_s)
                zw = plugins["wan21"].decode(backbone, u, tgt_centers=c_wan, t_phys=33)
            rec = dec_fl(zw)
            m = compute_video_metrics(rec, fl_ora, lpips_fn)
            save_annotated_strip(
                [
                    ("Ground Truth 480p", vids[k][0, :, 16]),
                    (f"UniLatent {src}->23MB FlashDec ({m['psnr']:.2f}dB / LP {m['lpips']:.3f})", rec[0, :, 16]),
                    ("Wan 2.1 Native FlashDec Oracle", fl_ora[0, :, 16]),
                ],
                a_dir / f"appa_curated_flash_{src}_{k}_f16.jpg",
                banner=f"App A: Zero-Decode {src} -> U -> 23 MB FlashDecoder Hot-Swap | {k}",
            )
            if k == "v01_girl_eggs" and src in ("minimax_h3", "cogvideox"):
                save_side_by_side_mp4(
                    [("Ground Truth", vids[k]), (f"{src}->23MB FlashDec ({m['psnr']:.1f}dB)", rec), ("Wan2.1 Flash Oracle", fl_ora)],
                    a_dir / f"appa_curated_flash_{src}_{k}.mp4",
                    banner=f"App A: 23 MB FlashDecoder Hot-Swap ({src}) | {k}",
                )
    del flash_dec, wan_vae
    gc.collect()
    torch.npu.empty_cache()

    # 3. Bright Curated App B: 3D+3D Compositing, Cross-Modal 2D-on-3D Compositing (+ MP4!), & Triple-2D 1024^2!
    b_dir = out_dir / "app_b_compositing"
    b_dir.mkdir(parents=True, exist_ok=True)
    h_lat, w_lat = 60, 104
    yy, xx = torch.meshgrid(torch.linspace(0.0, 1.0, h_lat, device=device), torch.linspace(0.0, 1.0, w_lat, device=device), indexing="ij")
    m_split = torch.sigmoid((0.5 - xx) * 14.0)[None, None, None, :, :].expand(1, 1, 9, h_lat, w_lat)
    m_box = (torch.sigmoid((xx - 0.28) * 18.0) * torch.sigmoid((0.72 - xx) * 18.0) * torch.sigmoid((yy - 0.22) * 18.0) * torch.sigmoid((0.78 - yy) * 18.0))[None, None, None, :, :].expand(1, 1, 9, h_lat, w_lat)
    m_split_px = F.interpolate(m_split[:, :, 0], size=(480, 832), mode="bilinear", align_corners=False).unsqueeze(2).cpu()
    m_box_px = F.interpolate(m_box[:, :, 0], size=(480, 832), mode="bilinear", align_corners=False).unsqueeze(2).cpu()

    # B1: 3D Unseen MiniMax-H3 (v01_girl_eggs) + 3D Wan 2.1 (v05_alpine_train) -> Wan 2.1!
    if "minimax_h3" in z_cur_vid and "v01_girl_eggs" in vids and "v05_alpine_train" in vids:
        c_h3 = get_temporal_centers("minimax_h3", 33, device)
        ctx_h3 = get_temporal_align_ctx("minimax_h3", "to_canon", 33, device)
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            ua = plugins["minimax_h3"].encode(backbone, z_cur_vid["minimax_h3"]["v01_girl_eggs"].to(device, dtype=torch.bfloat16), src_centers=c_h3, t_phys=33, align_ctx=ctx_h3)
            ub = plugins["wan21"].encode(backbone, z_cur_vid["wan21"]["v05_alpine_train"].to(device, dtype=torch.bfloat16), src_centers=c_wan, t_phys=33)
            zm = plugins["wan21"].decode(backbone, m_split.to(ua.dtype) * ua + (1.0 - m_split.to(ua.dtype)) * ub, tgt_centers=c_wan, t_phys=33)
        rec = decode_video_latents_bs1(wan_ad, zm.float().cpu(), 33)
        gt_c = m_split_px * vids["v01_girl_eggs"] + (1.0 - m_split_px) * vids["v05_alpine_train"]
        m = compute_video_metrics(rec, gt_c, lpips_fn)
        summary["curated_app_b"]["b1_3d_h3_plus_wan21"] = m
        save_annotated_strip(
            [
                ("Src A: Unseen 2.6B H3", vids["v01_girl_eggs"][0, :, 16]),
                ("Src B: 3D Wan 2.1", vids["v05_alpine_train"][0, :, 16]),
                (f"UniLatent Zero-Dec ({m['psnr']:.2f}dB / SS {m['ssim']:.3f})", rec[0, :, 16]),
                ("Pixel Composite GT", gt_c[0, :, 16]),
            ],
            b_dir / "appb1_curated_3d_h3_plus_wan21_f16.jpg",
            banner="App B1: Zero-Decode 3D+3D Native Latent Compositing in U (Unseen MiniMax-H3 + Wan 2.1 -> Wan 2.1)",
            panel_w=420,
        )
        save_side_by_side_mp4(
            [("UniLatent Zero-Dec Composite", rec), ("Pixel Composite GT", gt_c)],
            b_dir / "appb1_curated_3d_h3_plus_wan21.mp4",
            banner="App B1: Zero-Decode 3D H3 + Wan 2.1 Compositing in U",
        )

    # B2: Cross-Modal 2D Unseen FLUX.1 (p08_bengal_tiger) + 3D Moving Wan 2.1 (v05_alpine_train) -> Wan 2.1!
    if "flux1" in plugins and "p08_bengal_tiger" in imgs_480 and "v05_alpine_train" in vids:
        ad_fl = load_vae_decoder_for_eval("flux1", device=device, dtype=torch.bfloat16)
        zf = ad_fl.encode_raw(imgs_480["p08_bengal_tiger"].unsqueeze(2).to(device, dtype=torch.bfloat16))
        del ad_fl
        gc.collect()
        torch.npu.empty_cache()
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            u2d = plugins["flux1"].encode(backbone, zf, t_phys=1).repeat(1, 1, 9, 1, 1)
            u3d = plugins["wan21"].encode(backbone, z_cur_vid["wan21"]["v05_alpine_train"].to(device, dtype=torch.bfloat16), src_centers=c_wan, t_phys=33)
            z_sp = plugins["wan21"].decode(backbone, m_split.to(u3d.dtype) * u2d + (1.0 - m_split.to(u3d.dtype)) * u3d, tgt_centers=c_wan, t_phys=33)
            z_bx = plugins["wan21"].decode(backbone, m_box.to(u3d.dtype) * u2d + (1.0 - m_box.to(u3d.dtype)) * u3d, tgt_centers=c_wan, t_phys=33)
        rec_sp = decode_video_latents_bs1(wan_ad, z_sp.float().cpu(), 33)
        rec_bx = decode_video_latents_bs1(wan_ad, z_bx.float().cpu(), 33)
        fg_v = imgs_480["p08_bengal_tiger"].unsqueeze(2).repeat(1, 1, 33, 1, 1)
        bg_v = vids["v05_alpine_train"]
        gt_sp = m_split_px * fg_v + (1.0 - m_split_px) * bg_v
        gt_bx = m_box_px * fg_v + (1.0 - m_box_px) * bg_v
        m_sp = compute_video_metrics(rec_sp, gt_sp, lpips_fn)
        m_bx = compute_video_metrics(rec_bx, gt_bx, lpips_fn)
        summary["curated_app_b"]["b2_crossmodal_2d_flux_on_3d_wan21_split"] = m_sp
        summary["curated_app_b"]["b2_crossmodal_2d_flux_on_3d_wan21_box"] = m_bx
        save_annotated_strip(
            [
                ("2D Unseen FLUX.1 (T=1)", imgs_480["p08_bengal_tiger"][0]),
                ("3D Wan 2.1 Video (T=33)", bg_v[0, :, 16]),
                (f"UniLatent 2D-on-3D ({m_bx['psnr']:.2f}dB / SS {m_bx['ssim']:.3f})", rec_bx[0, :, 16]),
                ("Pixel Composite GT", gt_bx[0, :, 16]),
            ],
            b_dir / "appb2_curated_2d_tiger_on_3d_train_box_f16.jpg",
            banner="App B2: Cross-Modal Zero-Decode 2D Unseen FLUX.1 + 3D Wan 2.1 Moving Video Compositing (Box)",
            panel_w=420,
        )
        save_side_by_side_mp4(
            [("UniLatent 2D-on-3D Zero-Dec", rec_bx), ("Pixel Composite GT", gt_bx)],
            b_dir / "appb2_curated_2d_tiger_on_3d_train_box.mp4",
            banner="App B2: Cross-Modal 2D FLUX.1 Image + 3D Wan 2.1 Video in U",
        )

    # B3: Triple-Heterogeneous 2D 1024^2 Compositing (Unseen FLUX.1 + DC-AE 32x -> Wan 2.2!)
    if "flux1" in plugins and "dcae32" in plugins and "p08_bengal_tiger" in imgs_1024 and "p13_shinjuku_signs" in imgs_1024:
        ad_fl = load_vae_decoder_for_eval("flux1", device=device, dtype=torch.bfloat16)
        ad_dc = load_vae_decoder_for_eval("dcae32", device=device, dtype=torch.bfloat16)
        ad_w22 = load_3d_vae_decoder("wan22", device=device, dtype=torch.bfloat16)
        zf = ad_fl.encode_raw(imgs_1024["p08_bengal_tiger"].unsqueeze(2).to(device, dtype=torch.bfloat16))
        zd = ad_dc.encode_raw(imgs_1024["p13_shinjuku_signs"].unsqueeze(2).to(device, dtype=torch.bfloat16))
        xx2 = torch.linspace(0.0, 1.0, 128, device=device).view(1, 1, 1, 1, 128)
        m2 = torch.sigmoid((0.5 - xx2) * 14.0).expand(1, 1, 1, 128, 128)
        m2_px = F.interpolate(m2[:, :, 0], size=(1024, 1024), mode="bilinear", align_corners=False).cpu()
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            uf = plugins["flux1"].encode(backbone, zf, t_phys=1)
            ud = plugins["dcae32"].encode(backbone, zd, t_phys=1)
            zw = plugins["wan22"].decode(backbone, m2.to(uf.dtype) * uf + (1.0 - m2.to(uf.dtype)) * ud, t_phys=1)
        rec = ad_w22.decode_raw(zw)[:, :, 0].float().clamp(-1.0, 1.0).cpu()
        gt2 = m2_px * imgs_1024["p08_bengal_tiger"] + (1.0 - m2_px) * imgs_1024["p13_shinjuku_signs"]
        m3 = compute_image_metrics(rec, gt2, lpips_fn, device, batch_size=1)
        summary["curated_app_b"]["b3_triple_2d_flux_dcae_to_wan22_1024"] = m3
        save_annotated_strip(
            [
                ("Src A: Unseen FLUX.1 (8x)", imgs_1024["p08_bengal_tiger"][0]),
                ("Src B: DC-AE 32x (32x)", imgs_1024["p13_shinjuku_signs"][0]),
                (f"Zero-Dec -> Wan 2.2 16x ({m3['psnr']:.2f}dB / LP {m3['lpips']:.3f})", rec[0]),
                ("Pixel Composite GT", gt2[0]),
            ],
            b_dir / "appb3_curated_triple_2d_tiger_shinjuku_1024.jpg",
            banner="App B3: Triple-Heterogeneous 2D Compositing (Unseen FLUX.1 8x + DC-AE 32x -> Wan 2.2 16x, 1024^2)",
            panel_w=420,
        )
        del ad_fl, ad_dc, ad_w22
        gc.collect()
        torch.npu.empty_cache()

    del wan_ad
    gc.collect()
    torch.npu.empty_cache()

    # 4. Bright Curated App C: Unseen FLUX.1 -> Frozen SDXL Base 1024^2 SDEdit (3 vivid curated photos!)
    if "flux1" in plugins and imgs_1024:
        from diffusers import StableDiffusionXLImg2ImgPipeline
        c_dir = out_dir / "app_c_sdedit"
        c_dir.mkdir(parents=True, exist_ok=True)
        sd_cases = [
            ("p01_meadow_woman", "vibrant watercolor painting, soft pastel brushstrokes, sunlit floral meadow, artistic illustration"),
            ("p08_bengal_tiger", "dramatic Japanese ukiyo-e woodblock print of a majestic tiger in bamboo forest, crisp ink outlines"),
            ("p13_shinjuku_signs", "cinematic cyberpunk neon Tokyo night rain reflections, glowing magenta and cyan lights, moody photography"),
        ]
        sd_cases = [(k, pr) for k, pr in sd_cases if k in imgs_1024]
        ad_fl = load_vae_decoder_for_eval("flux1", device=device, dtype=torch.bfloat16)
        ad_sx = load_vae_decoder_for_eval("sdxl", device=device, dtype=torch.bfloat16)
        z_ou_map, z_rt_map = {}, {}
        for k, _ in sd_cases:
            zf = ad_fl.encode_raw(imgs_1024[k].unsqueeze(2).to(device, dtype=torch.bfloat16))
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                z_ou_map[k] = plugins["sdxl"].decode(backbone, plugins["flux1"].encode(backbone, zf, t_phys=1), t_phys=1)[:, :, 0].float().cpu()
            z_rt_map[k] = ad_sx.encode_raw(ad_fl.decode_raw(zf))[:, :, 0].float().cpu()
        del ad_fl, ad_sx
        gc.collect()
        torch.npu.empty_cache()

        pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
            str(CL_ROOT / "models_sdxl_base"), torch_dtype=torch.bfloat16, variant="fp16", use_safetensors=True, local_files_only=True
        ).to(device)
        pipe.set_progress_bar_config(disable=True)
        sf = pipe.vae.config.scaling_factor

        def sdedit(z_in, prompt, seed):
            pipe.scheduler.set_timesteps(25, device=device)
            ts = pipe.scheduler.timesteps[int(25 * (1.0 - 0.45)):]
            g = torch.Generator(device="cpu").manual_seed(seed)
            noise = torch.randn(z_in.shape, generator=g, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
            lat = pipe.scheduler.add_noise(z_in.to(device, dtype=torch.bfloat16) * sf, noise, ts[:1])
            pe, npe, ppe, nppe = pipe.encode_prompt(prompt=prompt, device=device, num_images_per_prompt=1, do_classifier_free_guidance=True, negative_prompt="blurry, distorted")
            tid = torch.tensor([[1024.0, 1024.0, 0.0, 0.0, 1024.0, 1024.0]], device=device, dtype=torch.bfloat16)
            pe_c, ppe_c, tid_c = torch.cat([npe, pe], dim=0), torch.cat([nppe, ppe], dim=0), torch.cat([tid, tid], dim=0)
            for t in ts:
                inp = pipe.scheduler.scale_model_input(torch.cat([lat, lat], dim=0), t)
                pred = pipe.unet(inp, t, encoder_hidden_states=pe_c, added_cond_kwargs={"text_embeds": ppe_c, "time_ids": tid_c}, return_dict=False)[0]
                u_p, c_p = pred.chunk(2)
                lat = pipe.scheduler.step(u_p + 7.5 * (c_p - u_p), t, lat, return_dict=False)[0]
            return pipe.vae.decode((lat / sf).to(torch.bfloat16), return_dict=False)[0].float().clamp(-1.0, 1.0).cpu()

        ms_c = []
        for ci, (k, pr) in enumerate(sd_cases):
            o = sdedit(z_ou_map[k], pr, 5027 + ci)
            p = sdedit(z_rt_map[k], pr, 5027 + ci)
            m = compute_image_metrics(o, p, lpips_fn, device, batch_size=1)
            ms_c.append(m)
            save_annotated_strip(
                [
                    ("Input 1024^2 (Unseen FLUX.1)", imgs_1024[k][0]),
                    (f"UniLatent Zero-Dec SDXL ({m['psnr']:.2f}dB / SS {m['ssim']:.3f})", o[0]),
                    ("PixelRT SDXL Base SDEdit", p[0]),
                ],
                c_dir / f"appc_curated_sdedit_{k}.jpg",
                banner=f"App C: Zero-Decode Unseen FLUX.1 -> Frozen SDXL Base 1024^2 SDEdit | {k}",
            )
        summary["curated_app_c"]["mean_psnr"] = round(float(np.mean([x["psnr"] for x in ms_c])), 2)
        summary["curated_app_c"]["mean_ssim"] = round(float(np.mean([x["ssim"] for x in ms_c])), 4)
        summary["curated_app_c"]["mean_lpips"] = round(float(np.mean([x["lpips"] for x in ms_c])), 4)
        del pipe
        gc.collect()
        torch.npu.empty_cache()

    out_j = out_dir / "curated_gallery_summary.json"
    tmp = out_j.with_suffix(".json.partial")
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.rename(out_j)
    print(f"[Gallery] ALL DONE! Saved {out_j}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-html", default="", help="Local directory containing rendered subfolders -> writes index.html")
    ap.add_argument("--pretrain-dir", default="")
    ap.add_argument("--plugins", nargs="*", default=[])
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()
    if args.build_html:
        build_local_html_dashboard(Path(args.build_html))
    else:
        render_remote_gallery(args)


if __name__ == "__main__":
    main()
