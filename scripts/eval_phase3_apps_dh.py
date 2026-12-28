"""
UniLatent Phase-3 Downstream Applications Suite (Apps D, E, F, G, H — matching & exceeding LatentPrism):
ALL powered by ONE single frozen Unified 2D+3D Backbone + lightweight Pure-IO plug-ins!

  App D1: Flagship E2E 1K Video SR (`Wan 2.1 UltraFlash 1K SR + 23 MB FlashDecoder`, 480x832 -> 960x1664)
          across 6 VAEs (Unseen MiniMax-H3, LTX-2.3, HunyuanVideo, Mochi-1 + Known CogVideoX, Wan 2.2)
          on BOTH OOD-HR (12 clips) AND vivid curated_v8 bright daylight videos (with MP4 demos)!
  App D2: Genuine Off-Manifold `H3-Base Turbo8 DiT` Synthetic Video 1K SR (384x640 -> 768x1280)
          (`data_cache_v5_vid_realdit/realdit_384_h3_s0.pt` -> U -> UltraFlash 1K SR + FlashDecoder vs PixelRT)!
  App E : Zero-Decode Cross-Modal 5B DiT I2V & 3D V2V on Frozen `Wan 2.2 TI2V-5B`:
          - E1 (2D->3D I2V): Unseen 2D `FLUX.1` -> U -> Wan 2.2 -> Frozen `Wan 2.2 TI2V-5B` (curated_v8 vivid scenes + MP4!)
          - E2 (3D->3D V2V): Unseen 3D `MiniMax-H3` -> U -> Wan 2.2 -> Frozen `Wan 2.2 TI2V-5B` (curated_v8 vivid videos + MP4!)
  App F : Zero-Decode Cross-Backbone Masked Latent Inpainting (Blended Latent Diffusion on Frozen `SD 2.1`):
          Unseen `FLUX.1` & `DC-AE 32x` -> U -> `SD 2.1` (exact 6-scene LatentPrism benchmark + curated_v8 bright photos)!
  App G : Zero-Decode 3D-to-2D Cross-Frame Video-to-Video Editing (Frozen 2D `SD 2.1` + Extended Self-Attention):
          Unseen `MiniMax-H3`, Unseen `HunyuanVideo`, Known `CogVideoX` -> U -> `SD 2.1` (448x768 + MP4 demos)!
  App H : Zero-Decode Latent Storage Compression Round-Trip (0 pixels decoded):
          - H1 (8.0x 2D): Unseen `FLUX.1` (512 KB) -> U -> `DC-AE 32x` (64 KB) -> U -> `FLUX.1` (24 x 1024^2 OOD + curated_v8)
          - H2 (4.0x 3D): `Wan 2.1` -> U -> Unseen `LTX-2.3` (32x fewer tokens) -> U -> `Wan 2.1` (12 x 480p33f OOD-HR + curated_v8)
"""
from __future__ import annotations

import argparse
import gc
import glob
import importlib.machinery
import json
import sys
import time
import types
from pathlib import Path
from typing import Dict, List, Tuple

import imageio.v2 as imageio
import lpips
import numpy as np
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
import transformers.configuration_utils
import transformers.modeling_utils
from PIL import Image, ImageDraw, ImageFont

# Safe compatibility shims for diffsynth under transformers 5.x
if not hasattr(transformers.modeling_utils, "PretrainedConfig"):
    transformers.modeling_utils.PretrainedConfig = transformers.configuration_utils.PretrainedConfig
if "ftfy" not in sys.modules:
    _ftfy_mod = types.ModuleType("ftfy")
    _ftfy_mod.fix_text = lambda s: s
    _ftfy_mod.__spec__ = importlib.machinery.ModuleSpec("ftfy", None)
    sys.modules["ftfy"] = _ftfy_mod

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from unilatent.data_3d import (
    CL_ROOT,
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
from eval_phase2_apps import load_onboarded_plugin
from eval_phase3_full_matrix import parse_plugin_specs
from run_phase2_unified import load_frozen_backbone_and_known

WAN22_DIR = (
    Path("/cache/cici/insave_benchmark/models/Wan2.2-TI2V-5B")
    if Path("/cache/cici/insave_benchmark/models/Wan2.2-TI2V-5B").exists()
    else (CL_ROOT / "models_wan22_ti2v")
)
SD21_DIR = Path("/cache/cici/insave_benchmark/models/stable-diffusion-2-1-base")
CURATED_DIR = CL_ROOT / "curated_v8" / "media"

WAN22_MEAN = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799,  0.0174,  0.1838,  0.1557,
    -0.1382,  0.0542,  0.2813,  0.0891,  0.1570, -0.0098,  0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698,  0.5109,  0.2665, -0.2108, -0.2158,  0.2502,
    -0.2055, -0.0322,  0.1109,  0.1567, -0.0729,  0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649,  0.0117,  0.0723, -0.2839, -0.2083, -0.0520,  0.3748,
     0.0152,  0.1957,  0.1433, -0.2944,  0.3573, -0.0548, -0.1681, -0.0667,
]
WAN22_STD = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
]
DEFAULT_NEG_PROMPT = (
    "blurry, low quality, distorted, flickering, jitter, static, overexposed, "
    "worst quality, artifacts, deformed, ugly, text watermark"
)


def _load_font(size: int = 18):
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def tensor_to_u8(chw: torch.Tensor) -> np.ndarray:
    return ((chw.float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()


def save_annotated_strip(
    panels: List[Tuple[str, torch.Tensor]],
    out_path: Path,
    banner: str = "",
    panel_w: int = 560,
    quality: int = 92,
) -> None:
    """Save clean high-clarity comparison strip with dark title banner & per-panel labels."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    p_imgs = []
    target_h = None
    for _, t in panels:
        im = Image.fromarray(tensor_to_u8(t))
        if target_h is None:
            scale = panel_w / max(im.width, 1)
            target_h = max(64, int(round(im.height * scale)))
        im = im.resize((panel_w, target_h), Image.Resampling.LANCZOS)
        p_imgs.append(im)

    pad = 8
    top_h = 34 if banner else 0
    lbl_h = 28
    tot_w = len(p_imgs) * panel_w + (len(p_imgs) + 1) * pad
    tot_h = top_h + lbl_h + target_h + pad * 2
    canvas = Image.new("RGB", (tot_w, tot_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    f_top = _load_font(17)
    f_lbl = _load_font(15)

    if banner:
        draw.rectangle([0, 0, tot_w, top_h], fill=(28, 34, 46))
        draw.text((12, 7), banner, fill=(240, 244, 250), font=f_top)

    for idx, ((label, _), im) in enumerate(zip(panels, p_imgs)):
        x0 = pad + idx * (panel_w + pad)
        y_lbl = top_h + 4
        draw.text((x0 + 4, y_lbl), label, fill=(215, 228, 245), font=f_lbl)
        canvas.paste(im, (x0, top_h + lbl_h + 2))

    tmp = out_path.with_suffix(".jpg.partial")
    canvas.save(tmp, format="JPEG", quality=quality, optimize=True)
    tmp.rename(out_path)


def save_side_by_side_mp4(
    vids_labeled: List[Tuple[str, torch.Tensor]],  # each [1, 3, T, H, W] in [-1, 1]
    out_path: Path,
    banner: str = "",
    panel_w: int = 448,
    fps: int = 12,
) -> None:
    """Save clean side-by-side labeled comparison MP4 atomically."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_min = min(v.shape[2] for _, v in vids_labeled)
    _, _, _, h0, w0 = vids_labeled[0][1].shape
    panel_h = int(round(h0 * (panel_w / max(w0, 1)))) // 2 * 2
    pad = 6
    top_h = 32 if banner else 0
    lbl_h = 26
    tot_w = (len(vids_labeled) * panel_w + (len(vids_labeled) + 1) * pad + 1) // 2 * 2
    tot_h = (top_h + lbl_h + panel_h + pad * 2 + 1) // 2 * 2
    f_top = _load_font(15)
    f_lbl = _load_font(14)

    frames = []
    for t in range(t_min):
        canvas = Image.new("RGB", (tot_w, tot_h), (18, 20, 26))
        draw = ImageDraw.Draw(canvas)
        if banner:
            draw.rectangle([0, 0, tot_w, top_h], fill=(28, 34, 46))
            draw.text((10, 6), f"{banner}  |  Frame {t:02d}/{t_min-1:02d}", fill=(240, 244, 250), font=f_top)
        for idx, (lbl, v) in enumerate(vids_labeled):
            x0 = pad + idx * (panel_w + pad)
            draw.text((x0 + 4, top_h + 4), lbl, fill=(215, 228, 245), font=f_lbl)
            im = Image.fromarray(tensor_to_u8(v[0, :, t])).resize((panel_w, panel_h), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, top_h + lbl_h + 2))
        frames.append(np.asarray(canvas))

    tmp = out_path.parent / f".partial_{out_path.name}"
    imageio.mimsave(str(tmp), frames, fps=fps, macro_block_size=1)
    tmp.rename(out_path)


def load_curated_video(mp4_path: Path, t_frames: int = 33, size_hw: Tuple[int, int] = (480, 832)) -> torch.Tensor:
    """Load [1, 3, T, H, W] float32 in [-1, 1] from a curated_v8 MP4."""
    reader = imageio.get_reader(str(mp4_path))
    imgs = []
    for i, frame in enumerate(reader):
        if i >= t_frames:
            break
        im = Image.fromarray(frame).resize((size_hw[1], size_hw[0]), Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
        imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
    reader.close()
    while len(imgs) < t_frames:
        imgs.append(imgs[-1])
    return torch.stack(imgs, dim=1).unsqueeze(0).contiguous()


def load_curated_image(img_path: Path, size_hw: Tuple[int, int]) -> torch.Tensor:
    """Load [1, 3, H, W] float32 in [-1, 1] center-cropped to aspect ratio & resized."""
    im = Image.open(img_path).convert("RGB")
    tw, th = size_hw[1], size_hw[0]
    tgt_ar = tw / th
    w, h = im.size
    if w / h > tgt_ar:
        nw = int(round(h * tgt_ar))
        x0 = (w - nw) // 2
        im = im.crop((x0, 0, x0 + nw, h))
    else:
        nh = int(round(w / tgt_ar))
        y0 = (h - nh) // 2
        im = im.crop((0, y0, w, y0 + nh))
    im = im.resize((tw, th), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


def wan22_raw_to_dit_norm(z_raw: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(WAN22_MEAN, device=z_raw.device, dtype=torch.float32).view(1, 48, 1, 1, 1)
    std = torch.tensor(WAN22_STD, device=z_raw.device, dtype=torch.float32).view(1, 48, 1, 1, 1)
    return (z_raw.float() - mean) / std


# ==============================================================================
# APP D1 & D2: Wan 2.1 UltraFlash 1K SR + 23 MB FlashDecoder (Real + Real H3-DiT)
# ==============================================================================
@torch.no_grad()
def run_app_d_ultraflash_1k_sr(
    backbone,
    plugins: Dict[str, VAEPlugin3D],
    out_dir: Path,
    device: torch.device,
    lpips_fn: lpips.LPIPS,
) -> Dict:
    for p_add in (CL_ROOT / "scripts", CL_ROOT / "scripts" / "research", CL_ROOT / "src"):
        if str(p_add) not in sys.path:
            sys.path.insert(0, str(p_add))
    from cross_latent.adapters import load_vae_adapter
    from phase1b_part1_real_sr import build_ultraflash_1k, run_ultraflash_1k_from_wan_norm

    d_dir = out_dir / "app_d_ultraflash_1k_sr"
    d_dir.mkdir(parents=True, exist_ok=True)

    wan_vae, up, sr, dec = build_ultraflash_1k(device)
    wan_ad = load_vae_adapter("wan21", device=device, dtype=torch.bfloat16)
    wan_mean = torch.tensor(wan_ad.model.config.latents_mean, dtype=torch.float32, device=device).view(1, 16, 1, 1, 1)
    wan_std = torch.tensor(wan_ad.model.config.latents_std, dtype=torch.float32, device=device).view(1, 16, 1, 1, 1)
    null_prompt = torch.zeros(1, 512, 4096, device=device, dtype=torch.bfloat16)

    def to_wan_norm(z_raw: torch.Tensor) -> torch.Tensor:
        return ((z_raw.float() - wan_mean) / wan_std).to(torch.bfloat16)

    results: Dict = {"d1_ood_hr_960x1664": {}, "d1_curated_bright_960x1664": {}, "d2_real_h3_dit_768x1280": {}}

    # ---- D1a: Quantitative 6-VAE -> U -> UltraFlash 1K SR on OOD-HR (480x832 -> 960x1664, 6 clips) ----
    src_vaes = [v for v in ["minimax_h3", "hunyuan", "mochi1", "ltx23", "cogvideox", "wan22"] if v in plugins]
    cache = load_video_cache(sorted(set(src_vaes + ["wan21"])), split="ood_hr", load_pixels=False)
    c_wan = get_temporal_centers("wan21", 33, device)
    n_eval = 6

    # Oracle Wan2.1 -> UltraFlash 1K SR
    oracle_sr = []
    for i in range(n_eval):
        v, _ = run_ultraflash_1k_from_wan_norm(to_wan_norm(cache["wan21"][i : i + 1].to(device)), up, sr, dec, null_prompt, t_eval=33, seed=101 + i)
        oracle_sr.append(v)
    oracle_sr_all = torch.cat(oracle_sr, dim=0)

    for src in src_vaes:
        c_src = get_temporal_centers(src, 33, device)
        ctx_src = get_temporal_align_ctx(src, "to_canon", 33, device)
        recs, ms_br, ms_sr = [], [], []
        for i in range(n_eval):
            zs = cache[src][i : i + 1].to(device, dtype=torch.bfloat16)
            torch.npu.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u = plugins[src].encode(backbone, zs, src_centers=c_src, t_phys=33, align_ctx=ctx_src)
                zw = plugins["wan21"].decode(backbone, u, tgt_centers=c_wan, t_phys=33)
            torch.npu.synchronize()
            t1 = time.perf_counter()
            v, sr_t = run_ultraflash_1k_from_wan_norm(to_wan_norm(zw), up, sr, dec, null_prompt, t_eval=33, seed=101 + i)
            if i > 0:
                ms_br.append((t1 - t0) * 1000.0)
                ms_sr.append(sr_t)
            recs.append(v)
        rec_all = torch.cat(recs, dim=0)
        m = compute_video_metrics(rec_all, oracle_sr_all, lpips_fn)
        m["bridge_ms"] = round(float(np.mean(ms_br)), 1)
        m["ultraflash_sr_decode_ms"] = round(float(np.mean(ms_sr)), 1)
        results["d1_ood_hr_960x1664"][f"{src}->U->wan21_1ksr"] = m
        print(f"[AppD1:1K-SR OOD] {src}->U->UltraFlash1K (960x1664): {m}", flush=True)

    del oracle_sr_all, cache
    gc.collect()

    # ---- D1b: Curated Bright Daylight 1K SR Visual Gallery (4 vivid curated_v8 scenes + MP4!) ----
    cur_vids = ["v01_girl_eggs", "v03_florence_tower", "v05_alpine_train", "v13_harbor_boats"]
    cur_clips = {k: load_curated_video(CURATED_DIR / "videos" / f"{k}.mp4", t_frames=33, size_hw=(480, 832)) for k in cur_vids if (CURATED_DIR / "videos" / f"{k}.mp4").exists()}
    if cur_clips:
        # Encode with Wan2.1 (Oracle SR) and Unseen MiniMax-H3 + Unseen Hunyuan + Known CogVideoX
        z_wan_cur = {k: wan_ad.encode_raw(v.to(device, dtype=torch.bfloat16)).half().cpu() for k, v in cur_clips.items()}
        sr_ora_cur = {}
        for ci, (k, zw) in enumerate(z_wan_cur.items()):
            v_sr, _ = run_ultraflash_1k_from_wan_norm(to_wan_norm(zw.to(device)), up, sr, dec, null_prompt, t_eval=33, seed=201 + ci)
            sr_ora_cur[k] = v_sr

        for src in [v for v in ["minimax_h3", "hunyuan", "cogvideox"] if v in plugins]:
            ad_s = load_3d_vae_decoder(src, device=device, dtype=torch.bfloat16)
            c_src = get_temporal_centers(src, 33, device)
            ctx_src = get_temporal_align_ctx(src, "to_canon", 33, device)
            ms_list, ps_list = [], []
            for ci, (k, vid_lr) in enumerate(cur_clips.items()):
                # MiniMax-H3 needs T=49 or replicate pad for 33f exact chunking
                if src == "minimax_h3":
                    pad_f = torch.cat([vid_lr, vid_lr[:, :, -1:].repeat(1, 1, 16, 1, 1)], dim=2)
                    zs = ad_s.encode_raw(pad_f.to(device, dtype=torch.bfloat16))
                else:
                    zs = ad_s.encode_raw(vid_lr.to(device, dtype=torch.bfloat16))
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    u = plugins[src].encode(backbone, zs.to(torch.bfloat16), src_centers=c_src, t_phys=33, align_ctx=ctx_src)
                    zw = plugins["wan21"].decode(backbone, u, tgt_centers=c_wan, t_phys=33)
                v_ours, _ = run_ultraflash_1k_from_wan_norm(to_wan_norm(zw), up, sr, dec, null_prompt, t_eval=33, seed=201 + ci)
                m = compute_video_metrics(v_ours, sr_ora_cur[k], lpips_fn)
                ps_list.append(m)
                if ci < 3:
                    save_annotated_strip(
                        [
                            ("Input 480p (Bicubic 2x)", F.interpolate(vid_lr[0, :, 16].unsqueeze(0), size=(960, 1664), mode="bicubic", align_corners=False)[0]),
                            (f"UniLatent Zero-Dec ({m['psnr']:.2f}dB / LP {m['lpips']:.3f})", v_ours[0, :, 16]),
                            ("Wan 2.1 UltraFlash 1K Oracle", sr_ora_cur[k][0, :, 16]),
                        ],
                        d_dir / f"appd1_1ksr_{src}_{k}_f16.jpg",
                        banner=f"App D1: Zero-Decode {src} -> U -> Wan 2.1 UltraFlash 1K SR (960x1664) | {k}",
                    )
                if ci == 0 and src in ("minimax_h3", "hunyuan"):
                    save_side_by_side_mp4(
                        [
                            ("Input 480p", vid_lr),
                            (f"UniLatent {src}->1K SR ({m['psnr']:.1f}dB)", v_ours),
                            ("Wan2.1 1K SR Oracle", sr_ora_cur[k]),
                        ],
                        d_dir / f"appd1_1ksr_{src}_{k}.mp4",
                        banner=f"App D1: Zero-Decode {src} -> U -> UltraFlash 1K SR",
                    )
            del ad_s
            gc.collect()
            torch.npu.empty_cache()
            results["d1_curated_bright_960x1664"][f"{src}->U->wan21_1ksr"] = {
                "mean_psnr": round(float(np.mean([x["psnr"] for x in ps_list])), 2),
                "mean_ssim": round(float(np.mean([x["ssim"] for x in ps_list])), 4),
                "mean_tpsnr": round(float(np.mean([x["tpsnr"] for x in ps_list])), 2),
                "mean_lpips": round(float(np.mean([x["lpips"] for x in ps_list])), 4),
            }
            print(f"[AppD1:Curated1K] {src}: {results['d1_curated_bright_960x1664'][f'{src}->U->wan21_1ksr']}", flush=True)

    # ---- D2: Genuine Off-Manifold H3-Base Turbo8 DiT Synthetic 1K SR (384x640 -> 768x1280) ----
    rd_h3_p = CL_ROOT / "data_cache_v5_vid_realdit" / "realdit_384_h3_s0.pt"
    rd_w_p = CL_ROOT / "data_cache_v5_vid_realdit" / "realdit_384_wan21_rt_s0.pt"
    if "minimax_h3" in plugins and rd_h3_p.exists() and rd_w_p.exists():
        z_h3_dit = torch.load(rd_h3_p, map_location="cpu", weights_only=True)[:8]
        z_w_rt = torch.load(rd_w_p, map_location="cpu", weights_only=True)[:8]
        c_h3 = get_temporal_centers("minimax_h3", 33, device)
        ctx_h3 = get_temporal_align_ctx("minimax_h3", "to_canon", 33, device)
        v_ours_list, v_rt_list, br_ms = [], [], []
        for i in range(z_h3_dit.shape[0]):
            zh = z_h3_dit[i : i + 1].to(device, dtype=torch.bfloat16)
            torch.npu.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u = plugins["minimax_h3"].encode(backbone, zh, src_centers=c_h3, t_phys=33, align_ctx=ctx_h3)
                zw = plugins["wan21"].decode(backbone, u, tgt_centers=c_wan, t_phys=33)
            torch.npu.synchronize()
            if i > 0:
                br_ms.append((time.perf_counter() - t0) * 1000.0)
            v_ou, _ = run_ultraflash_1k_from_wan_norm(to_wan_norm(zw), up, sr, dec, null_prompt, t_eval=33, seed=301 + i)
            v_rt, _ = run_ultraflash_1k_from_wan_norm(to_wan_norm(z_w_rt[i : i + 1].to(device)), up, sr, dec, null_prompt, t_eval=33, seed=301 + i)
            v_ours_list.append(v_ou)
            v_rt_list.append(v_rt)
            if i < 2:
                m_i = compute_video_metrics(v_ou, v_rt, lpips_fn)
                save_annotated_strip(
                    [
                        (f"UniLatent Zero-Dec ({m_i['psnr']:.2f}dB / SS {m_i['ssim']:.3f})", v_ou[0, :, 16]),
                        ("PixelRT (2.6B H3 Dec -> Wan2.1 Enc -> 1K SR)", v_rt[0, :, 16]),
                    ],
                    d_dir / f"appd2_realdit_h3_1ksr_clip{i}_f16.jpg",
                    banner=f"App D2: Off-Manifold H3-Base Turbo8 DiT -> U -> UltraFlash 1K SR (768x1280) | clip {i}",
                )
            if i == 0:
                save_side_by_side_mp4(
                    [("UniLatent Zero-Dec 1K SR", v_ou), ("PixelRT (2.6B H3 Dec) 1K SR", v_rt)],
                    d_dir / "appd2_realdit_h3_1ksr_clip0.mp4",
                    banner="App D2: Genuine H3-Base Turbo8 DiT -> UltraFlash 1K SR",
                )
        m_d2 = compute_video_metrics(torch.cat(v_ours_list, dim=0), torch.cat(v_rt_list, dim=0), lpips_fn)
        m_d2["bridge_ms"] = round(float(np.mean(br_ms)), 1)
        m_d2["num_dit_clips"] = int(z_h3_dit.shape[0])
        results["d2_real_h3_dit_768x1280"] = m_d2
        print(f"[AppD2:RealH3-DiT 1K-SR] vs PixelRT: {m_d2}", flush=True)

    del wan_vae, up, sr, dec, wan_ad
    gc.collect()
    torch.npu.empty_cache()
    return results


# ==============================================================================
# APP E: Frozen 5B Wan 2.2 TI2V-5B Cross-Modal 2D FLUX.1 I2V & 3D MiniMax-H3 V2V
# ==============================================================================
@torch.no_grad()
def run_app_e_wan22_ti2v_5b(
    backbone,
    plugins: Dict[str, VAEPlugin3D],
    out_dir: Path,
    device: torch.device,
    lpips_fn: lpips.LPIPS,
) -> Dict:
    for p_add in (Path("/cache/cici/insave_benchmark/repos/AVI-Edit"), CL_ROOT / "third_party"):
        if p_add.exists() and str(p_add) not in sys.path:
            sys.path.insert(0, str(p_add))
    from diffsynth.pipelines.wan_video_new import ModelConfig, WanVideoPipeline, model_fn_wan_video

    e_dir = out_dir / "app_e_wan22_ti2v_5b"
    e_dir.mkdir(parents=True, exist_ok=True)
    results: Dict = {"e1_2d_flux1_to_wan22_ti2v_5b_i2v": {}, "e2_3d_h3_to_wan22_ti2v_5b_v2v": {}}

    # ---- Step 1: Prepare zero-decode & PixelRT latents BEFORE loading 5B DiT (clean HBM!) ----
    i2v_cases = [
        ("p08_bengal_tiger", "A majestic Bengal tiger slowly turning its head in sunlit forest, gentle camera drift, natural documentary footage"),
        ("p01_meadow_woman", "A woman in a sunny flower meadow with hair gently swaying in the summer breeze, soft golden sunlight, cinematic"),
        ("p10_blue_glacier", "Crystal blue glacier ice glistening under Arctic daylight with drifting mist and calm rippling water, cinematic"),
        ("p09_orange_tulips", "Vibrant orange tulips gently swaying in a breezy spring garden, warm sunlight, shallow depth of field"),
    ]
    i2v_cases = [(k, pr) for k, pr in i2v_cases if (CURATED_DIR / "images" / f"{k}.jpg").exists()]
    i2v_data = {}
    ms_e1_ou, ms_e1_rt = [], []
    if "flux1" in plugins and i2v_cases:
        ad_fl = load_vae_decoder_for_eval("flux1", device=device, dtype=torch.bfloat16)
        ad_w22 = load_3d_vae_decoder("wan22", device=device, dtype=torch.bfloat16)
        for ci, (k, pr) in enumerate(i2v_cases):
            img = load_curated_image(CURATED_DIR / "images" / f"{k}.jpg", (480, 832))
            zf = ad_fl.encode_raw(img.unsqueeze(2).to(device, dtype=torch.bfloat16))  # [1, 16, 1, 60, 104]
            torch.npu.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u = plugins["flux1"].encode(backbone, zf, t_phys=1)
                zw_ou = plugins["wan22"].decode(backbone, u, t_phys=1)
            torch.npu.synchronize()
            if ci > 0:
                ms_e1_ou.append((time.perf_counter() - t0) * 1000.0)

            torch.npu.synchronize()
            t0 = time.perf_counter()
            x_rt = ad_fl.decode_raw(zf).clamp(-1.0, 1.0)
            zw_rt = ad_w22.encode_raw(x_rt)
            torch.npu.synchronize()
            if ci > 0:
                ms_e1_rt.append((time.perf_counter() - t0) * 1000.0)

            i2v_data[k] = {
                "prompt": pr,
                "img": img,
                "z_ou_norm": wan22_raw_to_dit_norm(zw_ou).cpu(),
                "z_rt_norm": wan22_raw_to_dit_norm(zw_rt).cpu(),
            }
        del ad_fl, ad_w22
        gc.collect()
        torch.npu.empty_cache()

    v2v_cases = [
        ("v05_alpine_train", "A cinematic oil painting of a scenic red alpine train winding through sunlit snow-dusted mountains, rich brushstrokes"),
        ("v11_ocean_waves", "Golden hour cinematic ocean waves shimmering with warm amber sunlight, crisp sea spray, filmic color grading"),
        ("v03_florence_tower", "Warm Renaissance sunset over historic Florence skyline with glowing terracotta roofs and soft golden clouds"),
    ]
    v2v_cases = [(k, pr) for k, pr in v2v_cases if (CURATED_DIR / "videos" / f"{k}.mp4").exists()]
    v2v_data = {}
    ms_e2_ou, ms_e2_rt = [], []
    if "minimax_h3" in plugins and v2v_cases:
        ad_h3 = load_3d_vae_decoder("minimax_h3", device=device, dtype=torch.bfloat16)
        ad_w22 = load_3d_vae_decoder("wan22", device=device, dtype=torch.bfloat16)
        c_h3 = get_temporal_centers("minimax_h3", 33, device)
        ctx_h3 = get_temporal_align_ctx("minimax_h3", "to_canon", 33, device)
        c_w22 = get_temporal_centers("wan22", 33, device)
        for ci, (k, pr) in enumerate(v2v_cases):
            vid = load_curated_video(CURATED_DIR / "videos" / f"{k}.mp4", t_frames=33, size_hw=(480, 832))
            pad_v = torch.cat([vid, vid[:, :, -1:].repeat(1, 1, 16, 1, 1)], dim=2)
            zh = ad_h3.encode_raw(pad_v.to(device, dtype=torch.bfloat16))
            torch.npu.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u = plugins["minimax_h3"].encode(backbone, zh.to(torch.bfloat16), src_centers=c_h3, t_phys=33, align_ctx=ctx_h3)
                zw_ou = plugins["wan22"].decode(backbone, u, tgt_centers=c_w22, t_phys=33)
            torch.npu.synchronize()
            if ci > 0:
                ms_e2_ou.append((time.perf_counter() - t0) * 1000.0)

            torch.npu.synchronize()
            t0 = time.perf_counter()
            x_rt = ad_h3.decode_raw(zh)[:, :, :33].clamp(-1.0, 1.0)
            zw_rt = ad_w22.encode_raw(x_rt)
            torch.npu.synchronize()
            if ci > 0:
                ms_e2_rt.append((time.perf_counter() - t0) * 1000.0)

            v2v_data[k] = {
                "prompt": pr,
                "vid": vid,
                "z_ou_norm": wan22_raw_to_dit_norm(zw_ou).cpu(),
                "z_rt_norm": wan22_raw_to_dit_norm(zw_rt).cpu(),
            }
        del ad_h3, ad_w22
        gc.collect()
        torch.npu.empty_cache()

    # ---- Step 2: Load Frozen Wan 2.2 TI2V-5B once and sample I2V & V2V with identical seeds! ----
    dit_paths = sorted(glob.glob(str(WAN22_DIR / "diffusion_pytorch_model-*.safetensors")))
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=str(device),
        model_configs=[
            ModelConfig(path=dit_paths),
            ModelConfig(path=str(WAN22_DIR / "models_t5_umt5-xxl-enc-bf16.pth")),
            ModelConfig(path=str(WAN22_DIR / "Wan2.2_VAE.pth")),
        ],
        tokenizer_path=str(WAN22_DIR / "google/umt5-xxl"),
    )
    pipe.dit.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    pipe.text_encoder.eval().requires_grad_(False)

    ctx_neg = pipe.prompter.encode_prompt(DEFAULT_NEG_PROMPT, positive=False, device=device).cpu()
    ctx_i2v = {k: pipe.prompter.encode_prompt(d["prompt"], positive=True, device=device).cpu() for k, d in i2v_data.items()}
    ctx_v2v = {k: pipe.prompter.encode_prompt(d["prompt"], positive=True, device=device).cpu() for k, d in v2v_data.items()}
    pipe.text_encoder.to("cpu")
    gc.collect()
    torch.npu.empty_cache()
    ctx_neg = ctx_neg.to(device=device, dtype=torch.bfloat16)

    def sample_i2v(z0_norm, ctx_pos, num_frames=33, num_steps=24, cfg=5.0, seed=2027):
        t_lat = (num_frames - 1) // 4 + 1
        h_lat, w_lat = z0_norm.shape[-2], z0_norm.shape[-1]
        pipe.scheduler.set_timesteps(num_steps, denoising_strength=1.0, shift=5.0)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        latents = torch.randn((1, 48, t_lat, h_lat, w_lat), generator=gen, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
        z0 = z0_norm.to(device=device, dtype=torch.bfloat16)
        latents[:, :, 0:1] = z0
        cp = ctx_pos.to(device=device, dtype=torch.bfloat16)
        for pi, ts_val in enumerate(pipe.scheduler.timesteps):
            ts = ts_val.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            np_pos = model_fn_wan_video(dit=pipe.dit, latents=latents, timestep=ts, context=cp, fuse_vae_embedding_in_latents=True)
            np_neg = model_fn_wan_video(dit=pipe.dit, latents=latents, timestep=ts, context=ctx_neg, fuse_vae_embedding_in_latents=True)
            latents = pipe.scheduler.step(np_neg + cfg * (np_pos - np_neg), ts_val, latents)
            latents[:, :, 0:1] = z0
        return pipe.vae.decode(latents, device=device, tiled=False, tile_size=None, tile_stride=None).float().clamp(-1.0, 1.0).cpu()

    def sample_v2v(zv_norm, ctx_pos, strength=0.45, num_steps=24, cfg=5.0, seed=2027):
        pipe.scheduler.set_timesteps(num_steps, denoising_strength=strength, shift=5.0)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(zv_norm.shape, generator=gen, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
        latents = pipe.scheduler.add_noise(zv_norm.to(device=device, dtype=torch.bfloat16), noise, timestep=pipe.scheduler.timesteps[0])
        cp = ctx_pos.to(device=device, dtype=torch.bfloat16)
        for pi, ts_val in enumerate(pipe.scheduler.timesteps):
            ts = ts_val.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            np_pos = model_fn_wan_video(dit=pipe.dit, latents=latents, timestep=ts, context=cp, fuse_vae_embedding_in_latents=False)
            np_neg = model_fn_wan_video(dit=pipe.dit, latents=latents, timestep=ts, context=ctx_neg, fuse_vae_embedding_in_latents=False)
            latents = pipe.scheduler.step(np_neg + cfg * (np_pos - np_neg), ts_val, latents)
        return pipe.vae.decode(latents, device=device, tiled=False, tile_size=None, tile_stride=None).float().clamp(-1.0, 1.0).cpu()

    if i2v_data:
        ms_i2v = []
        for ci, (k, d) in enumerate(i2v_data.items()):
            v_ou = sample_i2v(d["z_ou_norm"], ctx_i2v[k], seed=2027 + ci)
            v_rt = sample_i2v(d["z_rt_norm"], ctx_i2v[k], seed=2027 + ci)
            m = compute_video_metrics(v_ou, v_rt, lpips_fn)
            ms_i2v.append(m)
            save_annotated_strip(
                [
                    ("Input 2D Image (Unseen FLUX.1)", d["img"][0]),
                    (f"UniLatent I2V f16 ({m['psnr']:.2f}dB / SS {m['ssim']:.3f})", v_ou[0, :, 16]),
                    ("PixelRT I2V f16 (Wan2.2 TI2V-5B)", v_rt[0, :, 16]),
                ],
                e_dir / f"appe1_5b_i2v_flux_to_wan22_{k}_f16.jpg",
                banner=f"App E1: Zero-Decode Unseen 2D FLUX.1 -> U -> Frozen Wan 2.2 TI2V-5B I2V | {k}",
            )
            if ci < 2:
                save_side_by_side_mp4(
                    [("UniLatent Zero-Dec 5B I2V", v_ou), ("PixelRT 5B I2V", v_rt)],
                    e_dir / f"appe1_5b_i2v_flux_to_wan22_{k}.mp4",
                    banner=f"App E1: Unseen 2D FLUX.1 -> Frozen Wan 2.2 TI2V-5B I2V | {k}",
                )
            print(f"[AppE1:5B-I2V {k}] vs PixelRT: {m}", flush=True)
        results["e1_2d_flux1_to_wan22_ti2v_5b_i2v"] = {
            "mean_psnr": round(float(np.mean([x["psnr"] for x in ms_i2v])), 2),
            "mean_ssim": round(float(np.mean([x["ssim"] for x in ms_i2v])), 4),
            "mean_tpsnr": round(float(np.mean([x["tpsnr"] for x in ms_i2v])), 2),
            "mean_lpips": round(float(np.mean([x["lpips"] for x in ms_i2v])), 4),
            "ours_bridge_ms": round(float(np.mean(ms_e1_ou)), 1) if ms_e1_ou else 0.0,
            "pixelrt_ms": round(float(np.mean(ms_e1_rt)), 1) if ms_e1_rt else 0.0,
            "speedup_x": round(float(np.mean(ms_e1_rt) / max(np.mean(ms_e1_ou), 1e-3)), 2) if ms_e1_ou else 0.0,
        }

    if v2v_data:
        ms_v2v = []
        for ci, (k, d) in enumerate(v2v_data.items()):
            v_ou = sample_v2v(d["z_ou_norm"], ctx_v2v[k], seed=3027 + ci)
            v_rt = sample_v2v(d["z_rt_norm"], ctx_v2v[k], seed=3027 + ci)
            m = compute_video_metrics(v_ou, v_rt, lpips_fn)
            ms_v2v.append(m)
            save_annotated_strip(
                [
                    ("Source Video (Unseen 2.6B H3)", d["vid"][0, :, 16]),
                    (f"UniLatent V2V f16 ({m['psnr']:.2f}dB / SS {m['ssim']:.3f})", v_ou[0, :, 16]),
                    ("PixelRT V2V f16 (Wan2.2 TI2V-5B)", v_rt[0, :, 16]),
                ],
                e_dir / f"appe2_5b_v2v_h3_to_wan22_{k}_f16.jpg",
                banner=f"App E2: Zero-Decode Unseen 3D MiniMax-H3 -> U -> Frozen Wan 2.2 TI2V-5B V2V | {k}",
            )
            if ci < 2:
                save_side_by_side_mp4(
                    [("Source H3 Video", d["vid"]), ("UniLatent Zero-Dec 5B V2V", v_ou), ("PixelRT 5B V2V", v_rt)],
                    e_dir / f"appe2_5b_v2v_h3_to_wan22_{k}.mp4",
                    banner=f"App E2: Unseen MiniMax-H3 -> Frozen Wan 2.2 TI2V-5B V2V | {k}",
                )
            print(f"[AppE2:5B-V2V {k}] vs PixelRT: {m}", flush=True)
        results["e2_3d_h3_to_wan22_ti2v_5b_v2v"] = {
            "mean_psnr": round(float(np.mean([x["psnr"] for x in ms_v2v])), 2),
            "mean_ssim": round(float(np.mean([x["ssim"] for x in ms_v2v])), 4),
            "mean_tpsnr": round(float(np.mean([x["tpsnr"] for x in ms_v2v])), 2),
            "mean_lpips": round(float(np.mean([x["lpips"] for x in ms_v2v])), 4),
            "ours_bridge_ms": round(float(np.mean(ms_e2_ou)), 1) if ms_e2_ou else 0.0,
            "pixelrt_ms": round(float(np.mean(ms_e2_rt)), 1) if ms_e2_rt else 0.0,
            "speedup_x": round(float(np.mean(ms_e2_rt) / max(np.mean(ms_e2_ou), 1e-3)), 2) if ms_e2_ou else 0.0,
        }

    del pipe
    gc.collect()
    torch.npu.empty_cache()
    return results


# ==============================================================================
# APP F: Zero-Decode Masked Latent Inpainting (Blended Latent Diffusion on SD 2.1)
# ==============================================================================
@torch.no_grad()
def run_app_f_latent_inpaint(
    backbone,
    plugins: Dict[str, VAEPlugin3D],
    out_dir: Path,
    device: torch.device,
    lpips_fn: lpips.LPIPS,
) -> Dict:
    from diffusers import DDIMScheduler, StableDiffusionImg2ImgPipeline

    f_dir = out_dir / "app_f_latent_inpaint"
    f_dir.mkdir(parents=True, exist_ok=True)
    c2d = load_aligned_cache(["flux1", "dcae32"], split="ood", load_pixels=True)
    pix_1024 = c2d["pixels"].float()

    # Exact 6-scene LatentPrism benchmark + 2 bright curated_v8 showcase scenes
    cases = [
        ("ood", 22, "cafe_sunset",   (0, 26, 0, 64), "dramatic fiery golden sunset sky with glowing orange and violet clouds above an architectural cafe, photorealistic"),
        ("ood", 14, "tabla_aurora",  (0, 28, 0, 64), "vibrant glowing purple and cyan northern lights aurora concert backdrop behind classical musicians, cinematic stage lighting"),
        ("ood", 10, "kitten_sakura", (0, 22, 0, 64), "lush blooming pink Japanese cherry blossom branches in soft golden spring daylight behind a cute orange kitten, photography"),
        ("ood", 19, "ui_galaxy",     (0, 26, 0, 64), "deep colorful cosmic nebula galaxy starry night sky wallpaper, crisp high resolution"),
        ("ood", 6,  "keypad_wood",   (0, 24, 0, 64), "warm rustic oak desk with blooming yellow sunflowers in sunlit studio photography"),
        ("ood", 15, "scene_snow",    (0, 26, 0, 64), "snow-capped alpine mountain peaks under crisp cobalt winter sky, photorealistic"),
    ]
    if (CURATED_DIR / "images" / "p01_meadow_woman.jpg").exists():
        cases.append(("cur", "p01_meadow_woman", "cur_meadow_aurora", (0, 24, 0, 64), "vibrant glowing emerald and violet northern lights aurora night sky over a flower meadow, photorealistic"))
    if (CURATED_DIR / "images" / "p10_blue_glacier.jpg").exists():
        cases.append(("cur", "p10_blue_glacier", "cur_glacier_sunset", (0, 24, 0, 64), "dramatic fiery golden orange sunset clouds over icy blue arctic mountains, crisp photography"))

    ad_fl = load_vae_decoder_for_eval("flux1", device=device, dtype=torch.bfloat16)
    ad_dc = load_vae_decoder_for_eval("dcae32", device=device, dtype=torch.bfloat16)
    ad_sd = load_vae_decoder_for_eval("sd21", device=device, dtype=torch.bfloat16)

    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(str(SD21_DIR), torch_dtype=torch.bfloat16, safety_checker=None).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.vae.eval(); pipe.unet.eval(); pipe.text_encoder.eval()
    sf = float(pipe.vae.config.scaling_factor)

    def run_inpaint(z_sd_4d: torch.Tensor, mask_64: torch.Tensor, prompt: str, seed: int) -> torch.Tensor:
        pipe.scheduler.set_timesteps(35, device=device)
        pe, neg_pe = pipe.encode_prompt(prompt, device=device, num_images_per_prompt=1, do_classifier_free_guidance=True, negative_prompt="blurry, low quality, distorted")
        emb = torch.cat([neg_pe, pe], dim=0)
        z0 = (z_sd_4d * sf).to(device=device, dtype=torch.bfloat16)
        m_soft = F.avg_pool2d(mask_64.to(device=device, dtype=torch.bfloat16), kernel_size=3, stride=1, padding=1).clamp(0.0, 1.0)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(z0.shape, generator=gen, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
        lat = noise.clone()
        for t in pipe.scheduler.timesteps:
            zk = pipe.scheduler.add_noise(z0, noise, t.unsqueeze(0))
            lat = (1.0 - m_soft) * zk + m_soft * lat
            lin = pipe.scheduler.scale_model_input(torch.cat([lat, lat], dim=0), t)
            pred = pipe.unet(lin, t, encoder_hidden_states=emb, return_dict=False)[0]
            pu, pc = pred.chunk(2)
            lat = pipe.scheduler.step(pu + 8.0 * (pc - pu), t, lat, return_dict=False)[0]
        lat = (1.0 - m_soft) * z0 + m_soft * lat
        return pipe.vae.decode(lat / sf, return_dict=False)[0].float().clamp(-1.0, 1.0).cpu()

    fl_ms, dc_ms, fl_t_ou, fl_t_rt, dc_t_ou, dc_t_rt = [], [], [], [], [], []
    for ci, (kind, ref_id, tag, box, prompt) in enumerate(cases):
        if kind == "ood":
            im512 = F.interpolate(pix_1024[ref_id : ref_id + 1], size=(512, 512), mode="bicubic", align_corners=False, antialias=True).clamp(-1.0, 1.0)
        else:
            im512 = load_curated_image(CURATED_DIR / "images" / f"{ref_id}.jpg", (512, 512))
        im5 = im512.unsqueeze(2).to(device, dtype=torch.bfloat16)
        zf = ad_fl.encode_raw(im5)
        zd = ad_dc.encode_raw(im5)

        torch.npu.synchronize(); t0 = time.perf_counter()
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            z_sd_fl_ou = plugins["sd21"].decode(backbone, plugins["flux1"].encode(backbone, zf, t_phys=1), t_phys=1)[:, :, 0].float()
        torch.npu.synchronize(); fl_t_ou.append((time.perf_counter() - t0) * 1000.0)

        torch.npu.synchronize(); t0 = time.perf_counter()
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            z_sd_dc_ou = plugins["sd21"].decode(backbone, plugins["dcae32"].encode(backbone, zd, t_phys=1), t_phys=1)[:, :, 0].float()
        torch.npu.synchronize(); dc_t_ou.append((time.perf_counter() - t0) * 1000.0)

        torch.npu.synchronize(); t0 = time.perf_counter()
        z_sd_fl_rt = ad_sd.encode_raw(ad_fl.decode_raw(zf))[:, :, 0].float()
        torch.npu.synchronize(); fl_t_rt.append((time.perf_counter() - t0) * 1000.0)

        torch.npu.synchronize(); t0 = time.perf_counter()
        z_sd_dc_rt = ad_sd.encode_raw(ad_dc.decode_raw(zd))[:, :, 0].float()
        torch.npu.synchronize(); dc_t_rt.append((time.perf_counter() - t0) * 1000.0)

        y0, y1, x0, x1 = box
        mask_64 = torch.zeros(1, 1, 64, 64)
        mask_64[:, :, y0:y1, x0:x1] = 1.0
        seed = 2027 + ci * 31
        o_fl_ou = run_inpaint(z_sd_fl_ou, mask_64, prompt, seed)
        o_fl_rt = run_inpaint(z_sd_fl_rt, mask_64, prompt, seed)
        o_dc_ou = run_inpaint(z_sd_dc_ou, mask_64, prompt, seed)
        o_dc_rt = run_inpaint(z_sd_dc_rt, mask_64, prompt, seed)

        mf = compute_image_metrics(o_fl_ou, o_fl_rt, lpips_fn, device, batch_size=1)
        md = compute_image_metrics(o_dc_ou, o_dc_rt, lpips_fn, device, batch_size=1)
        if kind == "ood":
            fl_ms.append(mf)
            dc_ms.append(md)
        if kind == "cur" or ci < 2:
            save_annotated_strip(
                [
                    ("Input Image", im512[0]),
                    (f"Unseen FLUX->SD2.1 ({mf['psnr']:.2f}dB / SS {mf['ssim']:.3f})", o_fl_ou[0]),
                    ("PixelRT FLUX->SD2.1", o_fl_rt[0]),
                    (f"DC-AE32->SD2.1 ({md['psnr']:.2f}dB)", o_dc_ou[0]),
                ],
                f_dir / f"appf_inpaint_{tag}.jpg",
                banner=f"App F: Zero-Decode Masked Latent Inpainting -> Frozen SD 2.1 | {tag}",
                panel_w=420,
            )
        print(f"[AppF:Inpaint {tag}] FLUX->SD21: {mf} | DCAE->SD21: {md}", flush=True)

    del pipe, ad_fl, ad_dc, ad_sd
    gc.collect()
    torch.npu.empty_cache()
    return {
        "flux1_to_sd21_6scene_ood": {
            "mean_psnr": round(float(np.mean([x["psnr"] for x in fl_ms])), 2),
            "mean_ssim": round(float(np.mean([x["ssim"] for x in fl_ms])), 4),
            "mean_lpips": round(float(np.mean([x["lpips"] for x in fl_ms])), 4),
            "ours_bridge_ms": round(float(np.mean(fl_t_ou[1:])), 1),
            "pixelrt_ms": round(float(np.mean(fl_t_rt[1:])), 1),
            "speedup_x": round(float(np.mean(fl_t_rt[1:]) / max(np.mean(fl_t_ou[1:]), 1e-3)), 2),
        },
        "dcae32_to_sd21_6scene_ood": {
            "mean_psnr": round(float(np.mean([x["psnr"] for x in dc_ms])), 2),
            "mean_ssim": round(float(np.mean([x["ssim"] for x in dc_ms])), 4),
            "mean_lpips": round(float(np.mean([x["lpips"] for x in dc_ms])), 4),
            "ours_bridge_ms": round(float(np.mean(dc_t_ou[1:])), 1),
            "pixelrt_ms": round(float(np.mean(dc_t_rt[1:])), 1),
            "speedup_x": round(float(np.mean(dc_t_rt[1:]) / max(np.mean(dc_t_ou[1:]), 1e-3)), 2),
        },
    }


# ==============================================================================
# APP G: Zero-Decode 3D-to-2D Cross-Frame Video-to-Video Editing (Frozen SD 2.1)
# ==============================================================================
class CrossFrameAttnProcessor:
    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None):
        is_self = encoder_hidden_states is None
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        ndim = hidden_states.ndim
        if ndim == 4:
            b, c, h, w = hidden_states.shape
            hidden_states = hidden_states.view(b, c, h * w).transpose(1, 2)
        bs, _, _ = hidden_states.shape
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        q = attn.to_q(hidden_states)
        kv_in = hidden_states if is_self else encoder_hidden_states
        if attn.norm_cross and not is_self:
            kv_in = attn.norm_encoder_hidden_states(kv_in)
        k, v = attn.to_k(kv_in), attn.to_v(kv_in)
        if is_self and bs >= 4 and (bs % 2 == 0):
            nf = bs // 2
            prev = [0] + list(range(nf - 1))
            k = torch.cat([
                torch.cat([k[:nf][0:1].expand(nf, -1, -1), k[:nf][prev]], dim=1),
                torch.cat([k[nf:][0:1].expand(nf, -1, -1), k[nf:][prev]], dim=1),
            ], dim=0)
            v = torch.cat([
                torch.cat([v[:nf][0:1].expand(nf, -1, -1), v[:nf][prev]], dim=1),
                torch.cat([v[nf:][0:1].expand(nf, -1, -1), v[nf:][prev]], dim=1),
            ], dim=0)
        hd = q.shape[-1] // attn.heads
        q = q.view(bs, -1, attn.heads, hd).transpose(1, 2)
        k = k.view(bs, -1, attn.heads, hd).transpose(1, 2)
        v = v.view(bs, -1, attn.heads, hd).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(bs, -1, attn.heads * hd).to(q.dtype)
        out = attn.to_out[1](attn.to_out[0](out))
        if ndim == 4:
            out = out.transpose(-1, -2).reshape(b, c, h, w)
        if attn.residual_connection:
            out = out + residual
        return out / attn.rescale_output_factor


@torch.no_grad()
def run_app_g_3d_to_2d_v2v(
    backbone,
    plugins: Dict[str, VAEPlugin3D],
    out_dir: Path,
    device: torch.device,
    lpips_fn: lpips.LPIPS,
) -> Dict:
    from diffusers import DDIMScheduler, StableDiffusionImg2ImgPipeline

    g_dir = out_dir / "app_g_3d_to_2d_v2v"
    g_dir.mkdir(parents=True, exist_ok=True)
    f_ids = [0, 4, 8, 12, 16, 20, 24, 28, 32]
    src_vaes = [v for v in ["minimax_h3", "hunyuan", "cogvideox"] if v in plugins]
    cache = load_video_cache(src_vaes, split="ood_hr", load_pixels=True)

    # 4 exact LatentPrism OOD-HR clips + 2 curated bright videos!
    cases = [
        ("ood", 10, "vid_kitten_oil",    "vibrant Van Gogh oil painting of an adorable orange kitten, expressive swirling brushstrokes, museum lighting"),
        ("ood", 7,  "vid_concert_anime", "vibrant Studio Ghibli anime concert stage with guitarist, glowing cyan and magenta neon beams, sharp cel shading"),
        ("ood", 0,  "vid_bowl_water",    "delicate watercolor illustration of a cozy kitchen bowl on soft green fabric, warm sunlit paper texture"),
        ("ood", 1,  "vid_arch_snow",     "modern architectural building facade covered in fresh sparkling white winter snow, crisp cold daylight"),
    ]
    if (CURATED_DIR / "videos" / "v05_alpine_train.mp4").exists():
        cases.append(("cur", "v05_alpine_train", "cur_train_ghibli", "vibrant Studio Ghibli anime scenic mountain train under golden clouds, hand-painted cel shading"))
    if (CURATED_DIR / "videos" / "v10_reef_shark.mp4").exists():
        cases.append(("cur", "v10_reef_shark", "cur_shark_watercolor", "vibrant luminous underwater watercolor painting of a reef shark swimming over coral, artistic"))

    c_sd = get_temporal_centers("sd21", 33, device)
    z_ours: Dict[str, Dict[str, torch.Tensor]] = {s: {} for s in src_vaes}
    z_rt: Dict[str, Dict[str, torch.Tensor]] = {s: {} for s in src_vaes}
    ms_ou: Dict[str, List[float]] = {s: [] for s in src_vaes}
    ms_rt: Dict[str, List[float]] = {s: [] for s in src_vaes}
    src_pix: Dict[str, torch.Tensor] = {}

    ad_sd = load_3d_vae_decoder("sd21", device=device, dtype=torch.bfloat16)
    for src in src_vaes:
        ad_s = load_3d_vae_decoder(src, device=device, dtype=torch.bfloat16)
        c_s = get_temporal_centers(src, 33, device)
        ctx_s = get_temporal_align_ctx(src, "to_canon", 33, device)
        for ci, (kind, ref_id, tag, _) in enumerate(cases):
            if kind == "ood":
                zs = cache[src][ref_id : ref_id + 1].to(device, dtype=torch.bfloat16)
                src_pix[tag] = cache["pixels"][ref_id : ref_id + 1, :, f_ids, 16:464, 32:800].float()
            else:
                vid = load_curated_video(CURATED_DIR / "videos" / f"{ref_id}.mp4", t_frames=33, size_hw=(480, 832))
                src_pix[tag] = vid[:, :, f_ids, 16:464, 32:800].float()
                if src == "minimax_h3":
                    vid_in = torch.cat([vid, vid[:, :, -1:].repeat(1, 1, 16, 1, 1)], dim=2)
                else:
                    vid_in = vid
                zs = ad_s.encode_raw(vid_in.to(device, dtype=torch.bfloat16))

            torch.npu.synchronize(); t0 = time.perf_counter()
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u = plugins[src].encode(backbone, zs.to(torch.bfloat16), src_centers=c_s, t_phys=33, align_ctx=ctx_s)
                zsd = plugins["sd21"].decode(backbone, u, tgt_centers=c_sd, t_phys=33)[:, :, f_ids, 2:58, 4:100]
            torch.npu.synchronize()
            if ci > 0:
                ms_ou[src].append((time.perf_counter() - t0) * 1000.0)
            z_ours[src][tag] = zsd[0].permute(1, 0, 2, 3).float().cpu()

            torch.npu.synchronize(); t0 = time.perf_counter()
            v_dec = ad_s.decode_raw(zs)[:, :, f_ids, 16:464, 32:800].clamp(-1.0, 1.0)
            zsd_rt = ad_sd.encode_raw(v_dec).float()
            torch.npu.synchronize()
            if ci > 0:
                ms_rt[src].append((time.perf_counter() - t0) * 1000.0)
            z_rt[src][tag] = zsd_rt[0].permute(1, 0, 2, 3).cpu()
        del ad_s
        gc.collect()
        torch.npu.empty_cache()
    del ad_sd
    gc.collect()
    torch.npu.empty_cache()

    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(str(SD21_DIR), torch_dtype=torch.bfloat16, safety_checker=None).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.unet.set_attn_processor(CrossFrameAttnProcessor())
    pipe.vae.eval(); pipe.unet.eval(); pipe.text_encoder.eval()
    sf = float(pipe.vae.config.scaling_factor)

    def run_cf_v2v(z_frames: torch.Tensor, prompt: str, seed: int) -> torch.Tensor:
        nf = z_frames.shape[0]
        pipe.scheduler.set_timesteps(25, device=device)
        ts_list = pipe.scheduler.timesteps[int(25 * (1.0 - 0.50)):]
        pe, neg_pe = pipe.encode_prompt(prompt, device=device, num_images_per_prompt=nf, do_classifier_free_guidance=True, negative_prompt="blurry, distorted, ugly")
        emb = torch.cat([neg_pe, pe], dim=0)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(z_frames.shape, generator=gen, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
        lat = pipe.scheduler.add_noise((z_frames * sf).to(device=device, dtype=torch.bfloat16), noise, ts_list[:1])
        for t in ts_list:
            lin = pipe.scheduler.scale_model_input(torch.cat([lat, lat], dim=0), t)
            pred = pipe.unet(lin, t, encoder_hidden_states=emb, return_dict=False)[0]
            pu, pc = pred.chunk(2)
            lat = pipe.scheduler.step(pu + 7.5 * (pc - pu), t, lat, return_dict=False)[0]
        imgs = [pipe.vae.decode(lat[i : i + 1] / sf, return_dict=False)[0].float().clamp(-1.0, 1.0).cpu() for i in range(nf)]
        return torch.stack([im[0] for im in imgs], dim=1).unsqueeze(0)  # [1, 3, 9, H, W]

    res = {}
    for src in src_vaes:
        ood_metrics = []
        for ci, (kind, _, tag, prompt) in enumerate(cases):
            v_ou = run_cf_v2v(z_ours[src][tag], prompt, seed=4027 + ci)
            v_rt = run_cf_v2v(z_rt[src][tag], prompt, seed=4027 + ci)
            m = compute_video_metrics(v_ou, v_rt, lpips_fn)
            if kind == "ood":
                ood_metrics.append(m)
            if kind == "cur" or (src == "minimax_h3" and ci < 2):
                save_annotated_strip(
                    [
                        ("Source 3D Video Frame", src_pix[tag][0, :, 4]),
                        (f"UniLatent {src}->SD2.1 ({m['psnr']:.2f}dB / SS {m['ssim']:.3f})", v_ou[0, :, 4]),
                        ("PixelRT V2V Reference", v_rt[0, :, 4]),
                    ],
                    g_dir / f"appg_v2v_{src}_{tag}.jpg",
                    banner=f"App G: Zero-Decode 3D {src} -> U -> Frozen 2D SD 2.1 Cross-Frame V2V | {tag}",
                )
            if kind == "cur" and src in ("minimax_h3", "hunyuan"):
                save_side_by_side_mp4(
                    [("Source 3D Video", src_pix[tag]), (f"UniLatent {src}->SD2.1 V2V", v_ou), ("PixelRT V2V", v_rt)],
                    g_dir / f"appg_v2v_{src}_{tag}.mp4",
                    banner=f"App G: Zero-Decode 3D {src} -> 2D SD 2.1 V2V | {tag}",
                    fps=6,
                )
        res[f"{src}->U->sd21_v2v"] = {
            "mean_psnr": round(float(np.mean([x["psnr"] for x in ood_metrics])), 2),
            "mean_ssim": round(float(np.mean([x["ssim"] for x in ood_metrics])), 4),
            "mean_tpsnr": round(float(np.mean([x["tpsnr"] for x in ood_metrics])), 2),
            "mean_lpips": round(float(np.mean([x["lpips"] for x in ood_metrics])), 4),
            "ours_bridge_ms": round(float(np.mean(ms_ou[src])), 1),
            "pixelrt_ms": round(float(np.mean(ms_rt[src])), 1),
            "speedup_x": round(float(np.mean(ms_rt[src]) / max(np.mean(ms_ou[src]), 1e-3)), 2),
        }
        print(f"[AppG:3D->2D V2V] {src}: {res[f'{src}->U->sd21_v2v']}", flush=True)

    del pipe
    gc.collect()
    torch.npu.empty_cache()
    return res


# ==============================================================================
# APP H: Zero-Decode 8.0x 2D & 4.0x 3D Latent Storage Compression Round-Trip
# ==============================================================================
@torch.no_grad()
def run_app_h_latent_compression(
    backbone,
    plugins: Dict[str, VAEPlugin3D],
    out_dir: Path,
    device: torch.device,
    lpips_fn: lpips.LPIPS,
) -> Dict:
    h_dir = out_dir / "app_h_latent_compression"
    h_dir.mkdir(parents=True, exist_ok=True)
    res: Dict = {}

    # H1: 8.0x 2D Storage Compression (FLUX.1 512KB -> U -> DC-AE 32x 64KB -> U -> FLUX.1, 24 x 1024^2 OOD!)
    if "flux1" in plugins and "dcae32" in plugins:
        c2d = load_aligned_cache(["flux1"], split="ood", load_pixels=True)
        gt_px = c2d["pixels"].float()
        z_fl_all = c2d["flux1"]
        z_rt_preds, times = [], []
        for i in range(z_fl_all.shape[0]):
            zf = z_fl_all[i : i + 1].unsqueeze(2).to(device, dtype=torch.bfloat16)
            torch.npu.synchronize(); t0 = time.perf_counter()
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u1 = plugins["flux1"].encode(backbone, zf, t_phys=1)
                z_compact = plugins["dcae32"].decode(backbone, u1, t_phys=1)  # 8.0x smaller (16x fewer tokens!)
                u2 = plugins["dcae32"].encode(backbone, z_compact, t_phys=1)
                zf_rec = plugins["flux1"].decode(backbone, u2, t_phys=1)
            torch.npu.synchronize()
            if i > 0:
                times.append((time.perf_counter() - t0) * 1000.0)
            z_rt_preds.append(zf_rec[:, :, 0].float().cpu())
        ad_fl = load_vae_decoder_for_eval("flux1", device=device, dtype=torch.bfloat16)
        rec = decode_latents_batched(ad_fl, torch.cat(z_rt_preds, dim=0), batch_size=1)
        ora = decode_latents_batched(ad_fl, z_fl_all.float(), batch_size=1)
        m_gt = compute_image_metrics(rec, gt_px, lpips_fn, device, batch_size=2)
        m_or = compute_image_metrics(rec, ora, lpips_fn, device, batch_size=2)
        res["h1_8x_2d_flux_dcae_flux_1024"] = {
            "compression_ratio": "8.0x bytes (512 KB -> 64 KB, 16x fewer tokens)",
            "vs_gt": m_gt,
            "vs_flux_oracle": m_or,
            "roundtrip_ms": round(float(np.mean(times)), 1),
        }
        print(f"[AppH1:8x 2D Compress] FLUX->DC-AE->FLUX (1024^2): vs_Ora={m_or} vs_GT={m_gt}", flush=True)

        # Curated bright visual QC for H1
        for k in ["p08_bengal_tiger", "p13_shinjuku_signs"]:
            fp = CURATED_DIR / "images" / f"{k}.jpg"
            if fp.exists():
                im = load_curated_image(fp, (1024, 1024))
                zf = ad_fl.encode_raw(im.unsqueeze(2).to(device, dtype=torch.bfloat16))
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    z_c = plugins["dcae32"].decode(backbone, plugins["flux1"].encode(backbone, zf, t_phys=1), t_phys=1)
                    zf_r = plugins["flux1"].decode(backbone, plugins["dcae32"].encode(backbone, z_c, t_phys=1), t_phys=1)
                im_rec = ad_fl.decode_raw(zf_r)[:, :, 0].float().clamp(-1.0, 1.0).cpu()
                im_ora = ad_fl.decode_raw(zf)[:, :, 0].float().clamp(-1.0, 1.0).cpu()
                mc = compute_image_metrics(im_rec, im_ora, lpips_fn, device, batch_size=1)
                save_annotated_strip(
                    [
                        ("Original 1024^2 (FLUX.1 512 KB)", im_ora[0]),
                        (f"Zero-Dec 8.0x Round-Trip ({mc['psnr']:.2f}dB / LP {mc['lpips']:.3f})", im_rec[0]),
                    ],
                    h_dir / f"apph1_8x_compress_2d_{k}.jpg",
                    banner=f"App H1: Zero-Decode 8.0x Latent Storage Compression (FLUX.1 -> U -> DC-AE 32x -> U -> FLUX.1) | {k}",
                )
        del ad_fl
        gc.collect()
        torch.npu.empty_cache()

    # H2: 4.0x 3D Video Compression (Wan 2.1 -> U -> Unseen LTX-2.3 [32x fewer tokens!] -> U -> Wan 2.1, 480p33f!)
    if "ltx23" in plugins:
        c3d = load_video_cache(["wan21"], split="ood_hr", load_pixels=True)
        gt_v = c3d["pixels"].float()
        zw_all = c3d["wan21"]
        c_wan = get_temporal_centers("wan21", 33, device)
        c_ltx = get_temporal_centers("ltx23", 33, device)
        ctx_to_ltx = get_temporal_align_ctx("ltx23", "from_canon", 33, device)
        ctx_from_ltx = get_temporal_align_ctx("ltx23", "to_canon", 33, device)
        z_preds, times = [], []
        for i in range(zw_all.shape[0]):
            zw = zw_all[i : i + 1].to(device, dtype=torch.bfloat16)
            torch.npu.synchronize(); t0 = time.perf_counter()
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u1 = plugins["wan21"].encode(backbone, zw, src_centers=c_wan, t_phys=33)
                z_ltx = plugins["ltx23"].decode(backbone, u1, tgt_centers=c_ltx, t_phys=33, align_ctx=ctx_to_ltx)
                u2 = plugins["ltx23"].encode(backbone, z_ltx, src_centers=c_ltx, t_phys=33, align_ctx=ctx_from_ltx)
                zw_rec = plugins["wan21"].decode(backbone, u2, tgt_centers=c_wan, t_phys=33)
            torch.npu.synchronize()
            if i > 0:
                times.append((time.perf_counter() - t0) * 1000.0)
            z_preds.append(zw_rec.float().cpu())
        ad_w = load_3d_vae_decoder("wan21", device=device, dtype=torch.bfloat16)
        rec_v = decode_video_latents_bs1(ad_w, torch.cat(z_preds, dim=0), t_phys=33)
        ora_v = decode_video_latents_bs1(ad_w, zw_all.float(), t_phys=33)
        m_gt = compute_video_metrics(rec_v, gt_v, lpips_fn)
        m_or = compute_video_metrics(rec_v, ora_v, lpips_fn)
        res["h2_4x_3d_wan21_ltx23_wan21_480p"] = {
            "compression_ratio": "3.6x-4.0x bytes (32x fewer tokens!)",
            "vs_gt": m_gt,
            "vs_wan21_oracle": m_or,
            "roundtrip_ms": round(float(np.mean(times)), 1),
        }
        print(f"[AppH2:4x 3D Compress] Wan2.1->LTX2.3->Wan2.1 (480p33f): vs_Ora={m_or} vs_GT={m_gt}", flush=True)

        fp_v = CURATED_DIR / "videos" / "v13_harbor_boats.mp4"
        if fp_v.exists():
            v_cur = load_curated_video(fp_v, t_frames=33, size_hw=(480, 832))
            zw = ad_w.encode_raw(v_cur.to(device, dtype=torch.bfloat16))
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                z_ltx = plugins["ltx23"].decode(backbone, plugins["wan21"].encode(backbone, zw, src_centers=c_wan, t_phys=33), tgt_centers=c_ltx, t_phys=33, align_ctx=ctx_to_ltx)
                zw_r = plugins["wan21"].decode(backbone, plugins["ltx23"].encode(backbone, z_ltx, src_centers=c_ltx, t_phys=33, align_ctx=ctx_from_ltx), tgt_centers=c_wan, t_phys=33)
            vr = decode_video_latents_bs1(ad_w, zw_r.float().cpu(), t_phys=33)
            vo = decode_video_latents_bs1(ad_w, zw.float().cpu(), t_phys=33)
            mc = compute_video_metrics(vr, vo, lpips_fn)
            save_annotated_strip(
                [
                    ("Wan 2.1 Oracle 480p", vo[0, :, 16]),
                    (f"Zero-Dec 4x 3D Round-Trip via LTX-2.3 ({mc['psnr']:.2f}dB / LP {mc['lpips']:.3f})", vr[0, :, 16]),
                ],
                h_dir / "apph2_4x_compress_3d_v13_harbor_boats_f16.jpg",
                banner="App H2: Zero-Decode 4.0x 3D Video Latent Compression (Wan2.1 -> U -> LTX-2.3 -> U -> Wan2.1)",
            )
        del ad_w
        gc.collect()
        torch.npu.empty_cache()

    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrain-dir", required=True)
    ap.add_argument("--plugins", nargs="*", default=[])
    ap.add_argument("--tasks", default="d_sr,e_ti2v,f_inpaint,g_v2v,h_compress")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    device = torch.device("npu:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    backbone, plugins, _ = load_frozen_backbone_and_known(Path(args.pretrain_dir), device)
    for name, ckpt in parse_plugin_specs(args.plugins).items():
        plugins[name] = load_onboarded_plugin(ckpt, backbone, device)
    print(f"[Phase-3 Apps] Loaded {len(plugins)} VAEs: {sorted(plugins.keys())} | tasks={tasks}", flush=True)

    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    summary: Dict = {"pretrain_dir": str(args.pretrain_dir), "tasks": tasks}

    if "d_sr" in tasks:
        summary["app_d_ultraflash_1k_sr"] = run_app_d_ultraflash_1k_sr(backbone, plugins, out_dir, device, lpips_fn)
    if "e_ti2v" in tasks:
        summary["app_e_wan22_ti2v_5b"] = run_app_e_wan22_ti2v_5b(backbone, plugins, out_dir, device, lpips_fn)
    if "f_inpaint" in tasks:
        summary["app_f_latent_inpaint"] = run_app_f_latent_inpaint(backbone, plugins, out_dir, device, lpips_fn)
    if "g_v2v" in tasks:
        summary["app_g_3d_to_2d_v2v"] = run_app_g_3d_to_2d_v2v(backbone, plugins, out_dir, device, lpips_fn)
    if "h_compress" in tasks:
        summary["app_h_latent_compression"] = run_app_h_latent_compression(backbone, plugins, out_dir, device, lpips_fn)

    tag = "_".join(tasks)
    out_p = out_dir / f"phase3_apps_{tag}_summary.json"
    tmp = out_p.with_suffix(".json.partial")
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.rename(out_p)
    print(f"[Phase-3 Apps] ALL TASKS DONE! Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
