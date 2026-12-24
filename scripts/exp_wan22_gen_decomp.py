#!/usr/bin/env python3
"""
Exp C-Fix (W3 / Q2): Strict Same-8-Clip Wan 2.2 TI2V-5B [Gen] vs [Enc] Audit + Complete Error Decomposition.
  1. Verifies exact consistency between `pipe.vae.decode(latents)` and `ad_w22.decode_raw(wan22_dit_norm_to_raw(latents))`.
  2. Re-encodes the EXACT SAME 8 generated 480p 33f videos via `ad_w22.encode_raw(x_w22_gen)` for true same-content [Enc].
  3. Evaluates encoder-only UniLatent (ZERO Wan 2.2 [Gen] training) on `wan22->wan21` (1-hop) & `wan22->hunyuan` (2-hop).
  4. Decomposes `[Gen]` vs `PixelRT` MSE into:
       - Global RGB mean / DC brightness-color bias (and PSNR after per-clip RGB mean removal)
       - Temporal split: frame t=0 vs frames t=1..32
       - 2D-FFT spatial frequency bands: Low (r<0.125), Mid (0.125..0.25), High (r>=0.25)
       - Latent distribution drift: mean/std of z_gen vs z_enc_same8
  5. Saves side-by-side PNG visual strip for human inspection.
"""
from __future__ import annotations

import gc
import json
import sys
import warnings
from pathlib import Path
from typing import Dict

warnings.filterwarnings("ignore")

import lpips
import numpy as np
import torch
import torch_npu  # noqa: F401
from PIL import Image

REPO_ROOT = Path("/cache/zihaohe/uni_latent_backbone")
CL_ROOT = Path("/cache/zihaohe/cross_latent_icml27")
for p in [str(CL_ROOT / "third_party"), str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(CL_ROOT / "src"), str(CL_ROOT / "scripts")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_fm_v8_parity_suite import V8Runtime, atomic_json_write, clear_npu
from eval_phase3_apps_dh import load_curated_image
import run_v66_wan22_ti2v_apps as _w22mod
_w22mod.WAN22_DIR = CL_ROOT / "models_wan22_ti2v"
from run_v66_wan22_ti2v_apps import (
    DEFAULT_NEG_PROMPT,
    load_wan22_ti2v_pipeline,
    model_fn_wan_video,
    wan22_dit_norm_to_raw,
    wan22_raw_to_dit_norm,
)
from unilatent.data_3d import decode_video_latents_bs1, load_3d_vae_decoder


PLUGINS = [
    f"wan22={REPO_ROOT}/runs/fm_adapters_v85/adapter_fm_wan22_ema.pt",
    f"hunyuan={REPO_ROOT}/runs/fm_adapters_v8/adapter_fm_hunyuan_ema.pt",
]

W22_SCENES = [
    (0, "s00", "A classic muscle car accelerating down a sunlit desert highway kicking up dust, cinematic tracking shot"),
    (2, "s02", "A woman standing in a sunlit wildflower meadow with gentle breeze moving her hair and dress, natural daylight"),
    (4, "s04", "Golden hour sunlight glinting across rolling mountain peaks and pine trees, slow aerial camera glide"),
    (6, "s06", "Waves rolling gently over wet coastal sand at sunset with warm reflections, tripod cinema shot"),
    (8, "s08", "Busy neon city street in light rain at night with glowing reflections on asphalt, steady camera"),
    (10, "s10", "An artisan shaping pottery on a spinning wheel in warm studio light, shallow depth of field"),
    (12, "s12", "Close-up of colorful tropical fish swimming through sunlit coral reef water, ultra crisp"),
    (14, "s14", "A steam train curving across a forested alpine viaduct in crisp morning light, steady pan"),
]


def psnr_from_mse(mse: float) -> float:
    return float(10.0 * np.log10(4.0 / max(mse, 1e-10)))


def compute_video_metrics(pred: torch.Tensor, ref: torch.Tensor, lp_fn) -> Dict[str, float]:
    pred_f = pred.float().clamp(-1.0, 1.0)
    ref_f = ref.float().clamp(-1.0, 1.0)
    mse = float(((pred_f - ref_f) ** 2).mean().clamp_min(1e-10).item())
    psnr = psnr_from_mse(mse)
    dp = pred_f[:, :, 1:] - pred_f[:, :, :-1]
    dr = ref_f[:, :, 1:] - ref_f[:, :, :-1]
    tmse = float(((dp - dr) ** 2).mean().clamp_min(1e-10).item())
    tpsnr = float(10.0 * np.log10(16.0 / tmse))
    t = pred_f.shape[2]
    idx = torch.linspace(0, t - 1, min(9, t)).long()
    dev = next(lp_fn.parameters()).device
    lps = [float(lp_fn(pred_f[:, :, int(k)].to(dev), ref_f[:, :, int(k)].to(dev)).mean().item()) for k in idx]
    return {"psnr": round(psnr, 2), "tpsnr": round(tpsnr, 2), "lpips": round(float(np.mean(lps)), 4)}


def decompose_error(pred: torch.Tensor, ref: torch.Tensor) -> Dict[str, float]:
    """Decompose [1, 3, T, H, W] error into DC/color shift, t=0 vs t>0, and spatial FFT frequency bands."""
    p = pred.float().clamp(-1.0, 1.0)
    r = ref.float().clamp(-1.0, 1.0)
    err = p - r
    total_mse = float((err ** 2).mean().item())

    # 1. Per-clip RGB global DC bias
    rgb_bias = err.mean(dim=(2, 3, 4), keepdim=True)  # [1, 3, 1, 1, 1]
    dc_mse = float((rgb_bias ** 2).mean().item())
    ac_mse = float(((err - rgb_bias) ** 2).mean().item())

    # 2. Temporal split: t=0 vs t=1..end
    mse_t0 = float((err[:, :, 0:1] ** 2).mean().item())
    mse_tpos = float((err[:, :, 1:] ** 2).mean().item())

    # 3. Per-frame DC bias (temporal brightness flicker)
    frame_dc = err.mean(dim=(3, 4), keepdim=True)
    frame_dc_mse = float((frame_dc ** 2).mean().item())

    # 4. 2D-FFT spatial frequency decomposition (averaged over sampled frames)
    e2d = err[0, :, ::4].permute(1, 0, 2, 3)  # [T', 3, H, W]
    F_e = torch.fft.fft2(e2d, norm="ortho")
    pow2 = (F_e.real ** 2 + F_e.imag ** 2)
    h, w = e2d.shape[-2], e2d.shape[-1]
    fy = torch.fft.fftfreq(h).view(-1, 1)
    fx = torch.fft.fftfreq(w).view(1, -1)
    rad = torch.sqrt(fy ** 2 + fx ** 2)
    tot_p = float(pow2.sum().item()) + 1e-12
    low_frac = float(pow2[:, :, rad < 0.125].sum().item()) / tot_p
    mid_frac = float(pow2[:, :, (rad >= 0.125) & (rad < 0.25)].sum().item()) / tot_p
    hi_frac = float(pow2[:, :, rad >= 0.25].sum().item()) / tot_p

    return {
        "psnr_raw": round(psnr_from_mse(total_mse), 2),
        "psnr_after_rgb_dc_fix": round(psnr_from_mse(ac_mse), 2),
        "psnr_t0": round(psnr_from_mse(mse_t0), 2),
        "psnr_t1_32": round(psnr_from_mse(mse_tpos), 2),
        "rgb_dc_mse_frac": round(dc_mse / max(total_mse, 1e-12), 4),
        "frame_dc_mse_frac": round(frame_dc_mse / max(total_mse, 1e-12), 4),
        "fft_low_frac": round(low_frac, 4),
        "fft_mid_frac": round(mid_frac, 4),
        "fft_high_frac": round(hi_frac, 4),
        "abs_rgb_bias_255": [round(float(abs(x)) * 127.5, 2) for x in rgb_bias[0, :, 0, 0, 0].tolist()],
    }


@torch.no_grad()
def sample_wan22_gen_latent(pipe, z_first_norm, ctx_pos, ctx_neg, num_frames=33, num_steps=24, cfg_scale=5.0, seed=2027):
    device = z_first_norm.device
    t_lat = (num_frames - 1) // 4 + 1
    h_lat, w_lat = z_first_norm.shape[-2], z_first_norm.shape[-1]
    pipe.scheduler.set_timesteps(num_steps, denoising_strength=1.0, shift=5.0)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    latents = torch.randn((1, 48, t_lat, h_lat, w_lat), generator=gen, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
    z0 = z_first_norm.to(device=device, dtype=torch.bfloat16)
    latents[:, :, 0:1] = z0
    for pid, timestep in enumerate(pipe.scheduler.timesteps):
        ts = timestep.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        n_pos = model_fn_wan_video(dit=pipe.dit, latents=latents, timestep=ts, context=ctx_pos, fuse_vae_embedding_in_latents=True)
        n_neg = model_fn_wan_video(dit=pipe.dit, latents=latents, timestep=ts, context=ctx_neg, fuse_vae_embedding_in_latents=True)
        n_pred = n_neg + cfg_scale * (n_pos - n_neg)
        latents = pipe.scheduler.step(n_pred, pipe.scheduler.timesteps[pid], latents)
        latents[:, :, 0:1] = z0
    z_raw = wan22_dit_norm_to_raw(latents).float().cpu()
    vid = pipe.vae.decode(latents, device=device, tiled=False, tile_size=None, tile_stride=None).float().clamp(-1.0, 1.0).cpu()
    return z_raw, vid


@torch.no_grad()
def main() -> None:
    device = torch.device("npu:0")
    lp_alex = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    out_json = REPO_ROOT / "runs/r2_ac_hardening/wan22_gen_decomp.json"

    img_dir = CL_ROOT / "curated_v8/media/images"
    img_paths = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    ad_w22 = load_3d_vae_decoder("wan22", device=device, dtype=torch.bfloat16)
    z0_map = {}
    for idx, tag, _ in W22_SCENES:
        im = load_curated_image(img_paths[idx % len(img_paths)], (480, 832)).float()
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            z0 = ad_w22.encode_raw(im.unsqueeze(2).to(device, dtype=torch.bfloat16)).float()
        z0_map[tag] = wan22_raw_to_dit_norm(z0).cpu()
    del ad_w22
    clear_npu()

    print("=== Generating 8 genuine 24-step 5B Wan 2.2 [Gen] 480p clips ===", flush=True)
    pipe_w22 = load_wan22_ti2v_pipeline(device)
    ctx_neg = pipe_w22.prompter.encode_prompt(DEFAULT_NEG_PROMPT, positive=False, device=device).cpu()
    ctx_pos = {tag: pipe_w22.prompter.encode_prompt(pr, positive=True, device=device).cpu() for _, tag, pr in W22_SCENES}
    if pipe_w22.text_encoder is not None:
        pipe_w22.text_encoder.to("cpu")
        clear_npu()
    ctx_neg = ctx_neg.to(device=device, dtype=torch.bfloat16)

    z_gen_l, x_pipe_l = [], []
    for ci, (_, tag, _) in enumerate(W22_SCENES):
        zr, xv = sample_wan22_gen_latent(pipe_w22, z0_map[tag].to(device), ctx_pos[tag].to(device, dtype=torch.bfloat16), ctx_neg, num_frames=33, num_steps=24, cfg_scale=5.0, seed=2027 + ci)
        z_gen_l.append(zr)
        x_pipe_l.append(xv[:, :, :33])
    z_w22_gen = torch.cat(z_gen_l, dim=0)
    x_w22_pipe = torch.cat(x_pipe_l, dim=0)
    del pipe_w22
    clear_npu()

    # CHECK 1 & 2: Verify ad_w22.decode_raw(z_w22_gen) vs pipe.vae.decode AND re-encode EXACT SAME 8 clips!
    ad_w22 = load_3d_vae_decoder("wan22", device=device, dtype=torch.bfloat16)
    ad_w22.model.requires_grad_(False).eval()
    x_w22_ad_l, z_w22_enc_same8_l = [], []
    for i in range(8):
        x_ad = decode_video_latents_bs1(ad_w22, z_w22_gen[i : i + 1], t_phys=33)[:, :, :33]
        x_w22_ad_l.append(x_ad)
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            ze = ad_w22.encode_raw(x_w22_pipe[i : i + 1].to(device, dtype=torch.bfloat16))
        z_w22_enc_same8_l.append(ze.float().cpu())
    x_w22_ad = torch.cat(x_w22_ad_l, dim=0)
    z_w22_enc_same8 = torch.cat(z_w22_enc_same8_l, dim=0)
    del ad_w22
    clear_npu()

    pipe_vs_ad_psnr = [psnr_from_mse(float(((x_w22_pipe[i] - x_w22_ad[i]) ** 2).mean().item())) for i in range(8)]
    lat_diff_t0 = float((z_w22_gen[:, :, 0:1] - z_w22_enc_same8[:, :, 0:1]).abs().mean().item())
    lat_diff_tp = float((z_w22_gen[:, :, 1:] - z_w22_enc_same8[:, :, 1:]).abs().mean().item())
    lat_rel_l2 = float((z_w22_gen - z_w22_enc_same8).norm() / (z_w22_enc_same8.norm() + 1e-8))
    print(f"  [SANITY] pipe.vae.decode vs ad_w22.decode_raw PSNR = {np.mean(pipe_vs_ad_psnr):.2f} dB (min {np.min(pipe_vs_ad_psnr):.2f})", flush=True)
    print(f"  [LATENT SHIFT] z_gen std={z_w22_gen.std():.4f} vs z_enc_same8 std={z_w22_enc_same8.std():.4f} | L1(t=0)={lat_diff_t0:.4f}, L1(t>0)={lat_diff_tp:.4f}, relL2={lat_rel_l2:.4f}", flush=True)

    # Translate BOTH z_w22_gen AND z_w22_enc_same8 with encoder-only UniLatent!
    rt = V8Runtime(REPO_ROOT / "runs/fm_backbone", PLUGINS, device)
    _orig = rt.get_ctx
    def _safe(v, d, t):
        try:
            return _orig(v, d, t)
        except Exception:
            return None
    rt.get_ctx = _safe

    preds = {}
    for tgt in ("wan21", "hunyuan"):
        rt.attach_only(["wan22", tgt], for_3d=True)
        preds[(tgt, "gen")] = torch.cat([rt.translate("wan22", tgt, z_w22_gen[i : i + 1].to(device), t_phys=33)[0].float().cpu() for i in range(8)], dim=0)
        preds[(tgt, "enc_same8")] = torch.cat([rt.translate("wan22", tgt, z_w22_enc_same8[i : i + 1].to(device), t_phys=33)[0].float().cpu() for i in range(8)], dim=0)
        rt.detach_all_grafts()
    rt.offload_to_cpu()
    del rt
    clear_npu()

    res = {
        "n_clips": 8,
        "sanity_pipe_vs_ad_psnr": round(float(np.mean(pipe_vs_ad_psnr)), 2),
        "latent_stats": {
            "z_gen_std": round(float(z_w22_gen.std()), 4),
            "z_enc_same8_std": round(float(z_w22_enc_same8.std()), 4),
            "z_gen_mean": round(float(z_w22_gen.mean()), 4),
            "z_enc_same8_mean": round(float(z_w22_enc_same8.mean()), 4),
            "l1_t0": round(lat_diff_t0, 4),
            "l1_tpos": round(lat_diff_tp, 4),
            "rel_l2": round(lat_rel_l2, 4),
        },
        "routes": {},
    }

    strip_saved = False
    for tgt in ("wan21", "hunyuan"):
        ad_t = load_3d_vae_decoder(tgt, device=device, dtype=torch.bfloat16)
        ad_t.model.requires_grad_(False).eval()
        # Precompute PixelRT reference on the exact same 8 generated videos
        rt_recs = []
        for i in range(8):
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                z_rt = ad_t.encode_raw(x_w22_pipe[i : i + 1].to(device, dtype=torch.bfloat16))
            rt_recs.append(decode_video_latents_bs1(ad_t, z_rt.float().cpu(), t_phys=33)[:, :, :33])

        for mode in ("gen", "enc_same8"):
            m_src_l, m_rt_l, dec_rt_l, dec_src_l = [], [], [], []
            for i in range(8):
                rec = decode_video_latents_bs1(ad_t, preds[(tgt, mode)][i : i + 1], t_phys=33)[:, :, :33]
                m_src_l.append(compute_video_metrics(rec, x_w22_pipe[i : i + 1], lp_alex))
                m_rt_l.append(compute_video_metrics(rec, rt_recs[i], lp_alex))
                dec_rt_l.append(decompose_error(rec, rt_recs[i]))
                dec_src_l.append(decompose_error(rec, x_w22_pipe[i : i + 1]))
                if tgt == "wan21" and mode == "gen" and i == 0 and not strip_saved:
                    # Save a compact visual strip: t=0, t=16, t=32 for Src vs PixelRT vs UniLatent[Gen]
                    rows = []
                    for t_idx in (0, 16, 32):
                        a = ((x_w22_pipe[0, :, t_idx].clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).numpy()
                        b = ((rt_recs[0][0, :, t_idx].clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).numpy()
                        c = ((rec[0, :, t_idx].clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).numpy()
                        rows.append(np.concatenate([a, b, c], axis=1))
                    Image.fromarray(np.concatenate(rows, axis=0)).save(REPO_ROOT / "runs/r2_ac_hardening/wan22_gen_visual_check.png")
                    strip_saved = True

            rk = f"wan22->{tgt}_{mode}"
            res["routes"][rk] = {
                "vs_src": {
                    "psnr": round(float(np.mean([m["psnr"] for m in m_src_l])), 2),
                    "psnr_std": round(float(np.std([m["psnr"] for m in m_src_l])), 2),
                    "tpsnr": round(float(np.mean([m["tpsnr"] for m in m_src_l])), 2),
                    "lpips": round(float(np.mean([m["lpips"] for m in m_src_l])), 4),
                },
                "vs_pixelrt": {
                    "psnr": round(float(np.mean([m["psnr"] for m in m_rt_l])), 2),
                    "psnr_std": round(float(np.std([m["psnr"] for m in m_rt_l])), 2),
                    "tpsnr": round(float(np.mean([m["tpsnr"] for m in m_rt_l])), 2),
                    "lpips": round(float(np.mean([m["lpips"] for m in m_rt_l])), 4),
                },
                "decomp_vs_pixelrt": {
                    k: (
                        [round(float(np.mean([d[k][j] for d in dec_rt_l])), 2) for j in range(3)]
                        if k == "abs_rgb_bias_255"
                        else round(float(np.mean([d[k] for d in dec_rt_l])), 4)
                    )
                    for k in dec_rt_l[0].keys()
                },
            }
            r0 = res["routes"][rk]
            d0 = r0["decomp_vs_pixelrt"]
            print(
                f"  [{rk:22s}] vs_src={r0['vs_src']['psnr']:.2f}+-{r0['vs_src']['psnr_std']:.2f} (LP {r0['vs_src']['lpips']:.4f}) | "
                f"vs_RT={r0['vs_pixelrt']['psnr']:.2f}+-{r0['vs_pixelrt']['psnr_std']:.2f} (LP {r0['vs_pixelrt']['lpips']:.4f}) | "
                f"t0={d0['psnr_t0']:.2f} vs t1+={d0['psnr_t1_32']:.2f} | dc_fix={d0['psnr_after_rgb_dc_fix']:.2f} | "
                f"FFT L/M/H={d0['fft_low_frac']:.2f}/{d0['fft_mid_frac']:.2f}/{d0['fft_high_frac']:.2f}",
                flush=True,
            )
        del ad_t
        clear_npu()

    atomic_json_write(res, out_json)
    print(f"\n[DONE] Saved Wan 2.2 same-8-clip [Gen] decomposition -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
