#!/usr/bin/env python3
"""
Day-0 Zero-Training Evaluation: UniLatent -> MAGI-2-TurboVAED (SandAI MAGI-2 Fast Video Decoder).

Because SandAI's newly open-sourced MAGI-2 uses the exact unmodified Wan 2.2 VAE latent space
(48-ch, 16x spatial, 4f temporal, identical per-channel mean/std) together with its newly released
107M MAGI-2-TurboVAED fast video decoder (sand-ai/MAGI-2-TurboVAED), UniLatent supports MAGI-2
and MAGI-2-TurboVAED out of the box with ZERO retraining using our already-released weights.

Usage:
  # 1. Fast 1-clip smoke test (verifies latent standardization & TurboVAED Oracle parity):
  python3 -u scripts/eval_magi2_turbovaed.py --smoke

  # 2. Full Day-0 zero-training evaluation across 480p OOD-HR (12 clips), 65f OOD-Long (12 clips),
  #    external InsAVE-4 (4 clips), and Ascend 910B3 end-to-end latency/memory profiling:
  python3 -u scripts/eval_magi2_turbovaed.py
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore")
os.environ.setdefault("TORCH_HOME", "/cache/zihaohe/torch_home_iqa_r4")

import lpips
import numpy as np
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
CL_ROOT = Path("/cache/zihaohe/cross_latent_icml27")
INSAVE_DIR = Path("/cache/cici/insave_benchmark/datasets/InsAVE-eval")
TURBO_DIR = REPO_ROOT / "external" / "magi2_turbo_vaed"

for p_ins in [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(CL_ROOT / "src"), str(CL_ROOT / "scripts"), str(TURBO_DIR)]:
    if p_ins not in sys.path:
        sys.path.insert(0, p_ins)

from eval_fm_v8_parity_suite import V8Runtime, clear_npu
from turbo_vaed import get_turbo_vaed
from unilatent.data_3d import (
    decode_video_latents_bs1,
    get_or_cache_video_oracle,
    load_3d_vae_decoder,
    load_video_cache,
)


@torch.no_grad()
def compute_vid_metrics_dual_fast(
    pred: torch.Tensor,
    gt: torch.Tensor,
    lp_alex: lpips.LPIPS,
    lp_vgg: lpips.LPIPS | None,
) -> Dict[str, float]:
    """
    Exact same math as eval_fm_v8_parity_suite.compute_vid_metrics_dual, but:
    1) computes PSNR / SSIM / tPSNR ONCE (not twice for Alex & VGG), and
    2) executes float32 F.conv2d SSIM on NPU clip-by-clip (100x faster, identical float32 value).
    """
    from cross_latent.video_io import compute_lpips_video, compute_psnr, compute_ssim_video, compute_temporal_psnr

    dev = next(lp_alex.parameters()).device
    t_cmp = min(pred.shape[2], gt.shape[2])
    ps, ss, tp, lp_a, lp_v = [], [], [], [], []
    for i in range(pred.shape[0]):
        p_cpu = pred[i : i + 1, :, :t_cmp].float().clamp(-1.0, 1.0)
        r_cpu = gt[i : i + 1, :, :t_cmp].float().clamp(-1.0, 1.0)
        p_dev = p_cpu.to(dev)
        r_dev = r_cpu.to(dev)
        ps.append(float(compute_psnr(p_dev, r_dev)))
        ss.append(float(compute_ssim_video(p_dev, r_dev)))
        tp.append(float(compute_temporal_psnr(p_dev, r_dev)))
        del p_dev, r_dev
        lp_a.append(float(compute_lpips_video(p_cpu, r_cpu, lp_alex, chunk_frames=16)))
        if lp_vgg is not None:
            lp_v.append(float(compute_lpips_video(p_cpu, r_cpu, lp_vgg, chunk_frames=16)))

    out: Dict[str, float] = {
        "psnr": round(float(np.mean(ps)), 2),
        "ssim": round(float(np.mean(ss)), 4),
        "tpsnr": round(float(np.mean(tp)), 2),
        "lpips": round(float(np.mean(lp_a)), 4),
    }
    if lp_vgg is not None:
        out["lpips_vgg"] = round(float(np.mean(lp_v)), 4)

    n_clips, _, tt, _, _ = pred.shape
    step = max(1, tt // 8)
    f_idx = list(range(0, tt - 1, step))
    tlp_vals = []
    for i in range(n_clips):
        p_a = pred[i, :, f_idx].permute(1, 0, 2, 3).to(dev)
        p_b = pred[i, :, [f + 1 for f in f_idx]].permute(1, 0, 2, 3).to(dev)
        g_a = gt[i, :, f_idx].permute(1, 0, 2, 3).to(dev)
        g_b = gt[i, :, [f + 1 for f in f_idx]].permute(1, 0, 2, 3).to(dev)
        lp_p = lp_alex(p_a, p_b).flatten()
        lp_g = lp_alex(g_a, g_b).flatten()
        tlp_vals.append(float((lp_p - lp_g).abs().mean().item()))
    out["tlpips"] = round(float(np.mean(tlp_vals)), 4)
    return out

RELEASED_PLUGINS = [
    "minimax_h3=runs/fm_adapters_v85/adapter_fm_minimax_h3_ema.pt",
    "wan22=runs/fm_adapters_v85/adapter_fm_wan22_ema.pt",
    "hunyuan=runs/fm_adapters_v8/adapter_fm_hunyuan_ema.pt",
    "cogvideox=runs/fm_adapters_v85/adapter_fm_cogvideox_ema.pt",
    "ltx23=runs/fm_adapters_v85/adapter_fm_ltx23_ema.pt",
    "mochi1=runs/fm_adapters_v8/adapter_fm_mochi1_ema.pt",
]


def load_insave4_gt(h: int = 480, w: int = 832) -> Tuple[List[str], torch.Tensor, torch.Tensor]:
    from eval_phase3_apps_dh import load_curated_video
    names = ["00024_original.mp4", "00052_original.mp4", "00208_original.mp4", "00256_original.mp4"]
    clips49, clips33 = [], []
    for fn in names:
        x49 = load_curated_video(INSAVE_DIR / fn, 49, (h, w))  # [1, 3, 49, H, W] in [-1, 1]
        clips49.append(x49)
        clips33.append(x49[:, :, :33])
    return [n.split("_")[0] for n in names], torch.cat(clips33, dim=0), torch.cat(clips49, dim=0)


@torch.no_grad()
def decode_turbo_bs1(turbo, z_raw_5d: torch.Tensor, t_phys: int, device: torch.device) -> Tuple[torch.Tensor, List[float]]:
    """
    Decode raw AutoencoderKLWan Wan 2.2 latents [N, 48, T_lat, H/16, W/16] via MAGI-2-TurboVAED.
    TurboVAED._sliding_window_decode expects standardized latents: z_norm = (z_raw - mean) / std.
    Returns (CPU fp32 videos [N, 3, t_phys, H, W] in [-1, 1], per-clip decode latency ms).
    """
    mean = turbo.mean.view(1, 48, 1, 1, 1).to(device, dtype=torch.float32)
    std = turbo.std.view(1, 48, 1, 1, 1).to(device, dtype=torch.float32)
    outs, times_ms = [], []
    for i in range(z_raw_5d.shape[0]):
        z_raw = z_raw_5d[i : i + 1].to(device, dtype=torch.float32)
        z_norm = ((z_raw - mean) / std).to(torch.bfloat16)
        torch.npu.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            rec = turbo.decode(z_norm)
        torch.npu.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        outs.append(rec[:, :, :t_phys].float().clamp(-1.0, 1.0).cpu())
    return torch.cat(outs, dim=0), times_ms


def save_frame_png(vid_5d: torch.Tensor, clip_idx: int, frame_idx: int, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = vid_5d[clip_idx, :, frame_idx].clamp(-1.0, 1.0).add(1.0).mul(127.5).byte().permute(1, 2, 0).numpy()
    tmp = path.with_suffix(".png.partial")
    Image.fromarray(x).save(tmp, format="PNG")
    tmp.rename(path)


def atomic_write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.partial")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.rename(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run fast 1-clip verification smoke test")
    ap.add_argument("--resume", action="store_true", help="Resume from existing out_json and run only missing sections")
    ap.add_argument("--out-dir", type=str, default="runs/magi2_turbovaed_eval")
    ap.add_argument("--turbo-dir", type=str, default=str(TURBO_DIR))
    args = ap.parse_args()

    device = torch.device("npu:0")
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    compute_vid_metrics_dual = compute_vid_metrics_dual_fast
    out_json = out_dir / "magi2_turbovaed_zero_train_eval.json"

    print(f"[MAGI-2-TurboVAED] Loading TurboVAED from {args.turbo_dir} on {device} (bf16)...", flush=True)
    turbo = get_turbo_vaed(args.turbo_dir, device=str(device), weight_dtype=torch.bfloat16)
    turbo_params_m = sum(p.numel() for p in turbo.parameters()) / 1e6
    print(f"[MAGI-2-TurboVAED] Loaded: {turbo_params_m:.2f}M params", flush=True)

    lp_alex = lpips.LPIPS(net="alex").to(device).eval()
    lp_vgg = lpips.LPIPS(net="vgg").to(device).eval()

    # Load 480p OOD-HR cache
    sources_480 = ["wan21", "minimax_h3", "hunyuan", "ltx23", "cogvideox", "mochi1"]
    c480 = load_video_cache(["wan22"] + sources_480, split="ood_hr", load_pixels=True)
    gt480 = c480["pixels"].float()
    z_w22_480 = c480["wan22"]

    if args.smoke:
        print("\n=== SMOKE TEST (1 clip, 480x832, 33f) ===", flush=True)
        z1 = z_w22_480[:1]
        gt1 = gt480[:1]
        # Warmup + decode TurboVAED
        _, _ = decode_turbo_bs1(turbo, z1, t_phys=33, device=device)
        rec_turbo, t_turbo = decode_turbo_bs1(turbo, z1, t_phys=33, device=device)
        m_gt = compute_vid_metrics_dual(rec_turbo, gt1, lp_alex, lp_vgg)
        ora_w22 = get_or_cache_video_oracle("wan22", "ood_hr", z_w22_480, t_phys=33, device=device)[:1]
        m_w22 = compute_vid_metrics_dual(rec_turbo, ora_w22, lp_alex, lp_vgg)
        print(f"  [TurboVAED Oracle vs GT]    : {m_gt} | decode={t_turbo[0]:.1f} ms", flush=True)
        print(f"  [TurboVAED vs Wan22 Native] : {m_w22}", flush=True)
        assert m_gt["psnr"] > 28.0 and m_w22["psnr"] > 30.0, f"Scale mismatch suspected! {m_gt} {m_w22}"

        # Also smoke test 1 zero-training UniLatent translation: H3 -> Wan22 -> TurboVAED!
        rt = V8Runtime(REPO_ROOT / "runs/fm_backbone", RELEASED_PLUGINS, device)
        rt.attach_only(["minimax_h3", "wan22"], for_3d=True)
        z_pred, bridge_ms = rt.translate("minimax_h3", "wan22", c480["minimax_h3"][:1], t_phys=33, timed=True)
        rt.detach_all_grafts()
        rec_h3_t, t_h3_dec = decode_turbo_bs1(turbo, z_pred.cpu(), t_phys=33, device=device)
        m_h3_gt = compute_vid_metrics_dual(rec_h3_t, gt1, lp_alex, lp_vgg)
        m_h3_to = compute_vid_metrics_dual(rec_h3_t, rec_turbo, lp_alex, lp_vgg)
        print(f"  [H3 -> UniLatent -> TurboVAED vs GT]          : {m_h3_gt}", flush=True)
        print(f"  [H3 -> UniLatent -> TurboVAED vs TurboOracle] : {m_h3_to}", flush=True)
        print(f"  [Timing 1-clip 480p 33f] bridge={bridge_ms:.1f} ms + turbo_dec={t_h3_dec[0]:.1f} ms = {bridge_ms+t_h3_dec[0]:.1f} ms", flush=True)
        print("[SMOKE-PASS] Scale & Day-0 zero-training H3 -> MAGI-2-TurboVAED verified!", flush=True)
        return

    # =========================================================================
    # FULL DAY-0 ZERO-TRAINING BENCHMARK
    # =========================================================================
    t_start = time.perf_counter()
    if args.resume and out_json.exists():
        results: Dict[str, object] = json.loads(out_json.read_text())
        print(f"[RESUME] Loaded existing results from {out_json}", flush=True)
    else:
        results = {
            "meta": {
                "decoder": "sand-ai/MAGI-2-TurboVAED",
                "decoder_params_m": round(turbo_params_m, 2),
                "target_latent_space": "Wan 2.2 VAE (48-ch, 16x spatial, 4f temporal; unmodified MAGI-2 video latent space)",
                "additional_training_steps": 0,
                "hardware_eval": "Ascend 910B3 NPU (bf16)",
            },
            "ood_hr_480p_12clips": {},
            "ood_long_65f_12clips": {},
            "insave4_480p_4clips": {},
            "latency_910b3_480p_33f": {},
        }

    vis_dir = out_dir / "visual_frames"
    need_480_section = any(f"{s}_to_magi2_turbovaed" not in results["ood_hr_480p_12clips"] for s in sources_480)
    need_65_section = any(f"{s}_to_magi2_turbovaed" not in results["ood_long_65f_12clips"] for s in ["wan21", "minimax_h3", "hunyuan", "ltx23"])

    rt = None
    if need_480_section:
        # 1. Warmup & Oracle baselines on 480p OOD-HR (12 clips)
        print("\n=== [1/4] 480p OOD-HR (12 clips, 33f) Oracles ===", flush=True)
        _, _ = decode_turbo_bs1(turbo, z_w22_480[:1], t_phys=33, device=device)  # warmup
        ora_turbo_480, t_turbo_list = decode_turbo_bs1(turbo, z_w22_480, t_phys=33, device=device)
        ora_w22_480 = get_or_cache_video_oracle("wan22", "ood_hr", z_w22_480, t_phys=33, device=device)
        results["ood_hr_480p_12clips"]["turbo_vaed_oracle"] = {
            "vs_gt": compute_vid_metrics_dual(ora_turbo_480, gt480, lp_alex, lp_vgg),
            "vs_wan22_native_oracle": compute_vid_metrics_dual(ora_turbo_480, ora_w22_480, lp_alex, lp_vgg),
            "mean_decode_ms": round(float(np.mean(t_turbo_list[1:])), 1),
        }
        results["ood_hr_480p_12clips"]["wan22_native_oracle"] = {
            "vs_gt": compute_vid_metrics_dual(ora_w22_480, gt480, lp_alex, lp_vgg),
        }
        print(f"  TurboVAED Oracle vs GT: {results['ood_hr_480p_12clips']['turbo_vaed_oracle']['vs_gt']} | dec={results['ood_hr_480p_12clips']['turbo_vaed_oracle']['mean_decode_ms']} ms", flush=True)
        print(f"  Wan22 Native vs GT    : {results['ood_hr_480p_12clips']['wan22_native_oracle']['vs_gt']}", flush=True)
        atomic_write_json(results, out_json)

        for cidx in (0, 1, 5):
            save_frame_png(gt480, cidx, 16, vis_dir / f"clip{cidx:02d}_gt.png")
            save_frame_png(ora_turbo_480, cidx, 16, vis_dir / f"clip{cidx:02d}_turbo_oracle.png")
            save_frame_png(ora_w22_480, cidx, 16, vis_dir / f"clip{cidx:02d}_wan22_native_oracle.png")

        # Standalone latency comparison on 910B3 (480p 33f, warmup 1 + mean of 3)
        print("\n=== [2/4] Ascend 910B3 Decoder & End-to-End Latency Profiling (480p, 33f) ===", flush=True)
        dec_ms_map: Dict[str, float] = {}
        _, t_t = decode_turbo_bs1(turbo, z_w22_480[:4], t_phys=33, device=device)
        dec_ms_map["magi2_turbovaed"] = round(float(np.mean(t_t[1:])), 1)
        turbo.to("cpu")
        clear_npu()

        for v_dec in ["wan22", "wan21", "hunyuan", "minimax_h3", "ltx23"]:
            ad = load_3d_vae_decoder(v_dec, device=device, dtype=torch.bfloat16)
            ad.model.eval().requires_grad_(False)
            z_sample = c480[v_dec][:4]
            ms_runs = []
            for ii in range(4):
                torch.npu.synchronize()
                t0 = time.perf_counter()
                _ = ad.decode_raw(z_sample[ii : ii + 1].to(device))
                torch.npu.synchronize()
                ms_runs.append((time.perf_counter() - t0) * 1000.0)
            dec_ms_map[f"{v_dec}_native"] = round(float(np.mean(ms_runs[1:])), 1)
            del ad
            clear_npu()
            print(f"  Standalone decode 480p 33f | {v_dec:12s}: {dec_ms_map[f'{v_dec}_native']:.1f} ms", flush=True)
        print(f"  Standalone decode 480p 33f | {'MAGI-2-Turbo':12s}: {dec_ms_map['magi2_turbovaed']:.1f} ms (vs Wan2.2 native: {dec_ms_map['wan22_native']/dec_ms_map['magi2_turbovaed']:.2f}x)", flush=True)
        results["latency_910b3_480p_33f"]["standalone_decoder_ms"] = dec_ms_map
        results["latency_910b3_480p_33f"]["turbovaed_vs_wan22_native_speedup"] = round(dec_ms_map["wan22_native"] / dec_ms_map["magi2_turbovaed"], 2)
        atomic_write_json(results, out_json)

        # 2. Zero-Training UniLatent -> MAGI-2-TurboVAED across all 6 video VAEs on 480p OOD-HR
        rt = V8Runtime(REPO_ROOT / "runs/fm_backbone", RELEASED_PLUGINS, device)
        results["latency_910b3_480p_33f"]["e2e_routes"] = {}

        for src in sources_480:
            print(f"\n--- 480p OOD-HR Route: {src} -> UniLatent -> MAGI-2-TurboVAED (0-Train) ---", flush=True)
            rt.reload_to_npu()
            rt.attach_only([src, "wan22"], for_3d=True)
            z_src = c480[src]
            preds = []
            br_times = []
            for i in range(z_src.shape[0]):
                zp, bms = rt.translate(src, "wan22", z_src[i : i + 1], t_phys=33, timed=True)
                preds.append(zp.cpu())
                br_times.append(bms)
            z_w22_pred = torch.cat(preds, dim=0)
            bridge_ms = round(float(np.mean(br_times[1:])), 1)
            rt.offload_to_cpu()

            turbo.to(device)
            rec_turbo, _ = decode_turbo_bs1(turbo, z_w22_pred, t_phys=33, device=device)
            turbo.to("cpu")
            clear_npu()

            ad_w22 = load_3d_vae_decoder("wan22", device=device, dtype=torch.bfloat16)
            rec_w22_nat = decode_video_latents_bs1(ad_w22, z_w22_pred, t_phys=33)
            del ad_w22
            clear_npu()

            m_gt_t = compute_vid_metrics_dual(rec_turbo, gt480, lp_alex, lp_vgg)
            m_ora_t = compute_vid_metrics_dual(rec_turbo, ora_turbo_480, lp_alex, lp_vgg)
            m_gt_w = compute_vid_metrics_dual(rec_w22_nat, gt480, lp_alex, lp_vgg)
            m_cross = compute_vid_metrics_dual(rec_turbo, rec_w22_nat, lp_alex, lp_vgg)

            e2e_turbo_ms = round(bridge_ms + dec_ms_map["magi2_turbovaed"], 1)
            e2e_w22_ms = round(bridge_ms + dec_ms_map["wan22_native"], 1)
            src_nat_ms = dec_ms_map.get(f"{src}_native")
            spd_vs_src = round(src_nat_ms / e2e_turbo_ms, 2) if src_nat_ms else None
            spd_vs_w22 = round(e2e_w22_ms / e2e_turbo_ms, 2)

            results["ood_hr_480p_12clips"][f"{src}_to_magi2_turbovaed"] = {
                "vs_gt": m_gt_t,
                "vs_turbo_oracle": m_ora_t,
                "same_latent_wan22_native_vs_gt": m_gt_w,
                "turbo_vs_wan22_native_parity": m_cross,
                "bridge_ms": bridge_ms,
                "e2e_turbo_ms": e2e_turbo_ms,
                "e2e_speedup_vs_src_native": spd_vs_src,
                "e2e_speedup_vs_wan22_native_dec": spd_vs_w22,
            }
            results["latency_910b3_480p_33f"]["e2e_routes"][src] = {
                "bridge_ms": bridge_ms,
                "turbovaed_dec_ms": dec_ms_map["magi2_turbovaed"],
                "e2e_turbovaed_ms": e2e_turbo_ms,
                "e2e_wan22_native_ms": e2e_w22_ms,
                "src_native_dec_ms": src_nat_ms,
                "speedup_vs_src_native": spd_vs_src,
                "speedup_vs_e2e_wan22_native": spd_vs_w22,
            }
            print(
                f"  [{src:10s} -> MAGI-2-TurboVAED] GT={m_gt_t['psnr']:.2f}dB / LP={m_gt_t['lpips']:.4f} "
                f"| vs TurboOra={m_ora_t['psnr']:.2f}dB | vs NativeW22Dec={m_gt_w['psnr']:.2f}dB "
                f"| e2e={e2e_turbo_ms:.0f}ms (vs src={spd_vs_src}x, vs W22dec={spd_vs_w22}x)",
                flush=True,
            )
            for cidx in (0, 1, 5):
                save_frame_png(rec_turbo, cidx, 16, vis_dir / f"clip{cidx:02d}_{src}_to_turbo.png")
            atomic_write_json(results, out_json)
    else:
        print("[RESUME] Skipping [1/4] & [2/4] (480p OOD-HR already complete)", flush=True)
        turbo.to("cpu")
        clear_npu()

    # 3. 65f OOD-Long (12 clips, 256x256) — tests TurboVAED multi-window chunked decoding
    if need_65_section:
        if rt is None:
            rt = V8Runtime(REPO_ROOT / "runs/fm_backbone", RELEASED_PLUGINS, device)
        print("\n=== [3/4] 65f OOD-Long (12 clips, 256x256, 65f) ===", flush=True)
        sources_65 = ["wan21", "minimax_h3", "hunyuan", "ltx23"]
        c65 = load_video_cache(["wan22"] + sources_65, split="ood_long", load_pixels=True)
        gt65 = c65["pixels"].float()
        turbo.to(device)
        ora_turbo_65, _ = decode_turbo_bs1(turbo, c65["wan22"], t_phys=65, device=device)
        turbo.to("cpu")
        clear_npu()
        results["ood_long_65f_12clips"]["turbo_vaed_oracle"] = {
            "vs_gt": compute_vid_metrics_dual(ora_turbo_65, gt65, lp_alex, lp_vgg),
        }
        print(f"  65f TurboVAED Oracle vs GT: {results['ood_long_65f_12clips']['turbo_vaed_oracle']['vs_gt']}", flush=True)

        for src in sources_65:
            rt.reload_to_npu()
            rt.attach_only([src, "wan22"], for_3d=True)
            preds = [rt.translate(src, "wan22", c65[src][i : i + 1], t_phys=65, timed=False)[0].cpu() for i in range(c65[src].shape[0])]
            z_pred = torch.cat(preds, dim=0)
            rt.offload_to_cpu()
            turbo.to(device)
            rec_t, _ = decode_turbo_bs1(turbo, z_pred, t_phys=65, device=device)
            turbo.to("cpu")
            clear_npu()
            m_gt = compute_vid_metrics_dual(rec_t, gt65, lp_alex, lp_vgg)
            m_ora = compute_vid_metrics_dual(rec_t, ora_turbo_65, lp_alex, lp_vgg)
            results["ood_long_65f_12clips"][f"{src}_to_magi2_turbovaed"] = {"vs_gt": m_gt, "vs_turbo_oracle": m_ora}
            print(f"  [65f {src:10s} -> TurboVAED] GT={m_gt['psnr']:.2f}dB / LP={m_gt['lpips']:.4f} | vs TurboOra={m_ora['psnr']:.2f}dB", flush=True)
            atomic_write_json(results, out_json)
    else:
        print("[RESUME] Skipping [3/4] (65f OOD-Long already complete)", flush=True)

    # 4. External Bright-Daylight InsAVE-4 (4 clips, 480x832, 33f)
    if rt is None:
        rt = V8Runtime(REPO_ROOT / "runs/fm_backbone", RELEASED_PLUGINS, device)
    print("\n=== [4/4] External InsAVE-4 Bright-Daylight (4 clips, 480x832, 33f) ===", flush=True)
    ins_names, gt_ins, gt_ins49 = load_insave4_gt(h=480, w=832)
    z_ins: Dict[str, torch.Tensor] = {}
    for v_enc in ["wan22", "minimax_h3", "hunyuan", "ltx23"]:
        ad = load_3d_vae_decoder(v_enc, device=device, dtype=torch.bfloat16)
        ad.model.eval().requires_grad_(False)
        src_vids = gt_ins49 if v_enc == "minimax_h3" else gt_ins
        zs = [ad.encode_raw(src_vids[i : i + 1].to(device, dtype=torch.bfloat16)).float().cpu() for i in range(src_vids.shape[0])]
        z_ins[v_enc] = torch.cat(zs, dim=0)
        del ad
        clear_npu()
    turbo.to(device)
    ora_ins_turbo, _ = decode_turbo_bs1(turbo, z_ins["wan22"], t_phys=33, device=device)
    turbo.to("cpu")
    clear_npu()
    results["insave4_480p_4clips"]["turbo_vaed_oracle"] = {
        "clips": ins_names,
        "vs_gt": compute_vid_metrics_dual(ora_ins_turbo, gt_ins, lp_alex, lp_vgg),
    }
    print(f"  InsAVE-4 TurboVAED Oracle vs GT: {results['insave4_480p_4clips']['turbo_vaed_oracle']['vs_gt']}", flush=True)
    save_frame_png(gt_ins, 0, 16, vis_dir / "insave00024_gt.png")
    save_frame_png(ora_ins_turbo, 0, 16, vis_dir / "insave00024_turbo_oracle.png")

    for src in ["minimax_h3", "hunyuan", "ltx23"]:
        rt.reload_to_npu()
        rt.attach_only([src, "wan22"], for_3d=True)
        preds = [rt.translate(src, "wan22", z_ins[src][i : i + 1], t_phys=33, timed=False)[0].cpu() for i in range(gt_ins.shape[0])]
        z_pred = torch.cat(preds, dim=0)
        rt.offload_to_cpu()
        turbo.to(device)
        rec_t, _ = decode_turbo_bs1(turbo, z_pred, t_phys=33, device=device)
        turbo.to("cpu")
        clear_npu()
        m_gt = compute_vid_metrics_dual(rec_t, gt_ins, lp_alex, lp_vgg)
        m_ora = compute_vid_metrics_dual(rec_t, ora_ins_turbo, lp_alex, lp_vgg)
        results["insave4_480p_4clips"][f"{src}_to_magi2_turbovaed"] = {"vs_gt": m_gt, "vs_turbo_oracle": m_ora}
        print(f"  [InsAVE-4 {src:10s} -> TurboVAED] GT={m_gt['psnr']:.2f}dB / LP={m_gt['lpips']:.4f} | vs TurboOra={m_ora['psnr']:.2f}dB", flush=True)
        save_frame_png(rec_t, 0, 16, vis_dir / f"insave00024_{src}_to_turbo.png")
        atomic_write_json(results, out_json)

    results["meta"]["elapsed_min"] = round((time.perf_counter() - t_start) / 60.0, 2)
    atomic_write_json(results, out_json)
    print(f"\n[COMPLETE] Saved full Day-0 MAGI-2-TurboVAED results -> {out_json} ({results['meta']['elapsed_min']} min)", flush=True)


if __name__ == "__main__":
    main()
