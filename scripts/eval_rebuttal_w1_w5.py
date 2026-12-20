"""
Rebuttal Evaluation Suite for W1-W5 (Zero Claim Shrinking, Hard Empirical Proof):
  1. w4_swap      : Exact dynamic LoRA hot-swap folding latency (r=48 & r=64 on 910B3)
                    + exact frozen host graft trunk param accounting (0 MB extra disk).
  2. w5a_multicycle: Multi-cycle temporal extrapolation across >1x & >2x the 68-frame
                    lcm(17,4) beat cycle (T=33, 65, 81, 137) with per-frame PSNR(t).
  3. w5b_ucomp    : App 6 Native U-Compositing vs. Target-Space Mapped Blending
                    (M_C * T_{A->C}(z_A) + (1-M_C) * T_{B->C}(z_B)) & Target-Space Oracle,
                    across C=Wan2.1 (8x), C=Wan2.2 (16x), C=LTX-2.3 (32x) + K=3 broadcast ms.
  4. w5c_curated16: Hard native 1024^2 Curated-16 high-frequency stills with mean+-std across
                    UniLatent O(N), 2D-DCT48 Hub O(N), PixelRT ceiling, and Target Oracle.
  5. w5d_perclip  : Per-clip mean+-std uncertainty on 12-clip 480p OOD-HR & 4-clip InsAVE-4.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import lpips
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu  # noqa: F401

REPO_ROOT = Path("/cache/zihaohe/uni_latent_backbone")
CL_ROOT = Path("/cache/zihaohe/cross_latent_icml27")
for p in [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(CL_ROOT / "src"), str(CL_ROOT / "scripts")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_fm_v8_parity_suite import (
    V8Runtime,
    atomic_json_write,
    clear_npu,
)
from eval_phase3_apps_dh import load_curated_image, load_curated_video
from train_fm_gate import load_fm_foundation
from unilatent.data_3d import (
    compute_video_metrics,
    decode_video_latents_bs1,
    load_3d_vae_decoder,
    load_video_cache,
)
from unilatent.data_and_loss import (
    compute_image_metrics,
    decode_latents_batched,
    load_vae_decoder_for_eval,
)
from unilatent.model_fm import (
    LoRAConv2d,
    LoRAConv3d,
    LoRALinear,
    inject_lora_into_module,
    load_lora_state_dict,
    prepare_h3_graft_vae,
)

V85_PLUGINS = [
    "minimax_h3=runs/fm_adapters_v85/adapter_fm_minimax_h3_ema.pt",
    "wan22=runs/fm_adapters_v85/adapter_fm_wan22_ema.pt",
    "hunyuan=runs/fm_adapters_v8/adapter_fm_hunyuan_ema.pt",
    "flux1=runs/fm_adapters_v85/adapter_fm_flux1_ema.pt",
    "dcae32=runs/fm_adapters_v8/adapter_fm_dcae32_ema.pt",
    "sdxl=runs/fm_adapters_v8/adapter_fm_sdxl_ema.pt",
    "sd21=runs/fm_adapters_v85/adapter_fm_sd21_ema.pt",
    "ltx23=runs/fm_adapters_v85/adapter_fm_ltx23_ema.pt",
]


def _per_frame_psnr(pred: torch.Tensor, gt: torch.Tensor) -> List[float]:
    T = min(pred.shape[2], gt.shape[2])
    out = []
    for t in range(T):
        mse = float(((pred[:, :, t].float() - gt[:, :, t].float()) ** 2).mean().item())
        out.append(round(10.0 * math.log10(4.0 / max(mse, 1e-10)), 3))
    return out


def _per_clip_stats(
    pred: torch.Tensor,
    gt: torch.Tensor,
    lp_alex: lpips.LPIPS,
    lp_vgg: Optional[lpips.LPIPS] = None,
) -> Dict:
    N = pred.shape[0]
    ps, ss, tp, lpa, lpv = [], [], [], [], []
    is_vid = pred.ndim == 5
    dev = torch.device("npu:0")
    for i in range(N):
        if is_vid:
            m = compute_video_metrics(pred[i : i + 1], gt[i : i + 1], lp_alex)
            ps.append(m["psnr"])
            ss.append(m["ssim"])
            tp.append(m["tpsnr"])
            lpa.append(m["lpips"])
            if lp_vgg is not None:
                mv = compute_video_metrics(pred[i : i + 1], gt[i : i + 1], lp_vgg)
                lpv.append(mv["lpips"])
        else:
            m = compute_image_metrics(pred[i : i + 1], gt[i : i + 1], lp_alex, dev, batch_size=1)
            ps.append(m["psnr"])
            ss.append(m["ssim"])
            lpa.append(m["lpips"])
            if lp_vgg is not None:
                mv = compute_image_metrics(pred[i : i + 1], gt[i : i + 1], lp_vgg, dev, batch_size=1)
                lpv.append(mv["lpips"])
    res = {
        "n": N,
        "psnr_mean": round(float(np.mean(ps)), 3),
        "psnr_std": round(float(np.std(ps)), 3),
        "psnr_min": round(float(np.min(ps)), 3),
        "psnr_max": round(float(np.max(ps)), 3),
        "ssim_mean": round(float(np.mean(ss)), 4),
        "ssim_std": round(float(np.std(ss)), 4),
        "lpips_alex_mean": round(float(np.mean(lpa)), 4),
        "lpips_alex_std": round(float(np.std(lpa)), 4),
        "per_sample_psnr": [round(float(x), 3) for x in ps],
    }
    if is_vid:
        res["tpsnr_mean"] = round(float(np.mean(tp)), 3)
        res["tpsnr_std"] = round(float(np.std(tp)), 3)
    if lpv:
        res["lpips_vgg_mean"] = round(float(np.mean(lpv)), 4)
        res["lpips_vgg_std"] = round(float(np.std(lpv)), 4)
    return res


def _inplace_hot_swap_fold(
    base_w: Dict[str, torch.Tensor],
    lora_pairs: List[Tuple[str, torch.Tensor, torch.Tensor, float, Tuple[int, ...]]],
    dst_w: Dict[str, torch.Tensor],
) -> None:
    """Algebraic LoRA hot-swap W_k = W_0 + (alpha/r) * (B @ A) directly on NPU."""
    for name, a_w, b_w, scale, shape in lora_pairs:
        w0 = base_w[name]
        delta = torch.mm(b_w, a_w).view(shape)
        dst_w[name].copy_(w0).add_(delta, alpha=scale)


def _extract_lora_fold_plan(mod_lora: nn.Module):
    base_w, dst_w, pairs = {}, {}, []
    for name, m in mod_lora.named_modules():
        if isinstance(m, (LoRAConv2d, LoRAConv3d, LoRALinear)):
            w0 = m.base.weight.detach().clone()
            dst = torch.empty_like(w0)
            if isinstance(m, LoRALinear):
                a_mat = m.lora_a.weight.detach()
                b_mat = m.lora_b.weight.detach()
            else:
                a_mat = m.lora_a.weight.detach().flatten(1)
                b_mat = m.lora_b.weight.detach().flatten(1)
            base_w[name] = w0
            dst_w[name] = dst
            pairs.append((name, a_mat, b_mat, float(m.scale), tuple(w0.shape)))
    return base_w, pairs, dst_w


@torch.no_grad()
def task_w4_swap(device: torch.device, smoke: bool) -> Dict:
    print("\n=== [TASK W4] Dynamic LoRA Hot-Swap Folding Latency + Host Graft Trunk Accounting ===", flush=True)
    bb, _, _ = load_fm_foundation(REPO_ROOT / "runs/fm_backbone", device)
    res: Dict = {
        "backbone_params_m": round(sum(p.numel() for p in bb.parameters()) / 1e6, 3),
        "lora_hotswap_ms": {},
        "host_graft_trunks_m": {},
    }

    for vae_nm, ck_rel in [
        ("wan22_r48", "runs/fm_adapters_v85/adapter_fm_wan22_ema.pt"),
        ("minimax_h3_r64", "runs/fm_adapters_v85/adapter_fm_minimax_h3_ema.pt"),
    ]:
        ck = torch.load(REPO_ROOT / ck_rel, map_location="cpu", weights_only=False)
        rk = int(ck["lora_rank"])
        fe = copy.deepcopy(bb.f_enc).to(device)
        fd = copy.deepcopy(bb.f_dec).to(device)
        inject_lora_into_module(fe, rank=rk, train_aux_head=True, unlock_dw_norms=bool(ck.get("unlock_dw_norms", True)))
        inject_lora_into_module(fd, rank=rk, train_aux_head=True, unlock_dw_norms=bool(ck.get("unlock_dw_norms", True)))
        load_lora_state_dict(fe, ck["lora_enc_state"])
        load_lora_state_dict(fd, ck["lora_dec_state"])
        fe.to(device=device, dtype=torch.bfloat16).eval()
        fd.to(device=device, dtype=torch.bfloat16).eval()

        b_e, p_e, d_e = _extract_lora_fold_plan(fe)
        b_d, p_d, d_d = _extract_lora_fold_plan(fd)
        n_iters = 5 if smoke else 25
        for _ in range(3):
            _inplace_hot_swap_fold(b_e, p_e, d_e)
            _inplace_hot_swap_fold(b_d, p_d, d_d)
        torch.npu.synchronize()
        ts_half, ts_both = [], []
        for _ in range(n_iters):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            _inplace_hot_swap_fold(b_e, p_e, d_e)
            torch.npu.synchronize()
            t1 = time.perf_counter()
            _inplace_hot_swap_fold(b_d, p_d, d_d)
            torch.npu.synchronize()
            t2 = time.perf_counter()
            ts_half.append((t1 - t0) * 1000.0)
            ts_both.append((t2 - t0) * 1000.0)
        lora_m = round(
            (sum(t.numel() for t in ck["lora_enc_state"].values()) + sum(t.numel() for t in ck["lora_dec_state"].values())) / 1e6,
            2,
        )
        res["lora_hotswap_ms"][vae_nm] = {
            "rank": rk,
            "n_adapted_layers_per_half": len(p_e),
            "single_half_median_ms": round(float(np.median(ts_half)), 2),
            "both_halves_median_ms": round(float(np.median(ts_both)), 2),
            "lora_params_m": lora_m,
        }
        print(
            f"  [HotSwap {vae_nm}] layers={len(p_e)}/half | 1-half={res['lora_hotswap_ms'][vae_nm]['single_half_median_ms']:.2f}ms | both={res['lora_hotswap_ms'][vae_nm]['both_halves_median_ms']:.2f}ms",
            flush=True,
        )
        del fe, fd, b_e, p_e, d_e, b_d, p_d, d_d
        clear_npu()

    del bb
    clear_npu()

    for v3 in ["wan21", "wan22", "hunyuan", "ltx23", "minimax_h3"]:
        ad = load_3d_vae_decoder(v3, device=torch.device("cpu"), dtype=torch.bfloat16)
        tot = sum(p.numel() for p in ad.model.parameters())
        enc_p = sum(p.numel() for p in ad.model.encoder.parameters()) if hasattr(ad.model, "encoder") else 0
        dec_p = sum(p.numel() for p in ad.model.decoder.parameters()) if hasattr(ad.model, "decoder") else 0
        entry = {"full_vae_m": round(tot / 1e6, 2), "encoder_m": round(enc_p / 1e6, 2), "decoder_m": round(dec_p / 1e6, 2)}
        if v3 == "minimax_h3":
            prepare_h3_graft_vae(ad, k_layers=18, trim_unused=True)
            tr = sum(p.numel() for p in ad.model.parameters())
            entry["trimmed_graft_trunk_m"] = round(tr / 1e6, 2)
        res["host_graft_trunks_m"][v3] = entry
        print(f"  [HostVAE 3D {v3:10s}] {entry}", flush=True)
        del ad
        gc.collect()
    for v2 in ["flux1", "sdxl", "sd21", "dcae32"]:
        ad = load_vae_decoder_for_eval(v2, device=torch.device("cpu"), dtype=torch.bfloat16)
        tot = sum(p.numel() for p in ad.model.parameters())
        enc_p = sum(p.numel() for p in ad.model.encoder.parameters()) if hasattr(ad.model, "encoder") else 0
        dec_p = sum(p.numel() for p in ad.model.decoder.parameters()) if hasattr(ad.model, "decoder") else 0
        res["host_graft_trunks_m"][v2] = {"full_vae_m": round(tot / 1e6, 2), "encoder_m": round(enc_p / 1e6, 2), "decoder_m": round(dec_p / 1e6, 2)}
        print(f"  [HostVAE 2D {v2:10s}] {res['host_graft_trunks_m'][v2]}", flush=True)
        del ad
        gc.collect()
    return res


@torch.no_grad()
def task_w5a_multicycle(rt: V8Runtime, lp_alex: lpips.LPIPS, lp_vgg: lpips.LPIPS, smoke: bool) -> Dict:
    print("\n=== [TASK W5a] Multi-Cycle Temporal Extrapolation across 68f Beat Period (33/65/81/137f) ===", flush=True)
    vid_dir = CL_ROOT / "curated_v8/media/videos"
    all_mp4s = sorted(vid_dir.glob("*.mp4"))
    sel_names = [
        "v01_girl_eggs.mp4",
        "v03_florence_tower.mp4",
        "v05_alpine_train.mp4",
        "v06_desert_moto.mp4",
        "v08_track_athletes.mp4",
        "v10_ocean_cliff.mp4",
    ]
    sel_paths = [vid_dir / nm for nm in sel_names if (vid_dir / nm).exists()]
    if len(sel_paths) < 6:
        sel_paths = all_mp4s[:6]
    if smoke:
        sel_paths = sel_paths[:1]

    horizons = [33, 81, 137] if smoke else [33, 65, 81, 137]
    routes = [
        ("minimax_h3", "wan21"),
        ("wan21", "minimax_h3"),
        ("minimax_h3", "wan22"),
        ("minimax_h3", "hunyuan"),
        ("ltx23", "wan21"),
    ]
    if smoke:
        routes = [("minimax_h3", "wan21"), ("wan21", "minimax_h3"), ("minimax_h3", "hunyuan")]

    max_t = max(horizons)
    clips_137 = torch.cat([load_curated_video(p, max_t, (256, 256)) for p in sel_paths], dim=0).float()
    print(f"  Loaded {clips_137.shape[0]} curated videos at {tuple(clips_137.shape)} from {[p.name for p in sel_paths]}", flush=True)

    vaes_needed = sorted(set([s for s, _ in routes] + [t for _, t in routes]))
    lat_cache: Dict[Tuple[str, int], torch.Tensor] = {}
    ora_cache: Dict[Tuple[str, int], torch.Tensor] = {}

    rt.offload_to_cpu()
    for v in vaes_needed:
        ad = load_3d_vae_decoder(v, device=rt.device, dtype=torch.bfloat16)
        ad.model.requires_grad_(False).eval()
        for T in horizons:
            zs, orcs = [], []
            for i in range(clips_137.shape[0]):
                x_i = clips_137[i : i + 1, :, :T].to(rt.device, dtype=torch.bfloat16)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    z_i = ad.encode_raw(x_i)
                    o_i = ad.decode_raw(z_i)[:, :, :T].clamp(-1.0, 1.0)
                zs.append(z_i.float().cpu())
                orcs.append(o_i.float().cpu())
            lat_cache[(v, T)] = torch.cat(zs, dim=0)
            ora_cache[(v, T)] = torch.cat(orcs, dim=0)
            print(f"    Cached {v:10s} T={T:3d}: z={tuple(lat_cache[(v, T)].shape)}", flush=True)
        del ad
        clear_npu()
    rt.reload_to_npu()

    res: Dict = {"clips": [p.name for p in sel_paths], "resolution": "256x256", "horizons": horizons, "routes": {}}
    for src, tgt in routes:
        rkey = f"{src}->{tgt}"
        res["routes"][rkey] = {}
        rt.attach_only([src, tgt], for_3d=True)
        z_pred_by_T = {}
        for T in horizons:
            z_src = lat_cache[(src, T)]
            preds_z = []
            for i in range(z_src.shape[0]):
                zp, _ = rt.translate(src, tgt, z_src[i : i + 1], t_phys=T)
                preds_z.append(zp.float().cpu())
            z_pred_by_T[T] = torch.cat(preds_z, dim=0)
        rt.detach_all_grafts()

        rt.offload_to_cpu()
        ad_t = load_3d_vae_decoder(tgt, device=rt.device, dtype=torch.bfloat16)
        ad_t.model.requires_grad_(False).eval()
        for T in horizons:
            recs = decode_video_latents_bs1(ad_t, z_pred_by_T[T], t_phys=T)[:, :, :T]
            gts = clips_137[:, :, :T]
            oras = ora_cache[(tgt, T)]
            m_gt = _per_clip_stats(recs, gts, lp_alex, lp_vgg)
            m_or = _per_clip_stats(recs, oras, lp_alex, lp_vgg)
            entry = {"vs_gt": m_gt, "vs_oracle": m_or}
            if T >= 81:
                pf_gt = _per_frame_psnr(recs, gts)
                pf_or = _per_frame_psnr(recs, oras)
                entry["per_frame_psnr_gt"] = pf_gt
                entry["per_frame_psnr_ora"] = pf_or
                entry["slices_gt"] = {
                    "early_f0_8": round(float(np.mean(pf_gt[:9])), 3),
                    "cycle1_f0_67": round(float(np.mean(pf_gt[:68])), 3),
                    "beat1_seam_f65_71": round(float(np.mean(pf_gt[65 : min(72, T)])), 3),
                    "post_beat1_f68_end": round(float(np.mean(pf_gt[68:])), 3),
                }
                if T >= 137:
                    entry["slices_gt"]["cycle2_f68_135"] = round(float(np.mean(pf_gt[68:136])), 3)
                    entry["slices_gt"]["beat2_seam_f133_136"] = round(float(np.mean(pf_gt[133:137])), 3)
            res["routes"][rkey][f"T{T}"] = entry
            extra = ""
            if T >= 81:
                sl = entry["slices_gt"]
                c2_val = sl.get("cycle2_f68_135", sl["post_beat1_f68_end"])
                extra = f" | cyc1={sl['cycle1_f0_67']:.2f} seam68={sl['beat1_seam_f65_71']:.2f} cyc2={c2_val:.2f}"
            print(
                f"  [W5a {rkey:18s} T={T:3d}] GT={m_gt['psnr_mean']:.2f}+-{m_gt['psnr_std']:.2f}dB "
                f"(tP={m_gt['tpsnr_mean']:.2f}, LP={m_gt['lpips_alex_mean']:.4f}) | Ora={m_or['psnr_mean']:.2f}dB{extra}",
                flush=True,
            )
        del ad_t
        clear_npu()
        rt.reload_to_npu()

    del lat_cache, ora_cache
    clear_npu()
    return res


def _seam_band_mask(m_px: torch.Tensor, half_band_px: int = 32) -> torch.Tensor:
    edge = ((m_px > 0.02) & (m_px < 0.98)).float()
    if edge.sum() < 10:
        gx = (m_px[..., :, 1:] - m_px[..., :, :-1]).abs()
        gy = (m_px[..., 1:, :] - m_px[..., :-1, :]).abs()
        edge = torch.zeros_like(m_px)
        edge[..., :, 1:] += (gx > 0.05).float()
        edge[..., 1:, :] += (gy > 0.05).float()
        edge = (edge > 0).float()
    k = 2 * half_band_px + 1
    e2d = edge[:, :, 0]
    band = (F.max_pool2d(e2d, kernel_size=k, stride=1, padding=half_band_px) > 0.5).float()
    return band.unsqueeze(2)


def _seam_psnr(pred: torch.Tensor, gt: torch.Tensor, band: torch.Tensor) -> float:
    b = band.expand(pred.shape[0], 3, pred.shape[2], -1, -1)
    diff2 = ((pred.float() - gt.float()) ** 2) * b
    mse = float(diff2.sum().item() / max(float(b.sum().item()), 1.0))
    return round(10.0 * math.log10(4.0 / max(mse, 1e-10)), 3)


@torch.no_grad()
def task_w5b_ucomp(rt: V8Runtime, lp_alex: lpips.LPIPS, smoke: bool) -> Dict:
    print("\n=== [TASK W5b] App 6 Native U-Compositing vs. Target-Space Blending Baseline ===", flush=True)
    c3 = load_video_cache(["minimax_h3", "hunyuan", "ltx23", "wan21", "wan22"], split="ood_hr", load_pixels=True)
    gt3 = c3["pixels"].float()[:, :, :33]
    n_u = 1 if smoke else min(6, gt3.shape[0])

    h_u, w_u = 60, 104
    yy, xx = torch.meshgrid(torch.linspace(0.0, 1.0, h_u), torch.linspace(0.0, 1.0, w_u), indexing="ij")
    m_split_u = torch.sigmoid((0.5 - xx) * 14.0)[None, None, None, :, :].expand(1, 1, 9, h_u, w_u)
    m_box_u = (
        torch.sigmoid((xx - 0.25) * 18.0)
        * torch.sigmoid((0.75 - xx) * 18.0)
        * torch.sigmoid((yy - 0.20) * 18.0)
        * torch.sigmoid((0.80 - yy) * 18.0)
    )[None, None, None, :, :].expand(1, 1, 9, h_u, w_u)

    m_split_px = F.interpolate(m_split_u[:, :, 0], size=(480, 832), mode="bilinear", align_corners=False).unsqueeze(2)
    m_box_px = F.interpolate(m_box_u[:, :, 0], size=(480, 832), mode="bilinear", align_corners=False).unsqueeze(2)
    band_split = _seam_band_mask(m_split_px, 32)
    band_box = _seam_band_mask(m_box_px, 32)

    cases = [
        ("3d_h3_w21_to_wan21_split", "minimax_h3", "wan21", "wan21", m_split_u, m_split_px, band_split),
        ("3d_h3_hy_to_ltx23_split", "minimax_h3", "hunyuan", "ltx23", m_split_u, m_split_px, band_split),
        ("3d_h3_hy_to_ltx23_box", "minimax_h3", "hunyuan", "ltx23", m_box_u, m_box_px, band_box),
        ("3d_hy_ltx23_to_wan22_box", "hunyuan", "ltx23", "wan22", m_box_u, m_box_px, band_box),
    ]
    if smoke:
        cases = cases[:2]

    res: Dict = {"cases": {}, "multi_target_broadcast_ms": {}}
    for tag, va, vb, vc, m_u, m_px, band in cases:
        rt.attach_only(sorted(set([va, vb, vc])), for_3d=True)
        z_ucomp, z_tgtblend, z_tgtora, gt_comp = [], [], [], []
        for i in range(n_u):
            j = (i + 3) % gt3.shape[0]
            ua = rt.encode_u(va, c3[va][i : i + 1], t_phys=33)
            ub = rt.encode_u(vb, c3[vb][j : j + 1], t_phys=33)
            mu_d = m_u.to(device=ua.device, dtype=ua.dtype)
            zc_u = rt.decode_u(vc, mu_d * ua + (1.0 - mu_d) * ub, t_phys=33)
            z_ucomp.append(zc_u.float().cpu())

            za_c = rt.decode_u(vc, ua, t_phys=33)
            zb_c = rt.decode_u(vc, ub, t_phys=33)
            mc_d = (
                F.interpolate(m_px[:, :, 0], size=(za_c.shape[-2], za_c.shape[-1]), mode="area")[:, :, None, :, :]
                .expand(1, 1, za_c.shape[2], -1, -1)
                .to(device=za_c.device, dtype=za_c.dtype)
            )
            zc_tb = mc_d * za_c + (1.0 - mc_d) * zb_c
            z_tgtblend.append(zc_tb.float().cpu())

            za_ora = c3[vc][i : i + 1].float()
            zb_ora = c3[vc][j : j + 1].float()
            mc_cpu = mc_d.float().cpu()
            z_tgtora.append(mc_cpu * za_ora + (1.0 - mc_cpu) * zb_ora)
            gt_comp.append(m_px * gt3[i : i + 1] + (1.0 - m_px) * gt3[j : j + 1])

        rt.detach_all_grafts()
        rt.offload_to_cpu()
        ad_c = load_3d_vae_decoder(vc, device=rt.device, dtype=torch.bfloat16)
        ad_c.model.requires_grad_(False).eval()
        gts = torch.cat(gt_comp, dim=0)
        rec_u = decode_video_latents_bs1(ad_c, torch.cat(z_ucomp, dim=0), t_phys=33)[:, :, :33]
        rec_tb = decode_video_latents_bs1(ad_c, torch.cat(z_tgtblend, dim=0), t_phys=33)[:, :, :33]
        rec_or = decode_video_latents_bs1(ad_c, torch.cat(z_tgtora, dim=0), t_phys=33)[:, :, :33]
        del ad_c
        clear_npu()
        rt.reload_to_npu()

        mu_m = compute_video_metrics(rec_u, gts, lp_alex)
        mtb_m = compute_video_metrics(rec_tb, gts, lp_alex)
        mor_m = compute_video_metrics(rec_or, gts, lp_alex)
        mu_m["seam_psnr"] = _seam_psnr(rec_u, gts, band)
        mtb_m["seam_psnr"] = _seam_psnr(rec_tb, gts, band)
        mor_m["seam_psnr"] = _seam_psnr(rec_or, gts, band)

        res["cases"][tag] = {
            "native_u_comp": mu_m,
            "target_space_mapped_blend": mtb_m,
            "target_space_oracle_blend": mor_m,
            "delta_psnr_vs_tgt_mapped": round(mu_m["psnr"] - mtb_m["psnr"], 3),
            "delta_seam_psnr_vs_tgt_mapped": round(mu_m["seam_psnr"] - mtb_m["seam_psnr"], 3),
            "delta_lpips_vs_tgt_mapped": round(mu_m["lpips"] - mtb_m["lpips"], 4),
        }
        print(
            f"  [W5b {tag:26s}] U-Comp={mu_m['psnr']:.2f}dB (seam {mu_m['seam_psnr']:.2f}, LP {mu_m['lpips']:.4f}) vs "
            f"TgtBlend={mtb_m['psnr']:.2f}dB (seam {mtb_m['seam_psnr']:.2f}, LP {mtb_m['lpips']:.4f}) | "
            f"TgtOracle={mor_m['psnr']:.2f}dB (seam {mor_m['seam_psnr']:.2f})",
            flush=True,
        )

    # Multi-target broadcast timing: compose (H3 + HY) -> K=3 targets (Wan2.1, Wan2.2, LTX-2.3)
    targets_k3 = ["wan21", "wan22", "ltx23"]
    rt.attach_only(["minimax_h3", "hunyuan"] + targets_k3, for_3d=True)
    za0 = c3["minimax_h3"][:1]
    zb0 = c3["hunyuan"][1:2]
    mu0 = m_split_u.to(device=rt.device, dtype=torch.bfloat16)
    n_t = 2 if smoke else 4
    ts_u, ts_tb = [], []
    for k in range(n_t):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        ua = rt.encode_u("minimax_h3", za0, t_phys=33)
        ub = rt.encode_u("hunyuan", zb0, t_phys=33)
        um = mu0 * ua + (1.0 - mu0) * ub
        for tc in targets_k3:
            _ = rt.decode_u(tc, um, t_phys=33)
        torch.npu.synchronize()
        t1 = time.perf_counter()

        torch.npu.synchronize()
        t2 = time.perf_counter()
        for tc in targets_k3:
            ua_p = rt.encode_u("minimax_h3", za0, t_phys=33)
            ub_p = rt.encode_u("hunyuan", zb0, t_phys=33)
            za_c = rt.decode_u(tc, ua_p, t_phys=33)
            zb_c = rt.decode_u(tc, ub_p, t_phys=33)
            mc = (
                F.interpolate(m_split_px[:, :, 0], size=(za_c.shape[-2], za_c.shape[-1]), mode="area")[:, :, None, :, :]
                .expand(1, 1, za_c.shape[2], -1, -1)
                .to(device=za_c.device, dtype=za_c.dtype)
            )
            _ = mc * za_c + (1.0 - mc) * zb_c
        torch.npu.synchronize()
        t3 = time.perf_counter()
        if k > 0 or smoke:
            ts_u.append((t1 - t0) * 1000.0)
            ts_tb.append((t3 - t2) * 1000.0)
    rt.detach_all_grafts()
    res["multi_target_broadcast_ms"] = {
        "sources": ["minimax_h3", "hunyuan"],
        "targets_k3": targets_k3,
        "native_u_k3_ms": round(float(np.median(ts_u)), 1),
        "pairwise_target_blend_k3_ms": round(float(np.median(ts_tb)), 1),
        "speedup_x": round(float(np.median(ts_tb)) / max(float(np.median(ts_u)), 1e-3), 2),
    }
    print(
        f"  [W5b K=3 Broadcast] Native-U={res['multi_target_broadcast_ms']['native_u_k3_ms']}ms vs "
        f"Pairwise-TgtBlend={res['multi_target_broadcast_ms']['pairwise_target_blend_k3_ms']}ms "
        f"({res['multi_target_broadcast_ms']['speedup_x']}x)",
        flush=True,
    )
    return res


@torch.no_grad()
def task_w5c_curated16(rt: V8Runtime, lp_alex: lpips.LPIPS, lp_vgg: lpips.LPIPS, smoke: bool) -> Dict:
    print("\n=== [TASK W5c] Curated-16 Native 1024^2 High-Freq Stills: UniLatent vs 2D-DCT48 Hub vs PixelRT/Oracle ===", flush=True)
    from cross_latent.model_v2 import SPCLTTranscoderV2, build_continuous_alignment_tensors_v2
    from train_eval_2d_spclt import SPECS_2D, make_2d_profile

    img_dir = CL_ROOT / "curated_v8/media/images"
    img_paths = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    if smoke:
        img_paths = img_paths[:2]
    imgs = torch.cat([load_curated_image(p, (1024, 1024)) for p in img_paths], dim=0).float()
    print(f"  Loaded {imgs.shape[0]} curated 1024^2 stills: {[p.name for p in img_paths[:4]]}...", flush=True)

    vaes_2d = ["flux1", "sdxl", "sd21", "dcae32", "wan21"]
    z_cache: Dict[str, torch.Tensor] = {}
    ora_cache: Dict[str, torch.Tensor] = {}

    rt.offload_to_cpu()
    for v in vaes_2d:
        ad = load_3d_vae_decoder(v, device=rt.device, dtype=torch.bfloat16) if v == "wan21" else load_vae_decoder_for_eval(v, device=rt.device, dtype=torch.bfloat16)
        ad.model.requires_grad_(False).eval()
        zs, orcs = [], []
        for i in range(imgs.shape[0]):
            x5 = imgs[i : i + 1].unsqueeze(2).to(rt.device, dtype=torch.bfloat16)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                z = ad.encode_raw(x5)
                o = ad.decode_raw(z)[:, :, 0].clamp(-1.0, 1.0)
            zs.append(z[:, :, 0].float().cpu())
            orcs.append(o.float().cpu())
        z_cache[v] = torch.cat(zs, dim=0)
        ora_cache[v] = torch.cat(orcs, dim=0)
        del ad
        clear_npu()

    res: Dict = {"images": [p.name for p in img_paths], "oracle_vs_gt": {}, "pixelrt_vs_gt": {}, "unilatent_vs_gt": {}, "dct48_hub_vs_gt": {}}
    for v in vaes_2d:
        m = _per_clip_stats(ora_cache[v], imgs, lp_alex, lp_vgg)
        res["oracle_vs_gt"][v] = m
        print(f"  [Oracle {v:7s}] GT={m['psnr_mean']:.2f}+-{m['psnr_std']:.2f}dB LP={m['lpips_alex_mean']:.4f}", flush=True)

    routes_eval = [
        ("flux1", "wan21"),
        ("flux1", "sdxl"),
        ("dcae32", "sdxl"),
        ("dcae32", "flux1"),
        ("sdxl", "flux1"),
        ("sd21", "flux1"),
        ("flux1", "sd21"),
    ]
    if smoke:
        routes_eval = [("flux1", "wan21"), ("flux1", "sdxl"), ("dcae32", "flux1")]

    for tgt in sorted(set(t for _, t in routes_eval)):
        ad_t = load_3d_vae_decoder(tgt, device=rt.device, dtype=torch.bfloat16) if tgt == "wan21" else load_vae_decoder_for_eval(tgt, device=rt.device, dtype=torch.bfloat16)
        ad_t.model.requires_grad_(False).eval()
        for src, t2 in routes_eval:
            if t2 != tgt:
                continue
            rts = []
            for i in range(imgs.shape[0]):
                x_s = ora_cache[src][i : i + 1].unsqueeze(2).to(rt.device, dtype=torch.bfloat16)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    z_rt = ad_t.encode_raw(x_s)
                    x_rt = ad_t.decode_raw(z_rt)[:, :, 0].clamp(-1.0, 1.0)
                rts.append(x_rt.float().cpu())
            m = _per_clip_stats(torch.cat(rts, dim=0), imgs, lp_alex, lp_vgg)
            res["pixelrt_vs_gt"][f"{src}->{tgt}"] = m
            print(f"  [PixelRT {src:6s}->{tgt:6s}] GT={m['psnr_mean']:.2f}+-{m['psnr_std']:.2f}dB LP={m['lpips_alex_mean']:.4f}", flush=True)
        del ad_t
        clear_npu()

    piv_root = CL_ROOT / "runs/p2_2d_pivot"

    def _load_piv(ckpt_p: Path):
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        ss, ts = SPECS_2D[ck["src"]], SPECS_2D[ck["tgt"]]
        m = SPCLTTranscoderV2(
            c_src=ss["latent_channels"],
            c_tgt=ts["latent_channels"],
            r_s_src=ss["spatial_stride"],
            r_s_tgt=ts["spatial_stride"],
            k_t=1,
            hidden_dim=256,
            mid_dim=384,
            refine_dim=128,
            num_phase_bases=1,
            align_mode="continuous_support",
            use_linear_core=True,
            use_target_refine=True,
        ).to(rt.device).eval()
        m.load_state_dict(ck["model_state"])
        return m

    dct_vaes = {"flux1", "sdxl", "sd21", "dcae32"}
    for tgt in sorted(set(t for s, t in routes_eval if s in dct_vaes and t in dct_vaes)):
        dec_m = _load_piv(piv_root / f"piv2d_dec_{tgt}/best_ema.pt")
        ctx_d = build_continuous_alignment_tensors_v2(make_2d_profile("u2d_dct48"), make_2d_profile(tgt), k_t=1, device=rt.device)
        ad_t = load_vae_decoder_for_eval(tgt, device=rt.device, dtype=torch.bfloat16)
        ad_t.model.requires_grad_(False).eval()
        for src, t2 in routes_eval:
            if t2 != tgt or src not in dct_vaes:
                continue
            enc_m = _load_piv(piv_root / f"piv2d_enc_{src}/best_ema.pt")
            ctx_e = build_continuous_alignment_tensors_v2(make_2d_profile(src), make_2d_profile("u2d_dct48"), k_t=1, device=rt.device)
            recs = []
            for i in range(imgs.shape[0]):
                z_s5 = z_cache[src][i : i + 1].unsqueeze(2).to(rt.device)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    z_p5 = dec_m(enc_m(z_s5, ctx_e), ctx_d)
                    x_p = ad_t.decode_raw(z_p5)[:, :, 0].clamp(-1.0, 1.0)
                recs.append(x_p.float().cpu())
            m = _per_clip_stats(torch.cat(recs, dim=0), imgs, lp_alex, lp_vgg)
            res["dct48_hub_vs_gt"][f"{src}->{tgt}"] = m
            print(f"  [DCT48-O(N) {src:6s}->{tgt:6s}] GT={m['psnr_mean']:.2f}+-{m['psnr_std']:.2f}dB LP={m['lpips_alex_mean']:.4f}", flush=True)
            del enc_m
            clear_npu()
        del dec_m, ad_t
        clear_npu()

    rt.reload_to_npu()
    for src, tgt in routes_eval:
        rt.attach_only([src, tgt], for_3d=False)
        z_ps = []
        for i in range(imgs.shape[0]):
            zp, _ = rt.translate(src, tgt, z_cache[src][i : i + 1], t_phys=1)
            z5 = zp if zp.ndim == 5 else zp.unsqueeze(2)
            z_ps.append(z5.float().cpu())
        rt.detach_all_grafts()
        rt.offload_to_cpu()
        ad_t = load_3d_vae_decoder(tgt, device=rt.device, dtype=torch.bfloat16) if tgt == "wan21" else load_vae_decoder_for_eval(tgt, device=rt.device, dtype=torch.bfloat16)
        ad_t.model.requires_grad_(False).eval()
        recs_l = []
        for zp_i in z_ps:
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                x_i = ad_t.decode_raw(zp_i.to(rt.device, dtype=torch.bfloat16))[:, :, 0].clamp(-1.0, 1.0)
            recs_l.append(x_i.float().cpu())
        recs = torch.cat(recs_l, dim=0)
        del ad_t
        clear_npu()
        rt.reload_to_npu()
        m = _per_clip_stats(recs, imgs, lp_alex, lp_vgg)
        res["unilatent_vs_gt"][f"{src}->{tgt}"] = m
        print(f"  [UniLatent  {src:6s}->{tgt:6s}] GT={m['psnr_mean']:.2f}+-{m['psnr_std']:.2f}dB LP={m['lpips_alex_mean']:.4f} (VGG={m['lpips_vgg_mean']:.4f})", flush=True)

    return res


@torch.no_grad()
def task_w5d_perclip(rt: V8Runtime, lp_alex: lpips.LPIPS, lp_vgg: lpips.LPIPS, smoke: bool) -> Dict:
    print("\n=== [TASK W5d] Per-Clip Uncertainty (mean+-std) on 480p 12-Clip OOD-HR ===", flush=True)
    c3 = load_video_cache(["minimax_h3", "wan21", "wan22", "hunyuan", "ltx23"], split="ood_hr", load_pixels=True)
    gt3 = c3["pixels"].float()[:, :, :33]
    if smoke:
        gt3 = gt3[:2]
    routes = [
        ("minimax_h3", "wan21"),
        ("wan21", "minimax_h3"),
        ("ltx23", "wan21"),
        ("wan21", "ltx23"),
        ("minimax_h3", "wan22"),
        ("minimax_h3", "hunyuan"),
    ]
    if smoke:
        routes = routes[:2]

    res: Dict = {"ood_hr_480p_12clip": {}}
    for src, tgt in routes:
        rt.attach_only([src, tgt], for_3d=True)
        zps = []
        for i in range(gt3.shape[0]):
            zp, _ = rt.translate(src, tgt, c3[src][i : i + 1], t_phys=33)
            zps.append(zp.float().cpu())
        rt.detach_all_grafts()
        rt.offload_to_cpu()
        ad_t = load_3d_vae_decoder(tgt, device=rt.device, dtype=torch.bfloat16)
        ad_t.model.requires_grad_(False).eval()
        recs = decode_video_latents_bs1(ad_t, torch.cat(zps, dim=0), t_phys=33)[:, :, :33]
        del ad_t
        clear_npu()
        rt.reload_to_npu()
        m = _per_clip_stats(recs, gt3, lp_alex, lp_vgg)
        res["ood_hr_480p_12clip"][f"{src}->{tgt}"] = m
        print(
            f"  [W5d 480p {src:10s}->{tgt:8s}] GT={m['psnr_mean']:.2f}+-{m['psnr_std']:.2f}dB "
            f"(range {m['psnr_min']:.2f}-{m['psnr_max']:.2f}) | tP={m['tpsnr_mean']:.2f}+-{m['tpsnr_std']:.2f} | "
            f"Alex={m['lpips_alex_mean']:.4f} VGG={m['lpips_vgg_mean']:.4f}",
            flush=True,
        )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=str, default="w4_swap,w5a_multicycle,w5b_ucomp,w5c_curated16,w5d_perclip")
    ap.add_argument("--out-dir", type=str, default="/cache/zihaohe/uni_latent_backbone/runs/rebuttal_w1_w5")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / ("rebuttal_w1_w5_smoke.json" if args.smoke else "rebuttal_w1_w5.json")
    all_res = json.loads(out_json.read_text()) if out_json.exists() else {}

    device = torch.device("npu:0")
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    t_start = time.time()

    if "w4_swap" in tasks:
        all_res["w4_swap"] = task_w4_swap(device, args.smoke)
        atomic_json_write(all_res, out_json)

    need_rt = any(t in tasks for t in ("w5a_multicycle", "w5b_ucomp", "w5c_curated16", "w5d_perclip"))
    if need_rt:
        lp_alex = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
        lp_vgg = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)
        specs = [f"{s.split('=', 1)[0]}={REPO_ROOT / s.split('=', 1)[1]}" for s in V85_PLUGINS]
        rt = V8Runtime(REPO_ROOT / "runs/fm_backbone", specs, device)
        _orig_get_ctx = rt.get_ctx
        def _safe_get_ctx(vae: str, direction: str, t_phys: int):
            try:
                return _orig_get_ctx(vae, direction, t_phys)
            except (FileNotFoundError, ValueError):
                return None
        rt.get_ctx = _safe_get_ctx

        if "w5a_multicycle" in tasks:
            all_res["w5a_multicycle"] = task_w5a_multicycle(rt, lp_alex, lp_vgg, args.smoke)
            atomic_json_write(all_res, out_json)
        if "w5b_ucomp" in tasks:
            all_res["w5b_ucomp"] = task_w5b_ucomp(rt, lp_alex, args.smoke)
            atomic_json_write(all_res, out_json)
        if "w5c_curated16" in tasks:
            all_res["w5c_curated16"] = task_w5c_curated16(rt, lp_alex, lp_vgg, args.smoke)
            atomic_json_write(all_res, out_json)
        if "w5d_perclip" in tasks:
            all_res["w5d_perclip"] = task_w5d_perclip(rt, lp_alex, lp_vgg, args.smoke)
            atomic_json_write(all_res, out_json)

    print(f"\n[DONE] Saved {out_json} in {(time.time() - t_start) / 60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
