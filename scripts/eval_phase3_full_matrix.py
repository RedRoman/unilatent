"""
UniLatent Phase-3: Complete 13-VAE Zero-Shot Interoperability Matrix & Isolated Resource Audit.
  - Full 10x10 (90 directed 3D/mixed pairs) on 480x832x33f OOD-HR (and optional 65f OOD-Long),
    explicitly breaking down Known->Known, Unseen->Known, Known->Unseen, and Unseen->Unseen (42 pairs!).
  - Full 5x5 (20 directed 2D pairs) on 1024x1024 OOD.
  - Isolated Peak HBM VRAM (MB) & Bridge Latency (ms) across all 13 VAEs on Ascend 910B3.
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
import torch_npu  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from unilatent.data_3d import (
    VAE_SPECS_3D,
    compute_video_metrics,
    decode_video_latents_bs1,
    get_or_cache_2d_oracle,
    get_or_cache_video_oracle,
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
from run_phase2_unified import KNOWN_2D_VAES, KNOWN_3D_VAES, load_frozen_backbone_and_known

ALL_VIDEO_VAES = [
    "wan21", "wan22", "cogvideox", "sd21",
    "minimax_h3", "hunyuan", "mochi1", "ltx23", "ltx2", "ltx_video",
]
ALL_2D_VAES = ["sd21", "sdxl", "wan22", "dcae32", "flux1"]


def parse_plugin_specs(spec_list: List[str]) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for item in spec_list:
        if "=" in item:
            k, v = item.split("=", 1)
            p = Path(v)
            if p.exists():
                out[k.strip()] = p
    return out


@torch.no_grad()
def benchmark_isolated_bridge(backbone, plugins: Dict[str, VAEPlugin3D], video_vaes: List[str], device: torch.device) -> Dict:
    """Measure pure bridge latency (ms) and isolated Peak HBM (MB) at 480x832x33f."""
    cache = load_video_cache(video_vaes, split="ood_hr", load_pixels=False)
    centers = {v: get_temporal_centers(v, 33, device) for v in video_vaes}
    ctx_to = {v: get_temporal_align_ctx(v, "to_canon", 33, device) for v in video_vaes}
    ctx_from = {v: get_temporal_align_ctx(v, "from_canon", 33, device) for v in video_vaes}

    res = {}
    # Representative pairs into wan21 and from wan21
    for v in video_vaes:
        if v == "wan21":
            continue
        for src, tgt in [(v, "wan21"), ("wan21", v)]:
            zs = cache[src][0:1].to(device, dtype=torch.bfloat16)
            torch.npu.empty_cache()
            torch.npu.reset_peak_memory_stats(device)
            # Warmup
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u = plugins[src].encode(backbone, zs, src_centers=centers[src], t_phys=33, align_ctx=ctx_to[src])
                _ = plugins[tgt].decode(backbone, u, tgt_centers=centers[tgt], t_phys=33, align_ctx=ctx_from[tgt])
            torch.npu.synchronize()
            times = []
            for _ in range(5):
                t0 = time.perf_counter()
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    u = plugins[src].encode(backbone, zs, src_centers=centers[src], t_phys=33, align_ctx=ctx_to[src])
                    _ = plugins[tgt].decode(backbone, u, tgt_centers=centers[tgt], t_phys=33, align_ctx=ctx_from[tgt])
                torch.npu.synchronize()
                times.append((time.perf_counter() - t0) * 1000.0)
            peak_mb = round(torch.npu.max_memory_allocated(device) / (1024.0 * 1024.0), 1)
            res[f"{src}->{tgt}"] = {
                "bridge_ms_480p33f": round(float(np.median(times)), 1),
                "peak_hbm_mb": peak_mb,
                "src_plugin_m": plugins[src].param_breakdown()["interface_m"],
                "tgt_plugin_m": plugins[tgt].param_breakdown()["endpoint_m"],
            }
    return res


@torch.no_grad()
def eval_video_matrix(
    backbone,
    plugins: Dict[str, VAEPlugin3D],
    video_vaes: List[str],
    split: str,
    device: torch.device,
    lpips_fn: lpips.LPIPS,
) -> Dict:
    t_phys = 33 if split == "ood_hr" else 65
    cache = load_video_cache(video_vaes, split=split, load_pixels=True)
    gt_pix = cache["pixels"].float()
    centers = {v: get_temporal_centers(v, t_phys, device) for v in video_vaes}
    ctx_to = {v: get_temporal_align_ctx(v, "to_canon", t_phys, device) for v in video_vaes}
    ctx_from = {v: get_temporal_align_ctx(v, "from_canon", t_phys, device) for v in video_vaes}

    # Pre-encode EVERY VAE into U ONCE! (True O(N) showcase!)
    u_by_vae: Dict[str, torch.Tensor] = {}
    for src in video_vaes:
        us = []
        for i in range(cache[src].shape[0]):
            zs = cache[src][i : i + 1].to(device, dtype=torch.bfloat16)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u = plugins[src].encode(backbone, zs, src_centers=centers[src], t_phys=t_phys, align_ctx=ctx_to[src])
            us.append(u.half().cpu())
        u_by_vae[src] = torch.cat(us, dim=0)
    print(f"[Matrix:{split}] Pre-encoded all {len(video_vaes)} VAEs into U in O(N)!", flush=True)

    matrix: Dict[str, Dict] = {}
    oracles_vs_gt: Dict[str, Dict] = {}

    for tgt in video_vaes:
        oracle = get_or_cache_video_oracle(tgt, split, cache[tgt], t_phys=t_phys, device=device)
        oracles_vs_gt[tgt] = compute_video_metrics(oracle, gt_pix, lpips_fn)
        ad = load_3d_vae_decoder(tgt, device=device, dtype=torch.bfloat16)
        for src in video_vaes:
            if src == tgt:
                continue
            z_preds = []
            for i in range(u_by_vae[src].shape[0]):
                ui = u_by_vae[src][i : i + 1].to(device, dtype=torch.bfloat16)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    zt = plugins[tgt].decode(backbone, ui, tgt_centers=centers[tgt], t_phys=t_phys, align_ctx=ctx_from[tgt])
                z_preds.append(zt.float().cpu())
            z_pred = torch.cat(z_preds, dim=0)
            rec = decode_video_latents_bs1(ad, z_pred, t_phys=t_phys)
            m_ora = compute_video_metrics(rec, oracle, lpips_fn)
            m_gt = compute_video_metrics(rec, gt_pix, lpips_fn)
            src_unseen = src not in KNOWN_3D_VAES
            tgt_unseen = tgt not in KNOWN_3D_VAES
            cat = (
                "unseen->unseen" if (src_unseen and tgt_unseen)
                else ("unseen->known" if src_unseen else ("known->unseen" if tgt_unseen else "known->known"))
            )
            key = f"{src}->{tgt}"
            matrix[key] = {"category": cat, "vs_oracle": m_ora, "vs_gt": m_gt}
            print(
                f"  [Matrix:{split} {cat:13s}] {key:24s} | Ora: {m_ora['psnr']:.2f} / SS {m_ora['ssim']:.3f} / "
                f"tP {m_ora['tpsnr']:.2f} / LP {m_ora['lpips']:.3f}",
                flush=True,
            )
        del ad, oracle
        gc.collect()
        torch.npu.empty_cache()

    # Aggregate category means
    cat_summary = {}
    for cat in ("known->known", "unseen->known", "known->unseen", "unseen->unseen", "ALL"):
        rows = [v["vs_oracle"] for v in matrix.values() if cat == "ALL" or v["category"] == cat]
        if rows:
            cat_summary[cat] = {
                "count": len(rows),
                "mean_psnr": round(float(np.mean([r["psnr"] for r in rows])), 2),
                "mean_ssim": round(float(np.mean([r["ssim"] for r in rows])), 4),
                "mean_tpsnr": round(float(np.mean([r["tpsnr"] for r in rows])), 2),
                "mean_lpips": round(float(np.mean([r["lpips"] for r in rows])), 4),
            }
    return {"vaes": video_vaes, "oracles_vs_gt": oracles_vs_gt, "category_summary": cat_summary, "pairs": matrix}


@torch.no_grad()
def eval_2d_matrix(backbone, plugins: Dict[str, VAEPlugin3D], vaes_2d: List[str], device: torch.device, lpips_fn: lpips.LPIPS) -> Dict:
    cache = load_aligned_cache(vaes_2d, split="ood", load_pixels=True)
    gt_pix = cache["pixels"].float()
    u_by_vae: Dict[str, torch.Tensor] = {}
    for src in vaes_2d:
        us = []
        for i in range(cache[src].shape[0]):
            zs = cache[src][i : i + 1].unsqueeze(2).to(device, dtype=torch.bfloat16)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u = plugins[src].encode(backbone, zs, t_phys=1)
            us.append(u.half().cpu())
        u_by_vae[src] = torch.cat(us, dim=0)

    matrix: Dict[str, Dict] = {}
    oracles_vs_gt: Dict[str, Dict] = {}
    for tgt in vaes_2d:
        oracle = get_or_cache_2d_oracle(tgt, cache[tgt], device=device)
        oracles_vs_gt[tgt] = compute_image_metrics(oracle, gt_pix, lpips_fn, device, batch_size=2)
        ad = load_vae_decoder_for_eval(tgt, device=device, dtype=torch.bfloat16)
        for src in vaes_2d:
            if src == tgt:
                continue
            z_preds = []
            for i in range(u_by_vae[src].shape[0]):
                ui = u_by_vae[src][i : i + 1].to(device, dtype=torch.bfloat16)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    zt = plugins[tgt].decode(backbone, ui, t_phys=1)
                z_preds.append(zt[:, :, 0].float().cpu())
            rec = decode_latents_batched(ad, torch.cat(z_preds, dim=0), batch_size=1)
            m_ora = compute_image_metrics(rec, oracle, lpips_fn, device, batch_size=2)
            m_gt = compute_image_metrics(rec, gt_pix, lpips_fn, device, batch_size=2)
            src_u, tgt_u = (src not in KNOWN_2D_VAES), (tgt not in KNOWN_2D_VAES)
            cat = "unseen->known" if src_u else ("known->unseen" if tgt_u else "known->known")
            key = f"{src}->{tgt}"
            matrix[key] = {"category": cat, "vs_oracle": m_ora, "vs_gt": m_gt}
            print(f"  [Matrix:2D-1024 {cat:13s}] {key:18s} | Ora: {m_ora['psnr']:.2f} / SS {m_ora['ssim']:.3f} / LP {m_ora['lpips']:.3f}", flush=True)
        del ad, oracle
        gc.collect()
        torch.npu.empty_cache()

    rows = [v["vs_oracle"] for v in matrix.values()]
    return {
        "vaes": vaes_2d,
        "oracles_vs_gt": oracles_vs_gt,
        "mean_all": {
            "count": len(rows),
            "mean_psnr": round(float(np.mean([r["psnr"] for r in rows])), 2),
            "mean_ssim": round(float(np.mean([r["ssim"] for r in rows])), 4),
            "mean_lpips": round(float(np.mean([r["lpips"] for r in rows])), 4),
        },
        "pairs": matrix,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrain-dir", required=True)
    ap.add_argument("--plugins", nargs="*", default=[], help="List of name=ckpt_path pairs for onboarded unseen VAEs")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--run-long", action="store_true")
    args = ap.parse_args()

    device = torch.device("npu:0")
    backbone, plugins, _ = load_frozen_backbone_and_known(Path(args.pretrain_dir), device)
    for name, ckpt in parse_plugin_specs(args.plugins).items():
        plugins[name] = load_onboarded_plugin(ckpt, backbone, device)
    print(f"[FullMatrix] Loaded {len(plugins)} VAEs on ONE frozen backbone: {sorted(plugins.keys())}", flush=True)

    video_vaes = [v for v in ALL_VIDEO_VAES if v in plugins]
    vaes_2d = [v for v in ALL_2D_VAES if v in plugins]
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    out = {
        "pretrain_dir": str(args.pretrain_dir),
        "total_vaes": len(plugins),
        "vaes": sorted(plugins.keys()),
        "resource_bench_480p": benchmark_isolated_bridge(backbone, plugins, video_vaes, device),
        "matrix_3d_ood_hr": eval_video_matrix(backbone, plugins, video_vaes, split="ood_hr", device=device, lpips_fn=lpips_fn),
        "matrix_2d_1024": eval_2d_matrix(backbone, plugins, vaes_2d, device=device, lpips_fn=lpips_fn),
    }
    if args.run_long:
        out["matrix_3d_ood_long"] = eval_video_matrix(backbone, plugins, video_vaes, split="ood_long", device=device, lpips_fn=lpips_fn)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_suffix(".json.partial")
    tmp.write_text(json.dumps(out, indent=2))
    tmp.rename(out_p)
    print(f"[FullMatrix] SAVED {out_p}!", flush=True)


if __name__ == "__main__":
    main()
