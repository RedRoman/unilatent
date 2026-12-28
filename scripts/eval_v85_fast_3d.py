"""
Fast targeted 1:1 3D parity helper for UniLatent-FM v8.5 on idle NPUs (0 & 7).
Imports and mirrors the exact evaluation logic from eval_fm_v8_parity_suite.py
with zero overlap/conflict against running E2 (full 64-route matrix on NPU 1).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict

import lpips
import numpy as np
import torch
import torch_npu  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[1]
for p_ins in [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), "/cache/zihaohe/cross_latent_icml27/src", "/cache/zihaohe/cross_latent_icml27/scripts"]:
    if p_ins not in sys.path:
        sys.path.insert(0, p_ins)

from eval_fm_v8_parity_suite import (
    INSAVE_DIR,
    V8Runtime,
    atomic_json_write,
    clear_npu,
    compute_vid_metrics_dual,
)
from eval_phase3_apps_dh import load_curated_video, save_annotated_strip
from unilatent.data_3d import decode_video_latents_bs1, get_or_cache_video_oracle, load_3d_vae_decoder, load_video_cache


@torch.no_grad()
def run_targeted_480p(rt: V8Runtime, out_dir: Path, lp_alex: lpips.LPIPS, lp_vgg: lpips.LPIPS) -> Dict:
    res: Dict = {"ood_hr_480p_33f": {}, "clip_audits": {}, "latency_ms_480p": {}}
    pairs_hr = [
        ("wan21", "ltx23"),
        ("minimax_h3", "ltx23"),
        ("cogvideox", "wan21"),
        ("minimax_h3", "wan21"),
        ("wan22", "wan21"),
        ("hunyuan", "wan21"),
        ("ltx23", "wan21"),
        ("wan21", "minimax_h3"),
        ("wan21", "wan22"),
        ("minimax_h3", "wan22"),
    ]
    vaes_need = sorted(set([s for s, _ in pairs_hr] + [t for _, t in pairs_hr]))
    c_hr = load_video_cache(vaes_need, split="ood_hr", load_pixels=True)
    gt_hr = c_hr["pixels"].float()

    for tgt in sorted(set(t for _, t in pairs_hr)):
        ora_hr = get_or_cache_video_oracle(tgt, "ood_hr", c_hr[tgt], t_phys=33, device=rt.device)
        for src, _ in [p for p in pairs_hr if p[1] == tgt]:
            rt.attach_only([src, tgt], for_3d=True)
            preds, lats = [], []
            for i in range(c_hr[src].shape[0]):
                zt, ms = rt.translate(src, tgt, c_hr[src][i : i + 1], t_phys=33, timed=True)
                preds.append(zt.float().cpu())
                if i > 0:
                    lats.append(ms)
            ad_c = rt.attached_vaes.get("__anchor_wan21__") if tgt == "wan21" else (None if tgt == "minimax_h3" else rt.attached_vaes.get(tgt))
            ad_t = ad_c if ad_c is not None else load_3d_vae_decoder(tgt, device=rt.device, dtype=torch.bfloat16)
            rec = rt.run_lowmem_decode(ad_t, lambda: decode_video_latents_bs1(ad_t, torch.cat(preds, dim=0), t_phys=33))
            if ad_c is None:
                del ad_t
            m_gt = compute_vid_metrics_dual(rec, gt_hr, lp_alex, lp_vgg)
            m_or = compute_vid_metrics_dual(rec, ora_hr, lp_alex, lp_vgg)
            res["ood_hr_480p_33f"][f"{src}->{tgt}"] = {"vs_gt": m_gt, "vs_oracle": m_or}
            res["latency_ms_480p"][f"{src}->{tgt}"] = round(float(np.mean(lats)), 2) if lats else 0.0

            if (src, tgt) == ("wan21", "ltx23") and rec.shape[0] > 5:
                m5 = compute_vid_metrics_dual(rec[5:6], gt_hr[5:6], lp_alex, lp_vgg)
                m5_or = compute_vid_metrics_dual(rec[5:6], ora_hr[5:6], lp_alex, lp_vgg)
                res["clip_audits"]["clip05_fast_motion_wan21_to_ltx23"] = {"vs_gt": m5, "vs_oracle": m5_or}
                print(f"  [Clip 05] wan21->ltx23 | GT: {m5} | Ora: {m5_or}", flush=True)
            if (src, tgt) == ("ltx23", "wan21") and rec.shape[0] > 0:
                pf_ps = [10.0 * np.log10(4.0 / max(float(((rec[0, :, f] - gt_hr[0, :, f]) ** 2).mean().item()), 1e-10)) for f in range(rec.shape[2])]
                even_ps = float(np.mean([pf_ps[f] for f in range(0, len(pf_ps), 2)]))
                odd_ps = float(np.mean([pf_ps[f] for f in range(1, len(pf_ps), 2)]))
                res["clip_audits"]["clip00_oddeven_ltx23_to_wan21"] = {
                    "even_psnr": round(even_ps, 2),
                    "odd_psnr": round(odd_ps, 2),
                    "odd_even_gap_db": round(even_ps - odd_ps, 3),
                }
            if (src, tgt) == ("minimax_h3", "wan22") and rec.shape[0] > 0:
                pf_ps_or = [10.0 * np.log10(4.0 / max(float(((rec[0, :, f] - ora_hr[0, :, f]) ** 2).mean().item()), 1e-10)) for f in range(rec.shape[2])]
                res["clip_audits"]["h3_to_wan22_f00_f01_f02_psnr_vs_ora"] = [round(x, 2) for x in pf_ps_or[:5]]

            print(
                f"  [Fast3D-480p] {src:10s}->{tgt:10s} | GT: {m_gt['psnr']:.2f}/SS {m_gt['ssim']:.4f}/tP {m_gt['tpsnr']:.2f}/LP {m_gt['lpips']:.4f}(v {m_gt['lpips_vgg']:.4f}) | "
                f"Ora: {m_or['psnr']:.2f}/LP {m_or['lpips']:.4f}(v {m_or['lpips_vgg']:.4f}) | {res['latency_ms_480p'][f'{src}->{tgt}']:.1f}ms",
                flush=True,
            )
            rt.detach_all_grafts()
        del ora_hr
        clear_npu()

    atomic_json_write(res, out_dir / "parity_core_3d_targeted.json")
    return res


@torch.no_grad()
def run_65f_and_insave4(rt: V8Runtime, out_dir: Path, lp_alex: lpips.LPIPS, lp_vgg: lpips.LPIPS) -> Dict:
    res: Dict = {"ood_long_256p_65f": {}, "insave4_480p_33f": {}}

    # 1. InsAVE-4 FIRST (fast & high priority!)
    ins_ids = ["00024", "00052", "00208", "00256"]
    ins_paths = [(cid, INSAVE_DIR / f"{cid}_original.mp4") for cid in ins_ids if (INSAVE_DIR / f"{cid}_original.mp4").exists()]
    if ins_paths:
        print(f"  [InsAVE-4] Evaluating {len(ins_paths)} bright daylight 480p clips...", flush=True)
        ins_vids49 = {cid: load_curated_video(p, 49, (480, 832)) for cid, p in ins_paths}
        ins_vids33 = {cid: v[:, :, :33] for cid, v in ins_vids49.items()}
        ins_routes = [
            ("wan21", "ltx23"),
            ("ltx23", "wan21"),
            ("minimax_h3", "wan21"),
            ("minimax_h3", "wan22"),
            ("minimax_h3", "hunyuan"),
            ("wan22", "wan21"),
            ("hunyuan", "wan21"),
            ("cogvideox", "wan21"),
            ("wan21", "minimax_h3"),
        ]
        ins_vaes = sorted(set([s for s, _ in ins_routes] + [t for _, t in ins_routes]))
        z_ins: Dict[str, Dict[str, torch.Tensor]] = {v: {} for v in ins_vaes}
        ora_ins: Dict[str, Dict[str, torch.Tensor]] = {}
        tgt_ins = set(t for _, t in ins_routes)
        for v in ins_vaes:
            ad = load_3d_vae_decoder(v, device=rt.device, dtype=torch.bfloat16)
            for cid, _ in ins_paths:
                xin = ins_vids49[cid] if v == "minimax_h3" else ins_vids33[cid]
                z_ins[v][cid] = ad.encode_raw(xin.to(rt.device, dtype=torch.bfloat16)).float().cpu()
            if v in tgt_ins:
                ora_ins[v] = {cid: decode_video_latents_bs1(ad, z_ins[v][cid], t_phys=33) for cid, _ in ins_paths}
            del ad
            clear_npu()

        ins_dir = out_dir / "parity_insave4_v85"
        ins_dir.mkdir(parents=True, exist_ok=True)
        for src, tgt in ins_routes:
            rt.attach_only([src, tgt], for_3d=True)
            z_preds = {cid: rt.translate(src, tgt, z_ins[src][cid], t_phys=33)[0].float().cpu() for cid, _ in ins_paths}
            ad_c = rt.attached_vaes.get("__anchor_wan21__") if tgt == "wan21" else (None if tgt == "minimax_h3" else rt.attached_vaes.get(tgt))
            ad_t = ad_c if ad_c is not None else load_3d_vae_decoder(tgt, device=rt.device, dtype=torch.bfloat16)
            recs = rt.run_lowmem_decode(ad_t, lambda: {cid: decode_video_latents_bs1(ad_t, z_preds[cid], t_phys=33) for cid, _ in ins_paths})
            if ad_c is None:
                del ad_t
            pred_cat = torch.cat([recs[cid] for cid, _ in ins_paths], dim=0)
            gt_cat = torch.cat([ins_vids33[cid] for cid, _ in ins_paths], dim=0)
            ora_cat = torch.cat([ora_ins[tgt][cid] for cid, _ in ins_paths], dim=0)
            m_gt = compute_vid_metrics_dual(pred_cat, gt_cat, lp_alex, lp_vgg)
            m_or = compute_vid_metrics_dual(pred_cat, ora_cat, lp_alex, lp_vgg)
            res["insave4_480p_33f"][f"{src}->{tgt}"] = {"vs_gt": m_gt, "vs_oracle": m_or}
            print(
                f"  [InsAVE-4] {src:10s}->{tgt:10s} | GT: {m_gt['psnr']:.2f}/SS {m_gt['ssim']:.4f}/LP {m_gt['lpips']:.4f}(v {m_gt['lpips_vgg']:.4f}) | "
                f"Ora: {m_or['psnr']:.2f}/LP {m_or['lpips']:.4f}",
                flush=True,
            )
            cid0 = ins_paths[0][0]
            save_annotated_strip(
                [("GT InsAVE", ins_vids33[cid0][0, :, 16]), (f"v8.5 {src}->{tgt} ({m_gt['psnr']:.2f}dB/LP {m_gt['lpips']:.3f})", recs[cid0][0, :, 16]), (f"{tgt} Oracle", ora_ins[tgt][cid0][0, :, 16])],
                ins_dir / f"insave_{cid0}_{src}_to_{tgt}_f16.jpg",
                banner=f"UniLatent-FM v8.5 InsAVE-4 Bright Daylight | {src}->{tgt}",
                panel_w=520,
            )
            rt.detach_all_grafts()
        atomic_json_write(res, out_dir / "parity_65f_insave4.json")

    # 2. 65f OOD-Long (key routes!)
    pairs_lg = [
        ("minimax_h3", "wan21"),
        ("wan21", "minimax_h3"),
        ("minimax_h3", "wan22"),
        ("minimax_h3", "hunyuan"),
        ("wan22", "wan21"),
        ("wan21", "wan22"),
        ("cogvideox", "wan21"),
        ("ltx23", "wan21"),
        ("wan21", "ltx23"),
    ]
    vaes_lg = sorted(set([s for s, _ in pairs_lg] + [t for _, t in pairs_lg]))
    c_lg = load_video_cache(vaes_lg, split="ood_long", load_pixels=True)
    gt_lg = c_lg["pixels"].float()
    for tgt in sorted(set(t for _, t in pairs_lg)):
        ora_lg = get_or_cache_video_oracle(tgt, "ood_long", c_lg[tgt], t_phys=65, device=rt.device)
        for src, _ in [p for p in pairs_lg if p[1] == tgt]:
            rt.attach_only([src, tgt], for_3d=True)
            preds = [rt.translate(src, tgt, c_lg[src][i : i + 1], t_phys=65)[0].float().cpu() for i in range(c_lg[src].shape[0])]
            ad_c = rt.attached_vaes.get("__anchor_wan21__") if tgt == "wan21" else (None if tgt == "minimax_h3" else rt.attached_vaes.get(tgt))
            ad_t = ad_c if ad_c is not None else load_3d_vae_decoder(tgt, device=rt.device, dtype=torch.bfloat16)
            rec = rt.run_lowmem_decode(ad_t, lambda: decode_video_latents_bs1(ad_t, torch.cat(preds, dim=0), t_phys=65))
            if ad_c is None:
                del ad_t
            m_gt = compute_vid_metrics_dual(rec, gt_lg, lp_alex, lp_vgg)
            m_or = compute_vid_metrics_dual(rec, ora_lg, lp_alex, lp_vgg)
            res["ood_long_256p_65f"][f"{src}->{tgt}"] = {"vs_gt": m_gt, "vs_oracle": m_or}
            print(f"  [Fast3D-65f] {src:10s}->{tgt:10s} | GT: {m_gt['psnr']:.2f}/SS {m_gt['ssim']:.4f}/tP {m_gt['tpsnr']:.2f}/LP {m_gt['lpips']:.4f} | Ora: {m_or['psnr']:.2f}/LP {m_or['lpips']:.4f}", flush=True)
            rt.detach_all_grafts()
        del ora_lg
        clear_npu()

    atomic_json_write(res, out_dir / "parity_65f_insave4.json")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["targeted_480p", "65f_insave4"])
    ap.add_argument("--pretrain-dir", default="runs/fm_backbone")
    ap.add_argument("--out-dir", default="runs/fm_parity_v85")
    ap.add_argument("--plugins", nargs="+", required=True)
    args = ap.parse_args()

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rt = V8Runtime(Path(args.pretrain_dir), args.plugins, device)
    lp_alex = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    lp_vgg = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)
    t0 = time.time()
    if args.part == "targeted_480p":
        run_targeted_480p(rt, out_dir, lp_alex, lp_vgg)
    else:
        run_65f_and_insave4(rt, out_dir, lp_alex, lp_vgg)
    print(f"=== Fast3D ({args.part}) COMPLETE in {(time.time()-t0)/60.0:.2f} min ===", flush=True)


if __name__ == "__main__":
    main()
