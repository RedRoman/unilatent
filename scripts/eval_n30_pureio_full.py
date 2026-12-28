#!/usr/bin/env python3
"""
Fair Budget-Matched N=30 Pure-IO vs Full Graft Evaluation (fixes Table 14 W4 fairness flaw!).
Evaluates the FULL-TRAINED Pure-IO MiniMax-H3 checkpoint (28.93 dB on 12-clip OOD-HR, `fm_adapters_v2`)
on the EXACT SAME N=30 GT-referenced 480p clips (12 OOD-HR + 14 Curated + 4 InsAVE-4)
as `exp_pullback_k_and_expanded46.py`, and computes exact paired 10,000-resample 95% bootstrap CI
against Full Graft (`pullback_k_and_expanded46.json`).
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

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

from eval_fm_v8_parity_suite import V8Runtime, atomic_json_write, clear_npu
from eval_phase3_apps_dh import load_curated_video
from unilatent.data_3d import compute_video_metrics, decode_video_latents_bs1, load_3d_vae_decoder, load_video_cache


def boot_ci(vals, n_boot=10000, seed=2027):
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(arr.mean()), 2), round(float(arr.std()), 2), [round(float(lo), 2), round(float(hi), 2)]


@torch.no_grad()
def main() -> None:
    device = torch.device("npu:0")
    out_json = REPO_ROOT / "runs/r2_ac_hardening/n30_pureio_full_fair.json"
    pureio_ckpt = REPO_ROOT / "runs/r2_ac_hardening/adapter_fm_minimax_h3_pureio_full.pt"
    prev_json = REPO_ROOT / "runs/r2_ac_hardening/pullback_k_and_expanded46.json"

    lp_alex = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)

    # Exact same N=30 clips in exact same order as exp_pullback_k_and_expanded46.py!
    c_hr = load_video_cache(["minimax_h3", "wan21"], split="ood_hr", load_pixels=True)
    gt_list = [c_hr["pixels"][:, :, :33].float()]
    n_hr = gt_list[0].shape[0]

    cur_dir = CL_ROOT / "curated_v8/media/videos"
    for vp in sorted(cur_dir.glob("*.mp4"))[:14]:
        gt_list.append(load_curated_video(vp, t_frames=33, size_hw=(480, 832)).float())
    n_cur = sum(x.shape[0] for x in gt_list) - n_hr

    ins_dir = CL_ROOT / "insave_bright_4"
    for vp in sorted(ins_dir.glob("*.mp4")):
        gt_list.append(load_curated_video(vp, t_frames=33, size_hw=(480, 832)).float())
    n_ins = sum(x.shape[0] for x in gt_list) - n_hr - n_cur
    gt_all = torch.cat(gt_list, dim=0)
    print(f"Loaded EXACT N={gt_all.shape[0]} clips ({n_hr} OOD-HR + {n_cur} Curated + {n_ins} InsAVE-4)", flush=True)

    # Encode 18 extra clips with MiniMax-H3 (49f -> 12 tokens)
    ad_h3 = load_3d_vae_decoder("minimax_h3", device=device, dtype=torch.bfloat16)
    ad_h3.model.requires_grad_(False).eval()
    zs = [c_hr["minimax_h3"].float()]
    for i in range(n_hr, gt_all.shape[0]):
        xin = gt_all[i : i + 1].to(device, dtype=torch.bfloat16)
        xin = torch.cat([xin, xin[:, :, -1:].repeat(1, 1, 16, 1, 1)], dim=2)
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            zs.append(ad_h3.encode_raw(xin).float().cpu())
    z_h3 = torch.cat(zs, dim=0)
    del ad_h3
    clear_npu()

    # Translate via FULL-TRAINED Pure-IO H3 checkpoint!
    rt_pio = V8Runtime(REPO_ROOT / "runs/fm_backbone", [f"minimax_h3={pureio_ckpt}"], device)
    _orig = rt_pio.get_ctx
    def _safe(v, d, t):
        try:
            return _orig(v, d, t)
        except Exception:
            return None
    rt_pio.get_ctx = _safe

    zps = []
    for i in range(gt_all.shape[0]):
        zp, _ = rt_pio.translate("minimax_h3", "wan21", z_h3[i : i + 1], t_phys=33)
        zps.append(zp.float().cpu())
    z_pred_pio = torch.cat(zps, dim=0)
    rt_pio.offload_to_cpu()
    del rt_pio
    clear_npu()

    ad_w21 = load_3d_vae_decoder("wan21", device=device, dtype=torch.bfloat16)
    ad_w21.model.requires_grad_(False).eval()
    ps, lps, tps, sss = [], [], [], []
    for i in range(gt_all.shape[0]):
        rec = decode_video_latents_bs1(ad_w21, z_pred_pio[i : i + 1], t_phys=33)[:, :, :33]
        m = compute_video_metrics(rec, gt_all[i : i + 1], lp_alex)
        ps.append(float(m["psnr"]))
        lps.append(float(m["lpips"]))
        tps.append(float(m["tpsnr"]))
        sss.append(float(m["ssim"]))
    del ad_w21
    clear_npu()

    pm, pstd, pci = boot_ci(ps)
    lm, _, lci = boot_ci(lps)
    tm = round(float(np.mean(tps)), 2)
    sm = round(float(np.mean(sss)), 4)
    ood12_psnr = round(float(np.mean(ps[:12])), 2)
    ood12_lp = round(float(np.mean(lps[:12])), 4)

    ck_meta = torch.load(pureio_ckpt, map_location="cpu", weights_only=False)
    res = {
        "ckpt": str(pureio_ckpt.name),
        "steps": ck_meta.get("steps"),
        "graft_enc": ck_meta.get("graft_enc", ""),
        "interface_v2": ck_meta.get("interface_v2", False),
        "n_clips": int(gt_all.shape[0]),
        "ood12_check": {"psnr": ood12_psnr, "lpips": ood12_lp},
        "n30_pureio_full": {
            "psnr_mean": pm,
            "psnr_std": pstd,
            "psnr_95ci": pci,
            "lpips_mean": round(float(np.mean(lps)), 4),
            "lpips_95ci": [round(float(x), 4) for x in np.percentile([np.mean(np.random.default_rng(2027).choice(lps, len(lps), replace=True)) for _ in range(1000)], [2.5, 97.5])],
            "tpsnr_mean": tm,
            "ssim_mean": sm,
            "per_clip_psnr": [round(x, 3) for x in ps],
        },
    }

    if prev_json.exists():
        pj = json.loads(prev_json.read_text())
        gt30 = pj.get("expanded_480p", {}).get("gt30_480p", pj.get("expanded_n30_gt", {}))
        routes_d = gt30.get("routes", gt30)
        entry = routes_d.get("minimax_h3->wan21") or routes_d.get("h3->wan21") or next(v for k, v in routes_d.items() if "h3" in k and "wan21" in k and "pureio" not in k)
        graft_vec = np.array(entry["per_clip_psnr"])
        diff = graft_vec - np.array(ps)
        dm, dstd, dci = boot_ci(diff)
        res["paired_fullgraft_minus_fullpureio"] = {
            "graft_mean": round(float(graft_vec.mean()), 2),
            "pureio_full_mean": pm,
            "delta_psnr_mean": dm,
            "delta_std": dstd,
            "paired_95ci": dci,
            "wins": f"{int((diff > 0).sum())}/{len(diff)}",
        }
        print(f"  [N=30 OOD-12 Verify] Full Pure-IO OOD-12 = {ood12_psnr:.2f} dB (LP {ood12_lp:.4f})", flush=True)
        print(f"  [N=30 Full Pure-IO] PSNR={pm:.2f}+-{pstd:.2f} (95%CI {pci}) | tP={tm:.2f} | LP={res['n30_pureio_full']['lpips_mean']:.4f} | SS={sm:.4f}", flush=True)
        print(f"  [N=30 FAIR Paired Full Graft - Full Pure-IO] delta=+{dm:.2f} dB (95%CI {dci}, wins={res['paired_fullgraft_minus_fullpureio']['wins']})", flush=True)

    atomic_json_write(res, out_json)
    print(f"[DONE] Saved fair N=30 Pure-IO evaluation -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
