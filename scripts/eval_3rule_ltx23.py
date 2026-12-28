#!/usr/bin/env python3
"""
Strict 3-Rule Zero-Custom Default Recipe Evaluator on Unseen 32x LTX-2.3 -> Wan 2.1 (Answers Colleague Q5!).
Evaluates the strictly uniform 3-Rule Default checkpoint (NO ltx_wide, NO anti-grid / ltx_ultra_loss,
NO custom VGG-LPIPS, uniform lr=2e-4, uniform self-cycle p=0.30/sigma=0.04, uniform 1.8k+0.8k steps)
on exact 12-clip 480p OOD-HR, 12-clip 65f OOD-Long, and bright-daylight InsAVE-4, alongside Full Recipe.
"""
from __future__ import annotations

import json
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


@torch.no_grad()
def main() -> None:
    device = torch.device("npu:0")
    ckpt = REPO_ROOT / "runs/r2_ac_hardening/adapter_ltx23_3rule_default.pt"
    out_json = REPO_ROOT / "runs/r2_ac_hardening/ablation_3rule_ltx23.json"

    lp_alex = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    lp_vgg = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)

    c_hr = load_video_cache(["ltx23", "wan21"], split="ood_hr", load_pixels=True)
    c_lg = load_video_cache(["ltx23", "wan21"], split="ood_long", load_pixels=True)
    gt_hr = c_hr["pixels"][:, :, :33].float()
    gt_lg = c_lg["pixels"][:, :, :65].float()

    ins_dir = CL_ROOT / "insave_bright_4"
    gt_ins = torch.cat([load_curated_video(vp, t_frames=33, size_hw=(480, 832)).float() for vp in sorted(ins_dir.glob("*.mp4"))], dim=0)
    ad_ltx = load_3d_vae_decoder("ltx23", device=device, dtype=torch.bfloat16)
    ad_ltx.model.requires_grad_(False).eval()
    z_ins = torch.cat([ad_ltx.encode_raw(gt_ins[i : i + 1].to(device, dtype=torch.bfloat16)).float().cpu() for i in range(gt_ins.shape[0])], dim=0)
    del ad_ltx
    clear_npu()

    rt = V8Runtime(REPO_ROOT / "runs/fm_backbone", [f"ltx23={ckpt}"], device)
    rt.attach_only(["ltx23", "wan21"], for_3d=True)
    zp_hr = torch.cat([rt.translate("ltx23", "wan21", c_hr["ltx23"][i : i + 1], t_phys=33)[0].float().cpu() for i in range(gt_hr.shape[0])], dim=0)
    zp_lg = torch.cat([rt.translate("ltx23", "wan21", c_lg["ltx23"][i : i + 1], t_phys=65)[0].float().cpu() for i in range(gt_lg.shape[0])], dim=0)
    zp_ins = torch.cat([rt.translate("ltx23", "wan21", z_ins[i : i + 1], t_phys=33)[0].float().cpu() for i in range(gt_ins.shape[0])], dim=0)
    rt.detach_all_grafts()
    rt.offload_to_cpu()
    del rt
    clear_npu()

    ad_w21 = load_3d_vae_decoder("wan21", device=device, dtype=torch.bfloat16)
    ad_w21.model.requires_grad_(False).eval()
    rec_hr = decode_video_latents_bs1(ad_w21, zp_hr, t_phys=33)[:, :, :33]
    rec_lg = decode_video_latents_bs1(ad_w21, zp_lg, t_phys=65)[:, :, :65]
    rec_ins = decode_video_latents_bs1(ad_w21, zp_ins, t_phys=33)[:, :, :33]
    del ad_w21
    clear_npu()

    def _score(pred, gt):
        ma = compute_video_metrics(pred, gt, lp_alex)
        mv = compute_video_metrics(pred, gt, lp_vgg)
        return {
            "psnr": round(float(ma["psnr"]), 2),
            "ssim": round(float(ma["ssim"]), 4),
            "tpsnr": round(float(ma["tpsnr"]), 2),
            "lpips_alex": round(float(ma["lpips"]), 4),
            "lpips_vgg": round(float(mv["lpips"]), 4),
        }

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    res = {
        "protocol": "Strict 3-Rule Zero-Custom Default on unseen 32x LTX-2.3 -> Wan 2.1 (r=64, 4x-t2 graft, uniform lr=2e-4, 1.8k+0.8k steps, self-cycle p=0.30/s=0.04, ZERO ltx_wide / anti-grid / VGG-LP / custom boosts)",
        "steps": ck.get("steps"),
        "train_min": ck.get("train_min"),
        "hr_480p_12clip": _score(rec_hr, gt_hr),
        "long_65f_12clip": _score(rec_lg, gt_lg),
        "insave4_480p": _score(rec_ins, gt_ins),
        "full_recipe_ref": {"hr_480p_psnr": 33.06, "hr_480p_lpips_alex": 0.0551, "hr_480p_lpips_vgg": 0.1164, "long_65f_psnr": 29.04, "insave4_psnr": 29.19},
    }
    print(json.dumps(res, indent=2), flush=True)
    atomic_json_write(res, out_json)
    print(f"[DONE] Saved 3-Rule Default ablation -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
