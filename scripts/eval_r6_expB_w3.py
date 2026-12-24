#!/usr/bin/env python3
"""
R6 Experiment B Evaluator (W3 / Q3): Strict 3-Rule Zero-Custom Default Generalization
across TWO additional challenging regimes beyond LTX-2.3 -> Wan 2.1 encoding:
  - B1 (Unseen Bidirectional 2D): FLUX.1 <-> Wan 2.1 (r=48, 4x/2x graft, uniform lr=2e-4, 1.8k+0.8k, p=0.30/s=0.04,
        ZERO graft2x_wide / source_consistent_2d / use_vgg_lpips) evaluated side-by-side against Full-Recipe FLUX.1
        on Curated-16 native 1024^2 high-frequency stills (Table 13) AND OOD-HR-12 t=0 480x832 frames (Table 15).
  - B2 (Hard 3D 32x,8f Decoding): Wan 2.1 -> LTX-2.3 (r=64, wan4x_ltx4x graft, uniform lr=2e-4, 1.8k+0.8k, p=0.30/s=0.04,
        ZERO ltx_wide / ltx_ultra_loss / use_vgg_lpips) on 12-clip 480p OOD-HR, 12-clip 65f OOD-Long, and InsAVE-4.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import lpips
import torch
import torch_npu  # noqa: F401

REPO_ROOT = Path("/cache/zihaohe/uni_latent_backbone")
CL_ROOT = Path("/cache/zihaohe/cross_latent_icml27")
for p in [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(CL_ROOT / "src"), str(CL_ROOT / "scripts")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_fm_v8_parity_suite import V8Runtime, atomic_json_write, clear_npu, compute_img_metrics_dual
from eval_phase3_apps_dh import load_curated_image, load_curated_video
from unilatent.data_3d import compute_video_metrics, decode_video_latents_bs1, load_3d_vae_decoder, load_video_cache
from unilatent.data_and_loss import decode_latents_batched, load_vae_decoder_for_eval


def _score_vid(pred: torch.Tensor, gt: torch.Tensor, ora: torch.Tensor, lp_alex: lpips.LPIPS, lp_vgg: lpips.LPIPS) -> dict:
    ma = compute_video_metrics(pred, gt, lp_alex)
    mv = compute_video_metrics(pred, gt, lp_vgg)
    mo = compute_video_metrics(pred, ora, lp_alex)
    return {
        "psnr_gt": round(float(ma["psnr"]), 2),
        "psnr_ora": round(float(mo["psnr"]), 2),
        "ssim": round(float(ma["ssim"]), 4),
        "tpsnr": round(float(ma["tpsnr"]), 2),
        "lpips_alex": round(float(ma["lpips"]), 4),
        "lpips_vgg": round(float(mv["lpips"]), 4),
    }


@torch.no_grad()
def _eval_one_flux_ckpt(ckpt: Path, splits: dict, lp_alex: lpips.LPIPS, lp_vgg: lpips.LPIPS, device: torch.device) -> dict:
    rt = V8Runtime(REPO_ROOT / "runs/fm_backbone", [f"flux1={ckpt}"], device)
    rt.attach_only(["flux1", "wan21"], for_3d=False)
    preds = {}
    for sname, sp in splits.items():
        n_img = sp["gt"].shape[0]
        z_f2w = torch.cat([rt.translate("flux1", "wan21", sp["flux1"][i : i + 1], t_phys=1)[0].float().cpu() for i in range(n_img)], dim=0)
        z_w2f = torch.cat([rt.translate("wan21", "flux1", sp["wan21"][i : i + 1], t_phys=1)[0].float().cpu() for i in range(n_img)], dim=0)
        preds[sname] = (z_f2w, z_w2f)
    rt.detach_all_grafts()
    rt.offload_to_cpu()
    del rt
    clear_npu()

    ad_w21 = load_3d_vae_decoder("wan21", device=device, dtype=torch.bfloat16)
    ad_w21.model.requires_grad_(False).eval()
    ad_flx = load_vae_decoder_for_eval("flux1", device=device, dtype=torch.bfloat16)
    ad_flx.model.requires_grad_(False).eval()

    out = {"ckpt": ckpt.name}
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    out["steps"] = ck.get("steps")
    out["train_min"] = ck.get("train_min")
    for sname, sp in splits.items():
        z_f2w, z_w2f = preds[sname]
        rec_f2w = decode_latents_batched(ad_w21, z_f2w, batch_size=1)
        m_f2w_gt = compute_img_metrics_dual(rec_f2w, sp["gt"], lp_alex, lp_vgg, device)
        m_f2w_or = compute_img_metrics_dual(rec_f2w, sp["ora_w21"], lp_alex, lp_vgg, device)
        rec_w2f = decode_latents_batched(ad_flx, z_w2f, batch_size=1)
        m_w2f_gt = compute_img_metrics_dual(rec_w2f, sp["gt"], lp_alex, lp_vgg, device)
        m_w2f_or = compute_img_metrics_dual(rec_w2f, sp["ora_flx"], lp_alex, lp_vgg, device)
        out[sname] = {
            "n_images": int(sp["gt"].shape[0]),
            "flux1_to_wan21": {"vs_gt": m_f2w_gt, "vs_oracle": m_f2w_or},
            "wan21_to_flux1": {"vs_gt": m_w2f_gt, "vs_oracle": m_w2f_or},
        }
        del rec_f2w, rec_w2f
        clear_npu()
        print(
            f"  [{ckpt.name:30s} {sname:15s}] F->W21: {m_f2w_gt['psnr']:.2f} (Ora {m_f2w_or['psnr']:.2f}) LP {m_f2w_gt['lpips']:.4f} | "
            f"W21->F: {m_w2f_gt['psnr']:.2f} (Ora {m_w2f_or['psnr']:.2f}) LP {m_w2f_gt['lpips']:.4f}",
            flush=True,
        )
    del ad_w21, ad_flx
    clear_npu()
    return out


@torch.no_grad()
def eval_b1_flux(ckpt: Path, lp_alex: lpips.LPIPS, lp_vgg: lpips.LPIPS, device: torch.device) -> dict:
    print(f"\n=== [Exp B1] Evaluating Strict 3-Rule FLUX.1 <-> Wan 2.1 vs Full Recipe ({ckpt.name}) ===", flush=True)
    ad_w21 = load_3d_vae_decoder("wan21", device=device, dtype=torch.bfloat16)
    ad_w21.model.requires_grad_(False).eval()
    ad_flx = load_vae_decoder_for_eval("flux1", device=device, dtype=torch.bfloat16)
    ad_flx.model.requires_grad_(False).eval()

    splits = {}
    img_paths = sorted((CL_ROOT / "curated_v8" / "media" / "images").glob("*.jpg"))
    gt16 = torch.cat([load_curated_image(p, (1024, 1024)) for p in img_paths], dim=0).float()
    zf16 = torch.cat([ad_flx.encode_raw(gt16[i : i + 1].unsqueeze(2).to(device, dtype=torch.bfloat16))[:, :, 0].float().cpu() for i in range(gt16.shape[0])], dim=0)
    zw16 = torch.cat([ad_w21.encode_raw(gt16[i : i + 1].unsqueeze(2).to(device, dtype=torch.bfloat16))[:, :, 0].float().cpu() for i in range(gt16.shape[0])], dim=0)
    splits["curated16_1024"] = {
        "gt": gt16, "flux1": zf16, "wan21": zw16,
        "ora_w21": decode_latents_batched(ad_w21, zw16, batch_size=1),
        "ora_flx": decode_latents_batched(ad_flx, zf16, batch_size=1),
    }

    c3 = load_video_cache(["wan21"], split="ood_hr", load_pixels=True)
    gt12 = c3["pixels"][:, :, 0].float()
    zf12 = torch.cat([ad_flx.encode_raw(gt12[i : i + 1].unsqueeze(2).to(device, dtype=torch.bfloat16))[:, :, 0].float().cpu() for i in range(gt12.shape[0])], dim=0)
    zw12 = torch.cat([ad_w21.encode_raw(gt12[i : i + 1].unsqueeze(2).to(device, dtype=torch.bfloat16))[:, :, 0].float().cpu() for i in range(gt12.shape[0])], dim=0)
    splits["oodhr12_480x832"] = {
        "gt": gt12, "flux1": zf12, "wan21": zw12,
        "ora_w21": decode_latents_batched(ad_w21, zw12, batch_size=1),
        "ora_flx": decode_latents_batched(ad_flx, zf12, batch_size=1),
    }
    del ad_w21, ad_flx, c3
    clear_npu()

    res = {
        "protocol": "Strict 3-Rule Zero-Custom Default Bidirectional 2D FLUX.1 <-> Wan 2.1 (r=48, flux4x_wan4x / wan2x_flux2x, lr=2e-4, 1.8k+0.8k, p=0.30/s=0.04, ZERO graft2x_wide / source_consistent_2d / VGG-LP)",
        "strict_3rule": _eval_one_flux_ckpt(ckpt, splits, lp_alex, lp_vgg, device),
    }
    ref_ck = REPO_ROOT / "runs/r6_w1_w3/adapters_ref/adapter_fm_flux1_v85_ema.pt"
    if ref_ck.exists():
        res["full_recipe_matched_eval"] = _eval_one_flux_ckpt(ref_ck, splits, lp_alex, lp_vgg, device)
    return res


@torch.no_grad()
def eval_b2_ltxdec(ckpt: Path, lp_alex: lpips.LPIPS, lp_vgg: lpips.LPIPS, device: torch.device) -> dict:
    print(f"\n=== [Exp B2] Evaluating Strict 3-Rule Decoding Wan 2.1 -> LTX-2.3 ({ckpt.name}) ===", flush=True)
    c_hr = load_video_cache(["ltx23", "wan21"], split="ood_hr", load_pixels=True)
    c_lg = load_video_cache(["ltx23", "wan21"], split="ood_long", load_pixels=True)
    gt_hr = c_hr["pixels"][:, :, :33].float()
    gt_lg = c_lg["pixels"][:, :, :65].float()

    ins_dir = CL_ROOT / "insave_bright_4"
    gt_ins = torch.cat([load_curated_video(vp, t_frames=33, size_hw=(480, 832)).float() for vp in sorted(ins_dir.glob("*.mp4"))], dim=0)

    ad_w21 = load_3d_vae_decoder("wan21", device=device, dtype=torch.bfloat16)
    ad_w21.model.requires_grad_(False).eval()
    z_w21_ins = torch.cat([ad_w21.encode_raw(gt_ins[i : i + 1].to(device, dtype=torch.bfloat16)).float().cpu() for i in range(gt_ins.shape[0])], dim=0)
    del ad_w21
    clear_npu()

    rt = V8Runtime(REPO_ROOT / "runs/fm_backbone", [f"ltx23={ckpt}"], device)
    rt.attach_only(["ltx23", "wan21"], for_3d=True)
    zp_hr = torch.cat([rt.translate("wan21", "ltx23", c_hr["wan21"][i : i + 1], t_phys=33)[0].float().cpu() for i in range(gt_hr.shape[0])], dim=0)
    zp_lg = torch.cat([rt.translate("wan21", "ltx23", c_lg["wan21"][i : i + 1], t_phys=65)[0].float().cpu() for i in range(gt_lg.shape[0])], dim=0)
    zp_ins = torch.cat([rt.translate("wan21", "ltx23", z_w21_ins[i : i + 1], t_phys=33)[0].float().cpu() for i in range(gt_ins.shape[0])], dim=0)
    rt.detach_all_grafts()
    rt.offload_to_cpu()
    del rt
    clear_npu()

    ad_ltx = load_3d_vae_decoder("ltx23", device=device, dtype=torch.bfloat16)
    ad_ltx.model.requires_grad_(False).eval()
    z_ltx_ins = torch.cat([ad_ltx.encode_raw(gt_ins[i : i + 1].to(device, dtype=torch.bfloat16)).float().cpu() for i in range(gt_ins.shape[0])], dim=0)

    rec_hr = decode_video_latents_bs1(ad_ltx, zp_hr, t_phys=33)[:, :, :33]
    ora_hr = decode_video_latents_bs1(ad_ltx, c_hr["ltx23"], t_phys=33)[:, :, :33]
    m_hr = _score_vid(rec_hr, gt_hr, ora_hr, lp_alex, lp_vgg)
    del rec_hr, ora_hr
    clear_npu()

    rec_lg = decode_video_latents_bs1(ad_ltx, zp_lg, t_phys=65)[:, :, :65]
    ora_lg = decode_video_latents_bs1(ad_ltx, c_lg["ltx23"], t_phys=65)[:, :, :65]
    m_lg = _score_vid(rec_lg, gt_lg, ora_lg, lp_alex, lp_vgg)
    del rec_lg, ora_lg
    clear_npu()

    rec_ins = decode_video_latents_bs1(ad_ltx, zp_ins, t_phys=33)[:, :, :33]
    ora_ins = decode_video_latents_bs1(ad_ltx, z_ltx_ins, t_phys=33)[:, :, :33]
    m_ins = _score_vid(rec_ins, gt_ins, ora_ins, lp_alex, lp_vgg)
    del ad_ltx, rec_ins, ora_ins
    clear_npu()

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    out = {
        "protocol": "Strict 3-Rule Zero-Custom Default Hard 3D Decoding Wan 2.1 -> LTX-2.3 (32x, 8f; r=64, wan4x_ltx4x, lr=2e-4, 1.8k+0.8k, p=0.30/s=0.04, ZERO ltx_wide / ltx_ultra_loss / anti-grid / VGG-LP)",
        "steps": ck.get("steps"),
        "train_min": ck.get("train_min"),
        "hr_480p_12clip": m_hr,
        "long_65f_12clip": m_lg,
        "insave4_480p": m_ins,
        "full_recipe_ref": {
            "hr_480p_psnr": 31.56,
            "hr_480p_tpsnr": 40.72,
            "hr_480p_lpips_alex": 0.0764,
            "hr_480p_lpips_vgg": 0.1940,
            "long_65f_psnr": 27.82,
            "insave4_psnr": 28.65,
            "pw_graft4x_cmp_480p_psnr": 29.41,
            "pw_graft4x_cmp_insave4_psnr": 27.10,
        },
    }
    print(f"  [B2 W21->LTX23 480p] GT={m_hr['psnr_gt']:.2f} (Ora {m_hr['psnr_ora']:.2f}) tP={m_hr['tpsnr']:.2f} Alex={m_hr['lpips_alex']:.4f} VGG={m_hr['lpips_vgg']:.4f}", flush=True)
    print(f"  [B2 W21->LTX23  65f] GT={m_lg['psnr_gt']:.2f} (Ora {m_lg['psnr_ora']:.2f}) tP={m_lg['tpsnr']:.2f} Alex={m_lg['lpips_alex']:.4f}", flush=True)
    print(f"  [B2 W21->LTX23 Ins4] GT={m_ins['psnr_gt']:.2f} (Ora {m_ins['psnr_ora']:.2f}) tP={m_ins['tpsnr']:.2f} Alex={m_ins['lpips_alex']:.4f}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "b1", "b2"], default="all")
    args = ap.parse_args()

    device = torch.device("npu:0")
    out_dir = REPO_ROOT / "runs/r6_w1_w3"
    out_json = out_dir / "expB_w3_3rule_flux_ltxdec.json"
    res = json.loads(out_json.read_text()) if out_json.exists() else {}

    lp_alex = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    lp_vgg = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)

    if args.only in ("all", "b2"):
        ck_b2 = out_dir / "adapter_ltx23_dec_3rule_default.pt"
        if ck_b2.exists():
            res["b2_w21_to_ltx23_3rule"] = eval_b2_ltxdec(ck_b2, lp_alex, lp_vgg, device)
            atomic_json_write(res, out_json)
        else:
            print(f"[SKIP] Missing {ck_b2}", flush=True)

    if args.only in ("all", "b1"):
        ck_b1 = out_dir / "adapter_flux1_3rule_default.pt"
        if ck_b1.exists():
            res["b1_flux1_bidir_3rule"] = eval_b1_flux(ck_b1, lp_alex, lp_vgg, device)
            atomic_json_write(res, out_json)
        else:
            print(f"[SKIP] Missing {ck_b1}", flush=True)

    print(f"\n[DONE] Saved Exp B results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
