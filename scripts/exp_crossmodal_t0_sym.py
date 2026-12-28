import json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import lpips, numpy as np, torch, torch_npu

REPO_ROOT = Path("/cache/zihaohe/uni_latent_backbone")
CL_ROOT = Path("/cache/zihaohe/cross_latent_icml27")
for p in [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(CL_ROOT / "src"), str(CL_ROOT / "scripts")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_fm_v8_parity_suite import V8Runtime, clear_npu
from unilatent.data_3d import load_3d_vae_decoder, load_video_cache
from unilatent.data_and_loss import compute_image_metrics, load_vae_decoder_for_eval

PLUGINS = [
    f"minimax_h3={REPO_ROOT}/runs/fm_adapters_v85/adapter_fm_minimax_h3_ema.pt",
    f"wan22={REPO_ROOT}/runs/fm_adapters_v85/adapter_fm_wan22_ema.pt",
    f"hunyuan={REPO_ROOT}/runs/fm_adapters_v8/adapter_fm_hunyuan_ema.pt",
    f"flux1={REPO_ROOT}/runs/fm_adapters_v85/adapter_fm_flux1_ema.pt",
    f"dcae32={REPO_ROOT}/runs/fm_adapters_v8/adapter_fm_dcae32_ema.pt",
    f"sdxl={REPO_ROOT}/runs/fm_adapters_v8/adapter_fm_sdxl_ema.pt",
    f"sd21={REPO_ROOT}/runs/fm_adapters_v85/adapter_fm_sd21_ema.pt",
    f"ltx23={REPO_ROOT}/runs/fm_adapters_v85/adapter_fm_ltx23_ema.pt",
]

@torch.no_grad()
def main():
    device = torch.device("npu:0")
    lp_alex = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    rt = V8Runtime(REPO_ROOT / "runs/fm_backbone", PLUGINS, device)
    _orig = rt.get_ctx
    def _safe(v, d, t):
        try: return _orig(v, d, t)
        except Exception: return None
    rt.get_ctx = _safe

    srcs_3d = ["minimax_h3", "hunyuan", "ltx23", "wan22", "wan21"]
    tgts_2d = ["flux1", "sdxl", "sd21", "dcae32"]
    c3 = load_video_cache(srcs_3d, split="ood_hr", load_pixels=True)
    gt_t0 = c3["pixels"].float()[:, :, 0]  # [12, 3, 480, 832] exact t=0 keyframe!

    res = {"3d_to_2d_t0_oodhr": {}, "2d_to_3d_t0_oodhr": {}}

    # ---- PART 1: 3D (33f clip) -> 2D (exact causal t=0 frame) ----
    u_t0_3d = {}
    for s in srcs_3d:
        rt.attach_only([s], for_3d=True)
        us = []
        for i in range(gt_t0.shape[0]):
            u = rt.encode_u(s, c3[s][i:i+1].to(device), t_phys=33)
            us.append(u[:, :, 0:1].float().cpu())
        u_t0_3d[s] = torch.cat(us, dim=0)
        rt.detach_all_grafts()

    for t in tgts_2d:
        rt.attach_only([t], for_3d=False)
        z_preds = {}
        for s in srcs_3d:
            zps = []
            for i in range(gt_t0.shape[0]):
                zp = rt.decode_u(t, u_t0_3d[s][i:i+1].to(device), t_phys=1)
                if zp.ndim == 5: zp = zp[:, :, 0]
                zps.append(zp.float().cpu())
            z_preds[s] = torch.cat(zps, dim=0)
        rt.detach_all_grafts()

        rt.offload_to_cpu()
        ad = load_vae_decoder_for_eval(t, device=device, dtype=torch.bfloat16)
        ad.model.requires_grad_(False).eval()
        orcs = []
        for i in range(gt_t0.shape[0]):
            x5 = gt_t0[i:i+1].unsqueeze(2).to(device, dtype=torch.bfloat16)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                orcs.append(ad.decode_raw(ad.encode_raw(x5))[:, :, 0].clamp(-1.0, 1.0).float().cpu())
        ora_2d = torch.cat(orcs, dim=0)

        for s, zp_all in z_preds.items():
            recs = []
            for i in range(zp_all.shape[0]):
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    r = ad.decode_raw(zp_all[i:i+1].unsqueeze(2).to(device, dtype=torch.bfloat16))[:, :, 0].clamp(-1.0, 1.0)
                recs.append(r.float().cpu())
            rec_c = torch.cat(recs, dim=0)
            m_gt = compute_image_metrics(rec_c, gt_t0, lp_alex, device, batch_size=2)
            m_or = compute_image_metrics(rec_c, ora_2d, lp_alex, device, batch_size=2)
            res["3d_to_2d_t0_oodhr"][f"{s}->{t}"] = {
                "gt_psnr": round(m_gt["psnr"], 2), "gt_ssim": round(m_gt["ssim"], 4), "gt_lpips": round(m_gt["lpips"], 4),
                "ora_psnr": round(m_or["psnr"], 2), "ora_lpips": round(m_or["lpips"], 4),
                "non_anchor": (s != "wan21"),
            }
            ps, lp, op = m_gt["psnr"], m_gt["lpips"], m_or["psnr"]
            print(f"  [3D->2D t=0] {s:11s}->{t:8s}: GT={ps:.2f}dB / LP={lp:.4f} | Ora={op:.2f}dB", flush=True)
        del ad; clear_npu()
        rt.reload_to_npu()

    # ---- PART 2: 2D (t=0 OOD-HR 480x832) -> 3D (all 5 3D VAEs, 16 non-anchor!) ----
    z_2d = {}
    rt.offload_to_cpu()
    for s in tgts_2d:
        ad = load_vae_decoder_for_eval(s, device=device, dtype=torch.bfloat16)
        ad.model.requires_grad_(False).eval()
        zs = []
        for i in range(gt_t0.shape[0]):
            x5 = gt_t0[i:i+1].unsqueeze(2).to(device, dtype=torch.bfloat16)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                zs.append(ad.encode_raw(x5)[:, :, 0].float().cpu())
        z_2d[s] = torch.cat(zs, dim=0)
        del ad; clear_npu()
    rt.reload_to_npu()

    u_from_2d = {}
    for s in tgts_2d:
        rt.attach_only([s], for_3d=False)
        us = []
        for i in range(gt_t0.shape[0]):
            us.append(rt.encode_u(s, z_2d[s][i:i+1].to(device), t_phys=1).float().cpu())
        u_from_2d[s] = torch.cat(us, dim=0)
        rt.detach_all_grafts()

    for t in srcs_3d:
        rt.attach_only([t], for_3d=True)
        z_preds = {}
        for s in tgts_2d:
            zps = []
            for i in range(gt_t0.shape[0]):
                if t == "minimax_h3":
                    zp = rt.decode_u(t, u_from_2d[s][i:i+1].repeat(1, 1, 9, 1, 1).to(device), t_phys=33)
                else:
                    zp = rt.decode_u(t, u_from_2d[s][i:i+1].to(device), t_phys=1)
                zps.append(zp.float().cpu())
            z_preds[s] = torch.cat(zps, dim=0)
        rt.detach_all_grafts()

        rt.offload_to_cpu()
        ad = load_3d_vae_decoder(t, device=device, dtype=torch.bfloat16)
        ad.model.requires_grad_(False).eval()
        orcs = []
        for i in range(gt_t0.shape[0]):
            x5 = gt_t0[i:i+1].unsqueeze(2).to(device, dtype=torch.bfloat16)
            if t == "minimax_h3":
                x5 = x5.repeat(1, 1, 33, 1, 1)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                orcs.append(ad.decode_raw(ad.encode_raw(x5))[:, :, 0].clamp(-1.0, 1.0).float().cpu())
        ora_3d = torch.cat(orcs, dim=0)

        for s, zp_all in z_preds.items():
            recs = []
            for i in range(zp_all.shape[0]):
                zin = zp_all[i:i+1].to(device, dtype=torch.bfloat16)
                if zin.ndim == 4: zin = zin.unsqueeze(2)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    r = ad.decode_raw(zin)[:, :, 0].clamp(-1.0, 1.0)
                recs.append(r.float().cpu())
            rec_c = torch.cat(recs, dim=0)
            m_gt = compute_image_metrics(rec_c, gt_t0, lp_alex, device, batch_size=2)
            m_or = compute_image_metrics(rec_c, ora_3d, lp_alex, device, batch_size=2)
            res["2d_to_3d_t0_oodhr"][f"{s}->{t}"] = {
                "gt_psnr": round(m_gt["psnr"], 2), "gt_ssim": round(m_gt["ssim"], 4), "gt_lpips": round(m_gt["lpips"], 4),
                "ora_psnr": round(m_or["psnr"], 2), "ora_lpips": round(m_or["lpips"], 4),
                "non_anchor": (t != "wan21"),
            }
            ps, lp, op = m_gt["psnr"], m_gt["lpips"], m_or["psnr"]
            print(f"  [2D->3D t=0] {s:8s}->{t:11s}: GT={ps:.2f}dB / LP={lp:.4f} | Ora={op:.2f}dB", flush=True)
        del ad; clear_npu()
        rt.reload_to_npu()

    v32 = list(res["3d_to_2d_t0_oodhr"].values())
    v32_na = [x for x in v32 if x["non_anchor"]]
    v23 = list(res["2d_to_3d_t0_oodhr"].values())
    v23_na = [x for x in v23 if x["non_anchor"]]
    res["summary"] = {
        "n_3d_to_2d": len(v32), "mean_3d_to_2d_gt_psnr": round(float(np.mean([x["gt_psnr"] for x in v32])), 2),
        "mean_3d_to_2d_lpips": round(float(np.mean([x["gt_lpips"] for x in v32])), 4),
        "mean_3d_to_2d_non_anchor_gt_psnr": round(float(np.mean([x["gt_psnr"] for x in v32_na])), 2),
        "mean_3d_to_2d_non_anchor_lpips": round(float(np.mean([x["gt_lpips"] for x in v32_na])), 4),
        "n_2d_to_3d": len(v23), "mean_2d_to_3d_gt_psnr": round(float(np.mean([x["gt_psnr"] for x in v23])), 2),
        "mean_2d_to_3d_lpips": round(float(np.mean([x["gt_lpips"] for x in v23])), 4),
        "mean_2d_to_3d_non_anchor_gt_psnr": round(float(np.mean([x["gt_psnr"] for x in v23_na])), 2),
        "mean_2d_to_3d_non_anchor_lpips": round(float(np.mean([x["gt_lpips"] for x in v23_na])), 4),
    }
    out_p = REPO_ROOT / "runs/r2_ac_hardening/crossmodal_t0_oodhr.json"
    out_p.write_text(json.dumps(res, indent=2))
    print("CROSSMODAL T=0 OOD-HR DONE:", json.dumps(res["summary"], indent=2), flush=True)

if __name__ == "__main__":
    main()
