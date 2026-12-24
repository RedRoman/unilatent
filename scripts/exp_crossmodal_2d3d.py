import gc, json, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import lpips
import numpy as np
import torch
import torch.nn.functional as F
import torch_npu

REPO_ROOT = Path("/cache/zihaohe/uni_latent_backbone")
CL_ROOT = Path("/cache/zihaohe/cross_latent_icml27")
for p in [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(CL_ROOT / "src"), str(CL_ROOT / "scripts")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_fm_v8_parity_suite import V8Runtime, clear_npu
from eval_phase3_apps_dh import load_curated_image
from unilatent.data_3d import decode_video_latents_bs1, load_3d_vae_decoder, load_video_cache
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

    res = {"2d_to_3d_stills_480x832": {}, "3d_to_2d_keyframes_480x832": {}, "summary": {}}

    # =========================================================================
    # PART A: 2D -> 3D Cross-Modal Stills (12 native Curated-16 photos @ 480x832, T=1)
    # Sources: flux1, sdxl, sd21, dcae32 -> Targets: wan21, wan22, hunyuan, cogvideox, ltx23, minimax_h3
    # =========================================================================
    img_dir = CL_ROOT / "curated_v8/media/images"
    img_paths = (sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png")))[:12]
    imgs_480 = torch.cat([load_curated_image(p, (480, 832)) for p in img_paths], dim=0).float() # [12, 3, 480, 832]
    srcs_2d = ["flux1", "sdxl", "sd21", "dcae32"]
    tgts_3d = ["wan21", "wan22", "hunyuan", "ltx23", "minimax_h3"]

    z_2d_src, u_from_2d = {}, {}
    rt.offload_to_cpu()
    for s in srcs_2d:
        ad = load_vae_decoder_for_eval(s, device=device, dtype=torch.bfloat16)
        ad.model.requires_grad_(False).eval()
        zs = []
        for i in range(imgs_480.shape[0]):
            x5 = imgs_480[i:i+1].unsqueeze(2).to(device, dtype=torch.bfloat16)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                z = ad.encode_raw(x5)
            zs.append(z[:, :, 0].float().cpu())
        z_2d_src[s] = torch.cat(zs, dim=0)
        del ad; clear_npu()

    # Target 3D oracles at T=1 (or T=17 repeated still for H3/LTX if needed; check T=1 first)
    ora_3d = {}
    for t in tgts_3d:
        ad = load_3d_vae_decoder(t, device=device, dtype=torch.bfloat16)
        ad.model.requires_grad_(False).eval()
        recs = []
        for i in range(imgs_480.shape[0]):
            x5 = imgs_480[i:i+1].unsqueeze(2).to(device, dtype=torch.bfloat16)
            if t == "minimax_h3":
                x5 = x5.repeat(1, 1, 33, 1, 1)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                z = ad.encode_raw(x5)
                r = ad.decode_raw(z)[:, :, 0].clamp(-1.0, 1.0)
            recs.append(r.float().cpu())
        ora_3d[t] = torch.cat(recs, dim=0)
        del ad; clear_npu()

    rt.reload_to_npu()
    for s in srcs_2d:
        rt.attach_only([s], for_3d=False)
        us = []
        for i in range(imgs_480.shape[0]):
            u = rt.encode_u(s, z_2d_src[s][i:i+1].to(device), t_phys=1)
            us.append(u.float().cpu())
        u_from_2d[s] = torch.cat(us, dim=0) # [12, 16, 1, 60, 104]
        rt.detach_all_grafts()

    for t in tgts_3d:
        # Attach target 3D graft (use for_3d=True so 3D target graft attaches)
        rt.attach_only([t], for_3d=True)
        z_preds = {}
        for s in srcs_2d:
            zps = []
            for i in range(imgs_480.shape[0]):
                try:
                    zp = rt.decode_u(t, u_from_2d[s][i:i+1].repeat(1, 1, 9, 1, 1).to(device), t_phys=33) if t == "minimax_h3" else rt.decode_u(t, u_from_2d[s][i:i+1].to(device), t_phys=1)
                    zps.append(zp.float().cpu())
                except Exception as e:
                    zps = None
                    print(f"  [2D->3D WARN] {s}->{t} T=1 failed: {e}", flush=True)
                    break
            if zps is not None:
                z_preds[s] = torch.cat(zps, dim=0)
        rt.detach_all_grafts()

        if not z_preds:
            continue
        rt.offload_to_cpu()
        ad = load_3d_vae_decoder(t, device=device, dtype=torch.bfloat16)
        ad.model.requires_grad_(False).eval()
        for s, zp_all in z_preds.items():
            recs = []
            for i in range(zp_all.shape[0]):
                z_in = zp_all[i:i+1].to(device, dtype=torch.bfloat16)
                if z_in.ndim == 4:
                    z_in = z_in.unsqueeze(2)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    r = ad.decode_raw(z_in)[:, :, 0].clamp(-1.0, 1.0)
                recs.append(r.float().cpu())
            rec_c = torch.cat(recs, dim=0)
            m_gt = compute_image_metrics(rec_c, imgs_480, lp_alex, device, batch_size=2)
            m_or = compute_image_metrics(rec_c, ora_3d[t], lp_alex, device, batch_size=2)
            res["2d_to_3d_stills_480x832"][f"{s}->{t}"] = {
                "gt_psnr": round(m_gt["psnr"], 2), "gt_ssim": round(m_gt["ssim"], 4), "gt_lpips": round(m_gt["lpips"], 4),
                "ora_psnr": round(m_or["psnr"], 2), "ora_lpips": round(m_or["lpips"], 4),
                "non_anchor": (t != "wan21"),
            }
            print(f"  [2D->3D] {s:8s}->{t:11s}: GT={m_gt['psnr']:.2f}dB / LP={m_gt['lpips']:.4f} | Ora={m_or['psnr']:.2f}dB", flush=True)
        del ad; clear_npu()
        rt.reload_to_npu()

    # =========================================================================
    # PART B: 3D -> 2D Cross-Modal Video Keyframes (12-clip 480x832 OOD-HR, 3 frames/clip = 36 frames!)
    # Sources: minimax_h3, hunyuan, cogvideox, ltx23, wan22, wan21 -> Targets: flux1, sdxl, sd21, dcae32
    # =========================================================================
    srcs_3d = ["minimax_h3", "hunyuan", "ltx23", "wan22", "wan21"]
    tgts_2d = ["flux1", "sdxl", "sd21", "dcae32"]
    c3 = load_video_cache(srcs_3d, split="ood_hr", load_pixels=True)
    gt_vids = c3["pixels"].float()[:, :, :33] # [12, 3, 33, 480, 832]
    # Pick temporal latent indices matching frames t=0, t=16, t=32 (u indices 0, 4, 8 -> exact physical frames 0, 16, 32!)
    u_t_idxs = [0, 4, 8]
    pix_t_idxs = [0, 16, 32]
    gt_kf = torch.cat([gt_vids[:, :, ti] for ti in pix_t_idxs], dim=0) # [36, 3, 480, 832]

    u_from_3d = {}
    for s in srcs_3d:
        rt.attach_only([s], for_3d=True)
        ukfs = []
        for i in range(gt_vids.shape[0]):
            u = rt.encode_u(s, c3[s][i:i+1].to(device), t_phys=33) # [1, 16, 9, 60, 104]
            ukfs.append(u.float().cpu())
        u_all = torch.cat(ukfs, dim=0) # [12, 16, 9, 60, 104]
        # Stack the 3 keyframes along batch dim matching gt_kf order
        u_from_3d[s] = torch.cat([u_all[:, :, ui : ui + 1] for ui in u_t_idxs], dim=0) # [36, 16, 1, 60, 104]
        rt.detach_all_grafts()

    # Decode to each 2D target VAE directly from u_kf (T=1)
    for t in tgts_2d:
        rt.attach_only([t], for_3d=False)
        z_preds = {}
        for s in srcs_3d:
            zps = []
            for i in range(gt_kf.shape[0]):
                zp = rt.decode_u(t, u_from_3d[s][i:i+1].to(device), t_phys=1)
                if zp.ndim == 5: zp = zp[:, :, 0]
                zps.append(zp.float().cpu())
            z_preds[s] = torch.cat(zps, dim=0)
        rt.detach_all_grafts()

        rt.offload_to_cpu()
        ad = load_vae_decoder_for_eval(t, device=device, dtype=torch.bfloat16)
        ad.model.requires_grad_(False).eval()
        # 2D target oracle on gt_kf
        orcs = []
        for i in range(gt_kf.shape[0]):
            x5 = gt_kf[i:i+1].unsqueeze(2).to(device, dtype=torch.bfloat16)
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
            m_gt = compute_image_metrics(rec_c, gt_kf, lp_alex, device, batch_size=2)
            m_or = compute_image_metrics(rec_c, ora_2d, lp_alex, device, batch_size=2)
            res["3d_to_2d_keyframes_480x832"][f"{s}->{t}"] = {
                "gt_psnr": round(m_gt["psnr"], 2), "gt_ssim": round(m_gt["ssim"], 4), "gt_lpips": round(m_gt["lpips"], 4),
                "ora_psnr": round(m_or["psnr"], 2), "ora_lpips": round(m_or["lpips"], 4),
                "non_anchor": (s != "wan21"),
            }
            print(f"  [3D->2D] {s:11s}->{t:8s}: GT={m_gt['psnr']:.2f}dB / LP={m_gt['lpips']:.4f} | Ora={m_or['psnr']:.2f}dB", flush=True)
        del ad; clear_npu()
        rt.reload_to_npu()

    # Summaries
    v23 = list(res["2d_to_3d_stills_480x832"].values())
    v23_na = [x for x in v23 if x["non_anchor"]]
    v32 = list(res["3d_to_2d_keyframes_480x832"].values())
    v32_na = [x for x in v32 if x["non_anchor"]]
    res["summary"] = {
        "n_2d_to_3d_routes": len(v23),
        "n_2d_to_3d_non_anchor": len(v23_na),
        "mean_2d_to_3d_gt_psnr": round(float(np.mean([x["gt_psnr"] for x in v23])), 2) if v23 else 0,
        "mean_2d_to_3d_non_anchor_gt_psnr": round(float(np.mean([x["gt_psnr"] for x in v23_na])), 2) if v23_na else 0,
        "mean_2d_to_3d_non_anchor_lpips": round(float(np.mean([x["gt_lpips"] for x in v23_na])), 4) if v23_na else 0,
        "n_3d_to_2d_routes": len(v32),
        "n_3d_to_2d_non_anchor": len(v32_na),
        "mean_3d_to_2d_gt_psnr": round(float(np.mean([x["gt_psnr"] for x in v32])), 2) if v32 else 0,
        "mean_3d_to_2d_non_anchor_gt_psnr": round(float(np.mean([x["gt_psnr"] for x in v32_na])), 2) if v32_na else 0,
        "mean_3d_to_2d_non_anchor_lpips": round(float(np.mean([x["gt_lpips"] for x in v32_na])), 4) if v32_na else 0,
    }
    out_p = REPO_ROOT / "runs/r2_ac_hardening/crossmodal_2d3d.json"
    out_p.write_text(json.dumps(res, indent=2))
    print("CROSSMODAL 2D<->3D DONE:", json.dumps(res["summary"], indent=2), flush=True)

if __name__ == "__main__":
    main()
