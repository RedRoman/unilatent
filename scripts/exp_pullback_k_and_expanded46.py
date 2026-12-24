import gc, json, math, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import lpips
import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F
import torch_npu

REPO_ROOT = Path("/cache/zihaohe/uni_latent_backbone")
CL_ROOT = Path("/cache/zihaohe/cross_latent_icml27")
for p in [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(CL_ROOT / "src"), str(CL_ROOT / "scripts")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_fm_v8_parity_suite import V8Runtime, clear_npu
from eval_phase3_apps_dh import load_curated_video
from unilatent.data_3d import compute_video_metrics, decode_video_latents_bs1, load_3d_vae_decoder, load_video_cache

PLUGINS = [
    f"minimax_h3={REPO_ROOT}/runs/fm_adapters_v85/adapter_fm_minimax_h3_ema.pt",
    f"wan22={REPO_ROOT}/runs/fm_adapters_v85/adapter_fm_wan22_ema.pt",
    f"hunyuan={REPO_ROOT}/runs/fm_adapters_v8/adapter_fm_hunyuan_ema.pt",
    f"ltx23={REPO_ROOT}/runs/fm_adapters_v85/adapter_fm_ltx23_ema.pt",
]
PUREIO_H3 = f"minimax_h3={REPO_ROOT}/runs/w3_ablations_pio/w3_enc_pio_ours.pt"

def boot_ci(arr, n_boot=10000, seed=2027):
    rng = np.random.default_rng(seed)
    a = np.asarray(arr, dtype=float)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    means = a[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(a.mean()), 3), round(float(a.std()), 3), [round(float(lo), 3), round(float(hi), 3)]

def run_pullback_k_study(device):
    print("\n=== [PART A] Pullback Hutchinson-Rademacher Probe K & Bin Granularity Convergence ===", flush=True)
    c3 = load_video_cache(["minimax_h3"], split="ood_hr", load_pixels=False)
    z_clips = c3["minimax_h3"][:4] # 4 clips @ 480p (use central 160x256 crop -> 10x16 latent for fast exact VJP up to K=32!)
    z_sub = z_clips[:, :, :6, 10:20, 18:34].contiguous() # [4, 24, 6, 10, 16] (~17f -> 160x256 pixels)
    ad = load_3d_vae_decoder("minimax_h3", device=device, dtype=torch.bfloat16)
    ad.model.requires_grad_(False).eval()
    lp_alex = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)

    # Collect 32 independent Rademacher VJP probes per clip -> 128 total probes!
    K_MAX = 32
    C = 24
    # Store unitary 3D-rfft of probes [N, K_MAX, C, T, H, W_r]
    g_ffts = []
    torch.manual_seed(2027)
    for n in range(z_sub.shape[0]):
        z0 = z_sub[n:n+1].to(device, dtype=torch.float32)
        clip_ffts = []
        for k in range(K_MAX):
            z_in = z0.detach().clone().requires_grad_(True)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                x = ad.decode_grad(z_in).float()
                dt = x[:, :, 1:] - x[:, :, :-1]
                # Lightweight perceptual + pixel + temporal response matching Appendix B
                v_x = torch.randint(0, 2, x.shape, device=device, dtype=torch.float32) * 2.0 - 1.0
                v_dt = torch.randint(0, 2, dt.shape, device=device, dtype=torch.float32) * 2.0 - 1.0
                scalar = (x * v_x).sum() / math.sqrt(x.numel()) + (dt * v_dt).sum() / math.sqrt(dt.numel())
                # Add LPIPS mid-frame VJP
                mid = x[:, :, x.shape[2] // 2]
                lp_val = lp_alex.net(mid)
                for feat in lp_val:
                    vf = torch.randint(0, 2, feat.shape, device=device, dtype=torch.float32) * 2.0 - 1.0
                    scalar = scalar + 0.5 * (feat.float() * vf).sum() / math.sqrt(feat.numel())
            g = torch.autograd.grad(scalar, z_in)[0].detach().float() # [1, C, T, H, W]
            gf = torch.fft.rfftn(g[0], dim=(1, 2, 3), norm="ortho").cpu() # [C, T, H, W_r]
            clip_ffts.append(gf)
        g_ffts.append(torch.stack(clip_ffts, dim=0)) # [K_MAX, C, T, H, W_r]
        print(f"  Collected {K_MAX} VJP probes for clip {n+1}/{z_sub.shape[0]}", flush=True)
    del ad, lp_alex; clear_npu()
    G = torch.stack(g_ffts, dim=0) # [N, K_MAX, C, T, H, W_r]

    def build_bins(G_sub, nt, ns):
        N, K, C, T, H, Wr = G_sub.shape
        ft = torch.fft.fftfreq(T).abs()[:, None, None]
        fh = torch.fft.fftfreq(H)[:, None]
        fw = torch.fft.rfftfreq(z_sub.shape[-1])[None, :]
        rs = torch.sqrt(fh**2 + fw**2)[None, :, :]
        bt = torch.clamp((ft / 0.5001 * nt).long(), 0, nt - 1)
        bs = torch.clamp((rs / math.sqrt(0.5001) * ns).long(), 0, ns - 1)
        bidx = (bt * ns + bs).reshape(-1) # [T*H*Wr]
        nb = nt * ns
        flat = G_sub.reshape(N * K, C, -1) # [NK, C, F]
        M = torch.zeros(nb, C, C, dtype=torch.float64)
        for b in range(nb):
            mask = (bidx == b)
            if mask.sum() == 0:
                M[b] = torch.eye(C, dtype=torch.float64)
                continue
            gb = flat[:, :, mask] # [NK, C, m]
            re = gb.real.double().permute(0, 2, 1).reshape(-1, C)
            im = gb.imag.double().permute(0, 2, 1).reshape(-1, C)
            cov = (re.T @ re + im.T @ im) / max(re.shape[0], 1)
            tr = cov.trace().clamp(min=1e-12)
            M[b] = cov + 1e-3 * (tr / C) * torch.eye(C, dtype=torch.float64)
        # Global trace normalize strictly over populated frequency bins
        valid_b = [b for b in range(nb) if int((bidx == b).sum().item()) > 0]
        g_scale = M[valid_b].diagonal(dim1=1, dim2=2).mean().clamp(min=1e-12)
        M = M / g_scale
        diag_ch = M[valid_b].diagonal(dim1=1, dim2=2).mean(dim=0) # [C]
        return M, diag_ch

    M_ref, d_ref = build_bins(G, 4, 8)
    k_curves = {}
    for k in [1, 2, 4, 8, 16, 32]:
        Mk, dk = build_bins(G[:, :k], 4, 8)
        frob = float(torch.linalg.norm(Mk - M_ref) / torch.linalg.norm(M_ref))
        rho = float(spearmanr(dk.numpy(), d_ref.numpy()).statistic)
        aniso = float(dk.max() / dk.min().clamp(min=1e-12))
        k_curves[str(k)] = {"rel_frob_err_vs_K32": round(frob, 4), "diag_spearman_rho": round(rho, 4), "anisotropy_ratio": round(aniso, 1)}
        print(f"  [K={k:2d}] rel_frob={frob:.4f}, spearman_rho={rho:.4f}, aniso={aniso:.1f}x", flush=True)

    # Bin granularity comparison at K=8
    bin_study = {}
    for nt, ns in [(2, 4), (4, 8), (6, 12)]:
        Mb, db = build_bins(G[:, :8], nt, ns)
        rho_b = float(spearmanr(db.numpy(), d_ref.numpy()).statistic)
        aniso_b = float(db.max() / db.min().clamp(min=1e-12))
        bin_study[f"{nt}x{ns}"] = {"n_bins": nt * ns, "diag_spearman_rho": round(rho_b, 4), "anisotropy_ratio": round(aniso_b, 1)}
        print(f"  [Bins {nt}x{ns}] spearman_rho={rho_b:.4f}, aniso={aniso_b:.1f}x", flush=True)
    return {"k_convergence": k_curves, "bin_granularity": bin_study}

@torch.no_grad()
def run_expanded_480p(device):
    print("\n=== [PART B] Expanded Held-Out 480p Benchmark (N=30 GT-Referenced + N=16 Mixkit Oracle = 46 Clips) ===", flush=True)
    lp_alex = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    # 1. Load 12 OOD-HR clips + 14 Curated-v8 clips + 4 InsAVE-4 clips = 30 GT-referenced 480p clips!
    c_hr = load_video_cache(["minimax_h3", "wan21", "wan22", "hunyuan", "ltx23"], split="ood_hr", load_pixels=True)
    gt_list = [c_hr["pixels"][i:i+1, :, :33].float() for i in range(c_hr["pixels"].shape[0])]
    n_hr = len(gt_list)

    cur_dir = CL_ROOT / "curated_v8/media/videos"
    for vp in sorted(cur_dir.glob("*.mp4")):
        gt_list.append(load_curated_video(vp, t_frames=33, size_hw=(480, 832)).float())
    n_cur = len(gt_list) - n_hr

    ins_dir = CL_ROOT / "insave_bright_4"
    for vp in sorted(ins_dir.glob("*.mp4")):
        gt_list.append(load_curated_video(vp, t_frames=33, size_hw=(480, 832)).float())
    n_ins = len(gt_list) - n_hr - n_cur
    gt_all = torch.cat(gt_list, dim=0) # [30, 3, 33, 480, 832]
    print(f"  Loaded N={gt_all.shape[0]} GT-referenced 480p clips ({n_hr} OOD-HR + {n_cur} Curated + {n_ins} InsAVE-4)", flush=True)

    # Encode the 18 extra clips (Curated + InsAVE-4) for minimax_h3, wan21, ltx23 + decode Target Oracles
    vaes_need = ["minimax_h3", "wan21", "wan22", "hunyuan", "ltx23"]
    z_all = {v: [c_hr[v]] for v in vaes_need}
    for v in ["minimax_h3", "wan21", "ltx23"]:
        ad = load_3d_vae_decoder(v, device=device, dtype=torch.bfloat16)
        ad.model.requires_grad_(False).eval()
        zs = []
        for i in range(n_hr, gt_all.shape[0]):
            xin = gt_all[i:i+1].to(device, dtype=torch.bfloat16)
            if v == "minimax_h3":
                # Match OOD-HR T_lat=12 protocol (49 frames -> 12 H3 tokens)
                xin = torch.cat([xin, xin[:, :, -1:].repeat(1, 1, 16, 1, 1)], dim=2)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                zs.append(ad.encode_raw(xin).float().cpu())
        z_all[v].append(torch.cat(zs, dim=0))
        del ad; clear_npu()
    z_cat = {v: torch.cat(z_all[v], dim=0) for v in ["minimax_h3", "wan21", "ltx23"]}

    # Run UniLatent Full Graft across ALL 30 clips on 5 core routes
    rt = V8Runtime(REPO_ROOT / "runs/fm_backbone", PLUGINS, device)
    _orig = rt.get_ctx
    def _safe(v, d, t):
        try: return _orig(v, d, t)
        except Exception: return None
    rt.get_ctx = _safe

    routes = [
        ("minimax_h3", "wan21"),
        ("minimax_h3", "wan22"),
        ("minimax_h3", "hunyuan"),
        ("ltx23", "wan21"),
        ("wan21", "ltx23"),
    ]
    z_pred_full = {}
    for src, tgt in routes:
        rt.attach_only([src, tgt], for_3d=True)
        zps = []
        for i in range(gt_all.shape[0]):
            zp, _ = rt.translate(src, tgt, z_cat[src][i:i+1], t_phys=33)
            zps.append(zp.float().cpu())
        z_pred_full[f"{src}->{tgt}"] = torch.cat(zps, dim=0)
        rt.detach_all_grafts()

    # Also run Pure-IO H3->W21 on all 30 clips for paired N=30 Full Graft vs Pure-IO bootstrap CI!
    rt_pio = V8Runtime(REPO_ROOT / "runs/fm_backbone", [PUREIO_H3], device)
    rt_pio.get_ctx = _safe
    zps_pio = []
    for i in range(gt_all.shape[0]):
        zp, _ = rt_pio.translate("minimax_h3", "wan21", z_cat["minimax_h3"][i:i+1], t_phys=33)
        zps_pio.append(zp.float().cpu())
    z_pred_pio_h3w21 = torch.cat(zps_pio, dim=0)
    del rt, rt_pio; clear_npu()

    # Decode & compute per-clip metrics on all 30 clips
    res_30 = {"n_clips": int(gt_all.shape[0]), "breakdown": {"ood_hr": n_hr, "curated": n_cur, "insave4": n_ins}, "routes": {}, "paired_graft_vs_pureio": {}}
    by_tgt = {}
    for rname, zp in z_pred_full.items():
        tgt = rname.split("->")[1]
        by_tgt.setdefault(tgt, []).append((rname, zp))
    by_tgt["wan21"].append(("minimax_h3->wan21_pureio", z_pred_pio_h3w21))

    per_clip_store = {}
    for tgt, items in by_tgt.items():
        ad = load_3d_vae_decoder(tgt, device=device, dtype=torch.bfloat16)
        ad.model.requires_grad_(False).eval()
        for rname, zp in items:
            ps, lps, tps, sss = [], [], [], []
            for i in range(gt_all.shape[0]):
                rec = decode_video_latents_bs1(ad, zp[i:i+1], t_phys=33)[:, :, :33]
                m = compute_video_metrics(rec, gt_all[i:i+1], lp_alex)
                ps.append(m["psnr"]); lps.append(m["lpips"]); tps.append(m["tpsnr"]); sss.append(m["ssim"])
            pm, pstd, pci = boot_ci(ps)
            lm, lstd, lci = boot_ci(lps)
            tm, _, _ = boot_ci(tps)
            sm, _, _ = boot_ci(sss)
            per_clip_store[rname] = ps
            res_30["routes"][rname] = {
                "psnr_mean": pm, "psnr_std": pstd, "psnr_95ci": pci,
                "lpips_mean": lm, "lpips_95ci": lci, "tpsnr_mean": tm, "ssim_mean": sm,
                "per_clip_psnr": [round(x, 3) for x in ps],
            }
            print(f"  [N=30 {rname:26s}] PSNR={pm:.2f}+-{pstd:.2f} (95%CI {pci}) | LP={lm:.4f} | tP={tm:.2f}", flush=True)
        del ad; clear_npu()

    # Paired bootstrap CI: Full Graft - Pure-IO on H3->W21 across all 30 clips
    diff = np.array(per_clip_store["minimax_h3->wan21"]) - np.array(per_clip_store["minimax_h3->wan21_pureio"])
    dm, dstd, dci = boot_ci(diff)
    res_30["paired_graft_vs_pureio"]["h3->wan21"] = {
        "delta_psnr_mean": dm, "delta_std": dstd, "paired_95ci": dci, "wins": f"{int((diff > 0).sum())}/{len(diff)}"
    }
    print(f"  [N=30 Paired Graft - Pure-IO] delta=+{dm:.2f} dB, 95% CI={dci}, wins={int((diff > 0).sum())}/{len(diff)}", flush=True)

    # Also evaluate 16 held-out Mixkit val480 clips (Oracle-referenced) for total N=46 independent 480p clips!
    vd = CL_ROOT / "data_cache_v8/vid"
    val_h3 = torch.load(vd / "val480_minimax_h3.pt", map_location="cpu", weights_only=False)
    val_w21 = torch.load(vd / "val480_wan21.pt", map_location="cpu", weights_only=False)
    val_w22 = torch.load(vd / "val480_wan22.pt", map_location="cpu", weights_only=False)
    val_hy = torch.load(vd / "val480_hunyuan.pt", map_location="cpu", weights_only=False)
    rt = V8Runtime(REPO_ROOT / "runs/fm_backbone", PLUGINS, device)
    rt.get_ctx = _safe
    val16_res = {"n_clips": int(val_h3.shape[0]), "routes_vs_oracle": {}}
    for tgt, z_tgt_gt in [("wan21", val_w21), ("wan22", val_w22), ("hunyuan", val_hy)]:
        rt.attach_only(["minimax_h3", tgt], for_3d=True)
        zps = []
        for i in range(val_h3.shape[0]):
            zp, _ = rt.translate("minimax_h3", tgt, val_h3[i:i+1], t_phys=33)
            zps.append(zp.float().cpu())
        rt.detach_all_grafts()
        rt.offload_to_cpu()
        ad = load_3d_vae_decoder(tgt, device=device, dtype=torch.bfloat16)
        ad.model.requires_grad_(False).eval()
        ps, lps = [], []
        for i in range(val_h3.shape[0]):
            rec = decode_video_latents_bs1(ad, zps[i], t_phys=33)[:, :, :33]
            ora = decode_video_latents_bs1(ad, z_tgt_gt[i:i+1], t_phys=33)[:, :, :33]
            m = compute_video_metrics(rec, ora, lp_alex)
            ps.append(m["psnr"]); lps.append(m["lpips"])
        pm, pstd, pci = boot_ci(ps)
        lm, _, _ = boot_ci(lps)
        val16_res["routes_vs_oracle"][f"minimax_h3->{tgt}"] = {"ora_psnr_mean": pm, "ora_psnr_std": pstd, "ora_95ci": pci, "ora_lpips_mean": lm}
        print(f"  [Mixkit-16 vs Oracle H3->{tgt:7s}] OraPSNR={pm:.2f}+-{pstd:.2f} (95%CI {pci}) | LP={lm:.4f}", flush=True)
        del ad; clear_npu()
        rt.reload_to_npu()
    return {"gt30_480p": res_30, "mixkit16_val480_oracle": val16_res}

def main():
    device = torch.device("npu:0")
    out = {}
    out["pullback_k_study"] = run_pullback_k_study(device)
    out["expanded_480p"] = run_expanded_480p(device)
    out_p = REPO_ROOT / "runs/r2_ac_hardening/pullback_k_and_expanded46.json"
    out_p.write_text(json.dumps(out, indent=2))
    print("PULLBACK K + EXPANDED 46-CLIP AUDIT ALL DONE!", flush=True)

if __name__ == "__main__":
    main()
