import argparse, gc, json, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import lpips
import numpy as np
import torch
import torch.nn.functional as F
import torch_npu
from PIL import Image
from clip_vith14_loader import OpenCLIPViTH14Scorer

REPO_ROOT = Path("/cache/zihaohe/uni_latent_backbone")
CL_ROOT = Path("/cache/zihaohe/cross_latent_icml27")
CLIP_DIR = "/home/ma-user/.cache/huggingface/hub/models--laion--CLIP-ViT-H-14-laion2B-s32B-b79K/snapshots/1c2b8495b28150b8a4922ee1c8edee224c284c0c"
for p in [str(CL_ROOT / "third_party"), str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(CL_ROOT / "src"), str(CL_ROOT / "scripts")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_fm_v8_parity_suite import V8Runtime, clear_npu
from eval_phase3_apps_dh import load_curated_image
import run_v66_wan22_ti2v_apps as _w22mod
_w22mod.WAN22_DIR = CL_ROOT / "models_wan22_ti2v"
from run_v66_wan22_ti2v_apps import DEFAULT_NEG_PROMPT, load_wan22_ti2v_pipeline, wan22_raw_to_dit_norm, run_wan22_i2v_from_latent
from unilatent.data_3d import compute_video_metrics, load_3d_vae_decoder
from unilatent.data_and_loss import compute_image_metrics, load_vae_decoder_for_eval

PLUGINS = [
    f"flux1={REPO_ROOT}/runs/fm_adapters_v85/adapter_fm_flux1_ema.pt",
    f"wan22={REPO_ROOT}/runs/fm_adapters_v85/adapter_fm_wan22_ema.pt",
]

ALL_SCENES = [
    (0, "scene00_drift", "Smooth cinematic camera pan, subtle natural atmospheric motion, crisp photographic details, film look."),
    (2, "scene02_breeze", "Gentle natural breeze, soft cinematic sunlight movement, crisp realistic textures, high definition video."),
    (4, "scene04_orbit", "Slow cinematic dolly push-in, vivid natural colors, crisp fine details, smooth realistic motion."),
    (6, "scene06_golden", "Warm sunlit cinematic motion, gentle ambient breeze, sharp textures, natural camera movement."),
    (8, "scene08_vivid", "Smooth tracking shot, vibrant crisp lighting, realistic subtle motion, cinematic 4K footage."),
    (10, "scene10_film", "Slow cinematic camera glide, natural depth and lighting, sharp fine details, smooth fluid motion."),
    (12, "scene12_clarity", "Gentle cinematic motion, crisp micro-textures, balanced natural film grading, steady smooth movement."),
    (14, "scene14_cinema", "Smooth slow-motion cinematic pan, crisp edges, rich natural colors, photorealistic video."),
]

def to_pil(t_3hw):
    arr = ((t_3hw.clamp(-1, 1) * 0.5 + 0.5).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)

def vid_sharpness(vid_13thw):
    # [1, 3, T, H, W] -> sample 6 frames
    ts = torch.linspace(0, vid_13thw.shape[2] - 1, 6).long()
    fr = vid_13thw[0, :, ts].permute(1, 0, 2, 3) # [6, 3, H, W]
    gray = 0.299 * fr[:, 0:1] + 0.587 * fr[:, 1:2] + 0.114 * fr[:, 2:3]
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32).view(1, 1, 3, 3)
    return float(F.conv2d(gray, k, padding=1).var(dim=(1, 2, 3)).mean().item())

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, required=True, choices=[0, 1])
    args = ap.parse_args()
    device = torch.device("npu:0")
    scenes = ALL_SCENES[:4] if args.part == 0 else ALL_SCENES[4:]

    img_dir = CL_ROOT / "curated_v8/media/images"
    img_paths = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))

    # Step 1: Precompute FLUX -> Wan 2.2 conditioning latents (Ours, PixelRT, Oracle) at 480x832
    ad_fl = load_vae_decoder_for_eval("flux1", device=device, dtype=torch.bfloat16)
    ad_w22 = load_3d_vae_decoder("wan22", device=device, dtype=torch.bfloat16)
    i2v_pix, z_fl, z_rt, z_or = {}, {}, {}, {}
    for idx, tag, _ in scenes:
        im = load_curated_image(img_paths[idx % len(img_paths)], (480, 832)).float()
        i2v_pix[tag] = im
        zf = ad_fl.encode_raw(im.unsqueeze(2).to(device, dtype=torch.bfloat16))
        z_fl[tag] = zf[:, :, 0].float().cpu()
        z_rt[tag] = wan22_raw_to_dit_norm(ad_w22.encode_raw(ad_fl.decode_raw(zf).clamp(-1, 1)).float()).cpu()
        z_or[tag] = wan22_raw_to_dit_norm(ad_w22.encode_raw(im.unsqueeze(2).to(device, dtype=torch.bfloat16)).float()).cpu()
    del ad_fl; clear_npu()

    rt = V8Runtime(REPO_ROOT / "runs/fm_backbone", PLUGINS, device)
    rt.attach_only(["flux1", "wan22"], for_3d=False)
    z_ou = {}
    for _, tag, _ in scenes:
        zw, _ = rt.translate("flux1", "wan22", z_fl[tag].to(device), t_phys=1)
        if zw.ndim == 4:
            zw = zw.unsqueeze(2)
        z_ou[tag] = wan22_raw_to_dit_norm(zw.float()).cpu()
    rt.detach_all_grafts(); del rt, ad_w22; clear_npu()

    # Step 2: Run Frozen 5B Wan 2.2 TI2V-5B I2V (24 steps, CFG=5.0, 3 seeds per scene = 12 rollouts/part)
    pipe = load_wan22_ti2v_pipeline(device)
    lp_alex = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    clip_sc = OpenCLIPViTH14Scorer(device)

    def clip_vid_scores(vid_13thw, prompt, ref_img_13hw):
        ts = torch.linspace(0, vid_13thw.shape[2] - 1, 8).long()
        frames = torch.stack([vid_13thw[0, :, int(t)] for t in ts], dim=0)
        fe_i = clip_sc.encode_images_tensor(frames)
        fe_t = clip_sc.encode_texts([prompt])
        fe_r = clip_sc.encode_images_tensor(ref_img_13hw)
        clip_t = float((fe_i * fe_t).sum(dim=-1).mean().item())
        clip_f = float((fe_i[:-1] * fe_i[1:]).sum(dim=-1).mean().item())
        clip_i0 = float((fe_i[0:1] * fe_r).sum(dim=-1).mean().item())
        return round(clip_t, 4), round(clip_f, 4), round(clip_i0, 4)

    ctx_neg = pipe.prompter.encode_prompt(DEFAULT_NEG_PROMPT, positive=False, device=device).cpu()
    ctx_pos_map = {tag: pipe.prompter.encode_prompt(prompt, positive=True, device=device).cpu() for _, tag, prompt in scenes}
    if pipe.text_encoder is not None:
        pipe.text_encoder.to("cpu")
        clear_npu()
    ctx_neg = ctx_neg.to(device=device, dtype=torch.bfloat16)

    rollouts = []
    for _, tag, prompt in scenes:
        ctx_pos = ctx_pos_map[tag].to(device=device, dtype=torch.bfloat16)
        for sd in [2027, 3027, 4027]:
            v_rt = run_wan22_i2v_from_latent(pipe, z_rt[tag].to(device), ctx_pos, ctx_neg, num_frames=33, num_steps=24, cfg_scale=5.0, seed=sd)
            v_ou = run_wan22_i2v_from_latent(pipe, z_ou[tag].to(device), ctx_pos, ctx_neg, num_frames=33, num_steps=24, cfg_scale=5.0, seed=sd)
            m = compute_video_metrics(v_ou, v_rt, lp_alex)
            ct_ou, cf_ou, ci0_ou = clip_vid_scores(v_ou, prompt, i2v_pix[tag])
            ct_rt, cf_rt, ci0_rt = clip_vid_scores(v_rt, prompt, i2v_pix[tag])
            sh_ou, sh_rt = round(vid_sharpness(v_ou), 5), round(vid_sharpness(v_rt), 5)
            div = (m["psnr"] < 14.0) or (not np.isfinite(m["psnr"]))
            rec = {
                "scene": tag, "seed": sd, "diverged_14db": bool(div),
                "vs_pixelrt_psnr": m["psnr"], "vs_pixelrt_ssim": m["ssim"], "vs_pixelrt_lpips": m["lpips"], "vs_pixelrt_tpsnr": m["tpsnr"],
                "ours_clip_t": ct_ou, "ours_clip_f": cf_ou, "ours_clip_i0": ci0_ou, "ours_sharp": sh_ou,
                "rt_clip_t": ct_rt, "rt_clip_f": cf_rt, "rt_clip_i0": ci0_rt, "rt_sharp": sh_rt,
            }
            rollouts.append(rec)
            print(f"  [App3A p{args.part} {tag} s{sd}] PSNR={m['psnr']:.2f}dB LP={m['lpips']:.3f} div={div} | CLIP-T: {ct_ou:.4f} vs {ct_rt:.4f} | CLIP-F: {cf_ou:.4f} vs {cf_rt:.4f}", flush=True)

    out_p = REPO_ROOT / f"runs/r2_ac_hardening/app3a_clip_part{args.part}.json"
    out_p.write_text(json.dumps({"part": args.part, "rollouts": rollouts}, indent=2))
    print(f"APP 3A CLIP AUDIT PART {args.part} DONE!", flush=True)

if __name__ == "__main__":
    main()
