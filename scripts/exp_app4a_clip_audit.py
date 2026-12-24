import gc, json, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import lpips
import numpy as np
import torch
import torch.nn.functional as F
import torch_npu
from PIL import Image
from diffusers import EulerDiscreteScheduler, StableDiffusionXLPipeline
from clip_vith14_loader import OpenCLIPViTH14Scorer

REPO_ROOT = Path("/cache/zihaohe/uni_latent_backbone")
CL_ROOT = Path("/cache/zihaohe/cross_latent_icml27")
CLIP_DIR = "/home/ma-user/.cache/huggingface/hub/models--laion--CLIP-ViT-H-14-laion2B-s32B-b79K/snapshots/1c2b8495b28150b8a4922ee1c8edee224c284c0c"
for p in [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(CL_ROOT / "src"), str(CL_ROOT / "scripts")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_fm_v8_parity_suite import V8Runtime, clear_npu
from eval_phase3_apps_dh import load_curated_image
from unilatent.data_and_loss import compute_image_metrics, load_vae_decoder_for_eval

PLUGINS = [
    f"flux1={REPO_ROOT}/runs/fm_adapters_v85/adapter_fm_flux1_ema.pt",
    f"dcae32={REPO_ROOT}/runs/fm_adapters_v8/adapter_fm_dcae32_ema.pt",
    f"sdxl={REPO_ROOT}/runs/fm_adapters_v8/adapter_fm_sdxl_ema.pt",
]

PROMPTS = [
    "Oil painting style, rich impasto brushwork, warm dramatic museum lighting, masterpiece",
    "Cyberpunk neon rain reflections, crisp glowing atmospheric lighting, cinematic photography",
    "Watercolor architectural illustration, delicate ink outlines, crisp bright paper texture",
    "Golden sunset cinema look, warm volumetric light rays, sharp detailed photography",
    "Studio Ghibli inspired hand-painted anime scenery, vivid crisp colors, clean linework",
    "High-contrast editorial monochrome film photography, silver gelatin texture, crisp shadows",
]

def to_pil(t_3hw):
    arr = ((t_3hw.clamp(-1, 1) * 0.5 + 0.5).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)

def lap_sharpness(t_n3hw):
    # Mean Laplacian variance (higher = sharper texture, reference-free)
    gray = 0.299 * t_n3hw[:, 0:1] + 0.587 * t_n3hw[:, 1:2] + 0.114 * t_n3hw[:, 2:3]
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32).view(1, 1, 3, 3)
    lap = F.conv2d(gray, k, padding=1)
    return float(lap.var(dim=(1, 2, 3)).mean().item())

@torch.no_grad()
def main():
    device = torch.device("npu:0")
    lp_alex = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    img_dir = CL_ROOT / "curated_v8/media/images"
    img_paths = (sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png")))[:12]
    imgs = torch.cat([load_curated_image(p, (1024, 1024)) for p in img_paths], dim=0).float()

    # Step 1: Precompute FLUX->SDXL, DC-AE->SDXL (UniLatent, PixelRT, Oracle) latents
    ad_fl = load_vae_decoder_for_eval("flux1", device=device, dtype=torch.bfloat16)
    ad_dc = load_vae_decoder_for_eval("dcae32", device=device, dtype=torch.bfloat16)
    ad_sx = load_vae_decoder_for_eval("sdxl", device=device, dtype=torch.bfloat16)
    z_fl, z_dc, z_sx_gt, z_fl_rt, z_dc_rt = [], [], [], [], []
    for i in range(imgs.shape[0]):
        x5 = imgs[i:i+1].unsqueeze(2).to(device, dtype=torch.bfloat16)
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            zf = ad_fl.encode_raw(x5)
            zd = ad_dc.encode_raw(x5)
            z_sx_gt.append(ad_sx.encode_raw(x5)[:, :, 0].float().cpu())
            z_fl.append(zf[:, :, 0].float().cpu())
            z_dc.append(zd[:, :, 0].float().cpu())
            z_fl_rt.append(ad_sx.encode_raw(ad_fl.decode_raw(zf).clamp(-1, 1))[:, :, 0].float().cpu())
            z_dc_rt.append(ad_sx.encode_raw(ad_dc.decode_raw(zd).clamp(-1, 1))[:, :, 0].float().cpu())
    del ad_fl, ad_dc, ad_sx; clear_npu()
    z_fl, z_dc = torch.cat(z_fl), torch.cat(z_dc)
    z_sx_gt, z_fl_rt, z_dc_rt = torch.cat(z_sx_gt), torch.cat(z_fl_rt), torch.cat(z_dc_rt)

    rt = V8Runtime(REPO_ROOT / "runs/fm_backbone", PLUGINS, device)
    rt.attach_only(["flux1", "dcae32", "sdxl"], for_3d=False)
    z_fl_ou, z_dc_ou = [], []
    for i in range(imgs.shape[0]):
        a, _ = rt.translate("flux1", "sdxl", z_fl[i:i+1], t_phys=1)
        b, _ = rt.translate("dcae32", "sdxl", z_dc[i:i+1], t_phys=1)
        z_fl_ou.append(a.float().cpu())
        z_dc_ou.append(b.float().cpu())
    z_fl_ou, z_dc_ou = torch.cat(z_fl_ou), torch.cat(z_dc_ou)
    rt.detach_all_grafts(); del rt; clear_npu()

    # Step 2: Run Frozen SDXL 1.0 Base SDEdit (30 steps, strength=0.45, CFG=7.5)
    pipe = StableDiffusionXLPipeline.from_pretrained(str(CL_ROOT / "models_sdxl_base"), torch_dtype=torch.bfloat16, variant="fp16", use_safetensors=True, local_files_only=True)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)
    pipe.vae.to(dtype=torch.float32)
    sf = float(pipe.vae.config.scaling_factor)

    def sdedit(z0, prompt, seed):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        pe, npe, ppe, nppe = pipe.encode_prompt(prompt=prompt, negative_prompt="blurry, low quality, artifact", device=device, do_classifier_free_guidance=True)
        add_tid = torch.tensor([[1024, 1024, 0, 0, 1024, 1024]], device=device, dtype=torch.bfloat16)
        add_kw = {"text_embeds": torch.cat([nppe, ppe], dim=0).to(torch.bfloat16), "time_ids": torch.cat([add_tid, add_tid], dim=0)}
        pe_cat = torch.cat([npe, pe], dim=0).to(torch.bfloat16)
        pipe.scheduler.set_timesteps(30, device=device)
        t_start = max(0, 30 - int(round(30 * 0.45)))
        ts = pipe.scheduler.timesteps[t_start:]
        noise = torch.randn(z0.shape, generator=gen, dtype=torch.float32).to(device)
        lat = pipe.scheduler.add_noise(z0.to(device) * sf, noise, ts[:1]).to(torch.bfloat16)
        for t in ts:
            li = pipe.scheduler.scale_model_input(torch.cat([lat, lat], dim=0), t)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                np_u, np_c = pipe.unet(li, t, encoder_hidden_states=pe_cat, added_cond_kwargs=add_kw).sample.chunk(2)
            pred = np_u + 7.5 * (np_c - np_u)
            lat = pipe.scheduler.step(pred.float(), t, lat.float()).prev_sample.to(torch.bfloat16)
        return pipe.vae.decode(lat.float() / sf).sample.clamp(-1.0, 1.0).cpu()

    outputs = {}
    for name, z_src in [("oracle", z_sx_gt), ("flux_pixelrt", z_fl_rt), ("flux_ours", z_fl_ou), ("dcae_pixelrt", z_dc_rt), ("dcae_ours", z_dc_ou)]:
        ims = [sdedit(z_src[i:i+1], PROMPTS[i % len(PROMPTS)], 2027 + i * 17) for i in range(imgs.shape[0])]
        outputs[name] = torch.cat(ims, dim=0)
        print(f"  [App4A SDXL] Generated {name}: {outputs[name].shape}", flush=True)
    del pipe; clear_npu()

    # Step 3: Score ALL with locally cached CLIP-ViT-H-14 (CLIP-T, CLIP-I, CLIP-Ref, sharpness, PSNR/LPIPS)
    clip_sc = OpenCLIPViTH14Scorer(device)
    embed_imgs = clip_sc.encode_images_tensor
    embed_txts = clip_sc.encode_texts

    txt_emb = embed_txts([PROMPTS[i % len(PROMPTS)] for i in range(imgs.shape[0])])
    src_emb = embed_imgs(imgs)
    embs = {k: embed_imgs(v) for k, v in outputs.items()}

    res = {"n_images": imgs.shape[0], "clip_model": "CLIP-ViT-H-14", "methods": {}, "comparisons": {}}
    for k, v in outputs.items():
        ct = float((embs[k] * txt_emb).sum(dim=-1).mean().item())
        ci = float((embs[k] * src_emb).sum(dim=-1).mean().item())
        co = float((embs[k] * embs["oracle"]).sum(dim=-1).mean().item())
        sh = lap_sharpness(v)
        res["methods"][k] = {"clip_t": round(ct, 4), "clip_i_src": round(ci, 4), "clip_sim_oracle": round(co, 4), "lap_sharpness": round(sh, 5)}
        print(f"  [CLIP-ViT-H-14 {k:14s}] CLIP-T={ct:.4f} | CLIP-I={ci:.4f} | CLIP-Ora={co:.4f} | Sharp={sh:.5f}", flush=True)

    for tag, ko, kr in [("flux->sdxl", "flux_ours", "flux_pixelrt"), ("dcae->sdxl", "dcae_ours", "dcae_pixelrt")]:
        m_rt = compute_image_metrics(outputs[ko], outputs[kr], lp_alex, device, batch_size=2)
        m_or = compute_image_metrics(outputs[ko], outputs["oracle"], lp_alex, device, batch_size=2)
        cr = float((embs[ko] * embs[kr]).sum(dim=-1).mean().item())
        res["comparisons"][tag] = {
            "vs_pixelrt_psnr": round(m_rt["psnr"], 2), "vs_pixelrt_lpips": round(m_rt["lpips"], 4),
            "vs_oracle_psnr": round(m_or["psnr"], 2), "clip_sim_pixelrt": round(cr, 4),
        }

    out_p = REPO_ROOT / "runs/r2_ac_hardening/app4a_clip_audit.json"
    out_p.write_text(json.dumps(res, indent=2))
    print("APP 4A CLIP AUDIT ALL DONE!", flush=True)

if __name__ == "__main__":
    main()
