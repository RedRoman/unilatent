#!/usr/bin/env python3
"""
Universal Killer-App Evaluator for BOTH UniLatent v1 and v2 checkpoints:
  App 1: Zero-Decode Cross-Model Native Latent Compositing in Canonical Invariant Space U
         (e.g. Unseen FLUX.1 + SDXL -> U-mix -> FLUX.1, and Unseen FLUX.1 + Wan 2.2 -> U-mix -> FLUX.1)
  App 2: Zero-Decode Ecosystem Borrowing — Few-Shot Unseen FLUX.1 -> Frozen SDXL Base Text-Guided SDEdit
         (explicitly loads fp16 safetensors variant cleanly on Ascend NPU).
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
import torch.nn.functional as F
from PIL import Image

try:
    import torch_npu  # noqa: F401
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from unilatent.data_and_loss import (
    CL_ROOT,
    VAE_SPECS,
    compute_image_metrics,
    decode_latents_batched,
    load_aligned_cache,
    load_vae_decoder_for_eval,
)
from unilatent.model import SharedInvariantBackbone, VAEPlugin
from unilatent.model_v2 import SharedInvariantBackboneV2, VAEPluginV2


def get_device() -> torch.device:
    if hasattr(torch, "npu") and torch.npu.is_available():
        return torch.device("npu:0")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def sync_dev(device: torch.device) -> None:
    if device.type == "npu":
        torch.npu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def load_system(backbone_ckpt: str, new_plugin_ckpt: str, device: torch.device):
    ckpt = torch.load(backbone_ckpt, map_location="cpu", weights_only=False)
    p_ckpt = torch.load(new_plugin_ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    is_v2 = ckpt.get("version") == "v2"
    known_vaes: List[str] = cfg["train_vaes"]
    new_vae: str = p_ckpt["new_vae"]

    if is_v2:
        backbone = SharedInvariantBackboneV2(
            base_dim=cfg["base_dim"], mid_dim=cfg["mid_dim"], invariant_ch=cfg["inv_ch"],
            n_high=cfg["n_high"], n_mid=cfg["n_mid"], n_attn=cfg["n_attn"], num_heads=8, bound_scale=6.0,
        ).to(device)
        PlugCls = VAEPluginV2
    else:
        backbone = SharedInvariantBackbone(
            base_dim=cfg["base_dim"], mid_dim=cfg["mid_dim"], invariant_ch=cfg["inv_ch"],
            n_high=cfg["n_high"], n_mid=cfg["n_mid"], n_attn=cfg["n_attn"], num_heads=8,
        ).to(device)
        PlugCls = VAEPlugin

    backbone.load_state_dict(ckpt["backbone"])
    backbone.eval().requires_grad_(False)

    plugins: Dict[str, torch.nn.Module] = {}
    for v in known_vaes:
        pl = PlugCls(VAE_SPECS[v], backbone, mode="pure_io", stem_dim=cfg["stem_dim"]).to(device)
        pl.load_state_dict(ckpt["plugins"][v])
        pl.eval()
        plugins[v] = pl

    new_pl = PlugCls(
        VAE_SPECS[new_vae], backbone, mode=p_ckpt["mode"],
        lora_rank=p_ckpt["lora_rank"], stem_dim=p_ckpt["stem_dim"],
    ).to(device)
    new_pl.load_state_dict(p_ckpt["state_dict"])
    new_pl.eval()
    plugins[new_vae] = new_pl
    return backbone, plugins, known_vaes, new_vae, ("v2" if is_v2 else "v1")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone-ckpt", type=str, required=True)
    ap.add_argument("--new-plugin-ckpt", type=str, required=True)
    ap.add_argument("--comp-src-a", type=str, default="flux1")
    ap.add_argument("--comp-src-b", type=str, default="sdxl")
    ap.add_argument("--comp-tgt", type=str, default="flux1")
    ap.add_argument("--run-sdedit", action="store_true")
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    device = get_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    backbone, plugins, known_vaes, new_vae, ver = load_system(args.backbone_ckpt, args.new_plugin_ckpt, device)
    all_vaes = known_vaes + [new_vae]
    ood_cache = load_aligned_cache(all_vaes, split="ood", load_pixels=True)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)

    # ------------------------------------------------------------------
    # APP 1: Zero-Decode Cross-Model Native Latent Compositing inside U
    # Also evaluate Pixel-Space Oracle Composite (E_tgt(M*xA + (1-M)*xB)) and Seam Smoothness!
    # ------------------------------------------------------------------
    src_a, src_b, tgt = args.comp_src_a, args.comp_src_b, args.comp_tgt
    print(f"[App 1 ({ver}): In-Latent Compositing] {src_a} + {src_b} -> U-mix -> {tgt}", flush=True)
    dec_tgt = load_vae_decoder_for_eval(tgt, device=device, dtype=torch.bfloat16)

    h_u, w_u = 128, 128
    gx_u = torch.linspace(0.0, 1.0, w_u).view(1, 1, 1, w_u)
    mask_split_u = torch.sigmoid((gx_u - 0.5) * 24.0).expand(1, 1, h_u, w_u)
    mask_split_px = F.interpolate(mask_split_u, size=(1024, 1024), mode="bilinear", align_corners=False)

    mask_box_u = torch.zeros(1, 1, h_u, w_u)
    mask_box_u[:, :, 32:96, 32:96] = 1.0
    mask_box_u = F.avg_pool2d(F.pad(mask_box_u, (4, 4, 4, 4), mode="reflect"), kernel_size=9, stride=1)
    mask_box_px = F.interpolate(mask_box_u, size=(1024, 1024), mode="bilinear", align_corners=False)

    comp_metrics = {}
    for m_name, m_u, m_px in [("split", mask_split_u, mask_split_px), ("box", mask_box_u, mask_box_px)]:
        preds_u, refs_px, lat_ms = [], [], []
        for k in range(8):
            ia, ib = k, (k + 7) % 24
            za = ood_cache[src_a][ia : ia + 1].float().to(device)
            zb = ood_cache[src_b][ib : ib + 1].float().to(device)
            xa = ood_cache["pixels"][ia : ia + 1].float()
            xb = ood_cache["pixels"][ib : ib + 1].float()
            x_comp_gt = (m_px * xa + (1.0 - m_px) * xb).clamp(-1.0, 1.0)
            sync_dev(device)
            t0 = time.time()
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                ua = plugins[src_a].encode(backbone, za)
                ub = plugins[src_b].encode(backbone, zb)
                mu_dev = m_u.to(device, dtype=ua.dtype)
                u_mix = mu_dev * ua + (1.0 - mu_dev) * ub
                z_out = plugins[tgt].decode(backbone, u_mix)
            sync_dev(device)
            lat_ms.append((time.time() - t0) * 1000.0)
            x_out = decode_latents_batched(dec_tgt, z_out.float().cpu(), batch_size=1)
            preds_u.append(x_out)
            refs_px.append(x_comp_gt)
            if k < 2:
                strip = torch.cat([xa[0], xb[0], x_out[0], x_comp_gt[0]], dim=2)
                img_u8 = ((strip.clamp(-1, 1) * 0.5 + 0.5) * 255.0).byte().permute(1, 2, 0).numpy()
                Image.fromarray(img_u8).save(out_dir / f"app1_{ver}_comp_{m_name}_{src_a}_{src_b}_to_{tgt}_{k}.png")
        m = compute_image_metrics(torch.cat(preds_u, dim=0), torch.cat(refs_px, dim=0), lpips_fn, device, batch_size=2)
        m["compose_ms"] = round(float(np.mean(lat_ms[1:])), 2)
        comp_metrics[m_name] = m
        print(f"  [App 1 {ver} {m_name:5s}] vs Pixel-Composite GT: {m}", flush=True)

    del dec_tgt
    gc.collect()
    if device.type == "npu":
        torch.npu.empty_cache()

    # ------------------------------------------------------------------
    # APP 2: Zero-Decode Unseen FLUX.1 -> Frozen SDXL Base SDEdit
    # ------------------------------------------------------------------
    sdedit_res = {}
    sdxl_dir = CL_ROOT / "models_sdxl_base"
    if args.run_sdedit and sdxl_dir.exists() and "sdxl" in plugins and new_vae in plugins:
        print(f"[App 2 ({ver}): Zero-Decode SDEdit] Unseen {new_vae} -> Frozen SDXL Base UNet (6 scenes)", flush=True)
        from diffusers import StableDiffusionXLImg2ImgPipeline

        pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
            str(sdxl_dir),
            torch_dtype=torch.bfloat16,
            variant="fp16",
            use_safetensors=True,
            local_files_only=True,
        ).to(device)
        pipe.set_progress_bar_config(disable=True)
        sf = pipe.vae.config.scaling_factor

        prompts = [
            "watercolor painting, soft pastel brushstrokes, artistic illustration",
            "cinematic cyberpunk neon lighting at night, rain reflections, moody",
            "vintage 1970s kodachrome film photography, warm golden sunlight",
            "japanese ukiyo-e woodblock print style, crisp outlines, artistic",
            "winter snowstorm scene, frosty atmosphere, crisp cold daylight",
            "oil painting in the style of impressionism, rich textured canvas",
        ]
        src_dec = load_vae_decoder_for_eval(new_vae, device=device, dtype=torch.bfloat16)

        edit_psnrs, edit_ssims, edit_lps, t_ours_list, t_rt_list = [], [], [], [], []
        for idx_s, prompt in enumerate(prompts):
            z_src = ood_cache[new_vae][idx_s : idx_s + 1].float().to(device)
            sync_dev(device)
            t0 = time.time()
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                u = plugins[new_vae].encode(backbone, z_src)
                z_sdxl_ours = plugins["sdxl"].decode(backbone, u)
            sync_dev(device)
            t_ours_list.append((time.time() - t0) * 1000.0)

            sync_dev(device)
            t0 = time.time()
            with torch.no_grad():
                x_rt = src_dec.decode_raw(z_src.unsqueeze(2))[:, :, 0]
                z_sdxl_rt = pipe.vae.encode(x_rt.to(device, dtype=torch.bfloat16)).latent_dist.mode()
            sync_dev(device)
            t_rt_list.append((time.time() - t0) * 1000.0)

            def _run_sdedit(z_raw: torch.Tensor) -> torch.Tensor:
                pipe.scheduler.set_timesteps(25, device=device)
                init_ts_idx = int(25 * (1.0 - 0.45))
                timesteps = pipe.scheduler.timesteps[init_ts_idx:]
                gen = torch.Generator(device=device).manual_seed(1234 + idx_s)
                noise = torch.randn(z_raw.shape, generator=gen, device=device, dtype=torch.bfloat16)
                lat = pipe.scheduler.add_noise(z_raw.to(torch.bfloat16) * sf, noise, timesteps[:1])
                pe, npe, ppe, nppe = pipe.encode_prompt(
                    prompt=prompt, device=device, num_images_per_prompt=1, do_classifier_free_guidance=True,
                    negative_prompt="blurry, distorted, low quality",
                )
                # Build exact 6-dim SDXL Base time_ids [orig_h, orig_w, crop_y, crop_x, tgt_h, tgt_w]
                add_time_ids = torch.tensor(
                    [[1024.0, 1024.0, 0.0, 0.0, 1024.0, 1024.0]],
                    device=device,
                    dtype=torch.bfloat16,
                )
                pe_cat = torch.cat([npe, pe], dim=0)
                ppe_cat = torch.cat([nppe, ppe], dim=0)
                tids_cat = torch.cat([add_time_ids, add_time_ids], dim=0)
                for ts in timesteps:
                    li = pipe.scheduler.scale_model_input(torch.cat([lat, lat], dim=0), ts)
                    np_pred = pipe.unet(
                        li, ts, encoder_hidden_states=pe_cat,
                        added_cond_kwargs={"text_embeds": ppe_cat, "time_ids": tids_cat}, return_dict=False
                    )[0]
                    nu, nt = np_pred.chunk(2)
                    pred = nu + 7.5 * (nt - nu)
                    lat = pipe.scheduler.step(pred, ts, lat, return_dict=False)[0]
                img = pipe.vae.decode(lat / sf, return_dict=False)[0].float().clamp(-1.0, 1.0)
                return img.cpu()

            with torch.no_grad():
                img_ours = _run_sdedit(z_sdxl_ours)
                img_rt = _run_sdedit(z_sdxl_rt)
            m = compute_image_metrics(img_ours, img_rt, lpips_fn, device, batch_size=1)
            edit_psnrs.append(m["psnr"])
            edit_ssims.append(m["ssim"])
            edit_lps.append(m["lpips"])
            if idx_s < 2:
                x_orig = ood_cache["pixels"][idx_s].float()
                strip = torch.cat([x_orig, img_ours[0], img_rt[0]], dim=2)
                img_u8 = ((strip.clamp(-1, 1) * 0.5 + 0.5) * 255.0).byte().permute(1, 2, 0).numpy()
                Image.fromarray(img_u8).save(out_dir / f"app2_{ver}_sdedit_{new_vae}_to_sdxl_{idx_s}.png")
            print(f"  [SDEdit {ver} scene {idx_s}] Ours vs PixelRT: PSNR={m['psnr']:.2f} dB / SSIM={m['ssim']:.4f} / LP={m['lpips']:.4f}", flush=True)

        sdedit_res = {
            "mean_psnr_vs_rt": round(float(np.mean(edit_psnrs)), 3),
            "mean_ssim_vs_rt": round(float(np.mean(edit_ssims)), 4),
            "mean_lpips_vs_rt": round(float(np.mean(edit_lps)), 4),
            "ours_bridge_ms": round(float(np.mean(t_ours_list[1:])), 2),
            "rt_bridge_ms": round(float(np.mean(t_rt_list[1:])), 2),
            "bridge_speedup": round(float(np.mean(t_rt_list[1:]) / max(np.mean(t_ours_list[1:]), 1e-3)), 2),
        }
        print(f"[App 2 ({ver}) SDEdit SUMMARY] {json.dumps(sdedit_res)}", flush=True)

    with open(out_dir / "apps_eval_summary.json", "w") as f:
        json.dump({"version": ver, "app1_compositing": comp_metrics, "app2_sdedit": sdedit_res}, f, indent=2)


if __name__ == "__main__":
    main()
