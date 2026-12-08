#!/usr/bin/env python3
"""
Phase-1 UniLatent Pilot:
  1. pretrain          : Jointly pretrain SharedInvariantBackbone B=(B_enc, B_dec) + PixelAnchor on 4 known VAEs.
  2. onboard           : Freeze B, onboard a completely UNSEEN hold-out 5th VAE (Pure-IO vs Split-LoRA, M=50/200/2048)
                         using ZERO pairs with other VAEs, then zero-shot evaluate all 8 unseen cross-VAE directions at 1024^2.
  3. baseline_pairwise : Fair from-scratch pairwise baseline under identical sample count M and crop augmentation.
  4. baseline_dct48    : Matched-budget lightweight O(N) zero-param DCT48 pivot baseline.
  5. eval_apps         : Killer application checks:
                           (a) Native cross-model latent compositing inside invariant space U (FLUX.1 + SDXL / Wan2.2)
                           (b) Zero-decode unseen FLUX.1 -> frozen SDXL Base text-guided SDEdit.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lpips
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
    FastLatentLoss,
    compute_channel_stats,
    compute_image_metrics,
    decode_latents_batched,
    invariant_align_loss,
    invariant_variance_reg,
    load_aligned_cache,
    load_channel_weights,
    load_vae_decoder_for_eval,
    pixel_ground_loss,
)
from unilatent.model import (
    DCT48LightAdapter,
    PairwiseFromScratchNet,
    SharedInvariantBackbone,
    VAEPlugin,
)


def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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


def sample_aligned_batch(
    cache: Dict[str, torch.Tensor],
    keys: List[str],
    idx: torch.Tensor,
    device: torch.device,
    random_crop: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Extract a strictly pixel-aligned multi-VAE batch with 32px-quantized random multi-scale cropping
    (crop in {384, 448, 512} px) so 8x/16x/32x VAEs & RGB stay bit-exact aligned with zero flip distortion.
    """
    # Base 512px grid has 16 cells of 32px
    if random_crop:
        c32 = random.choice([12, 14, 16])
        y32 = random.randint(0, 16 - c32)
        x32 = random.randint(0, 16 - c32)
    else:
        c32, y32, x32 = 16, 0, 0

    batch: Dict[str, torch.Tensor] = {}
    for k in keys:
        t = cache[k][idx]  # [B, C, H, W]
        if k == "pixels":
            mul = 32
        elif k == "dct48":
            mul = 4
        else:
            mul = 32 // VAE_SPECS[k].stride
        y0, x0, sz = y32 * mul, x32 * mul, c32 * mul
        batch[k] = t[:, :, y0 : y0 + sz, x0 : x0 + sz].to(device, dtype=torch.float32, non_blocking=True)
    return batch


def make_random_spatial_mask(b: int, h: int, w: int, device: torch.device) -> torch.Tensor:
    """Create smooth CutMix / Alpha-Blend spatial masks in invariant space U to encourage native composability."""
    r = random.random()
    if r < 0.4:
        # Global alpha blend (interpolability)
        alpha = torch.empty(b, 1, 1, 1, device=device).uniform_(0.2, 0.8)
        return alpha.expand(b, 1, h, w)
    elif r < 0.75:
        # Smooth feathered rectangular CutMix (object/region compositing)
        mask = torch.zeros(b, 1, h, w, device=device)
        for i in range(b):
            rh = random.randint(h // 4, (3 * h) // 4)
            rw = random.randint(w // 4, (3 * w) // 4)
            y0 = random.randint(0, h - rh)
            x0 = random.randint(0, w - rw)
            mask[i, 0, y0 : y0 + rh, x0 : x0 + rw] = 1.0
        # Slight blur for smooth seam invariance
        mask = F.avg_pool2d(F.pad(mask, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
        return mask
    else:
        # Smooth half-split curtain
        grid = torch.linspace(0.0, 1.0, w, device=device).view(1, 1, 1, w)
        cut = random.uniform(0.3, 0.7)
        mask = torch.sigmoid((grid - cut) * 18.0).expand(b, 1, h, w)
        return mask


@torch.no_grad()
def update_ema(ema_mod: nn.Module, src_mod: nn.Module, decay: float = 0.995) -> None:
    for p_e, p_s in zip(ema_mod.parameters(), src_mod.parameters()):
        p_e.data.mul_(decay).add_(p_s.data, alpha=1.0 - decay)
    for b_e, b_s in zip(ema_mod.buffers(), src_mod.buffers()):
        b_e.data.copy_(b_s.data)


def _get_or_decode_oracle(dec, tgt: str, ood_cache: Dict[str, torch.Tensor]) -> torch.Tensor:
    oracle_dir = ROOT / "runs" / "_oracle_cache"
    oracle_dir.mkdir(parents=True, exist_ok=True)
    orc_path = oracle_dir / f"oracle_{tgt}_1024.pt"
    if orc_path.exists():
        return torch.load(orc_path, map_location="cpu", weights_only=True).float()
    orc_imgs = decode_latents_batched(dec, ood_cache[tgt].float(), batch_size=1)
    tmp_o = oracle_dir / f"oracle_{tgt}_1024.pt.{random.randint(10000,99999)}.partial"
    torch.save(orc_imgs.half(), tmp_o)
    tmp_o.rename(orc_path)
    return orc_imgs


@torch.no_grad()
def evaluate_cross_vae_1024(
    backbone: SharedInvariantBackbone,
    plugins: Dict[str, VAEPlugin],
    pairs: List[Tuple[str, str]],
    ood_cache: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """
    Exact 1024x1024 pixel-decoded evaluation across arbitrary (src -> tgt) pairs.
    Reports both vs GT 1024px and vs Target VAE Oracle 1024px (PSNR / SSIM / Alex-LPIPS).
    """
    backbone.eval()
    for p in plugins.values():
        p.eval()

    gt_imgs = ood_cache["pixels"].float()  # [24, 3, 1024, 1024]
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)

    # Group pairs by target VAE so each heavy decoder is loaded only once
    by_tgt: Dict[str, List[str]] = {}
    for s, t in pairs:
        by_tgt.setdefault(t, []).append(s)

    results: Dict[str, Dict[str, float]] = {}
    for tgt, srcs in by_tgt.items():
        if device.type == "npu":
            torch.npu.empty_cache()
        dec = load_vae_decoder_for_eval(tgt, device=device, dtype=torch.bfloat16)
        orc_imgs = _get_or_decode_oracle(dec, tgt, ood_cache)
        orc_vs_gt = compute_image_metrics(orc_imgs, gt_imgs, lpips_fn, device, batch_size=2)
        results[f"__oracle_{tgt}"] = orc_vs_gt

        for src in srcs:
            z_src = ood_cache[src].float()
            preds = []
            lat_ms = []
            for i in range(0, z_src.shape[0], 2):
                zb = z_src[i : i + 2].to(device)
                sync_dev(device)
                t0 = time.time()
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                    u = plugins[src].encode(backbone, zb)
                    zh = plugins[tgt].decode(backbone, u)
                sync_dev(device)
                lat_ms.append((time.time() - t0) * 1000.0 / zb.shape[0])
                preds.append(zh.float().cpu())
            z_hat = torch.cat(preds, dim=0)
            pred_imgs = decode_latents_batched(dec, z_hat, batch_size=1)
            m_gt = compute_image_metrics(pred_imgs, gt_imgs, lpips_fn, device, batch_size=2)
            m_orc = compute_image_metrics(pred_imgs, orc_imgs, lpips_fn, device, batch_size=2)
            results[f"{src}->{tgt}"] = {
                "psnr_gt": m_gt["psnr"],
                "ssim_gt": m_gt["ssim"],
                "lpips_gt": m_gt["lpips"],
                "psnr_orc": m_orc["psnr"],
                "ssim_orc": m_orc["ssim"],
                "lpips_orc": m_orc["lpips"],
                "bridge_ms": round(float(np.mean(lat_ms[1:] if len(lat_ms) > 1 else lat_ms)), 2),
            }
            print(
                f"  [Eval 1024^2] {src:6s}->{tgt:6s} | "
                f"GT: {m_gt['psnr']:.2f} dB / SSIM {m_gt['ssim']:.4f} / LP {m_gt['lpips']:.4f} | "
                f"Orc: {m_orc['psnr']:.2f} dB / LP {m_orc['lpips']:.4f} | {results[f'{src}->{tgt}']['bridge_ms']:.1f} ms/img",
                flush=True,
            )
        del dec
        gc.collect()
        if device.type == "npu":
            torch.npu.empty_cache()

    del lpips_fn
    return results


# ==============================================================================
# STAGE 1: PRETRAIN SHARED INVARIANT BACKBONE ON 4 KNOWN VAES
# ==============================================================================
def cmd_pretrain(args: argparse.Namespace) -> None:
    seed_all(args.seed)
    device = get_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_vaes = [v.strip() for v in args.train_vaes.split(",") if v.strip()]
    print(f"[Pretrain] Device={device} | Train VAEs={train_vaes} | Steps={args.steps} | BS={args.batch_size}", flush=True)

    tr_cache = load_aligned_cache(train_vaes, split="train", load_pixels=True)
    va_cache = load_aligned_cache(train_vaes, split="val", load_pixels=True)
    ood_cache = load_aligned_cache(train_vaes, split="ood", load_pixels=True)
    n_train = tr_cache[train_vaes[0]].shape[0]

    backbone = SharedInvariantBackbone(
        base_dim=args.base_dim,
        mid_dim=args.mid_dim,
        invariant_ch=args.inv_ch,
        n_high=args.n_high,
        n_mid=args.n_mid,
        n_attn=args.n_attn,
        num_heads=8,
    ).to(device)

    # Pretraining uses Pure-IO lightweight plugins for the 4 known VAEs so 95% of capacity is forced into B=(B_enc, B_dec)!
    plugins = nn.ModuleDict()
    z_stds: Dict[str, torch.Tensor] = {}
    ch_weights: Dict[str, torch.Tensor] = {}
    for v in train_vaes:
        plug = VAEPlugin(VAE_SPECS[v], backbone, mode="pure_io", stem_dim=args.stem_dim).to(device)
        mu, sd = compute_channel_stats(tr_cache[v])
        plug.set_stats(mu.to(device), sd.to(device))
        plugins[v] = plug
        z_stds[v] = sd.to(device)
        ch_weights[v] = load_channel_weights(v, device)

    bb_params = sum(p.numel() for p in backbone.parameters()) / 1e6
    b_enc_p = sum(p.numel() for p in backbone.b_enc.parameters()) / 1e6
    b_dec_p = sum(p.numel() for p in backbone.b_dec.parameters()) / 1e6
    plug_info = {v: plugins[v].param_breakdown() for v in train_vaes}
    print(f"[Pretrain] Backbone={bb_params:.2f}M (B_enc={b_enc_p:.2f}M, B_dec={b_dec_p:.2f}M) | Plugins={plug_info}", flush=True)

    ema_backbone = copy.deepcopy(backbone).eval().requires_grad_(False)
    ema_plugins = copy.deepcopy(plugins).eval().requires_grad_(False)

    all_params = list(backbone.parameters()) + list(plugins.parameters())
    opt = torch.optim.AdamW(all_params, lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
    lat_loss_fn = FastLatentLoss(w_charb=1.0, w_fft=0.25, w_grad=0.15)

    keys_all = train_vaes + ["pixels"]
    t_start = time.time()
    step_times: List[float] = []
    best_val = 1e9

    for step in range(1, args.steps + 1):
        t0 = time.time()
        idx = torch.randint(0, n_train, (args.batch_size,))
        batch = sample_aligned_batch(tr_cache, keys_all, idx, device, random_crop=True)

        # Pick 2 distinct source VAEs + 2 distinct target VAEs per step for dense multi-domain routing
        src_a, src_b = random.sample(train_vaes, 2)
        tgt_1, tgt_2 = random.sample(train_vaes, 2)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            u_pix = backbone.encode_pixels_to_invariant(batch["pixels"])
            u_a = plugins[src_a].encode(backbone, batch[src_a])
            u_b = plugins[src_b].encode(backbone, batch[src_b])

            # 1. Cross-Domain Invariance Alignment + Anti-Collapse Variance Floor
            u_mean = ((u_a + u_b + u_pix) / 3.0).detach()
            l_inv_a, cos_a = invariant_align_loss(u_a, u_pix.detach())
            l_inv_b, cos_b = invariant_align_loss(u_b, u_pix.detach())
            l_inv_ab, cos_ab = invariant_align_loss(u_a, u_b.detach())
            l_inv_m, _ = invariant_align_loss(u_pix, u_mean)
            l_var_p, u_std_p = invariant_variance_reg(u_pix, target_std=0.75)
            l_var_a, u_std_a = invariant_variance_reg(u_a, target_std=0.75)
            loss_inv = 0.4 * (l_inv_a + l_inv_b) + 0.3 * l_inv_ab + 0.1 * l_inv_m + 0.5 * (l_var_p + l_var_a)

            # 2. Native CutMix/Alpha-Blend Invariant Composability + Noise-Robust Decoding
            mask = make_random_spatial_mask(u_a.shape[0], u_a.shape[2], u_a.shape[3], device).to(u_a.dtype)
            u_mix = mask * u_a + (1.0 - mask) * u_b
            noise_std = random.uniform(0.0, 0.08)
            u_noisy_pix = u_pix + torch.randn_like(u_pix) * noise_std

            # Route across 3 paths: (src_a -> tgt_1), (mix(src_a, src_b) -> tgt_2), (noisy pixel anchor -> tgt_1)
            z_hat_1 = plugins[tgt_1].decode(backbone, u_a)
            z_hat_2 = plugins[tgt_2].decode(backbone, u_mix)
            z_hat_p = plugins[tgt_1].decode(backbone, u_noisy_pix)

            # 3. Pixel anchor grounding (keeps U visually interpretable & supports instant preview)
            pix_hat = backbone.decode_invariant_to_pixels(u_mix)

        loss_rec_1 = lat_loss_fn(z_hat_1, batch[tgt_1], z_stds[tgt_1], ch_weights[tgt_1])
        loss_rec_2 = lat_loss_fn(z_hat_2, batch[tgt_2], z_stds[tgt_2], ch_weights[tgt_2])
        loss_rec_p = lat_loss_fn(z_hat_p, batch[tgt_1], z_stds[tgt_1], ch_weights[tgt_1])
        loss_pix = pixel_ground_loss(pix_hat, batch["pixels"])

        loss = (loss_rec_1 + loss_rec_2 + 0.6 * loss_rec_p) / 2.6 + args.w_inv * loss_inv + args.w_pix * loss_pix
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()

        decay = min(0.995, (1.0 + step) / (10.0 + step))
        update_ema(ema_backbone, backbone, decay=decay)
        update_ema(ema_plugins, plugins, decay=decay)

        sync_dev(device)
        step_times.append(time.time() - t0)

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            ms = np.mean(step_times[-50:]) * 1000.0
            eta_m = (args.steps - step) * (ms / 1000.0) / 60.0
            print(
                f"[Pretrain {step:5d}/{args.steps}] loss={loss.item():.4f} "
                f"rec=({loss_rec_1.item():.3f},{loss_rec_2.item():.3f}) "
                f"inv={loss_inv.item():.4f} cos_ab={cos_ab:.4f} cos_pix={0.5*(cos_a+cos_b):.4f} "
                f"u_std={u_std_a:.3f} pix={loss_pix.item():.4f} | {ms:.1f} ms/st | ETA {eta_m:.1f}m",
                flush=True,
            )

        if step % args.val_every == 0 or step == args.steps:
            ema_backbone.eval()
            ema_plugins.eval()
            with torch.no_grad():
                v_idx = torch.arange(0, min(16, va_cache[train_vaes[0]].shape[0]))
                vb = sample_aligned_batch(va_cache, keys_all, v_idx, device, random_crop=False)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                    us = {v: ema_plugins[v].encode(ema_backbone, vb[v]) for v in train_vaes}
                    u_px = ema_backbone.encode_pixels_to_invariant(vb["pixels"])
                # Measure cross-domain cosine & mean cross-VAE val loss
                cos_list, vloss_list = [], []
                for i_s, vs in enumerate(train_vaes):
                    for i_t, vt in enumerate(train_vaes):
                        if vs == vt:
                            continue
                        cos_list.append(float(F.cosine_similarity(us[vs].float(), us[vt].float(), dim=1).mean().item()))
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                            zh = ema_plugins[vt].decode(ema_backbone, us[vs])
                        vloss_list.append(float(lat_loss_fn(zh, vb[vt], z_stds[vt], ch_weights[vt]).item()))
                mean_cos = float(np.mean(cos_list))
                mean_pix_cos = float(np.mean([
                    F.cosine_similarity(us[v].float(), u_px.float(), dim=1).mean().item() for v in train_vaes
                ]))
                mean_vl = float(np.mean(vloss_list))
                mean_u_std = float(np.mean([
                    torch.sqrt(us[v].float().var(dim=(0, 2, 3), unbiased=False) + 1e-4).mean().item() for v in train_vaes
                ]))
                print(
                    f"  >> [Val@{step}] cross_lat_loss={mean_vl:.4f} | "
                    f"cross_vae_U_cos={mean_cos:.4f} | vae_vs_pix_U_cos={mean_pix_cos:.4f} | u_std={mean_u_std:.3f}",
                    flush=True,
                )
                if mean_vl < best_val:
                    best_val = mean_vl
                    ckpt = {
                        "config": {
                            "base_dim": args.base_dim,
                            "mid_dim": args.mid_dim,
                            "inv_ch": args.inv_ch,
                            "n_high": args.n_high,
                            "n_mid": args.n_mid,
                            "n_attn": args.n_attn,
                            "stem_dim": args.stem_dim,
                            "train_vaes": train_vaes,
                        },
                        "backbone": ema_backbone.state_dict(),
                        "plugins": {v: ema_plugins[v].state_dict() for v in train_vaes},
                        "step": step,
                        "val_loss": best_val,
                        "cross_u_cos": mean_cos,
                        "pix_u_cos": mean_pix_cos,
                    }
                    tmp = out_dir / "backbone_best.pt.partial"
                    torch.save(ckpt, tmp)
                    tmp.rename(out_dir / "backbone_best.pt")

    total_min = (time.time() - t_start) / 60.0
    print(f"[Pretrain] Finished in {total_min:.2f} min. Best val_loss={best_val:.4f}", flush=True)

    if not args.skip_eval:
        best = torch.load(out_dir / "backbone_best.pt", map_location="cpu", weights_only=False)
        ema_backbone.load_state_dict(best["backbone"])
        for v in train_vaes:
            ema_plugins[v].load_state_dict(best["plugins"][v])
        eval_pairs = [(s, t) for s in train_vaes for t in train_vaes if s != t]
        res = evaluate_cross_vae_1024(ema_backbone, dict(ema_plugins.items()), eval_pairs, ood_cache, device)
        res["__meta"] = {"train_vaes": train_vaes, "steps": args.steps, "total_min": round(total_min, 2), "best_val": best_val}
        with open(out_dir / "pretrain_eval_1024.json", "w") as f:
            json.dump(res, f, indent=2)
        print(f"[Pretrain] Saved 1024^2 eval to {out_dir / 'pretrain_eval_1024.json'}", flush=True)


# ==============================================================================
# STAGE 2: STRICT ZERO-PAIR UNSEEN-VAE ONBOARDING (PURE-IO vs SPLIT-LORA)
# ==============================================================================
def cmd_onboard(args: argparse.Namespace) -> None:
    seed_all(args.seed)
    device = get_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.backbone_ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    known_vaes: List[str] = cfg["train_vaes"]
    new_vae: str = args.new_vae
    assert new_vae not in known_vaes, f"{new_vae} was already in pretrained VAEs {known_vaes}!"

    backbone = SharedInvariantBackbone(
        base_dim=cfg["base_dim"],
        mid_dim=cfg["mid_dim"],
        invariant_ch=cfg["inv_ch"],
        n_high=cfg["n_high"],
        n_mid=cfg["n_mid"],
        n_attn=cfg["n_attn"],
        num_heads=8,
    ).to(device)
    backbone.load_state_dict(ckpt["backbone"])
    # STRICTLY FREEZE THE PRETRAINED BACKBONE!
    backbone.eval().requires_grad_(False)

    # Create lightweight plugin for the unseen VAE
    new_plugin = VAEPlugin(
        VAE_SPECS[new_vae],
        backbone,
        mode=args.mode,
        lora_rank=args.lora_rank,
        stem_dim=args.stem_dim,
    ).to(device)

    # Load ONLY the new VAE's own latents + raw images (ZERO access to known VAEs during onboarding!)
    tr_cache = load_aligned_cache([new_vae], split="train", load_pixels=True)
    va_cache = load_aligned_cache([new_vae], split="val", load_pixels=True)
    n_avail = tr_cache[new_vae].shape[0]
    n_use = min(args.n_samples, n_avail)
    # Deterministic subset of training images for few-shot curve reproducibility
    g = torch.Generator().manual_seed(args.seed)
    subset_idx = torch.randperm(n_avail, generator=g)[:n_use]

    mu, sd = compute_channel_stats(tr_cache[new_vae][subset_idx])
    new_plugin.set_stats(mu.to(device), sd.to(device))
    z_std_new = sd.to(device)
    ch_w_new = load_channel_weights(new_vae, device)
    pbreak = new_plugin.param_breakdown()

    print(
        f"[Onboard] UNSEEN={new_vae} | mode={args.mode} (r={args.lora_rank}) | "
        f"n_samples={n_use}/{n_avail} | steps={args.steps} | params={pbreak}",
        flush=True,
    )

    ema_plugin = copy.deepcopy(new_plugin).eval().requires_grad_(False)
    opt = torch.optim.AdamW(new_plugin.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
    lat_loss_fn = FastLatentLoss(w_charb=1.0, w_fft=0.25, w_grad=0.15)

    t_start = time.time()
    best_val = 1e9
    step_times: List[float] = []

    for step in range(1, args.steps + 1):
        t0 = time.time()
        sel = subset_idx[torch.randint(0, n_use, (args.batch_size,))]
        batch = sample_aligned_batch(tr_cache, [new_vae, "pixels"], sel, device, random_crop=True)
        z_new = batch[new_vae]
        pix = batch["pixels"]

        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                u_star = backbone.encode_pixels_to_invariant(pix)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            # 1. Inbound (Interface + optional enc_lora): z_new -> u_star
            u_hat = new_plugin.encode(backbone, z_new)
            l_in_align, cos_u = invariant_align_loss(u_hat, u_star)
            # Fast frozen pixel-preview grounding keeps fine spatial geometry sharp
            pix_from_in = backbone.decode_invariant_to_pixels(u_hat)
            l_in_pix = pixel_ground_loss(pix_from_in, pix)

            # 2. Outbound (Endpoint + optional dec_lora): perturbed u* & self-cycle u_hat -> z_new
            sigma = random.uniform(0.0, 0.12)
            if random.random() < 0.5:
                u_for_dec = u_star + torch.randn_like(u_star) * sigma
            else:
                alpha = random.uniform(0.3, 0.8)
                u_for_dec = alpha * u_star + (1.0 - alpha) * u_hat.detach() + torch.randn_like(u_star) * (0.5 * sigma)
            z_rec = new_plugin.decode(backbone, u_for_dec)
            # Also direct self-cycle through inbound->outbound without detach on minor weight
            z_cyc = new_plugin.decode(backbone, u_hat)

        l_out = lat_loss_fn(z_rec, z_new, z_std_new, ch_w_new)
        l_cyc = lat_loss_fn(z_cyc, z_new, z_std_new, ch_w_new)
        loss = l_in_align + 0.35 * l_in_pix + l_out + 0.25 * l_cyc
        loss.backward()
        torch.nn.utils.clip_grad_norm_(new_plugin.parameters(), 1.0)
        opt.step()
        sched.step()

        decay = min(0.99, (1.0 + step) / (10.0 + step))
        update_ema(ema_plugin, new_plugin, decay=decay)
        sync_dev(device)
        step_times.append(time.time() - t0)

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            ms = np.mean(step_times[-50:]) * 1000.0
            eta_m = (args.steps - step) * (ms / 1000.0) / 60.0
            print(
                f"[Onboard {new_vae} {args.mode} N={n_use} | {step:4d}/{args.steps}] "
                f"loss={loss.item():.4f} in_u={l_in_align.item():.4f} cos={cos_u:.4f} "
                f"out={l_out.item():.4f} cyc={l_cyc.item():.4f} | {ms:.1f} ms/st | ETA {eta_m:.1f}m",
                flush=True,
            )

        if step % args.val_every == 0 or step == args.steps:
            ema_plugin.eval()
            with torch.no_grad():
                v_idx = torch.arange(0, min(16, va_cache[new_vae].shape[0]))
                vb = sample_aligned_batch(va_cache, [new_vae, "pixels"], v_idx, device, random_crop=False)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                    u_st = backbone.encode_pixels_to_invariant(vb["pixels"])
                    u_h = ema_plugin.encode(backbone, vb[new_vae])
                    z_r = ema_plugin.decode(backbone, u_st)
                vl_in, vcos = invariant_align_loss(u_h, u_st)
                vl_out = lat_loss_fn(z_r, vb[new_vae], z_std_new, ch_w_new)
                vl = float(vl_in.item() + vl_out.item())
                print(f"  >> [Val@{step}] total={vl:.4f} (in_u={vl_in.item():.4f}, cos={vcos:.4f}, out={vl_out.item():.4f})", flush=True)
                if vl < best_val:
                    best_val = vl
                    tmp = out_dir / f"plugin_{new_vae}.pt.partial"
                    torch.save(
                        {
                            "new_vae": new_vae,
                            "mode": args.mode,
                            "lora_rank": args.lora_rank,
                            "stem_dim": args.stem_dim,
                            "n_samples": n_use,
                            "state_dict": ema_plugin.state_dict(),
                            "param_breakdown": pbreak,
                            "val_loss": best_val,
                            "val_cos": vcos,
                        },
                        tmp,
                    )
                    tmp.rename(out_dir / f"plugin_{new_vae}.pt")

    train_min = (time.time() - t_start) / 60.0
    print(f"[Onboard] Finished in {train_min:.2f} min! Best val={best_val:.4f}", flush=True)
    del opt, sched, new_plugin
    gc.collect()
    if device.type == "npu":
        torch.npu.empty_cache()

    # Load all known plugins + best newly onboarded plugin -> ZERO-SHOT 8-way 1024^2 eval!
    best_p = torch.load(out_dir / f"plugin_{new_vae}.pt", map_location="cpu", weights_only=False)
    ema_plugin.load_state_dict(best_p["state_dict"])

    all_plugins: Dict[str, VAEPlugin] = {new_vae: ema_plugin}
    for v in known_vaes:
        pl = VAEPlugin(VAE_SPECS[v], backbone, mode="pure_io", stem_dim=cfg["stem_dim"]).to(device)
        pl.load_state_dict(ckpt["plugins"][v])
        pl.eval()
        all_plugins[v] = pl

    all_vaes = known_vaes + [new_vae]
    ood_cache = load_aligned_cache(all_vaes, split="ood", load_pixels=True)
    # All 8 strictly zero-shot directions involving the unseen VAE!
    unseen_pairs = [(new_vae, k) for k in known_vaes] + [(k, new_vae) for k in known_vaes]
    res = evaluate_cross_vae_1024(backbone, all_plugins, unseen_pairs, ood_cache, device)

    out_psnrs = [res[f"{new_vae}->{k}"]["psnr_gt"] for k in known_vaes]
    in_psnrs = [res[f"{k}->{new_vae}"]["psnr_gt"] for k in known_vaes]
    out_lps = [res[f"{new_vae}->{k}"]["lpips_gt"] for k in known_vaes]
    in_lps = [res[f"{k}->{new_vae}"]["lpips_gt"] for k in known_vaes]
    summary = {
        "new_vae": new_vae,
        "mode": args.mode,
        "lora_rank": args.lora_rank,
        "n_samples": n_use,
        "steps": args.steps,
        "train_min": round(train_min, 2),
        "param_breakdown": pbreak,
        "mean_outbound_psnr_gt": round(float(np.mean(out_psnrs)), 3),
        "mean_outbound_lpips_gt": round(float(np.mean(out_lps)), 4),
        "mean_inbound_psnr_gt": round(float(np.mean(in_psnrs)), 3),
        "mean_inbound_lpips_gt": round(float(np.mean(in_lps)), 4),
        "mean_8way_psnr_gt": round(float(np.mean(out_psnrs + in_psnrs)), 3),
        "mean_8way_lpips_gt": round(float(np.mean(out_lps + in_lps)), 4),
    }
    res["__summary"] = summary
    print(f"[Onboard SUMMARY] {json.dumps(summary)}", flush=True)
    with open(out_dir / f"onboard_{new_vae}_{args.mode}_N{n_use}_eval1024.json", "w") as f:
        json.dump(res, f, indent=2)


# ==============================================================================
# STAGE 3: FAIR FROM-SCRATCH PAIRWISE BASELINE (SAME N SAMPLES & SAME ARCH FAMILY)
# ==============================================================================
def cmd_baseline_pairwise(args: argparse.Namespace) -> None:
    seed_all(args.seed)
    device = get_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src, tgt = args.src, args.tgt
    tr_cache = load_aligned_cache([src, tgt], split="train", load_pixels=False)
    va_cache = load_aligned_cache([src, tgt], split="val", load_pixels=False)
    ood_cache = load_aligned_cache([src, tgt], split="ood", load_pixels=True)

    n_avail = tr_cache[src].shape[0]
    n_use = min(args.n_samples, n_avail)
    g = torch.Generator().manual_seed(args.seed)
    subset_idx = torch.randperm(n_avail, generator=g)[:n_use]

    model = PairwiseFromScratchNet(
        VAE_SPECS[src], VAE_SPECS[tgt],
        base_dim=args.base_dim, mid_dim=args.mid_dim,
        n_high=2, n_mid=3, n_attn=2, num_heads=4 if args.base_dim <= 160 else 8,
        stem_dim=args.stem_dim,
    ).to(device)
    mu_s, sd_s = compute_channel_stats(tr_cache[src][subset_idx])
    mu_t, sd_t = compute_channel_stats(tr_cache[tgt][subset_idx])
    model.set_stats(mu_s.to(device), sd_s.to(device), mu_t.to(device), sd_t.to(device))
    z_std_t = sd_t.to(device)
    ch_w_t = load_channel_weights(tgt, device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    print(f"[Pairwise Baseline] {src}->{tgt} | params={n_params:.2f}M | N={n_use} | steps={args.steps}", flush=True)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
    lat_loss_fn = FastLatentLoss(w_charb=1.0, w_fft=0.25, w_grad=0.15)

    t0 = time.time()
    best_val = 1e9
    for step in range(1, args.steps + 1):
        sel = subset_idx[torch.randint(0, n_use, (args.batch_size,))]
        batch = sample_aligned_batch(tr_cache, [src, tgt], sel, device, random_crop=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            zh = model(batch[src])
        loss = lat_loss_fn(zh, batch[tgt], z_std_t, ch_w_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        update_ema(ema, model, decay=min(0.99, (1.0 + step) / (10.0 + step)))

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(f"[Pairwise {src}->{tgt} N={n_use} | {step:4d}/{args.steps}] loss={loss.item():.4f}", flush=True)
        if step % args.val_every == 0 or step == args.steps:
            ema.eval()
            with torch.no_grad():
                v_idx = torch.arange(0, min(16, va_cache[src].shape[0]))
                vb = sample_aligned_batch(va_cache, [src, tgt], v_idx, device, random_crop=False)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                    zh = ema(vb[src])
                vl = float(lat_loss_fn(zh, vb[tgt], z_std_t, ch_w_t).item())
                if vl < best_val:
                    best_val = vl
                    torch.save(ema.state_dict(), out_dir / f"pw_{src}_to_{tgt}_N{n_use}.pt")

    train_min = (time.time() - t0) / 60.0
    ema.load_state_dict(torch.load(out_dir / f"pw_{src}_to_{tgt}_N{n_use}.pt", map_location=device, weights_only=True))
    ema.eval()

    dec = load_vae_decoder_for_eval(tgt, device=device, dtype=torch.bfloat16)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    gt_imgs = ood_cache["pixels"].float()
    orc_imgs = _get_or_decode_oracle(dec, tgt, ood_cache)

    preds = []
    with torch.no_grad():
        for i in range(0, ood_cache[src].shape[0], 2):
            zb = ood_cache[src][i : i + 2].float().to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                preds.append(ema(zb).float().cpu())
    z_hat = torch.cat(preds, dim=0)
    pred_imgs = decode_latents_batched(dec, z_hat, batch_size=1)
    m_gt = compute_image_metrics(pred_imgs, gt_imgs, lpips_fn, device, batch_size=2)
    m_orc = compute_image_metrics(pred_imgs, orc_imgs, lpips_fn, device, batch_size=2)
    res = {
        "src": src, "tgt": tgt, "n_samples": n_use, "params_m": round(n_params, 2),
        "train_min": round(train_min, 2), "best_val": round(best_val, 4),
        "psnr_gt": m_gt["psnr"], "ssim_gt": m_gt["ssim"], "lpips_gt": m_gt["lpips"],
        "psnr_orc": m_orc["psnr"], "ssim_orc": m_orc["ssim"], "lpips_orc": m_orc["lpips"],
    }
    print(f"[Pairwise RESULT] {json.dumps(res)}", flush=True)
    with open(out_dir / f"pw_{src}_to_{tgt}_N{n_use}_eval1024.json", "w") as f:
        json.dump(res, f, indent=2)


# ==============================================================================
# STAGE 4: MATCHED-BUDGET ZERO-PARAM DCT48 PIVOT ABLATION
# ==============================================================================
def cmd_baseline_dct48(args: argparse.Namespace) -> None:
    seed_all(args.seed)
    device = get_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vaes = [v.strip() for v in args.vaes.split(",") if v.strip()]
    tr_cache = load_aligned_cache(vaes, split="train", load_pixels=False, load_dct48=True)
    va_cache = load_aligned_cache(vaes, split="val", load_pixels=False, load_dct48=True)
    ood_cache = load_aligned_cache(vaes, split="ood", load_pixels=True, load_dct48=True)

    mu_d, sd_d = compute_channel_stats(tr_cache["dct48"])
    mu_d, sd_d = mu_d.to(device), sd_d.to(device)
    lat_loss_fn = FastLatentLoss(w_charb=1.0, w_fft=0.25, w_grad=0.15)
    n_avail = tr_cache["dct48"].shape[0]
    n_use = min(args.n_samples, n_avail)
    g = torch.Generator().manual_seed(args.seed)
    subset_idx = torch.randperm(n_avail, generator=g)[:n_use]

    encs: Dict[str, DCT48LightAdapter] = {}
    decs: Dict[str, DCT48LightAdapter] = {}

    for v in vaes:
        mu_v, sd_v = compute_channel_stats(tr_cache[v][subset_idx])
        mu_v, sd_v = mu_v.to(device), sd_v.to(device)
        ch_w_v = load_channel_weights(v, device)

        for is_enc in (True, False):
            adp = DCT48LightAdapter(VAE_SPECS[v], is_encoder=is_enc, dim=args.dim, n_blocks=3).to(device)
            if is_enc:
                adp.inp.set_stats(mu_v, sd_v)
                adp.out.set_stats(mu_d, sd_d)
            else:
                adp.inp.set_stats(mu_d, sd_d)
                adp.out.set_stats(mu_v, sd_v)
            p_m = sum(p.numel() for p in adp.parameters()) / 1e6
            opt = torch.optim.AdamW(adp.parameters(), lr=args.lr, weight_decay=1e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
            ema = copy.deepcopy(adp).eval().requires_grad_(False)
            for step in range(1, args.steps + 1):
                sel = subset_idx[torch.randint(0, n_use, (args.batch_size,))]
                batch = sample_aligned_batch(tr_cache, [v, "dct48"], sel, device, random_crop=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                    if is_enc:
                        pred = adp(batch[v])
                        loss = lat_loss_fn(pred, batch["dct48"], sd_d, None)
                    else:
                        u_in = batch["dct48"] + torch.randn_like(batch["dct48"]) * random.uniform(0.0, 0.06)
                        pred = adp(u_in)
                        loss = lat_loss_fn(pred, batch[v], sd_v, ch_w_v)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adp.parameters(), 1.0)
                opt.step()
                sched.step()
                update_ema(ema, adp, decay=min(0.99, (1.0 + step) / (10.0 + step)))
            tag = "enc" if is_enc else "dec"
            print(f"[DCT48 {v} {tag}] params={p_m:.2f}M N={n_use} final_loss={loss.item():.4f}", flush=True)
            if is_enc:
                encs[v] = ema
            else:
                decs[v] = ema

    # Evaluate all focus VAEs <-> others zero-shot through DCT48
    focus_list = [f.strip() for f in args.focus_vae.split(",") if f.strip()]
    pairs_set = set()
    for focus in focus_list:
        for o in vaes:
            if o != focus:
                pairs_set.add((focus, o))
                pairs_set.add((o, focus))
    pairs = sorted(pairs_set)
    gt_imgs = ood_cache["pixels"].float()
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)

    by_tgt: Dict[str, List[str]] = {}
    for s, t in pairs:
        by_tgt.setdefault(t, []).append(s)

    results = {}
    for tgt, srcs in by_tgt.items():
        if device.type == "npu":
            torch.npu.empty_cache()
        dec = load_vae_decoder_for_eval(tgt, device=device, dtype=torch.bfloat16)
        orc_imgs = _get_or_decode_oracle(dec, tgt, ood_cache)
        for src in srcs:
            preds = []
            with torch.no_grad():
                for i in range(0, ood_cache[src].shape[0], 2):
                    zb = ood_cache[src][i : i + 2].float().to(device)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                        u = encs[src](zb)
                        zh = decs[tgt](u)
                    preds.append(zh.float().cpu())
            pred_imgs = decode_latents_batched(dec, torch.cat(preds, dim=0), batch_size=1)
            m_gt = compute_image_metrics(pred_imgs, gt_imgs, lpips_fn, device, batch_size=2)
            m_orc = compute_image_metrics(pred_imgs, orc_imgs, lpips_fn, device, batch_size=2)
            results[f"{src}->{tgt}"] = {
                "psnr_gt": m_gt["psnr"], "ssim_gt": m_gt["ssim"], "lpips_gt": m_gt["lpips"],
                "psnr_orc": m_orc["psnr"], "lpips_orc": m_orc["lpips"],
            }
            print(f"  [DCT48 1024^2] {src:6s}->{tgt:6s} | GT: {m_gt['psnr']:.2f} dB / LP {m_gt['lpips']:.4f}", flush=True)
        del dec
        gc.collect()
    for focus in focus_list:
        others = [v for v in vaes if v != focus]
        out_p = [results[f"{focus}->{o}"]["psnr_gt"] for o in others]
        in_p = [results[f"{o}->{focus}"]["psnr_gt"] for o in others]
        out_l = [results[f"{focus}->{o}"]["lpips_gt"] for o in others]
        in_l = [results[f"{o}->{focus}"]["lpips_gt"] for o in others]
        results[f"__summary_{focus}"] = {
            "mean_outbound_psnr_gt": round(float(np.mean(out_p)), 3),
            "mean_inbound_psnr_gt": round(float(np.mean(in_p)), 3),
            "mean_8way_psnr_gt": round(float(np.mean(out_p + in_p)), 3),
            "mean_8way_lpips_gt": round(float(np.mean(out_l + in_l)), 4),
        }
        print(f"[DCT48 SUMMARY {focus}] {json.dumps(results[f'__summary_{focus}'])}", flush=True)
    tag = "_".join(focus_list)
    with open(out_dir / f"dct48_{tag}_N{n_use}_eval1024.json", "w") as f:
        json.dump(results, f, indent=2)


# ==============================================================================
# STAGE 5: KILLER APPLICATION VERIFICATION (COMPOSITING + UNSEEN SDXL SDEDIT)
# ==============================================================================
def cmd_eval_apps(args: argparse.Namespace) -> None:
    from PIL import Image
    device = get_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.backbone_ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    known_vaes: List[str] = cfg["train_vaes"]
    p_ckpt = torch.load(args.new_plugin_ckpt, map_location="cpu", weights_only=False)
    new_vae = p_ckpt["new_vae"]

    backbone = SharedInvariantBackbone(
        base_dim=cfg["base_dim"], mid_dim=cfg["mid_dim"], invariant_ch=cfg["inv_ch"],
        n_high=cfg["n_high"], n_mid=cfg["n_mid"], n_attn=cfg["n_attn"], num_heads=8,
    ).to(device)
    backbone.load_state_dict(ckpt["backbone"])
    backbone.eval().requires_grad_(False)

    plugins: Dict[str, VAEPlugin] = {}
    for v in known_vaes:
        pl = VAEPlugin(VAE_SPECS[v], backbone, mode="pure_io", stem_dim=cfg["stem_dim"]).to(device)
        pl.load_state_dict(ckpt["plugins"][v])
        pl.eval()
        plugins[v] = pl
    new_pl = VAEPlugin(
        VAE_SPECS[new_vae], backbone, mode=p_ckpt["mode"],
        lora_rank=p_ckpt["lora_rank"], stem_dim=p_ckpt["stem_dim"],
    ).to(device)
    new_pl.load_state_dict(p_ckpt["state_dict"])
    new_pl.eval()
    plugins[new_vae] = new_pl

    all_vaes = known_vaes + [new_vae]
    ood_cache = load_aligned_cache(all_vaes, split="ood", load_pixels=True)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)

    # ------------------------------------------------------------------
    # APP 1: Zero-Decode Cross-Model Native Latent Compositing in U
    # Combine Image i encoded by src_a (e.g. Unseen FLUX.1) and Image j encoded by src_b (e.g. SDXL / Wan2.2)
    # directly inside canonical invariant space U, then render to target VAE (e.g. FLUX.1 or SDXL)!
    # Compare against Pixel-Space Compositing GT (M * x_i + (1-M) * x_j).
    # ------------------------------------------------------------------
    src_a, src_b, tgt = args.comp_src_a, args.comp_src_b, args.comp_tgt
    print(f"[App 1: In-Latent Compositing] {src_a} (unseen/srcA) + {src_b} (srcB) -> U-mix -> {tgt}", flush=True)
    dec_tgt = load_vae_decoder_for_eval(tgt, device=device, dtype=torch.bfloat16)

    # Feathered horizontal split mask & central box mask at 1024^2 and canonical 128^2
    h_u, w_u = 128, 128
    gx_u = torch.linspace(0.0, 1.0, w_u).view(1, 1, 1, w_u)
    mask_split_u = torch.sigmoid((gx_u - 0.5) * 24.0).expand(1, 1, h_u, w_u)
    mask_split_px = F.interpolate(mask_split_u, size=(1024, 1024), mode="bilinear", align_corners=False)

    # Central box mask
    mask_box_u = torch.zeros(1, 1, h_u, w_u)
    mask_box_u[:, :, 32:96, 32:96] = 1.0
    mask_box_u = F.avg_pool2d(F.pad(mask_box_u, (4, 4, 4, 4), mode="reflect"), kernel_size=9, stride=1)
    mask_box_px = F.interpolate(mask_box_u, size=(1024, 1024), mode="bilinear", align_corners=False)

    comp_metrics = {}
    for m_name, m_u, m_px in [("split", mask_split_u, mask_split_px), ("box", mask_box_u, mask_box_px)]:
        preds_u, refs_px, seam_diffs_u, seam_diffs_px = [], [], [], []
        n_pairs = 8
        for k in range(n_pairs):
            ia, ib = k, (k + 7) % 24
            za = ood_cache[src_a][ia : ia + 1].float().to(device)
            zb = ood_cache[src_b][ib : ib + 1].float().to(device)
            xa = ood_cache["pixels"][ia : ia + 1].float()
            xb = ood_cache["pixels"][ib : ib + 1].float()
            x_comp_gt = (m_px * xa + (1.0 - m_px) * xb).clamp(-1.0, 1.0)
            with torch.no_grad():
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                    ua = plugins[src_a].encode(backbone, za)
                    ub = plugins[src_b].encode(backbone, zb)
                    mu_dev = m_u.to(device, dtype=ua.dtype)
                    u_mix = mu_dev * ua + (1.0 - mu_dev) * ub
                    z_out = plugins[tgt].decode(backbone, u_mix)
                x_out = decode_latents_batched(dec_tgt, z_out.float().cpu(), batch_size=1)
            preds_u.append(x_out)
            refs_px.append(x_comp_gt)
            # Save first 2 visual triptychs (srcA | srcB | U-composite | Pixel-GT)
            if k < 2:
                strip = torch.cat([xa[0], xb[0], x_out[0], x_comp_gt[0]], dim=2)
                img_u8 = ((strip.clamp(-1, 1) * 0.5 + 0.5) * 255.0).byte().permute(1, 2, 0).numpy()
                Image.fromarray(img_u8).save(out_dir / f"app1_comp_{m_name}_{src_a}_{src_b}_to_{tgt}_{k}.png")
        p_all = torch.cat(preds_u, dim=0)
        r_all = torch.cat(refs_px, dim=0)
        comp_metrics[m_name] = compute_image_metrics(p_all, r_all, lpips_fn, device)
        print(f"  [App 1 {m_name:5s}] vs Pixel-Composite GT: {comp_metrics[m_name]}", flush=True)

    del dec_tgt
    gc.collect()

    # ------------------------------------------------------------------
    # APP 2: Zero-Decode Unseen FLUX.1 -> Frozen SDXL Base SDEdit (Text-Guided Editing)
    # Only runs if SDXL base exists and both flux1/sdxl plugins are available.
    # ------------------------------------------------------------------
    sdedit_res = {}
    sdxl_dir = CL_ROOT / "models_sdxl_base"
    if args.run_sdedit and sdxl_dir.exists() and "sdxl" in plugins and new_vae in plugins:
        print(f"[App 2: Zero-Decode SDEdit] Unseen {new_vae} -> Frozen SDXL Base UNet (6 scenes)", flush=True)
        from diffusers import StableDiffusionXLImg2ImgPipeline

        pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
            str(sdxl_dir), torch_dtype=torch.bfloat16, local_files_only=True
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

        edit_psnrs, edit_lps, t_ours_list, t_rt_list = [], [], [], []
        for idx_s, prompt in enumerate(prompts):
            z_src = ood_cache[new_vae][idx_s : idx_s + 1].float().to(device)
            # 1. Ours zero-decode bridge: z_new -> U -> z_sdxl_raw
            sync_dev(device)
            t0 = time.time()
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                u = plugins[new_vae].encode(backbone, z_src)
                z_sdxl_ours = plugins["sdxl"].decode(backbone, u)
            sync_dev(device)
            t_ours_list.append((time.time() - t0) * 1000.0)

            # 2. Pixel Round-Trip bridge: D_new(z_new) -> E_sdxl(x)
            sync_dev(device)
            t0 = time.time()
            with torch.no_grad():
                x_rt = src_dec.decode_raw(z_src.unsqueeze(2))[:, :, 0]
                z_sdxl_rt = pipe.vae.encode(x_rt.to(device, dtype=torch.bfloat16)).latent_dist.mode()
            sync_dev(device)
            t_rt_list.append((time.time() - t0) * 1000.0)

            # Run identical frozen SDXL SDEdit (strength=0.45, 25 steps, fixed seed) from both latents!
            def _run_sdedit(z_raw: torch.Tensor) -> torch.Tensor:
                pipe.scheduler.set_timesteps(25, device=device)
                init_ts_idx = int(25 * (1.0 - 0.45))
                timesteps = pipe.scheduler.timesteps[init_ts_idx:]
                gen = torch.Generator(device=device).manual_seed(1234 + idx_s)
                noise = torch.randn(z_raw.shape, generator=gen, device=device, dtype=torch.bfloat16)
                lat = pipe.scheduler.add_noise(z_raw.to(torch.bfloat16) * sf, noise, timesteps[:1])
                (pe, npe, ppe, nppe) = pipe.encode_prompt(
                    prompt=prompt, device=device, num_images_per_prompt=1, do_classifier_free_guidance=True,
                    negative_prompt="blurry, distorted, low quality",
                )
                add_time_ids = pipe._get_add_time_ids(
                    (1024, 1024), (0, 0), (1024, 1024), dtype=torch.bfloat16,
                    text_encoder_projection_dim=pipe.text_encoder_2.config.projection_dim,
                ).to(device)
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
            m = compute_image_metrics(img_ours, img_rt, lpips_fn, device)
            edit_psnrs.append(m["psnr"])
            edit_lps.append(m["lpips"])
            if idx_s < 2:
                x_orig = ood_cache["pixels"][idx_s].float()
                strip = torch.cat([x_orig, img_ours[0], img_rt[0]], dim=2)
                img_u8 = ((strip.clamp(-1, 1) * 0.5 + 0.5) * 255.0).byte().permute(1, 2, 0).numpy()
                Image.fromarray(img_u8).save(out_dir / f"app2_sdedit_{new_vae}_to_sdxl_{idx_s}.png")
            print(f"  [SDEdit scene {idx_s}] Ours vs PixelRT: PSNR={m['psnr']:.2f} dB / LPIPS={m['lpips']:.4f}", flush=True)

        sdedit_res = {
            "mean_psnr_vs_rt": round(float(np.mean(edit_psnrs)), 3),
            "mean_lpips_vs_rt": round(float(np.mean(edit_lps)), 4),
            "ours_bridge_ms": round(float(np.mean(t_ours_list[1:])), 2),
            "rt_bridge_ms": round(float(np.mean(t_rt_list[1:])), 2),
            "bridge_speedup": round(float(np.mean(t_rt_list[1:]) / max(np.mean(t_ours_list[1:]), 1e-3)), 2),
        }
        print(f"[App 2 SDEdit SUMMARY] {json.dumps(sdedit_res)}", flush=True)

    with open(out_dir / "apps_eval_summary.json", "w") as f:
        json.dump({"app1_compositing": comp_metrics, "app2_sdedit": sdedit_res}, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("pretrain")
    p1.add_argument("--train-vaes", type=str, required=True)
    p1.add_argument("--out-dir", type=str, required=True)
    p1.add_argument("--steps", type=int, default=4000)
    p1.add_argument("--batch-size", type=int, default=8)
    p1.add_argument("--lr", type=float, default=3e-4)
    p1.add_argument("--base-dim", type=int, default=256)
    p1.add_argument("--mid-dim", type=int, default=384)
    p1.add_argument("--inv-ch", type=int, default=32)
    p1.add_argument("--stem-dim", type=int, default=128)
    p1.add_argument("--n-high", type=int, default=2)
    p1.add_argument("--n-mid", type=int, default=3)
    p1.add_argument("--n-attn", type=int, default=2)
    p1.add_argument("--w-inv", type=float, default=0.35)
    p1.add_argument("--w-pix", type=float, default=0.25)
    p1.add_argument("--log-every", type=int, default=100)
    p1.add_argument("--val-every", type=int, default=500)
    p1.add_argument("--seed", type=int, default=42)
    p1.add_argument("--skip-eval", action="store_true")

    p2 = sub.add_parser("onboard")
    p2.add_argument("--backbone-ckpt", type=str, required=True)
    p2.add_argument("--new-vae", type=str, required=True)
    p2.add_argument("--mode", type=str, choices=["pure_io", "split_lora"], required=True)
    p2.add_argument("--lora-rank", type=int, default=16)
    p2.add_argument("--stem-dim", type=int, default=128)
    p2.add_argument("--n-samples", type=int, default=2048)
    p2.add_argument("--steps", type=int, default=2000)
    p2.add_argument("--batch-size", type=int, default=8)
    p2.add_argument("--lr", type=float, default=4e-4)
    p2.add_argument("--weight-decay", type=float, default=5e-3)
    p2.add_argument("--log-every", type=int, default=100)
    p2.add_argument("--val-every", type=int, default=250)
    p2.add_argument("--out-dir", type=str, required=True)
    p2.add_argument("--seed", type=int, default=42)

    p3 = sub.add_parser("baseline_pairwise")
    p3.add_argument("--src", type=str, required=True)
    p3.add_argument("--tgt", type=str, required=True)
    p3.add_argument("--n-samples", type=int, default=200)
    p3.add_argument("--steps", type=int, default=2000)
    p3.add_argument("--batch-size", type=int, default=8)
    p3.add_argument("--base-dim", type=int, default=128)
    p3.add_argument("--mid-dim", type=int, default=192)
    p3.add_argument("--stem-dim", type=int, default=96)
    p3.add_argument("--lr", type=float, default=4e-4)
    p3.add_argument("--weight-decay", type=float, default=5e-3)
    p3.add_argument("--log-every", type=int, default=200)
    p3.add_argument("--val-every", type=int, default=250)
    p3.add_argument("--out-dir", type=str, required=True)
    p3.add_argument("--seed", type=int, default=42)

    p4 = sub.add_parser("baseline_dct48")
    p4.add_argument("--vaes", type=str, required=True)
    p4.add_argument("--focus-vae", type=str, required=True)
    p4.add_argument("--n-samples", type=int, default=2048)
    p4.add_argument("--steps", type=int, default=2000)
    p4.add_argument("--batch-size", type=int, default=8)
    p4.add_argument("--dim", type=int, default=160)
    p4.add_argument("--lr", type=float, default=4e-4)
    p4.add_argument("--out-dir", type=str, required=True)
    p4.add_argument("--seed", type=int, default=42)

    p5 = sub.add_parser("eval_apps")
    p5.add_argument("--backbone-ckpt", type=str, required=True)
    p5.add_argument("--new-plugin-ckpt", type=str, required=True)
    p5.add_argument("--comp-src-a", type=str, default="flux1")
    p5.add_argument("--comp-src-b", type=str, default="sdxl")
    p5.add_argument("--comp-tgt", type=str, default="flux1")
    p5.add_argument("--run-sdedit", action="store_true")
    p5.add_argument("--out-dir", type=str, required=True)

    args = ap.parse_args()
    if args.cmd == "pretrain":
        cmd_pretrain(args)
    elif args.cmd == "onboard":
        cmd_onboard(args)
    elif args.cmd == "baseline_pairwise":
        cmd_baseline_pairwise(args)
    elif args.cmd == "baseline_dct48":
        cmd_baseline_dct48(args)
    elif args.cmd == "eval_apps":
        cmd_eval_apps(args)


if __name__ == "__main__":
    main()
