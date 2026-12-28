#!/usr/bin/env python3
"""
Phase-1 v2: Asymmetric High-Band Invariant Backbone (Breaking Lowest-Common-Denominator Collapse!).

Key differences from v1 (strictly isolated in its own module/script so v1 runs are untouched):
  1. Lossless 8x PixelUnshuffle pixel anchor -> full-band teacher U* (40+ dB ceiling!).
  2. Amplitude-preserving bounded canonical space U (C_u=64, 6*tanh(u/6), NO token-norm amplitude squashing).
  3. STRICTLY ASYMMETRIC INVARIANCE ALIGNMENT:
       - U_pix is shaped ONLY by full-band pixel + high-fidelity multi-VAE target reconstruction.
       - Never pulled down toward lower-bandwidth VAEs (e.g. DC-AE 32x / SD 2.1).
       - Every source VAE aligns ONE-WAY to sg(U_pix) with BOTH spatial L1 AND high-frequency 2D-FFT loss!
  4. Native CutMix/Alpha compositing mixes (u_a, u_b) and (u_a, u_pix) to preserve seamless editability.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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
    invariant_variance_reg,
    load_aligned_cache,
    load_channel_weights,
    load_vae_decoder_for_eval,
    pixel_ground_loss,
)
from unilatent.model_v2 import SharedInvariantBackboneV2, VAEPluginV2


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


def sample_aligned_batch(cache, keys, idx, device, random_crop=True):
    if random_crop:
        c32 = random.choice([12, 14, 16])
        y32 = random.randint(0, 16 - c32)
        x32 = random.randint(0, 16 - c32)
    else:
        c32, y32, x32 = 16, 0, 0
    batch = {}
    for k in keys:
        t = cache[k][idx]
        mul = 32 if k == "pixels" else (32 // VAE_SPECS[k].stride)
        y0, x0, sz = y32 * mul, x32 * mul, c32 * mul
        batch[k] = t[:, :, y0 : y0 + sz, x0 : x0 + sz].to(device, dtype=torch.float32, non_blocking=True)
    return batch


def make_random_spatial_mask(b: int, h: int, w: int, device: torch.device) -> torch.Tensor:
    r = random.random()
    if r < 0.4:
        alpha = torch.empty(b, 1, 1, 1, device=device).uniform_(0.2, 0.8)
        return alpha.expand(b, 1, h, w)
    elif r < 0.75:
        mask = torch.zeros(b, 1, h, w, device=device)
        for i in range(b):
            rh = random.randint(h // 4, (3 * h) // 4)
            rw = random.randint(w // 4, (3 * w) // 4)
            y0 = random.randint(0, h - rh)
            x0 = random.randint(0, w - rw)
            mask[i, 0, y0 : y0 + rh, x0 : x0 + rw] = 1.0
        return F.avg_pool2d(F.pad(mask, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
    else:
        grid = torch.linspace(0.0, 1.0, w, device=device).view(1, 1, 1, w)
        return torch.sigmoid((grid - random.uniform(0.3, 0.7)) * 18.0).expand(b, 1, h, w)


@torch.no_grad()
def update_ema(ema_mod: nn.Module, src_mod: nn.Module, decay: float = 0.995) -> None:
    for p_e, p_s in zip(ema_mod.parameters(), src_mod.parameters()):
        p_e.data.mul_(decay).add_(p_s.data, alpha=1.0 - decay)
    for b_e, b_s in zip(ema_mod.buffers(), src_mod.buffers()):
        b_e.data.copy_(b_s.data)


def freq_invariant_align_loss(u_pred: torch.Tensor, u_ref: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Spatial Charbonnier + 2D-FFT high-frequency alignment + cosine similarity in U."""
    p = u_pred.float()
    r = u_ref.float()
    diff = p - r
    charb = torch.sqrt(diff * diff + 1e-4).mean()
    cos = F.cosine_similarity(p, r, dim=1).mean()
    # High-frequency 2D-FFT alignment keeps sharp edges aligned in U!
    fp = torch.fft.rfft2(p, norm="ortho")
    fr = torch.fft.rfft2(r, norm="ortho")
    h, w = p.shape[-2], p.shape[-1]
    fy = torch.fft.fftfreq(h, device=p.device)[:, None]
    fx = torch.fft.rfftfreq(w, device=p.device)[None, :]
    rad = torch.sqrt(fy * fy + fx * fx)
    hf_w = (1.0 + 1.5 * (rad / 0.5).clamp(0.0, 1.5)).view(1, 1, h, fr.shape[-1])
    fd = fp - fr
    fft_l = (hf_w * (fd.real.abs() + fd.imag.abs())).mean()
    return charb + 0.25 * fft_l + 0.25 * (1.0 - cos), float(cos.item())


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
def evaluate_cross_vae_1024_v2(backbone, plugins, pairs, ood_cache, device):
    backbone.eval()
    for p in plugins.values():
        p.eval()
    gt_imgs = ood_cache["pixels"].float()
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)

    # Also measure Pixel-Anchor round-trip PSNR (ceiling of U* itself!)
    pix_recs = []
    for i in range(0, gt_imgs.shape[0], 2):
        xb = gt_imgs[i : i + 2].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            u_px = backbone.encode_pixels_to_invariant(xb)
            xr = backbone.decode_invariant_to_pixels(u_px)
        pix_recs.append(xr.float().cpu())
    pix_m = compute_image_metrics(torch.cat(pix_recs, dim=0), gt_imgs, lpips_fn, device, batch_size=2)
    print(f"  [U* Pixel-Anchor Ceiling 1024^2] PSNR={pix_m['psnr']:.2f} dB / SSIM={pix_m['ssim']:.4f} / LP={pix_m['lpips']:.4f}", flush=True)

    by_tgt: Dict[str, List[str]] = {}
    for s, t in pairs:
        by_tgt.setdefault(t, []).append(s)

    results = {"__pixel_anchor_ceiling": pix_m}
    for tgt, srcs in by_tgt.items():
        if device.type == "npu":
            torch.npu.empty_cache()
        dec = load_vae_decoder_for_eval(tgt, device=device, dtype=torch.bfloat16)
        orc_imgs = _get_or_decode_oracle(dec, tgt, ood_cache)
        results[f"__oracle_{tgt}"] = compute_image_metrics(orc_imgs, gt_imgs, lpips_fn, device, batch_size=2)

        for src in srcs:
            z_src = ood_cache[src].float()
            preds, lat_ms = [], []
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
                "psnr_gt": m_gt["psnr"], "ssim_gt": m_gt["ssim"], "lpips_gt": m_gt["lpips"],
                "psnr_orc": m_orc["psnr"], "ssim_orc": m_orc["ssim"], "lpips_orc": m_orc["lpips"],
                "bridge_ms": round(float(np.mean(lat_ms[1:] if len(lat_ms) > 1 else lat_ms)), 2),
            }
            print(
                f"  [EvalV2 1024^2] {src:6s}->{tgt:6s} | "
                f"GT: {m_gt['psnr']:.2f} dB / SS {m_gt['ssim']:.4f} / LP {m_gt['lpips']:.4f} | "
                f"Orc: {m_orc['psnr']:.2f} dB / LP {m_orc['lpips']:.4f} | {results[f'{src}->{tgt}']['bridge_ms']:.1f}ms",
                flush=True,
            )
        del dec
        gc.collect()
        if device.type == "npu":
            torch.npu.empty_cache()
    del lpips_fn
    return results


def cmd_pretrain(args: argparse.Namespace) -> None:
    seed_all(args.seed)
    device = get_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_vaes = [v.strip() for v in args.train_vaes.split(",") if v.strip()]
    print(f"[PretrainV2] Device={device} | Train VAEs={train_vaes} | Steps={args.steps} | C_u={args.inv_ch}", flush=True)

    tr_cache = load_aligned_cache(train_vaes, split="train", load_pixels=True)
    va_cache = load_aligned_cache(train_vaes, split="val", load_pixels=True)
    ood_cache = load_aligned_cache(train_vaes, split="ood", load_pixels=True)
    n_train = tr_cache[train_vaes[0]].shape[0]

    backbone = SharedInvariantBackboneV2(
        base_dim=args.base_dim, mid_dim=args.mid_dim, invariant_ch=args.inv_ch,
        n_high=args.n_high, n_mid=args.n_mid, n_attn=args.n_attn, num_heads=8, bound_scale=6.0,
    ).to(device)

    plugins = nn.ModuleDict()
    z_stds, ch_weights = {}, {}
    for v in train_vaes:
        pl = VAEPluginV2(VAE_SPECS[v], backbone, mode="pure_io", stem_dim=args.stem_dim).to(device)
        mu, sd = compute_channel_stats(tr_cache[v])
        pl.set_stats(mu.to(device), sd.to(device))
        plugins[v] = pl
        z_stds[v] = sd.to(device)
        ch_weights[v] = load_channel_weights(v, device)

    bb_m = sum(p.numel() for p in backbone.parameters()) / 1e6
    p_map = {v: plugins[v].param_breakdown()["total_m"] for v in train_vaes}
    print(f"[PretrainV2] Backbone={bb_m:.2f}M | Plugins={p_map}", flush=True)

    ema_bb = copy.deepcopy(backbone).eval().requires_grad_(False)
    ema_pl = copy.deepcopy(plugins).eval().requires_grad_(False)
    all_params = list(backbone.parameters()) + list(plugins.parameters())
    opt = torch.optim.AdamW(all_params, lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.03)
    lat_loss_fn = FastLatentLoss(w_charb=1.0, w_fft=0.30, w_grad=0.20)

    keys_all = train_vaes + ["pixels"]
    t_start = time.time()
    step_times: List[float] = []
    best_val = 1e9

    for step in range(1, args.steps + 1):
        t0 = time.time()
        idx = torch.randint(0, n_train, (args.batch_size,))
        batch = sample_aligned_batch(tr_cache, keys_all, idx, device, random_crop=True)
        src_a, src_b = random.sample(train_vaes, 2)
        tgt_1, tgt_2 = random.sample(train_vaes, 2)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            # 1. Full-band pixel anchor U* (NEVER pulled down by lossy VAEs!)
            u_pix = backbone.encode_pixels_to_invariant(batch["pixels"])
            u_pix_det = u_pix.detach()

            # 2. Source VAEs encode into U and align STRICTLY ONE-WAY to sg(U_pix)!
            u_a = plugins[src_a].encode(backbone, batch[src_a])
            u_b = plugins[src_b].encode(backbone, batch[src_b])

            l_inv_a, cos_a = freq_invariant_align_loss(u_a, u_pix_det)
            l_inv_b, cos_b = freq_invariant_align_loss(u_b, u_pix_det)
            # Mild variance floor on U_pix only so channels stay rich and well-conditioned
            l_var_p, u_std_p = invariant_variance_reg(u_pix, target_std=0.80)
            loss_inv = 0.5 * (l_inv_a + l_inv_b) + 0.2 * l_var_p

            # 3. Full-band anchor decoding trains B_dec + Endpoints to full-band high fidelity!
            #    Simultaneously, cross-VAE & CutMix routes train B_enc/B_dec for real cross-model & compositing fidelity!
            noise_std = random.uniform(0.0, 0.05)
            u_pix_noisy = u_pix + torch.randn_like(u_pix) * noise_std
            mask = make_random_spatial_mask(u_a.shape[0], u_a.shape[2], u_a.shape[3], device).to(u_a.dtype)
            u_mix = mask * u_a + (1.0 - mask) * u_b

            z_from_pix_1 = plugins[tgt_1].decode(backbone, u_pix_noisy)
            z_from_src_1 = plugins[tgt_1].decode(backbone, u_a)
            z_from_mix_2 = plugins[tgt_2].decode(backbone, u_mix)

            # High-fidelity pixel grounding on BOTH u_pix (shapes U* sharply!) and u_mix
            pix_from_pix = backbone.decode_invariant_to_pixels(u_pix)
            pix_from_mix = backbone.decode_invariant_to_pixels(u_mix)

        l_rec_pix = lat_loss_fn(z_from_pix_1, batch[tgt_1], z_stds[tgt_1], ch_weights[tgt_1])
        l_rec_src = lat_loss_fn(z_from_src_1, batch[tgt_1], z_stds[tgt_1], ch_weights[tgt_1])
        l_rec_mix = lat_loss_fn(z_from_mix_2, batch[tgt_2], z_stds[tgt_2], ch_weights[tgt_2])
        l_px_anchor = pixel_ground_loss(pix_from_pix, batch["pixels"])
        l_px_mix = pixel_ground_loss(pix_from_mix, batch["pixels"])

        loss = (
            0.40 * l_rec_pix + 0.35 * l_rec_src + 0.35 * l_rec_mix
            + args.w_inv * loss_inv
            + args.w_pix * (0.6 * l_px_anchor + 0.4 * l_px_mix)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()

        decay = min(0.995, (1.0 + step) / (10.0 + step))
        update_ema(ema_bb, backbone, decay=decay)
        update_ema(ema_pl, plugins, decay=decay)
        sync_dev(device)
        step_times.append(time.time() - t0)

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            ms = np.mean(step_times[-50:]) * 1000.0
            eta_m = (args.steps - step) * (ms / 1000.0) / 60.0
            print(
                f"[PretrainV2 {step:5d}/{args.steps}] loss={loss.item():.4f} "
                f"rec=(px:{l_rec_pix.item():.3f},src:{l_rec_src.item():.3f},mix:{l_rec_mix.item():.3f}) "
                f"inv={loss_inv.item():.4f} cos_px={0.5*(cos_a+cos_b):.4f} u_std={u_std_p:.3f} "
                f"px={l_px_anchor.item():.4f} | {ms:.1f} ms/st | ETA {eta_m:.1f}m",
                flush=True,
            )

        if step % args.val_every == 0 or step == args.steps:
            ema_bb.eval()
            ema_pl.eval()
            with torch.no_grad():
                v_idx = torch.arange(0, min(16, va_cache[train_vaes[0]].shape[0]))
                vb = sample_aligned_batch(va_cache, keys_all, v_idx, device, random_crop=False)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                    us = {v: ema_pl[v].encode(ema_bb, vb[v]) for v in train_vaes}
                    u_px = ema_bb.encode_pixels_to_invariant(vb["pixels"])
                vloss_list, cos_px_list = [], []
                for vs in train_vaes:
                    cos_px_list.append(float(F.cosine_similarity(us[vs].float(), u_px.float(), dim=1).mean().item()))
                    for vt in train_vaes:
                        if vs == vt:
                            continue
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                            zh = ema_pl[vt].decode(ema_bb, us[vs])
                        vloss_list.append(float(lat_loss_fn(zh, vb[vt], z_stds[vt], ch_weights[vt]).item()))
                mean_vl = float(np.mean(vloss_list))
                mean_cos_px = float(np.mean(cos_px_list))
                u_sd = float(torch.sqrt(u_px.float().var(dim=(0, 2, 3), unbiased=False) + 1e-4).mean().item())
                print(
                    f"  >> [ValV2@{step}] cross_lat_loss={mean_vl:.4f} | vae_vs_U*_cos={mean_cos_px:.4f} | U*_std={u_sd:.3f}",
                    flush=True,
                )
                if mean_vl < best_val:
                    best_val = mean_vl
                    ckpt = {
                        "version": "v2",
                        "config": {
                            "base_dim": args.base_dim, "mid_dim": args.mid_dim, "inv_ch": args.inv_ch,
                            "n_high": args.n_high, "n_mid": args.n_mid, "n_attn": args.n_attn,
                            "stem_dim": args.stem_dim, "train_vaes": train_vaes,
                        },
                        "backbone": ema_bb.state_dict(),
                        "plugins": {v: ema_pl[v].state_dict() for v in train_vaes},
                        "step": step, "val_loss": best_val, "cos_px": mean_cos_px, "u_std": u_sd,
                    }
                    tmp = out_dir / "backbone_best.pt.partial"
                    torch.save(ckpt, tmp)
                    tmp.rename(out_dir / "backbone_best.pt")

    total_min = (time.time() - t_start) / 60.0
    print(f"[PretrainV2] Finished in {total_min:.2f} min. Best val_loss={best_val:.4f}", flush=True)
    if not args.skip_eval:
        best = torch.load(out_dir / "backbone_best.pt", map_location="cpu", weights_only=False)
        ema_bb.load_state_dict(best["backbone"])
        for v in train_vaes:
            ema_pl[v].load_state_dict(best["plugins"][v])
        eval_pairs = [(s, t) for s in train_vaes for t in train_vaes if s != t]
        res = evaluate_cross_vae_1024_v2(ema_bb, dict(ema_pl.items()), eval_pairs, ood_cache, device)
        res["__meta"] = {"train_vaes": train_vaes, "steps": args.steps, "total_min": round(total_min, 2), "best_val": best_val}
        with open(out_dir / "pretrain_eval_1024.json", "w") as f:
            json.dump(res, f, indent=2)


def cmd_onboard(args: argparse.Namespace) -> None:
    seed_all(args.seed)
    device = get_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.backbone_ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    known_vaes: List[str] = cfg["train_vaes"]
    new_vae: str = args.new_vae
    assert new_vae not in known_vaes

    backbone = SharedInvariantBackboneV2(
        base_dim=cfg["base_dim"], mid_dim=cfg["mid_dim"], invariant_ch=cfg["inv_ch"],
        n_high=cfg["n_high"], n_mid=cfg["n_mid"], n_attn=cfg["n_attn"], num_heads=8, bound_scale=6.0,
    ).to(device)
    backbone.load_state_dict(ckpt["backbone"])
    backbone.eval().requires_grad_(False)

    new_plugin = VAEPluginV2(
        VAE_SPECS[new_vae], backbone, mode=args.mode, lora_rank=args.lora_rank, stem_dim=args.stem_dim,
    ).to(device)

    tr_cache = load_aligned_cache([new_vae], split="train", load_pixels=True)
    va_cache = load_aligned_cache([new_vae], split="val", load_pixels=True)
    n_avail = tr_cache[new_vae].shape[0]
    n_use = min(args.n_samples, n_avail)
    g = torch.Generator().manual_seed(args.seed)
    subset_idx = torch.randperm(n_avail, generator=g)[:n_use]

    mu, sd = compute_channel_stats(tr_cache[new_vae][subset_idx])
    new_plugin.set_stats(mu.to(device), sd.to(device))
    z_std_new = sd.to(device)
    ch_w_new = load_channel_weights(new_vae, device)
    pbreak = new_plugin.param_breakdown()
    print(f"[OnboardV2] UNSEEN={new_vae} | mode={args.mode} (r={args.lora_rank}) | N={n_use} | params={pbreak}", flush=True)

    ema_pl = copy.deepcopy(new_plugin).eval().requires_grad_(False)
    opt = torch.optim.AdamW(new_plugin.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
    lat_loss_fn = FastLatentLoss(w_charb=1.0, w_fft=0.30, w_grad=0.20)

    t_start = time.time()
    best_val = 1e9
    step_times: List[float] = []

    for step in range(1, args.steps + 1):
        t0 = time.time()
        sel = subset_idx[torch.randint(0, n_use, (args.batch_size,))]
        batch = sample_aligned_batch(tr_cache, [new_vae, "pixels"], sel, device, random_crop=True)
        z_new, pix = batch[new_vae], batch["pixels"]

        opt.zero_grad(set_to_none=True)
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            u_star = backbone.encode_pixels_to_invariant(pix)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            u_hat = new_plugin.encode(backbone, z_new)
            l_in_u, cos_u = freq_invariant_align_loss(u_hat, u_star)
            pix_from_in = backbone.decode_invariant_to_pixels(u_hat)
            l_in_pix = pixel_ground_loss(pix_from_in, pix)

            sigma = random.uniform(0.0, 0.06)
            if random.random() < 0.55:
                u_dec_in = u_star + torch.randn_like(u_star) * sigma
            else:
                alpha = random.uniform(0.35, 0.85)
                u_dec_in = alpha * u_star + (1.0 - alpha) * u_hat.detach() + torch.randn_like(u_star) * (0.5 * sigma)
            z_rec = new_plugin.decode(backbone, u_dec_in)
            z_cyc = new_plugin.decode(backbone, u_hat)

        l_out = lat_loss_fn(z_rec, z_new, z_std_new, ch_w_new)
        l_cyc = lat_loss_fn(z_cyc, z_new, z_std_new, ch_w_new)
        loss = l_in_u + 0.40 * l_in_pix + l_out + 0.25 * l_cyc
        loss.backward()
        torch.nn.utils.clip_grad_norm_(new_plugin.parameters(), 1.0)
        opt.step()
        sched.step()
        update_ema(ema_pl, new_plugin, decay=min(0.99, (1.0 + step) / (10.0 + step)))
        sync_dev(device)
        step_times.append(time.time() - t0)

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            ms = np.mean(step_times[-50:]) * 1000.0
            print(
                f"[OnboardV2 {new_vae} {args.mode} N={n_use} | {step:4d}/{args.steps}] "
                f"loss={loss.item():.4f} in_u={l_in_u.item():.4f} cos={cos_u:.4f} out={l_out.item():.4f} | {ms:.1f}ms",
                flush=True,
            )

        if step % args.val_every == 0 or step == args.steps:
            ema_pl.eval()
            with torch.no_grad():
                v_idx = torch.arange(0, min(16, va_cache[new_vae].shape[0]))
                vb = sample_aligned_batch(va_cache, [new_vae, "pixels"], v_idx, device, random_crop=False)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                    u_st = backbone.encode_pixels_to_invariant(vb["pixels"])
                    u_h = ema_pl.encode(backbone, vb[new_vae])
                    z_r = ema_pl.decode(backbone, u_st)
                vl_in, vcos = freq_invariant_align_loss(u_h, u_st)
                vl_out = lat_loss_fn(z_r, vb[new_vae], z_std_new, ch_w_new)
                vl = float(vl_in.item() + vl_out.item())
                print(f"  >> [ValV2@{step}] total={vl:.4f} (in_u={vl_in.item():.4f}, cos={vcos:.4f}, out={vl_out.item():.4f})", flush=True)
                if vl < best_val:
                    best_val = vl
                    tmp = out_dir / f"plugin_{new_vae}.pt.partial"
                    torch.save(
                        {
                            "version": "v2", "new_vae": new_vae, "mode": args.mode, "lora_rank": args.lora_rank,
                            "stem_dim": args.stem_dim, "n_samples": n_use, "state_dict": ema_pl.state_dict(),
                            "param_breakdown": pbreak, "val_loss": best_val, "val_cos": vcos,
                        },
                        tmp,
                    )
                    tmp.rename(out_dir / f"plugin_{new_vae}.pt")

    train_min = (time.time() - t_start) / 60.0
    del opt, sched, new_plugin
    gc.collect()
    if device.type == "npu":
        torch.npu.empty_cache()

    best_p = torch.load(out_dir / f"plugin_{new_vae}.pt", map_location="cpu", weights_only=False)
    ema_pl.load_state_dict(best_p["state_dict"])
    all_plugins = {new_vae: ema_pl}
    for v in known_vaes:
        pl = VAEPluginV2(VAE_SPECS[v], backbone, mode="pure_io", stem_dim=cfg["stem_dim"]).to(device)
        pl.load_state_dict(ckpt["plugins"][v])
        pl.eval()
        all_plugins[v] = pl

    ood_cache = load_aligned_cache(known_vaes + [new_vae], split="ood", load_pixels=True)
    unseen_pairs = [(new_vae, k) for k in known_vaes] + [(k, new_vae) for k in known_vaes]
    res = evaluate_cross_vae_1024_v2(backbone, all_plugins, unseen_pairs, ood_cache, device)

    out_p = [res[f"{new_vae}->{k}"]["psnr_gt"] for k in known_vaes]
    in_p = [res[f"{k}->{new_vae}"]["psnr_gt"] for k in known_vaes]
    out_l = [res[f"{new_vae}->{k}"]["lpips_gt"] for k in known_vaes]
    in_l = [res[f"{k}->{new_vae}"]["lpips_gt"] for k in known_vaes]
    res["__summary"] = {
        "version": "v2", "new_vae": new_vae, "mode": args.mode, "lora_rank": args.lora_rank,
        "n_samples": n_use, "steps": args.steps, "train_min": round(train_min, 2),
        "param_breakdown": pbreak,
        "mean_outbound_psnr_gt": round(float(np.mean(out_p)), 3),
        "mean_outbound_lpips_gt": round(float(np.mean(out_l)), 4),
        "mean_inbound_psnr_gt": round(float(np.mean(in_p)), 3),
        "mean_inbound_lpips_gt": round(float(np.mean(in_l)), 4),
        "mean_8way_psnr_gt": round(float(np.mean(out_p + in_p)), 3),
        "mean_8way_lpips_gt": round(float(np.mean(out_l + in_l)), 4),
    }
    print(f"[OnboardV2 SUMMARY] {json.dumps(res['__summary'])}", flush=True)
    with open(out_dir / f"onboard_{new_vae}_{args.mode}_N{n_use}_eval1024.json", "w") as f:
        json.dump(res, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("pretrain")
    p1.add_argument("--train-vaes", type=str, required=True)
    p1.add_argument("--out-dir", type=str, required=True)
    p1.add_argument("--steps", type=int, default=7000)
    p1.add_argument("--batch-size", type=int, default=8)
    p1.add_argument("--lr", type=float, default=3.5e-4)
    p1.add_argument("--base-dim", type=int, default=256)
    p1.add_argument("--mid-dim", type=int, default=384)
    p1.add_argument("--inv-ch", type=int, default=64)
    p1.add_argument("--stem-dim", type=int, default=128)
    p1.add_argument("--n-high", type=int, default=3)
    p1.add_argument("--n-mid", type=int, default=3)
    p1.add_argument("--n-attn", type=int, default=2)
    p1.add_argument("--w-inv", type=float, default=0.35)
    p1.add_argument("--w-pix", type=float, default=0.45)
    p1.add_argument("--log-every", type=int, default=250)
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
    p2.add_argument("--steps", type=int, default=2500)
    p2.add_argument("--batch-size", type=int, default=8)
    p2.add_argument("--lr", type=float, default=4e-4)
    p2.add_argument("--weight-decay", type=float, default=5e-3)
    p2.add_argument("--log-every", type=int, default=250)
    p2.add_argument("--val-every", type=int, default=250)
    p2.add_argument("--out-dir", type=str, required=True)
    p2.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    if args.cmd == "pretrain":
        cmd_pretrain(args)
    elif args.cmd == "onboard":
        cmd_onboard(args)


if __name__ == "__main__":
    main()
