"""
UniLatent Phase-2: Unified 2D Image + 3D Video Pretrained Invariant Backbone.

Modes:
  1. `pretrain`: Jointly train SharedInvariantBackbone3D (~69M) + 6 known Pure-IO plug-ins
     spanning 2D + 3D ({wan21, wan22, cogvideox, sd21} in 3D + {sd21, wan22, sdxl, dcae32} in 2D)
     with Asymmetric High-Band Anchor + Static-2D/3D Equivalence + Alpha Compositing Consistency.
  2. `onboard`: Freeze backbone completely; strictly zero-pair onboard an unseen 2D or 3D VAE
     ({minimax_h3, flux1, ltx23}) with Pure-IO plug-in only, at configurable data budget N.
  3. `eval_pretrain`: Run exact decoded OOD evaluation (480x832x33f HR video, 256x256x65f Long video,
     and 1024x1024 2D images) on a pretrained checkpoint.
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
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from unilatent.data_3d import (
    UL_ROOT,
    VAE_SPECS_3D,
    FastLatentLoss3D,
    compute_channel_stats_5d,
    compute_video_metrics,
    decode_video_latents_bs1,
    get_or_cache_2d_oracle,
    get_or_cache_video_oracle,
    get_temporal_align_ctx,
    get_temporal_centers,
    get_valid_t_mask,
    invariant_align_loss_3d,
    invariant_variance_reg_3d,
    load_3d_vae_decoder,
    load_channel_weights_3d,
    load_video_cache,
    pixel_ground_loss_3d,
)
from unilatent.data_and_loss import (
    compute_image_metrics,
    decode_latents_batched,
    load_aligned_cache,
    load_vae_decoder_for_eval,
)
from unilatent.model_3d import SharedInvariantBackbone3D, VAEPlugin3D

KNOWN_3D_VAES = ["wan21", "wan22", "cogvideox", "sd21"]
KNOWN_2D_VAES = ["sd21", "wan22", "sdxl", "dcae32"]
KNOWN_ALL_VAES = ["wan21", "wan22", "cogvideox", "sd21", "sdxl", "dcae32"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.npu.manual_seed_all(seed)


def make_smooth_spatial_mask(b: int, h_lat: int, w_lat: int, device: torch.device) -> torch.Tensor:
    """Create random smooth soft-edge split/box compositing mask [B, 1, 1, h_lat, w_lat] in [0, 1]."""
    masks = []
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, h_lat, device=device),
        torch.linspace(0.0, 1.0, w_lat, device=device),
        indexing="ij",
    )
    for _ in range(b):
        if random.random() < 0.5:
            # Soft vertical or horizontal split
            pos = random.uniform(0.3, 0.7)
            coord = xx if random.random() < 0.5 else yy
            m = torch.sigmoid((coord - pos) * 14.0)
        else:
            # Soft rectangular box
            x0, x1 = random.uniform(0.15, 0.35), random.uniform(0.65, 0.85)
            y0, y1 = random.uniform(0.15, 0.35), random.uniform(0.65, 0.85)
            mx = torch.sigmoid((xx - x0) * 14.0) * torch.sigmoid((x1 - xx) * 14.0)
            my = torch.sigmoid((yy - y0) * 14.0) * torch.sigmoid((y1 - yy) * 14.0)
            m = mx * my
        masks.append(m)
    return torch.stack(masks, dim=0)[:, None, None, :, :]


class EMAHelper:
    def __init__(self, module: nn.Module, decay: float = 0.995):
        self.decay = decay
        self.step = 0
        self.shadow = {k: v.detach().clone().float() for k, v in module.state_dict().items()}

    @torch.no_grad()
    def update(self, module: nn.Module) -> None:
        self.step += 1
        d = min(self.decay, (1.0 + self.step) / (10.0 + self.step))
        for k, v in module.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v.detach())

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.cpu() for k, v in self.shadow.items()}


def cosine_lr(step: int, total_steps: int, warmup: int, base_lr: float, min_lr: float = 1e-5) -> float:
    if step < warmup:
        return base_lr * float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total_steps - warmup))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))


@torch.no_grad()
def evaluate_video_pairs(
    backbone: SharedInvariantBackbone3D,
    plugins: Dict[str, VAEPlugin3D],
    pairs: List[Tuple[str, str]],
    split: str,
    device: torch.device,
    lpips_fn: lpips.LPIPS,
) -> Dict[str, Dict]:
    backbone.eval()
    for p in plugins.values():
        p.eval()

    vaes_needed = sorted(set([s for s, _ in pairs] + [t for _, t in pairs]))
    t_phys = 33 if split in ("val", "ood_hr") else 65
    cache = load_video_cache(vaes_needed, split=split, load_pixels=True)
    gt_pix = cache["pixels"].float()
    centers = {v: get_temporal_centers(v, t_phys, device) for v in vaes_needed}
    ctx_to = {v: get_temporal_align_ctx(v, "to_canon", t_phys, device) for v in vaes_needed}
    ctx_from = {v: get_temporal_align_ctx(v, "from_canon", t_phys, device) for v in vaes_needed}

    # First translate all pairs in latent space (fast!)
    preds_by_tgt: Dict[str, List[Tuple[str, torch.Tensor]]] = {}
    for src, tgt in pairs:
        z_src_all = cache[src]
        z_preds = []
        for i in range(z_src_all.shape[0]):
            zs = z_src_all[i : i + 1].to(device, dtype=torch.bfloat16)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u = plugins[src].encode(backbone, zs, src_centers=centers[src], t_phys=t_phys, align_ctx=ctx_to[src])
                zt = plugins[tgt].decode(backbone, u, tgt_centers=centers[tgt], t_phys=t_phys, align_ctx=ctx_from[tgt])
            z_preds.append(zt.float().cpu())
        preds_by_tgt.setdefault(tgt, []).append((src, torch.cat(z_preds, dim=0)))

    # Also check pixel anchor preview ceiling
    pix_recs = []
    for i in range(gt_pix.shape[0]):
        xi = gt_pix[i : i + 1].to(device, dtype=torch.bfloat16)
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            u = backbone.encode_pixels_to_invariant(xi)
            xr = backbone.decode_invariant_to_pixels(u)
        pix_recs.append(xr.float().cpu())
    pix_rec_all = torch.cat(pix_recs, dim=0)
    results: Dict[str, Dict] = {
        "pixel_anchor_ceiling": compute_video_metrics(pix_rec_all, gt_pix, lpips_fn),
    }

    # Decode grouped by target VAE (load each VAE decoder only ONCE!)
    for tgt, items in preds_by_tgt.items():
        oracle = get_or_cache_video_oracle(tgt, split, cache[tgt], t_phys=t_phys, device=device)
        ad = load_3d_vae_decoder(tgt, device=device, dtype=torch.bfloat16)
        for src, z_pred in items:
            rec = decode_video_latents_bs1(ad, z_pred, t_phys=t_phys)
            m_ora = compute_video_metrics(rec, oracle, lpips_fn)
            m_gt = compute_video_metrics(rec, gt_pix, lpips_fn)
            key = f"{src}->{tgt}"
            results[key] = {"vs_oracle": m_ora, "vs_gt": m_gt}
            print(
                f"  [Eval:{split}] {key:22s} | vs_Ora: PSNR={m_ora['psnr']:.2f} SSIM={m_ora['ssim']:.4f} "
                f"tPSNR={m_ora['tpsnr']:.2f} LP={m_ora['lpips']:.4f} | vs_GT: PSNR={m_gt['psnr']:.2f} LP={m_gt['lpips']:.4f}",
                flush=True,
            )
        del ad, oracle
        gc.collect()
        torch.npu.empty_cache()

    return results


@torch.no_grad()
def evaluate_2d_pairs(
    backbone: SharedInvariantBackbone3D,
    plugins: Dict[str, VAEPlugin3D],
    pairs: List[Tuple[str, str]],
    device: torch.device,
    lpips_fn: lpips.LPIPS,
) -> Dict[str, Dict]:
    backbone.eval()
    for p in plugins.values():
        p.eval()

    vaes_needed = sorted(set([s for s, _ in pairs] + [t for _, t in pairs]))
    cache = load_aligned_cache(vaes_needed, split="ood", load_pixels=True)
    gt_pix = cache["pixels"].float()

    preds_by_tgt: Dict[str, List[Tuple[str, torch.Tensor]]] = {}
    for src, tgt in pairs:
        z_src_all = cache[src]
        z_preds = []
        for i in range(z_src_all.shape[0]):
            zs = z_src_all[i : i + 1].unsqueeze(2).to(device, dtype=torch.bfloat16)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u = plugins[src].encode(backbone, zs, t_phys=1)
                zt = plugins[tgt].decode(backbone, u, t_phys=1)
            z_preds.append(zt[:, :, 0].float().cpu())
        preds_by_tgt.setdefault(tgt, []).append((src, torch.cat(z_preds, dim=0)))

    # Pixel anchor 2D ceiling
    pix_recs = []
    for i in range(gt_pix.shape[0]):
        xi = gt_pix[i : i + 1].unsqueeze(2).to(device, dtype=torch.bfloat16)
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            u = backbone.encode_pixels_to_invariant(xi)
            xr = backbone.decode_invariant_to_pixels(u)
        pix_recs.append(xr[:, :, 0].float().cpu())
    results: Dict[str, Dict] = {
        "pixel_anchor_2d_ceiling": compute_image_metrics(torch.cat(pix_recs, dim=0), gt_pix, lpips_fn, device, batch_size=2),
    }

    for tgt, items in preds_by_tgt.items():
        oracle = get_or_cache_2d_oracle(tgt, cache[tgt], device=device)
        ad = load_vae_decoder_for_eval(tgt, device=device, dtype=torch.bfloat16)
        for src, z_pred in items:
            rec = decode_latents_batched(ad, z_pred, batch_size=1)
            m_ora = compute_image_metrics(rec, oracle, lpips_fn, device, batch_size=2)
            m_gt = compute_image_metrics(rec, gt_pix, lpips_fn, device, batch_size=2)
            key = f"{src}->{tgt}"
            results[key] = {"vs_oracle": m_ora, "vs_gt": m_gt}
            print(
                f"  [Eval:2D-1024] {key:18s} | vs_Ora: PSNR={m_ora['psnr']:.2f} SSIM={m_ora['ssim']:.4f} "
                f"LP={m_ora['lpips']:.4f} | vs_GT: PSNR={m_gt['psnr']:.2f} LP={m_gt['lpips']:.4f}",
                flush=True,
            )
        del ad, oracle
        gc.collect()
        torch.npu.empty_cache()

    return results


def run_pretrain(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("npu:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[Pretrain] Loading 3D video cache (1024 x 33x256^2) and 2D image cache (2048 x 512^2)...", flush=True)
    vid_train = load_video_cache(KNOWN_3D_VAES, split="train", load_pixels=True)
    img_train = None if args.video_only else load_aligned_cache(KNOWN_2D_VAES, split="train", load_pixels=True)
    active_vaes = KNOWN_3D_VAES if args.video_only else KNOWN_ALL_VAES
    n_vid = vid_train["pixels"].shape[0]
    n_img = 0 if args.video_only else img_train["pixels"].shape[0]
    print(f"[Pretrain] video_only={args.video_only} | Loaded n_vid={n_vid}, n_img={n_img}", flush=True)

    backbone = SharedInvariantBackbone3D(
        base_dim=args.base_dim,
        mid_dim=args.mid_dim,
        invariant_ch=args.invariant_ch,
        n_high=args.n_high,
        n_mid=args.n_mid,
        n_attn=args.n_attn,
        bound_scale=args.bound_scale,
        per_frame_norm=args.per_frame_norm,
    ).to(device)
    plugins = nn.ModuleDict({
        v: VAEPlugin3D(VAE_SPECS_3D[v], backbone, stem_dim=args.stem_dim)
        for v in active_vaes
    }).to(device)

    # Initialize exact per-channel stats (3D VAEs from video train, 2D-only from 2D train)
    for v in active_vaes:
        src_ten = vid_train[v] if v in vid_train else img_train[v]
        m, s = compute_channel_stats_5d(src_ten)
        plugins[v].set_stats(m.to(device), s.to(device))

    ch_weights = {v: load_channel_weights_3d(v, device) for v in active_vaes}
    centers_33 = {v: get_temporal_centers(v, 33, device) for v in KNOWN_3D_VAES}

    bb_m = sum(p.numel() for p in backbone.parameters()) / 1e6
    pl_info = {v: plugins[v].param_breakdown() for v in active_vaes}
    print(f"[Pretrain] Backbone params: {bb_m:.2f}M | Plugins: {json.dumps(pl_info)}", flush=True)

    all_params = list(backbone.parameters()) + list(plugins.parameters())
    opt = torch.optim.AdamW(all_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-4)
    loss_fn = FastLatentLoss3D(w_charb=1.0, w_fft=0.25, w_grad=0.15, w_tgrad=0.35)

    ema_bb = EMAHelper(backbone, decay=0.995)
    ema_pl = EMAHelper(plugins, decay=0.995)

    vid_pairs = [(a, b) for a in KNOWN_3D_VAES for b in KNOWN_3D_VAES if a != b]
    img_pairs = [(a, b) for a in KNOWN_2D_VAES for b in KNOWN_2D_VAES if a != b]

    t0 = time.time()
    step_times = []
    for step in range(args.steps):
        ts = time.time()
        lr = cosine_lr(step, args.steps, warmup=min(400, max(10, args.steps // 15)), base_lr=args.lr)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)

        # ---- 1. 3D Video Half-Step (B_vid, 33x256x256) ----
        if args.self_prob > 0.0 and random.random() < args.self_prob:
            v_src = random.choice(KNOWN_3D_VAES)
            v_tgt = v_src
        else:
            v_src, v_tgt = random.choice(vid_pairs)
        v_idx = torch.randint(0, n_vid, (args.batch_vid,))
        x_vid = vid_train["pixels"][v_idx].to(device, dtype=torch.bfloat16)
        z_vsrc = vid_train[v_src][v_idx].to(device, dtype=torch.bfloat16)
        z_vtgt = vid_train[v_tgt][v_idx].to(device, dtype=torch.bfloat16)

        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            u_pix_v = backbone.encode_pixels_to_invariant(x_vid)
            x_rec_v = backbone.decode_invariant_to_pixels(u_pix_v)
            z_tgt_pix_v = plugins[v_tgt].decode(backbone, u_pix_v, tgt_centers=centers_33[v_tgt], t_phys=33)

            u_src_v = plugins[v_src].encode(backbone, z_vsrc, src_centers=centers_33[v_src], t_phys=33)
            z_tgt_src_v = plugins[v_tgt].decode(backbone, u_src_v, tgt_centers=centers_33[v_tgt], t_phys=33)

        l_pix_v = pixel_ground_loss_3d(x_rec_v, x_vid)
        l_var_v, u_std_v = invariant_variance_reg_3d(u_pix_v, target_std=0.80)
        l_a2t_v = loss_fn(z_tgt_pix_v, z_vtgt, plugins[v_tgt].endpoint.z_std, ch_weights[v_tgt])
        l_ali_v, cos_v = invariant_align_loss_3d(u_src_v, u_pix_v.detach())
        l_x2t_v = loss_fn(z_tgt_src_v, z_vtgt, plugins[v_tgt].endpoint.z_std, ch_weights[v_tgt])

        loss_vid = 1.0 * l_x2t_v + 0.8 * l_a2t_v + args.w_pix * l_pix_v + 0.45 * l_ali_v + 0.15 * l_var_v

        # 25% 3D In-Latent Alpha Compositing Consistency
        if random.random() < 0.25 and args.batch_vid >= 2:
            m_lat = make_smooth_spatial_mask(args.batch_vid, u_pix_v.shape[-2], u_pix_v.shape[-1], device)
            m_px = F.interpolate(m_lat[:, :, 0], size=x_vid.shape[-2:], mode="bilinear", align_corners=False).unsqueeze(2)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u_mix = m_lat.to(u_src_v.dtype) * u_src_v + (1.0 - m_lat.to(u_src_v.dtype)) * u_pix_v.detach().roll(1, 0)
                x_mix_pred = backbone.decode_invariant_to_pixels(u_mix)
            x_mix_gt = m_px * x_vid.float() + (1.0 - m_px) * x_vid.float().roll(1, 0)
            loss_vid = loss_vid + 0.35 * pixel_ground_loss_3d(x_mix_pred, x_mix_gt)

        loss_vid.backward()

        # ---- 2. 2D Image Half-Step (B_img, 512x512, T=1) ----
        i_src, i_tgt = "-", "-"
        l_x2t_i_val, l_pix_i_val, cos_i, u_std_i = 0.0, 0.0, 0.0, 0.0
        if not args.video_only:
            if args.self_prob > 0.0 and random.random() < args.self_prob:
                i_src = random.choice(KNOWN_2D_VAES)
                i_tgt = i_src
            else:
                i_src, i_tgt = random.choice(img_pairs)
            i_idx = torch.randint(0, n_img, (args.batch_img,))
            x_img = img_train["pixels"][i_idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
            z_isrc = img_train[i_src][i_idx].unsqueeze(2).to(device, dtype=torch.bfloat16)
            z_itgt = img_train[i_tgt][i_idx].unsqueeze(2).to(device, dtype=torch.bfloat16)

            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                u_pix_i = backbone.encode_pixels_to_invariant(x_img)
                x_rec_i = backbone.decode_invariant_to_pixels(u_pix_i)
                z_tgt_pix_i = plugins[i_tgt].decode(backbone, u_pix_i, t_phys=1)

                u_src_i = plugins[i_src].encode(backbone, z_isrc, t_phys=1)
                z_tgt_src_i = plugins[i_tgt].decode(backbone, u_src_i, t_phys=1)

            l_pix_i = pixel_ground_loss_3d(x_rec_i, x_img)
            l_var_i, u_std_i = invariant_variance_reg_3d(u_pix_i, target_std=0.80)
            l_a2t_i = loss_fn(z_tgt_pix_i, z_itgt, plugins[i_tgt].endpoint.z_std, ch_weights[i_tgt])
            l_ali_i, cos_i = invariant_align_loss_3d(u_src_i, u_pix_i.detach())
            l_x2t_i = loss_fn(z_tgt_src_i, z_itgt, plugins[i_tgt].endpoint.z_std, ch_weights[i_tgt])

            loss_img = 1.0 * l_x2t_i + 0.8 * l_a2t_i + args.w_pix * l_pix_i + 0.45 * l_ali_i + 0.15 * l_var_i

            # 25% 2D In-Latent Alpha Compositing Consistency
            if random.random() < 0.25 and args.batch_img >= 2:
                m_lat = make_smooth_spatial_mask(args.batch_img, u_pix_i.shape[-2], u_pix_i.shape[-1], device)
                m_px = F.interpolate(m_lat[:, :, 0], size=x_img.shape[-2:], mode="bilinear", align_corners=False).unsqueeze(2)
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    u_mix = m_lat.to(u_src_i.dtype) * u_src_i + (1.0 - m_lat.to(u_src_i.dtype)) * u_pix_i.detach().roll(1, 0)
                    x_mix_pred = backbone.decode_invariant_to_pixels(u_mix)
                x_mix_gt = m_px * x_img.float() + (1.0 - m_px) * x_img.float().roll(1, 0)
                loss_img = loss_img + 0.35 * pixel_ground_loss_3d(x_mix_pred, x_mix_gt)

            # 15% Static-2D-to-3D Equivalence Regularizer (ensures repeating a 2D U along T is exact static 3D!)
            if random.random() < 0.15:
                x_crop = x_img[:1, :, :, :256, :256]
                x_static = x_crop.repeat(1, 1, 9, 1, 1)  # 9 frames -> T_u = 3 static chunks
                with torch.amp.autocast("npu", dtype=torch.bfloat16):
                    u_static_3d = backbone.encode_pixels_to_invariant(x_static)
                    u_static_2d = backbone.encode_pixels_to_invariant(x_crop).detach().repeat(1, 1, 3, 1, 1)
                loss_img = loss_img + 0.20 * F.l1_loss(u_static_3d.float(), u_static_2d.float())

            (0.85 * loss_img).backward()
            l_x2t_i_val, l_pix_i_val = l_x2t_i.item(), l_pix_i.item()

        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        ema_bb.update(backbone)
        ema_pl.update(plugins)

        torch.npu.synchronize()
        step_times.append(time.time() - ts)

        if (step + 1) % args.log_every == 0 or step == 0 or (step + 1) == args.steps:
            ms = 1000.0 * sum(step_times[-50:]) / max(1, len(step_times[-50:]))
            hbm_gb = torch.npu.max_memory_allocated() / 1e9
            print(
                f"[Pretrain {step+1:5d}/{args.steps}] lr={lr:.2e} | "
                f"V({v_src}->{v_tgt}): x2t={l_x2t_v.item():.3f} pix={l_pix_v.item():.3f} cos={cos_v:.3f} std={u_std_v:.2f} | "
                f"I({i_src}->{i_tgt}): x2t={l_x2t_i_val:.3f} pix={l_pix_i_val:.3f} cos={cos_i:.3f} std={u_std_i:.2f} | "
                f"{ms:.1f}ms/it HBM={hbm_gb:.1f}GB",
                flush=True,
            )

        if args.save_every > 0 and (step + 1) % args.save_every == 0 and (step + 1) < args.steps:
            _save_pretrain_ckpt(out_dir, backbone, plugins, ema_bb, ema_pl, args, step + 1, active_vaes)

    _save_pretrain_ckpt(out_dir, backbone, plugins, ema_bb, ema_pl, args, args.steps, active_vaes)
    train_sec = time.time() - t0
    print(f"[Pretrain] Training finished in {train_sec / 60.0:.2f} min ({sum(step_times)/len(step_times)*1000:.1f} ms/it)", flush=True)

    if args.skip_eval:
        return

    # Free optimizer & train caches BEFORE loading VAE decoders for exact OOD evaluation!
    del opt, vid_train, img_train
    gc.collect()
    torch.npu.empty_cache()

    backbone.load_state_dict(ema_bb.state_dict())
    plugins.load_state_dict(ema_pl.state_dict())
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    print("[Pretrain Eval] Evaluating known 3D pairs on OOD-HR (480x832, 33f)...", flush=True)
    eval_3d_pairs = [
        ("wan21", "wan22"), ("wan22", "wan21"),
        ("cogvideox", "wan21"), ("wan21", "cogvideox"),
        ("sd21", "wan21"), ("wan21", "sd21"),
        ("cogvideox", "wan22"), ("sd21", "wan22"),
    ]
    res_hr = evaluate_video_pairs(backbone, dict(plugins), eval_3d_pairs, "ood_hr", device, lpips_fn)

    print("[Pretrain Eval] Evaluating known 3D pairs on OOD-Long (256x256, 65f)...", flush=True)
    eval_long_pairs = [("wan21", "wan22"), ("wan22", "wan21"), ("cogvideox", "wan21"), ("sd21", "wan21")]
    res_long = evaluate_video_pairs(backbone, dict(plugins), eval_long_pairs, "ood_long", device, lpips_fn)

    res_2d = {}
    if not args.video_only:
        print("[Pretrain Eval] Evaluating known 2D pairs on OOD-1024 (1024x1024)...", flush=True)
        eval_2d_pairs = [
            ("sd21", "sdxl"), ("sdxl", "sd21"),
            ("wan22", "sd21"), ("sd21", "wan22"),
            ("wan22", "sdxl"), ("dcae32", "wan22"),
        ]
        res_2d = evaluate_2d_pairs(backbone, dict(plugins), eval_2d_pairs, device, lpips_fn)

    summary = {
        "steps": args.steps,
        "video_only": args.video_only,
        "train_min": round(train_sec / 60.0, 2),
        "ms_per_step": round(sum(step_times) / len(step_times) * 1000.0, 1),
        "backbone_params_m": round(bb_m, 2),
        "plugin_params": pl_info,
        "ood_hr_3d": res_hr,
        "ood_long_3d": res_long,
        "ood_1024_2d": res_2d,
    }
    tmp = out_dir / "pretrain_eval_summary.json.partial"
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.rename(out_dir / "pretrain_eval_summary.json")
    print("[Pretrain Eval] Saved pretrain_eval_summary.json!", flush=True)


def _save_pretrain_ckpt(
    out_dir: Path,
    backbone: SharedInvariantBackbone3D,
    plugins: nn.ModuleDict,
    ema_bb: EMAHelper,
    ema_pl: EMAHelper,
    args: argparse.Namespace,
    step: int,
    active_vaes: List[str],
) -> None:
    cfg = {
        "base_dim": args.base_dim,
        "mid_dim": args.mid_dim,
        "invariant_ch": args.invariant_ch,
        "bound_scale": args.bound_scale,
        "per_frame_norm": args.per_frame_norm,
        "n_high": args.n_high,
        "n_mid": args.n_mid,
        "n_attn": args.n_attn,
        "stem_dim": args.stem_dim,
        "known_vaes": active_vaes,
        "step": step,
    }
    for name, payload in [
        ("backbone_ema.pt", {"config": cfg, "state": ema_bb.state_dict()}),
        ("plugins_ema.pt", {"config": cfg, "state": ema_pl.state_dict()}),
        ("backbone_last.pt", {"config": cfg, "state": {k: v.cpu() for k, v in backbone.state_dict().items()}}),
    ]:
        tmp = out_dir / f"{name}.partial"
        torch.save(payload, tmp)
        tmp.rename(out_dir / name)


def load_frozen_backbone_and_known(
    pretrain_dir: Path,
    device: torch.device,
) -> Tuple[SharedInvariantBackbone3D, Dict[str, VAEPlugin3D], Dict]:
    bb_ck = torch.load(pretrain_dir / "backbone_ema.pt", map_location="cpu", weights_only=False)
    pl_ck = torch.load(pretrain_dir / "plugins_ema.pt", map_location="cpu", weights_only=False)
    cfg = bb_ck["config"]
    backbone = SharedInvariantBackbone3D(
        base_dim=cfg["base_dim"],
        mid_dim=cfg["mid_dim"],
        invariant_ch=cfg["invariant_ch"],
        n_high=cfg["n_high"],
        n_mid=cfg["n_mid"],
        n_attn=cfg["n_attn"],
        bound_scale=cfg.get("bound_scale", 6.0),
        per_frame_norm=cfg.get("per_frame_norm", False),
    ).to(device)
    backbone.load_state_dict(bb_ck["state"])
    backbone.eval().requires_grad_(False)

    pl_md = nn.ModuleDict({
        v: VAEPlugin3D(VAE_SPECS_3D[v], backbone, stem_dim=cfg["stem_dim"])
        for v in cfg["known_vaes"]
    }).to(device)
    pl_md.load_state_dict(pl_ck["state"])
    pl_md.eval().requires_grad_(False)
    return backbone, dict(pl_md), cfg


def run_onboard(args: argparse.Namespace) -> None:
    """
    Strictly ZERO cross-VAE paired data onboarding of an unseen 2D or 3D VAE onto the frozen backbone.
    Trains ONLY the Pure-IO plug-in (Interface + Endpoint) using (pixels, z_new) of the new VAE alone!
    """
    set_seed(args.seed)
    device = torch.device("npu:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pretrain_dir = Path(args.pretrain_dir)

    backbone, known_plugins, cfg = load_frozen_backbone_and_known(pretrain_dir, device)
    new_vae = args.new_vae
    spec = VAE_SPECS_3D[new_vae]
    is_3d_onboard = spec.is_video

    if is_3d_onboard:
        tr = load_video_cache([new_vae], split="train", load_pixels=True)
        n_total = tr["pixels"].shape[0]
        t_phys_tr = 33
        centers_tr = get_temporal_centers(new_vae, t_phys_tr, device)
        ctx_to_tr = get_temporal_align_ctx(new_vae, "to_canon", t_phys_tr, device)
        ctx_from_tr = get_temporal_align_ctx(new_vae, "from_canon", t_phys_tr, device)
        t_mask_tr = get_valid_t_mask(new_vae, t_phys_tr, device)
    else:
        tr = load_aligned_cache([new_vae], split="train", load_pixels=True)
        n_total = tr["pixels"].shape[0]
        t_phys_tr = 1
        centers_tr = None
        ctx_to_tr = None
        ctx_from_tr = None
        t_mask_tr = None

    n_use = min(args.num_samples, n_total)
    # Deterministic evenly spaced subset so N=32/128/1024 (or 50/200/2048) is reproducible
    perm = torch.randperm(n_total, generator=torch.Generator().manual_seed(42))[:n_use]
    pix_sub = tr["pixels"][perm].contiguous()
    z_sub = tr[new_vae][perm].contiguous()
    del tr
    gc.collect()

    plugin = VAEPlugin3D(spec, backbone, stem_dim=cfg["stem_dim"]).to(device)
    m, s = compute_channel_stats_5d(z_sub)
    plugin.set_stats(m.to(device), s.to(device))
    cw = load_channel_weights_3d(new_vae, device)
    pinfo = plugin.param_breakdown()
    print(
        f"[Onboard:{new_vae}] FROZEN backbone | ZERO cross-VAE pairs | N={n_use}/{n_total} | "
        f"mode={spec.temporal_mode} k_sub={spec.k_sub} | Pure-IO params={pinfo}",
        flush=True,
    )

    opt = torch.optim.AdamW(plugin.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-4)
    loss_fn = FastLatentLoss3D(w_charb=1.0, w_fft=0.25, w_grad=0.15, w_tgrad=0.35)
    ema = EMAHelper(plugin, decay=0.992)

    t0 = time.time()
    step_times = []
    bs = args.batch_vid if is_3d_onboard else args.batch_img
    for step in range(args.steps):
        ts = time.time()
        lr = cosine_lr(step, args.steps, warmup=min(200, max(10, args.steps // 12)), base_lr=args.lr)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)

        idx = torch.randint(0, n_use, (min(bs, n_use),))
        xb = pix_sub[idx].to(device, dtype=torch.bfloat16)
        zb = z_sub[idx].to(device, dtype=torch.bfloat16)
        if not is_3d_onboard:
            xb = xb.unsqueeze(2)
            zb = zb.unsqueeze(2)

        with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
            u_anchor = backbone.encode_pixels_to_invariant(xb)

        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            # 1. Interface: z_new -> U aligned to frozen backbone's pixel anchor U* + RGB consistency
            u_new = plugin.encode(backbone, zb, src_centers=centers_tr, t_phys=t_phys_tr, align_ctx=ctx_to_tr)
            x_from_new = backbone.decode_invariant_to_pixels(u_new)
            # 2. Endpoint: frozen U* -> z_new + self-cycle from u_new.detach()
            z_rec_anchor = plugin.decode(backbone, u_anchor, tgt_centers=centers_tr, t_phys=t_phys_tr, align_ctx=ctx_from_tr)
            z_rec_self = plugin.decode(backbone, u_new.detach(), tgt_centers=centers_tr, t_phys=t_phys_tr, align_ctx=ctx_from_tr)

        l_ali, cos_u = invariant_align_loss_3d(u_new, u_anchor)
        l_pix = pixel_ground_loss_3d(x_from_new, xb)
        l_dec_a = loss_fn(z_rec_anchor, zb, plugin.endpoint.z_std, cw, t_mask=t_mask_tr)
        l_dec_s = loss_fn(z_rec_self, zb, plugin.endpoint.z_std, cw, t_mask=t_mask_tr)
        loss = 1.0 * l_ali + 0.45 * l_pix + 1.0 * l_dec_a + 0.35 * l_dec_s

        loss.backward()
        torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0)
        opt.step()
        ema.update(plugin)

        torch.npu.synchronize()
        step_times.append(time.time() - ts)
        if (step + 1) % args.log_every == 0 or step == 0 or (step + 1) == args.steps:
            ms = 1000.0 * sum(step_times[-50:]) / max(1, len(step_times[-50:]))
            print(
                f"[Onboard:{new_vae} {step+1:4d}/{args.steps}] lr={lr:.2e} | "
                f"ali={l_ali.item():.3f} (cos={cos_u:.3f}) pix={l_pix.item():.3f} "
                f"decA={l_dec_a.item():.3f} decS={l_dec_s.item():.3f} | {ms:.1f}ms/it",
                flush=True,
            )

    train_sec = time.time() - t0
    tmp = out_dir / f"plugin_{new_vae}_ema.pt.partial"
    torch.save({"vae": new_vae, "config": cfg, "state": ema.state_dict(), "n_samples": n_use, "steps": args.steps}, tmp)
    tmp.rename(out_dir / f"plugin_{new_vae}_ema.pt")
    print(f"[Onboard:{new_vae}] Trained in {train_sec / 60.0:.2f} min! Saved plugin_{new_vae}_ema.pt", flush=True)

    if args.skip_eval:
        return

    del opt, pix_sub, z_sub
    gc.collect()
    torch.npu.empty_cache()

    plugin.load_state_dict(ema.state_dict())
    plugin.eval()
    all_plugins = dict(known_plugins)
    all_plugins[new_vae] = plugin
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    summary: Dict = {
        "new_vae": new_vae,
        "num_samples": n_use,
        "steps": args.steps,
        "train_min": round(train_sec / 60.0, 2),
        "plugin_params": pinfo,
    }

    if is_3d_onboard:
        pairs_3d = [
            (new_vae, "wan21"), ("wan21", new_vae),
            (new_vae, "wan22"), ("wan22", new_vae),
            (new_vae, "cogvideox"), ("cogvideox", new_vae),
            (new_vae, "sd21"), ("sd21", new_vae),
        ]
        print(f"[Onboard Eval:{new_vae}] 8-way ZERO-PAIR transfer on OOD-HR (480x832, 33f)...", flush=True)
        summary["ood_hr_3d"] = evaluate_video_pairs(backbone, all_plugins, pairs_3d, "ood_hr", device, lpips_fn)
        if not args.skip_long_eval:
            print(f"[Onboard Eval:{new_vae}] 4-way ZERO-PAIR transfer on OOD-Long (256x256, 65f)...", flush=True)
            pairs_long = [(new_vae, "wan21"), ("wan21", new_vae), (new_vae, "wan22"), ("cogvideox", new_vae)]
            summary["ood_long_3d"] = evaluate_video_pairs(backbone, all_plugins, pairs_long, "ood_long", device, lpips_fn)
    else:
        pairs_2d = [
            (new_vae, "sd21"), ("sd21", new_vae),
            (new_vae, "sdxl"), ("sdxl", new_vae),
            (new_vae, "wan22"), ("wan22", new_vae),
            (new_vae, "dcae32"), ("dcae32", new_vae),
        ]
        print(f"[Onboard Eval:{new_vae}] 8-way ZERO-PAIR transfer on OOD-1024 (1024x1024)...", flush=True)
        summary["ood_1024_2d"] = evaluate_2d_pairs(backbone, all_plugins, pairs_2d, device, lpips_fn)

    tmp_j = out_dir / f"onboard_{new_vae}_summary.json.partial"
    tmp_j.write_text(json.dumps(summary, indent=2))
    tmp_j.rename(out_dir / f"onboard_{new_vae}_summary.json")
    print(f"[Onboard Eval:{new_vae}] Saved onboard_{new_vae}_summary.json!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["pretrain", "onboard"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pretrain-dir", default="")
    ap.add_argument("--new-vae", default="minimax_h3")
    ap.add_argument("--num-samples", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-vid", type=int, default=2)
    ap.add_argument("--batch-img", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--base-dim", type=int, default=256)
    ap.add_argument("--mid-dim", type=int, default=384)
    ap.add_argument("--invariant-ch", type=int, default=64)
    ap.add_argument("--bound-scale", type=float, default=6.0)
    ap.add_argument("--per-frame-norm", action="store_true")
    ap.add_argument("--self-prob", type=float, default=0.0)
    ap.add_argument("--w-pix", type=float, default=0.6)
    ap.add_argument("--stem-dim", type=int, default=128)
    ap.add_argument("--n-high", type=int, default=3)
    ap.add_argument("--n-mid", type=int, default=3)
    ap.add_argument("--n-attn", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-long-eval", action="store_true")
    ap.add_argument("--video-only", action="store_true")
    args = ap.parse_args()

    if args.mode == "pretrain":
        run_pretrain(args)
    else:
        run_onboard(args)


if __name__ == "__main__":
    main()
