#!/usr/bin/env python3
"""
R6 Experiment A Evaluator (W1 / Q1): Strict 3-Way Controlled Attribution at Compact LoRA r=16
on In-Family Unseen VAEs (FLUX.1 2D 8x,1f & HunyuanVideo 3D 8x,4f; Pure-IO — ZERO host graft confounding!):
  1. Pretrained Frozen W_0 + Compact LoRA (r=16)  -> ~4.2M/VAE (12 VAEs + 53.98M = ~104M total, ~HALF of 196.1M Small Scratch!)
  2. Random Frozen W_rand + Compact LoRA (r=16)   -> ~4.2M/VAE (identical capacity/architecture; strictly isolates pretrained W_0!)
  3. Small Independent Scratch (128/224/64)       -> 16.34M/VAE standalone copy (196.1M across 12 VAEs!)

Evaluates BOTH directions (src -> Wan 2.1 AND Wan 2.1 -> src) in real pixels on authentic paper benchmarks:
  - A1 (FLUX.1 N=50 scarce) & A3 (FLUX.1 Full):
      * Curated-16 native 1024^2 high-frequency stills (Table 13 benchmark)
      * OOD-HR-12 held-out t=0 480x832 frames (Table 15 benchmark)
  - A2 (HunyuanVideo N=50 scarce):
      * OOD-HR-12 held-out 480p,33f clips (Table 2 benchmark) + exact flow_mag inside motion_align!
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, Tuple

warnings.filterwarnings("ignore")

import lpips
import numpy as np
import torch
import torch_npu  # noqa: F401

REPO_ROOT = Path("/cache/zihaohe/uni_latent_backbone")
CL_ROOT = Path("/cache/zihaohe/cross_latent_icml27")
for p in [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(CL_ROOT / "src"), str(CL_ROOT / "scripts")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_fm_v8_parity_suite import atomic_json_write, clear_npu, compute_img_metrics_dual
from eval_phase3_apps_dh import load_curated_image
from train_fm_gate import _load_state_dict_compat, load_fm_foundation
from unilatent.data_3d import (
    VAE_SPECS_3D,
    compute_video_metrics,
    decode_video_latents_bs1,
    load_3d_vae_decoder,
    load_video_cache,
)
from unilatent.data_and_loss import decode_latents_batched, load_vae_decoder_for_eval
from unilatent.model_fm import (
    FMAdapterPlugin,
    FMFoundationBackbone,
    inject_lora_into_module,
    load_lora_state_dict,
    merge_lora_module,
)
from unilatent.model_v3_wan21_8x import u_to_wan21, wan21_to_u
from unilatent.model_v4_sharp import get_v4_temporal_align_ctx


def _r2_score(pred: torch.Tensor, tgt: torch.Tensor) -> float:
    p, t = pred.float(), tgt.float()
    ss_res = float(((p - t) ** 2).sum().item())
    ss_tot = float(((t - t.mean()) ** 2).sum().item())
    return round(1.0 - ss_res / max(ss_tot, 1e-8), 5)


def _load_arbitrary_adapter(
    ckpt_path: Path,
    base_backbone: FMFoundationBackbone,
    device: torch.device,
) -> Tuple[FMAdapterPlugin, torch.nn.Module, torch.nn.Module, dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    v = ck["vae"]
    bd, md, sd = int(cfg["base_dim"]), int(cfg["mid_dim"]), int(cfg["sub_dim"])
    cch = int(cfg.get("canonical_ch", 16))
    r = int(ck.get("lora_rank", 0))
    eff_r = int(ck.get("effective_lora_rank", r))
    unlock_dw = bool(ck.get("unlock_dw_norms", False))

    pl = FMAdapterPlugin(
        VAE_SPECS_3D[v],
        base_dim=bd,
        stem_dim=int(cfg.get("stem_dim", 192)),
        k_t=int(cfg.get("k_t", 5)),
        interface_v2=bool(ck.get("interface_v2", False)),
        bb_mid_dim=md,
        bb_sub_dim=sd,
        graft_enc=str(ck.get("graft_enc", "")),
        graft_dec=str(ck.get("graft_dec", "")),
        center_unlock=bool(ck.get("center_unlock", False)),
        v2_stem_dim=int(ck.get("v2_stem_dim", 192)),
        v2_unet_mid=int(ck.get("v2_unet_mid", 288)),
        graft2x_wide=bool(ck.get("graft2x_wide", False)),
        ltx_wide=bool(ck.get("ltx_wide", False)),
    ).to(device)
    _load_state_dict_compat(pl, ck["plugin_state"])
    pl.eval().requires_grad_(False)

    if r > 0:
        fe_l = copy.deepcopy(base_backbone.f_enc).cpu()
        fd_l = copy.deepcopy(base_backbone.f_dec).cpu()
        inject_lora_into_module(fe_l, rank=r, train_aux_head=False, unlock_dw_norms=unlock_dw)
        inject_lora_into_module(fd_l, rank=r, train_aux_head=False, unlock_dw_norms=unlock_dw)
        load_lora_state_dict(fe_l, ck["lora_enc_state"])
        load_lora_state_dict(fd_l, ck["lora_dec_state"])
        trainable_bb_m = round(
            (sum(t.numel() for t in ck["lora_enc_state"].values()) + sum(t.numel() for t in ck["lora_dec_state"].values())) / 1e6,
            3,
        )
        f_enc = merge_lora_module(fe_l.eval()).to(device).eval().requires_grad_(False)
        f_dec = merge_lora_module(fd_l.eval()).to(device).eval().requires_grad_(False)
    else:
        bb = FMFoundationBackbone(base_dim=bd, mid_dim=md, sub_dim=sd, canonical_ch=cch).cpu()
        f_enc = bb.f_enc
        f_dec = bb.f_dec
        _load_state_dict_compat(f_enc, ck["lora_enc_state"])
        _load_state_dict_compat(f_dec, ck["lora_dec_state"])
        if ck.get("random_frozen_lora", False) and eff_r > 0:
            dum_e = copy.deepcopy(base_backbone.f_enc).cpu()
            dum_d = copy.deepcopy(base_backbone.f_dec).cpu()
            inject_lora_into_module(dum_e, rank=eff_r, train_aux_head=False, unlock_dw_norms=unlock_dw)
            inject_lora_into_module(dum_d, rank=eff_r, train_aux_head=False, unlock_dw_norms=unlock_dw)
            trainable_bb_m = round(
                (sum(p.numel() for p in dum_e.parameters() if p.requires_grad) + sum(p.numel() for p in dum_d.parameters() if p.requires_grad)) / 1e6,
                3,
            )
            del dum_e, dum_d
        else:
            trainable_bb_m = round(
                (sum(p.numel() for p in f_enc.parameters()) + sum(p.numel() for p in f_dec.parameters())) / 1e6,
                3,
            )
        f_enc = f_enc.to(device).eval().requires_grad_(False)
        f_dec = f_dec.to(device).eval().requires_grad_(False)

    meta = {
        "ckpt": ckpt_path.name,
        "vae": v,
        "base_dim": bd,
        "mid_dim": md,
        "sub_dim": sd,
        "lora_rank_eff": eff_r,
        "cold_start": bool(ck.get("cold_start", False)),
        "cold_start_full": bool(ck.get("cold_start_full", False)),
        "random_frozen_lora": bool(ck.get("random_frozen_lora", False)),
        "trainable_bb_both_M": trainable_bb_m,
        "io_both_M": round((sum(p.numel() for p in pl.interface.parameters()) + sum(p.numel() for p in pl.endpoint.parameters())) / 1e6, 3),
        "steps": ck.get("steps"),
        "train_min": ck.get("train_min"),
    }
    return pl, f_enc, f_dec, meta


@torch.no_grad()
def _eval_flux_split(
    pl: FMAdapterPlugin,
    f_enc: torch.nn.Module,
    f_dec: torch.nn.Module,
    gt: torch.Tensor,
    z_flx: torch.Tensor,
    z_w21: torch.Tensor,
    ad_w21,
    ad_flx,
    ora_w21: torch.Tensor,
    ora_flx: torch.Tensor,
    lp_alex: lpips.LPIPS,
    lp_vgg: lpips.LPIPS,
    device: torch.device,
) -> dict:
    n_img = gt.shape[0]
    u_gt = wan21_to_u(z_w21.unsqueeze(2)).squeeze(2)
    u_preds, zf_preds = [], []
    for i in range(n_img):
        zf_i = z_flx[i : i + 1].unsqueeze(2).to(device, dtype=torch.bfloat16)
        ui = u_gt[i : i + 1].unsqueeze(2).to(device, dtype=torch.bfloat16)
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            u_hat = pl.encode(f_enc, zf_i, t_phys=1, align_ctx=None)
            zf_hat = pl.decode(f_dec, ui, t_phys=1, align_ctx=None)
        u_preds.append(u_hat[:, :, 0].float().cpu())
        zf_preds.append(zf_hat[:, :, 0].float().cpu())

    u_pred_all = torch.cat(u_preds, dim=0)
    zf_pred_all = torch.cat(zf_preds, dim=0)
    zw_pred_all = u_to_wan21(u_pred_all.unsqueeze(2)).squeeze(2)

    enc_r2 = _r2_score(u_pred_all, u_gt)
    dec_r2 = _r2_score(zf_pred_all, z_flx)

    rec_f2w = decode_latents_batched(ad_w21, zw_pred_all, batch_size=1)
    m_f2w_gt = compute_img_metrics_dual(rec_f2w, gt, lp_alex, lp_vgg, device)
    m_f2w_or = compute_img_metrics_dual(rec_f2w, ora_w21, lp_alex, lp_vgg, device)

    rec_w2f = decode_latents_batched(ad_flx, zf_pred_all, batch_size=1)
    m_w2f_gt = compute_img_metrics_dual(rec_w2f, gt, lp_alex, lp_vgg, device)
    m_w2f_or = compute_img_metrics_dual(rec_w2f, ora_flx, lp_alex, lp_vgg, device)

    del rec_f2w, rec_w2f
    clear_npu()
    return {
        "n_images": int(n_img),
        "enc_r2": enc_r2,
        "dec_r2": dec_r2,
        "flux1_to_wan21": {"vs_gt": m_f2w_gt, "vs_oracle": m_f2w_or},
        "wan21_to_flux1": {"vs_gt": m_w2f_gt, "vs_oracle": m_w2f_or},
    }


@torch.no_grad()
def _prepare_flux_eval_splits(ad_w21, ad_flx, device: torch.device) -> Dict[str, dict]:
    splits = {}
    # 1. Curated-16 native 1024^2 stills (Table 13 exact benchmark)
    img_paths = sorted((CL_ROOT / "curated_v8" / "media" / "images").glob("*.jpg"))
    gt16 = torch.cat([load_curated_image(p, (1024, 1024)) for p in img_paths], dim=0).float()
    zf16 = torch.cat([ad_flx.encode_raw(gt16[i : i + 1].unsqueeze(2).to(device, dtype=torch.bfloat16))[:, :, 0].float().cpu() for i in range(gt16.shape[0])], dim=0)
    zw16 = torch.cat([ad_w21.encode_raw(gt16[i : i + 1].unsqueeze(2).to(device, dtype=torch.bfloat16))[:, :, 0].float().cpu() for i in range(gt16.shape[0])], dim=0)
    ora_w16 = decode_latents_batched(ad_w21, zw16, batch_size=1)
    ora_f16 = decode_latents_batched(ad_flx, zf16, batch_size=1)
    splits["curated16_1024"] = {"gt": gt16, "flux1": zf16, "wan21": zw16, "ora_w21": ora_w16, "ora_flx": ora_f16}
    clear_npu()

    # 2. OOD-HR-12 held-out t=0 480x832 frames (Table 15 exact benchmark)
    c3 = load_video_cache(["wan21"], split="ood_hr", load_pixels=True)
    gt12 = c3["pixels"][:, :, 0].float()
    zf12 = torch.cat([ad_flx.encode_raw(gt12[i : i + 1].unsqueeze(2).to(device, dtype=torch.bfloat16))[:, :, 0].float().cpu() for i in range(gt12.shape[0])], dim=0)
    zw12 = torch.cat([ad_w21.encode_raw(gt12[i : i + 1].unsqueeze(2).to(device, dtype=torch.bfloat16))[:, :, 0].float().cpu() for i in range(gt12.shape[0])], dim=0)
    ora_w12 = decode_latents_batched(ad_w21, zw12, batch_size=1)
    ora_f12 = decode_latents_batched(ad_flx, zf12, batch_size=1)
    splits["oodhr12_480x832"] = {"gt": gt12, "flux1": zf12, "wan21": zw12, "ora_w21": ora_w12, "ora_flx": ora_f12}
    del c3
    clear_npu()
    return splits


@torch.no_grad()
def eval_hunyuan_variant(
    tag: str,
    ckpt_path: Path,
    base_backbone: FMFoundationBackbone,
    c3: Dict[str, torch.Tensor],
    ad_w21,
    ad_hy,
    ora_w21: torch.Tensor,
    ora_hy: torch.Tensor,
    lp_alex: lpips.LPIPS,
    lp_vgg: lpips.LPIPS,
    device: torch.device,
) -> dict:
    pl, f_enc, f_dec, meta = _load_arbitrary_adapter(ckpt_path, base_backbone, device)
    gt = c3["pixels"][:, :, :33].float()
    n_clip = gt.shape[0]
    z_hy = c3["hunyuan"]
    z_w21 = c3["wan21"]
    u_gt = wan21_to_u(z_w21)
    ctx_to = get_v4_temporal_align_ctx("hunyuan", "to_canon", 33, device, k_t=5)
    ctx_from = get_v4_temporal_align_ctx("hunyuan", "from_canon", 33, device, k_t=5)

    u_preds, zh_preds, f_mags = [], [], []
    for i in range(n_clip):
        zh_i = z_hy[i : i + 1].to(device, dtype=torch.bfloat16)
        ui = u_gt[i : i + 1].to(device, dtype=torch.bfloat16)
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            iface_out = pl.interface.forward_pre(zh_i, t_phys=33, align_ctx=ctx_to)
            f_mags.append(float(iface_out[2].float().item()))
            u_hat = pl.encode(f_enc, zh_i, t_phys=33, align_ctx=ctx_to)
            zh_hat = pl.decode(f_dec, ui, t_phys=33, align_ctx=ctx_from)
        u_preds.append(u_hat.float().cpu())
        zh_preds.append(zh_hat.float().cpu())

    u_pred_all = torch.cat(u_preds, dim=0)
    zh_pred_all = torch.cat(zh_preds, dim=0)
    zw_pred_all = u_to_wan21(u_pred_all)

    enc_r2 = _r2_score(u_pred_all, u_gt)
    dec_r2 = _r2_score(zh_pred_all, z_hy)
    flow_mag = round(float(np.mean(f_mags)), 4)

    rec_h2w = decode_video_latents_bs1(ad_w21, zw_pred_all, t_phys=33)[:, :, :33]
    ma_h2w = compute_video_metrics(rec_h2w, gt, lp_alex)
    mv_h2w = compute_video_metrics(rec_h2w, gt, lp_vgg)
    mo_h2w = compute_video_metrics(rec_h2w, ora_w21, lp_alex)

    rec_w2h = decode_video_latents_bs1(ad_hy, zh_pred_all, t_phys=33)[:, :, :33]
    ma_w2h = compute_video_metrics(rec_w2h, gt, lp_alex)
    mv_w2h = compute_video_metrics(rec_w2h, gt, lp_vgg)
    mo_w2h = compute_video_metrics(rec_w2h, ora_hy, lp_alex)

    del pl, f_enc, f_dec, rec_h2w, rec_w2h
    clear_npu()

    def _pack(ma, mv, mo):
        return {
            "psnr_gt": round(float(ma["psnr"]), 2),
            "psnr_ora": round(float(mo["psnr"]), 2),
            "ssim": round(float(ma["ssim"]), 4),
            "tpsnr": round(float(ma["tpsnr"]), 2),
            "lpips_alex": round(float(ma["lpips"]), 4),
            "lpips_vgg": round(float(mv["lpips"]), 4),
        }

    m_h2w = _pack(ma_h2w, mv_h2w, mo_h2w)
    m_w2h = _pack(ma_w2h, mv_w2h, mo_w2h)
    out = {
        **meta,
        "enc_r2": enc_r2,
        "dec_r2": dec_r2,
        "flow_mag": flow_mag,
        "hunyuan_to_wan21": m_h2w,
        "wan21_to_hunyuan": m_w2h,
    }
    print(
        f"  [{tag:20s}] BB={meta['trainable_bb_both_M']:.2f}M flow={flow_mag:.4f} | "
        f"HY->W21: {m_h2w['psnr_gt']:.2f}dB / tP {m_h2w['tpsnr']:.2f} / LP {m_h2w['lpips_alex']:.4f} | "
        f"W21->HY: {m_w2h['psnr_gt']:.2f}dB / tP {m_w2h['tpsnr']:.2f} / LP {m_w2h['lpips_alex']:.4f}",
        flush=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "a1", "a2", "a3"], default="all")
    args = ap.parse_args()

    device = torch.device("npu:0")
    out_dir = REPO_ROOT / "runs/r6_w1_w3"
    out_json = out_dir / "expA_w1_compact_transfer.json"
    res = json.loads(out_json.read_text()) if out_json.exists() else {}

    base_backbone, _, _ = load_fm_foundation(REPO_ROOT / "runs/fm_backbone", device=torch.device("cpu"))
    lp_alex = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    lp_vgg = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)

    # A1 (FLUX.1 N=50) & A3 (FLUX.1 Full)
    flux_groups = []
    if args.only in ("all", "a1"):
        flux_groups.append((
            "a1_flux1_n50_pureio",
            [
                ("w0_r16", out_dir / "expA_flux1_n50_w0_r16.pt"),
                ("wrand_r16", out_dir / "expA_flux1_n50_wrand_r16.pt"),
                ("small_scratch_16m", out_dir / "expA_flux1_n50_smallscratch.pt"),
            ],
        ))
    if args.only in ("all", "a3"):
        flux_groups.append((
            "a3_flux1_full_pureio",
            [
                ("w0_r16", out_dir / "expA_flux1_full_w0_r16.pt"),
                ("wrand_r16", out_dir / "expA_flux1_full_wrand_r16.pt"),
                ("small_scratch_16m", out_dir / "expA_flux1_full_smallscratch.pt"),
            ],
        ))

    if flux_groups and any(p.exists() for _, items in flux_groups for _, p in items):
        ad_w21 = load_3d_vae_decoder("wan21", device=device, dtype=torch.bfloat16)
        ad_w21.model.requires_grad_(False).eval()
        ad_flx = load_vae_decoder_for_eval("flux1", device=device, dtype=torch.bfloat16)
        ad_flx.model.requires_grad_(False).eval()
        splits = _prepare_flux_eval_splits(ad_w21, ad_flx, device)

        for gname, items in flux_groups:
            print(f"\n=== Evaluating {gname} (Curated-16 1024^2 + OOD-HR-12 480x832) ===", flush=True)
            res.setdefault(gname, {})
            for tag, p in items:
                if not p.exists():
                    print(f"  [SKIP] Missing {p}", flush=True)
                    continue
                pl, f_enc, f_dec, meta = _load_arbitrary_adapter(p, base_backbone, device)
                entry = {**meta}
                for sname, sp in splits.items():
                    entry[sname] = _eval_flux_split(
                        pl, f_enc, f_dec, sp["gt"], sp["flux1"], sp["wan21"],
                        ad_w21, ad_flx, sp["ora_w21"], sp["ora_flx"], lp_alex, lp_vgg, device
                    )
                del pl, f_enc, f_dec
                clear_npu()
                c16 = entry["curated16_1024"]
                o12 = entry["oodhr12_480x832"]
                print(
                    f"  [{tag:18s}] BB={meta['trainable_bb_both_M']:.2f}M | "
                    f"Cur16 F->W:{c16['flux1_to_wan21']['vs_gt']['psnr']:.2f}/LP{c16['flux1_to_wan21']['vs_gt']['lpips']:.4f} "
                    f"W->F:{c16['wan21_to_flux1']['vs_gt']['psnr']:.2f}/LP{c16['wan21_to_flux1']['vs_gt']['lpips']:.4f} | "
                    f"OOD12 F->W:{o12['flux1_to_wan21']['vs_gt']['psnr']:.2f} W->F:{o12['wan21_to_flux1']['vs_gt']['psnr']:.2f}",
                    flush=True,
                )
                res[gname][tag] = entry
                atomic_json_write(res, out_json)

        del ad_w21, ad_flx, splits
        clear_npu()

    # A2 (HunyuanVideo N=50)
    if args.only in ("all", "a2"):
        hy_items = [
            ("w0_r16", out_dir / "expA_hunyuan_n50_w0_r16.pt"),
            ("wrand_r16", out_dir / "expA_hunyuan_n50_wrand_r16.pt"),
            ("small_scratch_16m", out_dir / "expA_hunyuan_n50_smallscratch.pt"),
        ]
        if any(p.exists() for _, p in hy_items):
            print("\n=== Evaluating a2_hunyuan_n50_pureio (12 x 480p OOD-HR) ===", flush=True)
            c3 = load_video_cache(["hunyuan", "wan21"], split="ood_hr", load_pixels=True)
            ad_w21 = load_3d_vae_decoder("wan21", device=device, dtype=torch.bfloat16)
            ad_w21.model.requires_grad_(False).eval()
            ad_hy = load_3d_vae_decoder("hunyuan", device=device, dtype=torch.bfloat16)
            ad_hy.model.requires_grad_(False).eval()
            ora_w21 = decode_video_latents_bs1(ad_w21, c3["wan21"], t_phys=33)[:, :, :33]
            ora_hy = decode_video_latents_bs1(ad_hy, c3["hunyuan"], t_phys=33)[:, :, :33]

            res.setdefault("a2_hunyuan_n50_pureio", {})
            for tag, p in hy_items:
                if p.exists():
                    res["a2_hunyuan_n50_pureio"][tag] = eval_hunyuan_variant(
                        tag, p, base_backbone, c3, ad_w21, ad_hy, ora_w21, ora_hy, lp_alex, lp_vgg, device
                    )
                    atomic_json_write(res, out_json)
                else:
                    print(f"  [SKIP] Missing {p}", flush=True)

            del ad_w21, ad_hy, ora_w21, ora_hy, c3
            clear_npu()

    print(f"\n[DONE] Saved Exp A results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
