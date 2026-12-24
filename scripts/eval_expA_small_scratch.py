#!/usr/bin/env python3
"""
Exp A Evaluator: Parameter-Matched Small Independent Scratch Backbone (base_dim=128, mid_dim=224, sub_dim=64 -> 8.17M enc)
vs. Frozen 26.99M Shared Backbone + 7.84M LoRA r=64 on MiniMax-H3 -> Wan 2.1 (1-hop 480p & 65f) and 0-shot 2-hop (H3 -> W22, H3 -> HY).
Supports arbitrary `ck["config"]["base_dim"]` for the encoder while plugging canonical `u` directly into the exact frozen V8Runtime decoders!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Dict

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

from eval_fm_v8_parity_suite import V8Runtime, atomic_json_write, clear_npu
from eval_w3_ablations import _eval_video_full
from train_fm_gate import GRAFT_ENC_3D_WAN4X, _load_state_dict_compat
from unilatent.data_3d import VAE_SPECS_3D, decode_video_latents_bs1, load_3d_vae_decoder, load_video_cache
from unilatent.model_fm import FMAdapterPlugin, FMFoundationBackbone, prepare_h3_graft_vae
from unilatent.model_v4_sharp import get_v4_temporal_align_ctx


@torch.no_grad()
def eval_small_scratch_ckpt(
    tag: str,
    ckpt_path: Path,
    c3_hr: Dict[str, torch.Tensor],
    c3_long: Dict[str, torch.Tensor],
    lp_alex: lpips.LPIPS,
    lp_vgg: lpips.LPIPS,
    device: torch.device,
) -> Dict:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    bd, md, sd = int(cfg["base_dim"]), int(cfg["mid_dim"]), int(cfg["sub_dim"])
    graft_enc = str(ck.get("graft_enc", ""))
    bb = FMFoundationBackbone(
        base_dim=bd, mid_dim=md, sub_dim=sd, canonical_ch=int(cfg.get("canonical_ch", 16))
    ).to(device)
    f_enc = bb.f_enc
    _load_state_dict_compat(f_enc, ck["lora_enc_state"])
    f_enc.eval().requires_grad_(False)

    pl = FMAdapterPlugin(
        VAE_SPECS_3D["minimax_h3"],
        base_dim=bd,
        stem_dim=int(cfg.get("stem_dim", 192)),
        k_t=int(cfg.get("k_t", 5)),
        interface_v2=bool(ck.get("interface_v2", False)),
        bb_mid_dim=md,
        bb_sub_dim=sd,
        graft_enc=graft_enc,
        graft_dec=str(ck.get("graft_dec", "")),
        center_unlock=bool(ck.get("center_unlock", False)),
        v2_stem_dim=int(ck.get("v2_stem_dim", 192)),
        v2_unet_mid=int(ck.get("v2_unet_mid", 288)),
        graft2x_wide=bool(ck.get("graft2x_wide", False)),
        ltx_wide=bool(ck.get("ltx_wide", False)),
    ).to(device)
    _load_state_dict_compat(pl, ck["plugin_state"])
    pl.eval().requires_grad_(False)

    bb_enc_m = round(sum(p.numel() for p in f_enc.parameters()) / 1e6, 3)
    iface_m = round(sum(p.numel() for p in pl.interface.parameters()) / 1e6, 3)
    print(f"\n=== Evaluating Exp A [{tag}] ({ckpt_path.name}): dim=({bd},{md},{sd}), f_enc={bb_enc_m}M, iface={iface_m}M, graft={graft_enc or 'Pure-IO'} ===", flush=True)

    ad_h3 = ad_w21 = None
    if graft_enc:
        ad_h3 = load_3d_vae_decoder("minimax_h3", device=device, dtype=torch.bfloat16)
        if graft_enc in ("h3_vit18", "h3_vit18_wan4x_t2"):
            prepare_h3_graft_vae(ad_h3, k_layers=18, trim_unused=True)
        pl.attach_graft_vae(ad_h3)
        if graft_enc in GRAFT_ENC_3D_WAN4X:
            ad_w21 = load_3d_vae_decoder("wan21", device=device, dtype=torch.bfloat16)
            ad_w21.model.requires_grad_(False).eval()
            pl.attach_anchor_vae(ad_w21)

    def _safe_ctx(t_phys: int):
        try:
            return get_v4_temporal_align_ctx("minimax_h3", "to_canon", t_phys=t_phys, device=device)
        except Exception:
            return None

    n_hr = c3_hr["pixels"].shape[0]
    n_lg = c3_long["pixels"].shape[0]
    gt_hr = c3_hr["pixels"][:n_hr, :, :33].float()
    gt_lg = c3_long["pixels"][:n_lg, :, :65].float()

    ctx_33 = _safe_ctx(33)
    ctx_65 = _safe_ctx(65)
    u_hr_list, u_lg_list = [], []
    for i in range(n_hr):
        z5 = c3_hr["minimax_h3"][i : i + 1].to(device, dtype=torch.bfloat16)
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            u_hr_list.append(pl.encode(f_enc, z5, t_phys=33, align_ctx=ctx_33).float().cpu())
    for i in range(n_lg):
        z5 = c3_long["minimax_h3"][i : i + 1].to(device, dtype=torch.bfloat16)
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            u_lg_list.append(pl.encode(f_enc, z5, t_phys=65, align_ctx=ctx_65).float().cpu())
    u_hr = torch.cat(u_hr_list, dim=0)
    u_lg = torch.cat(u_lg_list, dim=0)

    # Clean up encoder & host VAEs before loading V8Runtime for 1-hop unnorm + 2-hop decoding
    del pl, f_enc, bb, ad_h3, ad_w21
    clear_npu()

    # Load V8Runtime with exact frozen wan21 (identity unnorm), wan22, hunyuan decoders
    specs = [
        f"wan22={REPO_ROOT / 'runs/fm_adapters_v85/adapter_fm_wan22_ema.pt'}",
        f"hunyuan={REPO_ROOT / 'runs/fm_adapters_v8/adapter_fm_hunyuan_ema.pt'}",
    ]
    rt = V8Runtime(REPO_ROOT / "runs/fm_backbone", specs, device)
    _orig_get_ctx = rt.get_ctx
    def _safe_rt_ctx(vae: str, direction: str, t_phys: int):
        try:
            return _orig_get_ctx(vae, direction, t_phys)
        except Exception:
            return None
    rt.get_ctx = _safe_rt_ctx

    preds_hr: Dict[str, torch.Tensor] = {}
    preds_lg: Dict[str, torch.Tensor] = {}
    preds_hr["h3->wan21"] = torch.cat([rt.decode_u("wan21", u_hr[i : i + 1].to(device, dtype=torch.bfloat16), t_phys=33).float().cpu() for i in range(n_hr)], dim=0)
    preds_lg["h3->wan21"] = torch.cat([rt.decode_u("wan21", u_lg[i : i + 1].to(device, dtype=torch.bfloat16), t_phys=65).float().cpu() for i in range(n_lg)], dim=0)

    for tgt_2h in ("wan22", "hunyuan"):
        rt.attach_only([tgt_2h], for_3d=True)
        preds_hr[f"h3->{tgt_2h}"] = torch.cat(
            [rt.decode_u(tgt_2h, u_hr[i : i + 1].to(device, dtype=torch.bfloat16), t_phys=33).float().cpu() for i in range(n_hr)], dim=0
        )
        rt.detach_all_grafts()

    rt.offload_to_cpu()
    del rt
    clear_npu()

    res: Dict = {
        "ckpt": ckpt_path.name,
        "base_dim": bd,
        "mid_dim": md,
        "sub_dim": sd,
        "bb_enc_M": bb_enc_m,
        "iface_enc_M": iface_m,
        "total_enc_M": round(bb_enc_m + iface_m, 3),
        "graft_enc": graft_enc or "Pure-IO",
        "steps": ck.get("steps"),
        "train_min": ck.get("train_min"),
        "hr_480p_33f": {},
        "long_256p_65f": {},
    }

    for tgt_vae, rkeys_hr, rkeys_lg in [
        ("wan21", ["h3->wan21"], ["h3->wan21"]),
        ("wan22", ["h3->wan22"], []),
        ("hunyuan", ["h3->hunyuan"], []),
    ]:
        ad = load_3d_vae_decoder(tgt_vae, device=device, dtype=torch.bfloat16)
        ad.model.requires_grad_(False).eval()
        for rk in rkeys_hr:
            rec = decode_video_latents_bs1(ad, preds_hr[rk], t_phys=33)[:, :, :33]
            res["hr_480p_33f"][rk] = _eval_video_full(rec, gt_hr, lp_alex, lp_vgg)
            m = res["hr_480p_33f"][rk]
            print(f"  [{tag:16s} 480p {rk:11s}] PSNR={m['psnr']:.2f}+-{m['psnr_std']:.2f} (f0-8={m['f0_f8_psnr']:.2f}) tP={m['tpsnr']:.2f} SS={m['ssim']:.4f} Alex={m['lpips']:.4f} VGG={m['lpips_vgg']:.4f}", flush=True)
        for rk in rkeys_lg:
            rec = decode_video_latents_bs1(ad, preds_lg[rk], t_phys=65)[:, :, :65]
            res["long_256p_65f"][rk] = _eval_video_full(rec, gt_lg, lp_alex, lp_vgg)
            m = res["long_256p_65f"][rk]
            print(f"  [{tag:16s}  65f {rk:11s}] PSNR={m['psnr']:.2f}+-{m['psnr_std']:.2f} (f0-8={m['f0_f8_psnr']:.2f}) tP={m['tpsnr']:.2f} Alex={m['lpips']:.4f}", flush=True)
        del ad
        clear_npu()
    return res


def main() -> None:
    device = torch.device("npu:0")
    abl_dir = REPO_ROOT / "runs/w3_ablations"
    out_json = REPO_ROOT / "runs/r2_ac_hardening/expA_small_scratch_q1.json"

    lp_alex = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    lp_vgg = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)
    c3_hr = load_video_cache(["minimax_h3", "wan21"], split="ood_hr", load_pixels=True)
    c3_long = load_video_cache(["minimax_h3", "wan21"], split="ood_long", load_pixels=True)

    all_res = {}
    for tag, fname in [
        ("enc_graft_small8m", "w3_enc_small8m.pt"),
        ("enc_pio_small8m", "w3_enc_pio_small8m.pt"),
    ]:
        ck = abl_dir / fname
        if ck.exists():
            all_res[tag] = eval_small_scratch_ckpt(tag, ck, c3_hr, c3_long, lp_alex, lp_vgg, device)
            atomic_json_write(all_res, out_json)
        else:
            print(f"[SKIP] Missing {ck}", flush=True)

    print(f"\n[DONE] Saved Exp A results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
