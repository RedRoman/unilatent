#!/usr/bin/env python3
"""
Builds local FLUX.1 <-> Wan 2.1 512^2 training/val paired caches on 30533 directly from
already-staged real tr512_flux1_s00..01.pt & val512_flux1.pt shards using local flux1_vae + Wan2.1_VAE.
Zero network transfer; runs in ~2.5 min on one 910B3 NPU.
"""
from __future__ import annotations

import gc
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import torch
import torch_npu  # noqa: F401

REPO_ROOT = Path("/cache/zihaohe/uni_latent_backbone")
CL_ROOT = Path("/cache/zihaohe/cross_latent_icml27")
for p in [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(CL_ROOT / "src"), str(CL_ROOT / "scripts")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from unilatent.data_3d import load_3d_vae_decoder
from unilatent.data_and_loss import load_vae_decoder_for_eval


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    device = torch.device("npu:0")
    d_2d = CL_ROOT / "data_cache_2d"
    d_w21 = REPO_ROOT / "data_cache_wan21_2d"
    d_2d.mkdir(parents=True, exist_ok=True)
    d_w21.mkdir(parents=True, exist_ok=True)

    p_tr_f = d_2d / "train_flux1.pt"
    p_tr_px = d_2d / "train_pixels_512.pt"
    p_tr_w = d_w21 / "train_wan21_512.pt"
    p_va_f = d_2d / "val_flux1.pt"
    p_va_px = d_2d / "val_pixels_512.pt"
    p_va_w = d_w21 / "val512_wan21.pt"
    if all(p.exists() for p in (p_tr_f, p_tr_px, p_tr_w, p_va_f, p_va_px, p_va_w)):
        print("[CACHE-2D] All FLUX.1 <-> Wan 2.1 512^2 caches already exist; skipping.", flush=True)
        return

    v8_2d = CL_ROOT / "data_cache_v8" / "2d"
    s0 = torch.load(v8_2d / "tr512_flux1_s00.pt", map_location="cpu", weights_only=True)
    s1 = torch.load(v8_2d / "tr512_flux1_s01.pt", map_location="cpu", weights_only=True)
    z_tr_f = torch.cat([s0, s1], dim=0)[:1024].to(torch.float16).contiguous()
    z_va_f = torch.load(v8_2d / "val512_flux1.pt", map_location="cpu", weights_only=True)[:32].to(torch.float16).contiguous()
    del s0, s1
    print(f"[CACHE-2D] Source FLUX.1 shards: train={tuple(z_tr_f.shape)}, val={tuple(z_va_f.shape)}", flush=True)

    ad_flx = load_vae_decoder_for_eval("flux1", device=device, dtype=torch.bfloat16)
    ad_flx.model.requires_grad_(False).eval()

    def _decode_batched(z_in: torch.Tensor, bs: int = 8) -> torch.Tensor:
        outs = []
        for i in range(0, z_in.shape[0], bs):
            zb = z_in[i : i + bs].to(device, dtype=torch.bfloat16)
            xb = ad_flx.decode_raw(zb).clamp(-1.0, 1.0)
            if xb.ndim == 5:
                xb = xb[:, :, 0]
            outs.append(xb.to(torch.float16).cpu())
        return torch.cat(outs, dim=0).contiguous()

    px_tr = _decode_batched(z_tr_f, bs=8)
    px_va = _decode_batched(z_va_f, bs=8)
    del ad_flx
    gc.collect()
    torch.npu.empty_cache()
    print(f"[CACHE-2D] Decoded FLUX.1 -> 512^2 pixels in {time.time() - t0:.1f}s: train={tuple(px_tr.shape)}, val={tuple(px_va.shape)}", flush=True)

    ad_w21 = load_3d_vae_decoder("wan21", device=device, dtype=torch.bfloat16)
    ad_w21.model.requires_grad_(False).eval()

    def _encode_wan21(px_in: torch.Tensor, bs: int = 8) -> torch.Tensor:
        outs = []
        for i in range(0, px_in.shape[0], bs):
            xb = px_in[i : i + bs].unsqueeze(2).to(device, dtype=torch.bfloat16)
            zb = ad_w21.encode_raw(xb)[:, :, 0]
            outs.append(zb.to(torch.float16).cpu())
        return torch.cat(outs, dim=0).contiguous()

    z_tr_w = _encode_wan21(px_tr, bs=8)
    z_va_w = _encode_wan21(px_va, bs=8)
    del ad_w21
    gc.collect()
    torch.npu.empty_cache()
    print(f"[CACHE-2D] Encoded Wan 2.1 512^2 latents in {time.time() - t0:.1f}s: train={tuple(z_tr_w.shape)}, val={tuple(z_va_w.shape)}", flush=True)

    for obj, path in [
        (z_tr_f, p_tr_f),
        (px_tr, p_tr_px),
        (z_tr_w, p_tr_w),
        (z_va_f, p_va_f),
        (px_va, p_va_px),
        (z_va_w, p_va_w),
    ]:
        tmp = path.with_suffix(".pt.partial")
        torch.save(obj, tmp)
        tmp.rename(path)

    print(f"[CACHE-2D] DONE in {time.time() - t0:.1f}s -> {d_2d} & {d_w21}", flush=True)


if __name__ == "__main__":
    main()
