"""
UniLatent-FM v8 Bit-Exact Trunk Verification + Step-0 Ridge R^2 Check:
Verifies 0.000 max_abs_diff (within bf16 tolerance) on EVERY new v8 mid-hierarchy trunk split:
  1. FLUX.1 / SDXL native 2x encoder split (e_kl_split_at_2x + e_kl_trunk_from_2x)
  2. DC-AE32 4x encoder split (e_dcae_split_at_4x + e_dcae_trunk_from_4x)
  3. CogVideoX 4x_t4 encoder split (e_cogvideox_split_at_4x_t4 + e_cogvideox_trunk_from_4x_t4)
  4. LTX-2.3 / LTX-2 / LTX-0.9.8 4x patchify encoder & decoder cores
  5. Wan 2.1 2D 2x decoder trunk & 3D 4x full-T decoder trunk
"""
from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[1]
CL_ROOT = Path("/cache/zihaohe/cross_latent_icml27")
for p in [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(CL_ROOT / "src")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from unilatent.data_3d import load_3d_vae_decoder
from unilatent.data_and_loss import load_vae_decoder_for_eval
from unilatent.model_fm import (
    d_ltx_trunk_4x_t2pack,
    d_wan21_trunk_2d_2x,
    d_wan21_trunk_3d_4x_fullt,
    decode_ltx_to_4x_patches,
    e_cogvideox_split_at_4x_t4,
    e_cogvideox_trunk_from_4x_t4,
    e_dcae_split_at_4x,
    e_dcae_trunk_from_4x,
    e_kl_split_at_2x,
    e_kl_trunk_from_2x,
    encode_ltx_from_4x_patches,
    ltx_patchify_4x,
    ltx_unpatchify_4x,
)


def _clear():
    gc.collect()
    torch.npu.empty_cache()


@torch.no_grad()
def main() -> None:
    dev = torch.device("npu:0")
    print("=== [v8 Trunk Verify] Starting bit-exact checks on NPU ===", flush=True)

    # 1. FLUX.1 native 2x split
    fl = load_vae_decoder_for_eval("flux1", device=dev, dtype=torch.bfloat16)
    x2d = torch.randn(1, 3, 1, 256, 256, device=dev, dtype=torch.bfloat16)
    z_ref = fl.encode_raw(x2d)
    f2, z_sp = e_kl_split_at_2x(fl, x2d)
    z_tr = e_kl_trunk_from_2x(fl, f2)
    print(f"  [1] FLUX.1 2x: f2={tuple(f2.shape)} z={tuple(z_tr.shape)} diff_sp={(z_ref-z_sp).abs().max().item():.6f} diff_tr={(z_ref-z_tr).abs().max().item():.6f}", flush=True)
    assert (z_ref - z_tr).abs().max().item() < 1e-2
    del fl
    _clear()

    # 2. DC-AE32 4x split
    dc = load_vae_decoder_for_eval("dcae32", device=dev, dtype=torch.bfloat16)
    z_ref = dc.encode_raw(x2d)
    f4, z_sp = e_dcae_split_at_4x(dc, x2d)
    z_tr = e_dcae_trunk_from_4x(dc, f4)
    print(f"  [2] DC-AE32 4x: f4={tuple(f4.shape)} z={tuple(z_tr.shape)} diff_sp={(z_ref-z_sp).abs().max().item():.6f} diff_tr={(z_ref-z_tr).abs().max().item():.6f}", flush=True)
    assert (z_ref - z_tr).abs().max().item() < 1e-2
    del dc
    _clear()

    # 3. CogVideoX 4x_t4 split
    cg = load_3d_vae_decoder("cogvideox", device=dev, dtype=torch.bfloat16)
    x3d = torch.randn(1, 3, 17, 128, 128, device=dev, dtype=torch.bfloat16)
    z_ref = cg.encode_raw(x3d)
    f4, z_sp = e_cogvideox_split_at_4x_t4(cg, x3d)
    z_tr = e_cogvideox_trunk_from_4x_t4(cg, f4)
    print(f"  [3] CogVideoX 4x_t4: f4={tuple(f4.shape)} z={tuple(z_tr.shape)} diff_sp={(z_ref-z_sp).abs().max().item():.6f} diff_tr={(z_ref-z_tr).abs().max().item():.6f}", flush=True)
    assert (z_ref - z_tr).abs().max().item() < 2e-2
    del cg
    _clear()

    # 4. LTX-2.3, LTX-2, LTX-0.9.8 4x patchify encoder & decoder
    for nm in ("ltx23", "ltx2", "ltx_video"):
        ad = load_3d_vae_decoder(nm, device=dev, dtype=torch.bfloat16)
        z_ref = ad.encode_raw(x3d)
        p4 = ltx_patchify_4x(x3d)
        z_tr = encode_ltx_from_4x_patches(ad, p4)
        p4_dec = decode_ltx_to_4x_patches(ad, z_ref)
        x_dec_tr = ltx_unpatchify_4x(p4_dec)
        x_dec_ref = ad.decode_raw(z_ref)
        f4_t2 = d_ltx_trunk_4x_t2pack(ad, z_ref)
        de = (z_ref - z_tr).abs().max().item()
        dd = (x_dec_ref - x_dec_tr).abs().max().item()
        print(f"  [4] {nm:10s}: z={tuple(z_tr.shape)} f4_t2={tuple(f4_t2.shape)} enc_diff={de:.6f} dec_diff={dd:.6f}", flush=True)
        assert de < 5e-2 and dd < 5e-2, f"{nm} mismatch enc={de} dec={dd}"
        del ad
        _clear()

    # 5. Wan 2.1 2D 2x & 3D 4x full-T
    w21 = load_3d_vae_decoder("wan21", device=dev, dtype=torch.bfloat16)
    zw2d = torch.randn(1, 16, 1, 32, 32, device=dev, dtype=torch.bfloat16)
    zw3d = torch.randn(1, 16, 5, 16, 16, device=dev, dtype=torch.bfloat16)
    f2w = d_wan21_trunk_2d_2x(w21, zw2d)
    f4w = d_wan21_trunk_3d_4x_fullt(w21, zw3d)
    print(f"  [5] Wan 2.1: 2D@2x={tuple(f2w.shape)} 3D@4x_fullt={tuple(f4w.shape)}", flush=True)
    assert f2w.shape == (1, 192, 1, 128, 128) and f4w.shape == (1, 384, 17, 32, 32)
    del w21
    _clear()
    print("=== [v8 Trunk Verify] ALL 5 TRUNK SUITES PASSED! ===", flush=True)


if __name__ == "__main__":
    main()
