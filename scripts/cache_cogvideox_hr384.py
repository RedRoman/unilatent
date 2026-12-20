"""
Fast Anchor-Only 384x640 CogVideoX Cache Builder (400 clips from data_cache_v4_vid/hr384x640_wan21_s*.pt).
Strictly uses ONLY (Wan 2.1 anchor, CogVideoX) — ZERO cross-VAE pairs!
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[1]
CL_ROOT = Path("/cache/zihaohe/cross_latent_icml27")
for p in (str(REPO_ROOT / "src"), str(CL_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from unilatent.data_3d import load_3d_vae_decoder


@torch.no_grad()
def main() -> None:
    out_dir = REPO_ROOT / "data_cache_cogvideox_384"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "hr384x640_cogvideox_n400.pt"
    if out_p.exists():
        t = torch.load(out_p, map_location="cpu", weights_only=True)
        print(f"[CacheCog384] Already exists: {out_p} shape={tuple(t.shape)}", flush=True)
        return

    dev = torch.device("npu:0")
    dv4 = CL_ROOT / "data_cache_v4_vid"
    w_fs = sorted(dv4.glob("hr384x640_wan21_s*.pt"))
    assert len(w_fs) >= 1, f"Missing hr384x640_wan21 shards in {dv4}"
    zw_all = torch.cat([torch.load(p, map_location="cpu", weights_only=True) for p in w_fs], dim=0)[:400]
    n = zw_all.shape[0]
    print(f"[CacheCog384] Encoding {n} 384x640x33f clips (Wan2.1 -> RGB -> E_CogVideoX)...", flush=True)

    ad_w = load_3d_vae_decoder("wan21", device=dev, dtype=torch.bfloat16)
    ad_c = load_3d_vae_decoder("cogvideox", device=dev, dtype=torch.bfloat16)
    ad_w.model.requires_grad_(False).eval()
    ad_c.model.requires_grad_(False).eval()

    outs = []
    t0 = time.time()
    for i in range(n):
        zw = zw_all[i : i + 1].to(dev, dtype=torch.bfloat16)
        x = ad_w.decode_raw(zw)[:, :, :33].clamp(-1.0, 1.0)
        zc = ad_c.encode_raw(x).half().cpu()
        outs.append(zc)
        if (i + 1) % 50 == 0 or (i + 1) == n:
            el = time.time() - t0
            print(f"  [CacheCog384 {i+1:3d}/{n}] shape={tuple(zc.shape)} | {el:.1f}s ({el/(i+1):.2f}s/clip)", flush=True)

    cat = torch.cat(outs, dim=0).contiguous()
    tmp = out_p.with_suffix(".pt.partial")
    torch.save(cat, tmp)
    tmp.rename(out_p)
    print(f"[CacheCog384] DONE! Saved {out_p} shape={tuple(cat.shape)} in {(time.time()-t0)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
