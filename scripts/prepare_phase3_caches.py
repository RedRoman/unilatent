"""
Phase-3 Fast Parallel Data Prep on 30837 (read-only access to cross_latent_icml27):
  1. --task encode_p1 --vae {hunyuan,mochi1}:
     Encodes existing 1024 bit-exact 33x256x256 clips (`data_3d/train_pixels_33x256.pt`)
     into `data_3d/train_{vae}.pt` so ALL 10 3D VAEs share the exact same 1024-clip train split!
  2. --task decode_v8_hr --shard-start S0 --shard-end S1:
     Decodes lossless Wan 2.2 (47.97 dB Oracle) multi-scale HR caches:
       - `data_cache_v8/vid/tr384_wan22_s{i:02d}.pt` (75 clips x 33f x 384x640 per shard)
         -> `data_3d/v8_384_pixels_s{i:02d}.pt`
       - `data_cache_v8/2d/tr480x832_wan22_s{i:02d}.pt` (500 images x 480x832 per shard, shards 0..3)
         -> `data_3d/v8_2d_480_pixels_s{i:02d}.pt`
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from unilatent.data_3d import CL_ROOT, UL_ROOT, load_3d_vae_decoder


def atomic_save(tensor: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".pt.pid{os.getpid()}.partial")
    torch.save(tensor, tmp)
    tmp.rename(path)


@torch.no_grad()
def task_encode_p1(vae_name: str, device: torch.device, limit: int = 0) -> None:
    out_path = UL_ROOT / "data_3d" / f"train_{vae_name}.pt"
    if out_path.exists() and limit == 0:
        t = torch.load(out_path, map_location="cpu", weights_only=True)
        print(f"[encode_p1:{vae_name}] Already exists: {tuple(t.shape)}", flush=True)
        return

    pix = torch.load(UL_ROOT / "data_3d" / "train_pixels_33x256.pt", map_location="cpu", weights_only=True)
    n_tot = limit if limit > 0 else pix.shape[0]
    t_in = 31 if vae_name == "mochi1" else 33
    print(f"[encode_p1:{vae_name}] Encoding {n_tot} clips (T={t_in}, 256x256)...", flush=True)

    ad = load_3d_vae_decoder(vae_name, device=device, dtype=torch.bfloat16)
    t0 = time.time()
    outs = []
    for i in range(n_tot):
        x = pix[i : i + 1, :, :t_in].to(device=device, dtype=torch.bfloat16)
        z = ad.encode_raw(x).half().cpu()
        outs.append(z)
        if (i + 1) % 128 == 0 or (i + 1) == n_tot:
            dt = time.time() - t0
            print(f"  [{vae_name}] {i+1}/{n_tot} | shape={tuple(z.shape)} | {dt:.1f}s ({(i+1)/dt:.1f} clips/s)", flush=True)
    z_all = torch.cat(outs, dim=0).contiguous()

    # Sanity decode check on clip 0
    rec0 = ad.decode_raw(z_all[0:1].to(device=device, dtype=torch.bfloat16)).float().cpu()
    t_c = min(rec0.shape[2], t_in)
    mse = ((rec0[:, :, :t_c] - pix[0:1, :, :t_c].float()) ** 2).mean().item()
    psnr = -10.0 * torch.log10(torch.tensor(max(mse / 4.0, 1e-8))).item()
    print(f"[encode_p1:{vae_name}] Done! Full shape={tuple(z_all.shape)} | clip0 recon PSNR={psnr:.2f} dB", flush=True)

    if limit == 0:
        atomic_save(z_all, out_path)
    del ad
    gc.collect()
    torch.npu.empty_cache()


@torch.no_grad()
def task_decode_v8_hr(shard_start: int, shard_end: int, device: torch.device, limit: int = 0) -> None:
    ad = load_3d_vae_decoder("wan22", device=device, dtype=torch.bfloat16)
    out_dir = UL_ROOT / "data_3d"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Decode 384x640 video shards (75 clips each -> ~2.8 GB fp16/shard)
    for s in range(shard_start, shard_end):
        out_p = out_dir / f"v8_384_pixels_s{s:02d}.pt"
        if out_p.exists() and limit == 0:
            print(f"[decode_v8_hr] Skip existing {out_p.name}", flush=True)
            continue
        src_p = CL_ROOT / "data_cache_v8" / "vid" / f"tr384_wan22_s{s:02d}.pt"
        z_all = torch.load(src_p, map_location="cpu", weights_only=True)
        n = limit if limit > 0 else z_all.shape[0]
        t0 = time.time()
        recs = []
        for i in range(n):
            rgb = ad.decode_raw(z_all[i : i + 1].to(device=device, dtype=torch.bfloat16))[:, :, :33].clamp(-1.0, 1.0).half().cpu()
            recs.append(rgb)
            if (i + 1) % 25 == 0 or (i + 1) == n:
                dt = time.time() - t0
                print(f"  [v8_384 s{s:02d}] {i+1}/{n} | {tuple(rgb.shape)} | {dt:.1f}s", flush=True)
        cat = torch.cat(recs, dim=0).contiguous()
        if limit == 0:
            atomic_save(cat, out_p)
            print(f"  Saved {out_p.name} shape={tuple(cat.shape)} ({out_p.stat().st_size/1e9:.2f} GB)", flush=True)

    # 2. Decode 480x832 2D shards for shards < 4 (500 images each -> 2000 total HR 2D images)
    for s in range(shard_start, min(shard_end, 4)):
        out_p = out_dir / f"v8_2d_480_pixels_s{s:02d}.pt"
        if out_p.exists() and limit == 0:
            print(f"[decode_v8_hr] Skip existing {out_p.name}", flush=True)
            continue
        src_p = CL_ROOT / "data_cache_v8" / "2d" / f"tr480x832_wan22_s{s:02d}.pt"
        z_all = torch.load(src_p, map_location="cpu", weights_only=True)
        n = limit if limit > 0 else z_all.shape[0]
        t0 = time.time()
        recs = []
        bs = 4
        for i in range(0, n, bs):
            zb = z_all[i : min(i + bs, n)].to(device=device, dtype=torch.bfloat16)
            if zb.ndim == 4:
                zb = zb.unsqueeze(2)
            # Decode bs=1 for Wan2.2 3D VAE safety
            for k in range(zb.shape[0]):
                rgb = ad.decode_raw(zb[k : k + 1])[:, :, 0].clamp(-1.0, 1.0).half().cpu()
                recs.append(rgb)
            if (i + bs) % 100 == 0 or (i + bs) >= n:
                dt = time.time() - t0
                print(f"  [v8_2d_480 s{s:02d}] {min(i+bs,n)}/{n} | {dt:.1f}s", flush=True)
        cat = torch.cat(recs, dim=0).contiguous()
        if limit == 0:
            atomic_save(cat, out_p)
            print(f"  Saved {out_p.name} shape={tuple(cat.shape)} ({out_p.stat().st_size/1e9:.2f} GB)", flush=True)

    del ad
    gc.collect()
    torch.npu.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["encode_p1", "decode_v8_hr"])
    ap.add_argument("--vae", default="hunyuan")
    ap.add_argument("--shard-start", type=int, default=0)
    ap.add_argument("--shard-end", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("npu:0")
    if args.task == "encode_p1":
        task_encode_p1(args.vae, device, limit=args.limit)
    else:
        task_decode_v8_hr(args.shard_start, args.shard_end, device, limit=args.limit)


if __name__ == "__main__":
    main()
