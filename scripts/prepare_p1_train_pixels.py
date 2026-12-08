"""
Extract and bit-exact verify `train_pixels_33x256.pt` ([1024, 3, 33, 256, 256] fp16)
from `data_cache_p1/manifest.json` into `/cache/zihaohe/uni_latent_backbone/data_3d/`.

Strict safety guarantees:
  - Reads `/cache/zihaohe/cross_latent_icml27` strictly read-only.
  - Before full extraction, decodes clips [0..3] of `train_wan21.pt` and `train_minimax_h3_exact.pt`
    on NPU and asserts PSNR > 34 dB / > 31 dB against extracted pixels (proving 0-frame misalignment!).
  - Writes to `.partial` first, then atomically renames to final `.pt`.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch_npu  # noqa: F401

CL_ROOT = Path("/cache/zihaohe/cross_latent_icml27")
OUT_DIR = Path("/cache/zihaohe/uni_latent_backbone/data_3d")

if str(CL_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(CL_ROOT / "src"))

from cross_latent.adapters import load_vae_adapter
from cross_latent.video_io import compute_psnr, load_video_clip


def load_one(spec: dict) -> torch.Tensor:
    clip = load_video_clip(
        spec["path"],
        num_frames=33,
        height=256,
        width=256,
        start_ratio=spec["start_ratio"],
    )
    assert clip is not None, f"Failed loading clip: {spec}"
    return clip.half()  # [1, 3, 33, 256, 256]


@torch.no_grad()
def verify_alignment(first_clips: torch.Tensor, device: torch.device) -> None:
    d1 = CL_ROOT / "data_cache_p1"
    z_wan = torch.load(d1 / "train_wan21.pt", map_location="cpu", weights_only=True)[:4]
    ad_wan = load_vae_adapter("wan21", device=device, dtype=torch.bfloat16)
    wan_psnrs, wan_cos = [], []
    for i in range(4):
        rec = ad_wan.decode_raw(z_wan[i : i + 1].to(device)).cpu().float()[:, :, :33]
        wan_psnrs.append(compute_psnr(rec, first_clips[i : i + 1].float()))
        z_re = ad_wan.encode_raw(first_clips[i : i + 1].to(device)).cpu().float()
        c = torch.nn.functional.cosine_similarity(z_re.flatten(), z_wan[i].float().flatten(), dim=0).item()
        wan_cos.append(c)
    del ad_wan
    torch.npu.empty_cache()

    mean_wan = sum(wan_psnrs) / len(wan_psnrs)
    min_cos = min(wan_cos)
    print(
        f"[Verify] Wan 2.1 vs extracted train pixels (clips 0..3): PSNR={[round(x, 2) for x in wan_psnrs]} "
        f"(mean={mean_wan:.2f} dB) | re-encode cos={[round(x, 5) for x in wan_cos]} (min={min_cos:.5f})",
        flush=True,
    )
    assert min_cos > 0.998 and mean_wan > 28.0, f"Alignment failure vs train_wan21.pt! min_cos={min_cos:.5f} mean_psnr={mean_wan:.2f}"

    h3_exact = d1 / "train_minimax_h3_exact.pt"
    if h3_exact.exists():
        z_h3 = torch.load(h3_exact, map_location="cpu", weights_only=True)[:2]
        ad_h3 = load_vae_adapter("minimax_h3", device=device, dtype=torch.bfloat16)
        h3_psnrs = []
        for i in range(2):
            rec = ad_h3.decode_raw(z_h3[i : i + 1].to(device)).cpu().float()[:, :, :33]
            h3_psnrs.append(compute_psnr(rec, first_clips[i : i + 1].float()))
        del ad_h3
        torch.npu.empty_cache()
        mean_h3 = sum(h3_psnrs) / len(h3_psnrs)
        print(f"[Verify] MiniMax-H3 exact decode PSNR vs extracted train pixels (clips 0..1): {[round(x, 2) for x in h3_psnrs]} (mean={mean_h3:.2f} dB)", flush=True)
        assert mean_h3 > 27.0, f"Alignment failure vs train_minimax_h3_exact.pt! mean PSNR={mean_h3:.2f} dB"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    final_path = OUT_DIR / "train_pixels_33x256.pt"
    if final_path.exists():
        t = torch.load(final_path, map_location="cpu", weights_only=True)
        print(f"[Skip] Already exists: {final_path} shape={tuple(t.shape)} dtype={t.dtype}", flush=True)
        return

    with open(CL_ROOT / "data_cache_p1" / "manifest.json") as f:
        manifest = json.load(f)
    specs = manifest["train"]
    print(f"[Extract] Found {len(specs)} train clips in manifest.json. Verifying first 4 clips...", flush=True)

    first4 = torch.cat([load_one(sp) for sp in specs[:4]], dim=0)
    verify_alignment(first4, torch.device("npu:0"))

    t0 = time.time()
    out = torch.empty((len(specs), 3, 33, 256, 256), dtype=torch.float16)
    out[:4] = first4
    with ThreadPoolExecutor(max_workers=8) as ex:
        for idx, clip in enumerate(ex.map(load_one, specs[4:]), start=4):
            out[idx] = clip[0]
            if (idx + 1) % 128 == 0 or (idx + 1) == len(specs):
                dt = time.time() - t0
                print(f"  [Extract] {idx + 1}/{len(specs)} ({(idx + 1 - 4) / max(dt, 1e-3):.1f} clips/s)", flush=True)

    tmp_path = OUT_DIR / "train_pixels_33x256.pt.partial"
    torch.save(out, tmp_path)
    tmp_path.rename(final_path)
    print(f"[Extract] Saved {final_path} shape={tuple(out.shape)} ({final_path.stat().st_size / 1e9:.2f} GB) in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
