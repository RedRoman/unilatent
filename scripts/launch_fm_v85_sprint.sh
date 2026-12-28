#!/usr/bin/env bash
set -euo pipefail
# UniLatent-FM v8.5 Surgical 4-NPU Clean-Sweep Launcher
# Strictly writes ONLY to runs/fm_adapters_v85/ (NEVER overwrites runs/fm_adapters_v8/)!
# Usage: bash scripts/launch_fm_v85_sprint.sh <SMOKE|L1|L2|L3|L4> <npu_id>

LANE="${1:?Usage: $0 <SMOKE|L1|L2|L3|L4> <npu_id>}"
NPU_ID="${2:?Usage: $0 <SMOKE|L1|L2|L3|L4> <npu_id>}"

cd /cache/zihaohe/uni_latent_backbone
export ASCEND_RT_VISIBLE_DEVICES="${NPU_ID}"
source /cache/zihaohe/cross_latent_icml27/env.sh
export TORCH_HOME=/cache/zihaohe/torch_home_iqa_r4
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

mkdir -p runs/fm_adapters_v85 runs/_smoke_v85 logs

echo "======================================================================"
echo "[FM-v8.5 Lane ${LANE}] Starting on 30837 NPU ${NPU_ID} at $(date)"
echo "======================================================================"

if [ "${LANE}" = "SMOKE" ]; then
  echo ">>> [SMOKE 1/6] L1a FLUX.1 Dec (graft2x-wide + source-consistent-2d + vgg-lpips)"
  python3 -u scripts/train_fm_gate.py --mode adapt_fm --smoke \
    --pretrain-dir runs/fm_backbone --out-dir runs/_smoke_v85 \
    --new-vae flux1 --graft-enc flux4x_wan4x --graft-dec wan2x_flux2x --graft2x-wide \
    --source-consistent-2d --use-vgg-lpips \
    --init-enc-ckpt runs/fm_adapters_v8/adapter_fm_flux1_ema.pt --freeze-enc \
    --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.2e-4 --grad-accum 2 \
    --u-noise-prob 0.25 --u-noise-sigma 0.030 --basis-lr-mult 0.10 \
    --w-grid-override 0.80 --max-gan-w 0.015 --s2-lat-w 1.35 --s2-perc-w 0.90 \
    --v8-2d-shards 1 --s1-steps 2 --s2-steps 2 --eval-every 2 --save-every 0

  echo ">>> [SMOKE 2/6] L1b SD 2.1 Enc (source-consistent-2d + vgg-lpips)"
  python3 -u scripts/train_fm_gate.py --mode adapt_fm --smoke \
    --pretrain-dir runs/fm_backbone --out-dir runs/_smoke_v85 \
    --new-vae sd21 --graft-enc sd21_4x_wan4x --graft-dec wan2x_sd21_2x \
    --source-consistent-2d --use-vgg-lpips \
    --init-adapter-ckpt runs/fm_adapters_v8/adapter_fm_sd21_ema.pt --freeze-dec \
    --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 1.4e-4 --grad-accum 2 \
    --basis-lr-mult 0.08 --w-grid-override 0.65 --max-gan-w 0.015 --s2-lat-w 1.35 --s2-perc-w 0.90 \
    --v8-2d-shards 1 --s1-steps 2 --s2-steps 2 --eval-every 2 --save-every 0 \
    --save-name adapter_fm_sd21_enc_v85.pt

  echo ">>> [SMOKE 3/6] L2 LTX-2.3 Dec (ltx-wide + ltx-ultra-loss + vgg-lpips)"
  python3 -u scripts/train_fm_gate.py --mode adapt_fm --smoke \
    --pretrain-dir runs/fm_backbone --out-dir runs/_smoke_v85 \
    --new-vae ltx23 --graft-enc ltx4x_wan4x_t2 --graft-dec wan4x_ltx4x --ltx-wide \
    --ltx-ultra-loss --use-vgg-lpips \
    --init-enc-ckpt runs/fm_adapters_v8/adapter_fm_ltx23_ema.pt --freeze-enc \
    --unlock-dw-norms --lora-rank 64 --use-cmuon --lr 2.2e-4 --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 \
    --basis-lr-mult 0.10 --u-noise-prob 0.15 --u-noise-sigma 0.025 \
    --t0-boost 0.25 --boundary-boost 0.50 --f01-boost 0.45 --temp-vel-mult 1.45 \
    --max-gan-w 0.025 --s2-lat-w 1.00 --s2-perc-w 0.85 \
    --v8-vid-shards 1 --v5-vid-shards 1 --s1-steps 2 --s2-steps 2 --eval-every 2 --save-every 0

  echo ">>> [SMOKE 4/6] L3a Wan 2.2 Dec (wan22-dit-norm-w 2.0 + zero GAN)"
  python3 -u scripts/train_fm_gate.py --mode adapt_fm --smoke \
    --pretrain-dir runs/fm_backbone --out-dir runs/_smoke_v85 \
    --new-vae wan22 --graft-enc wan22_4x_wan4x_t2 --graft-dec wan4x_wan22_8x \
    --init-adapter-ckpt runs/fm_adapters_v8/adapter_fm_wan22_ema.pt --freeze-enc \
    --wan22-dit-norm-w 2.0 --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 1.4e-4 \
    --bs-2d 1 --bs-3d-256 1 --grad-accum 2 --prob-3d 0.55 --basis-lr-mult 0.08 \
    --u-noise-prob 0.25 --u-noise-sigma 0.030 --t0-boost 0.35 --boundary-boost 0.70 --f01-boost 0.65 --temp-vel-mult 1.45 \
    --max-gan-w 0.0 --s2-lat-w 1.40 --s2-perc-w 0.85 \
    --v8-2d-shards 1 --v8-vid-shards 1 --s1-steps 2 --s2-steps 2 --eval-every 2 --save-every 0

  echo ">>> [SMOKE 5/6] L3b MiniMax-H3 Enc (strictly held-out-safe realdit prob 0.50)"
  python3 -u scripts/train_fm_gate.py --mode adapt_fm --smoke \
    --pretrain-dir runs/fm_backbone --out-dir runs/_smoke_v85 \
    --new-vae minimax_h3 --graft-enc h3_vit18_wan4x_t2 --graft-dec wan4x_h3_t2 \
    --init-adapter-ckpt runs/fm_adapters_v8/adapter_fm_minimax_h3_ema.pt --freeze-dec \
    --enable-beat65 --h3-realdit-prob 0.50 --unlock-dw-norms --lora-rank 64 --use-cmuon --lr 1.1e-4 \
    --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --basis-lr-mult 0.06 \
    --t0-boost 0.30 --boundary-boost 0.65 --f01-boost 0.50 --temp-vel-mult 1.45 \
    --max-gan-w 0.03 --s2-lat-w 1.10 --s2-perc-w 1.10 \
    --v8-vid-shards 1 --v5-vid-shards 1 --s1-steps 2 --s2-steps 2 --eval-every 2 --save-every 0 \
    --save-name adapter_fm_minimax_h3_enc_v85.pt

  echo ">>> [SMOKE 6/6] L4b MiniMax-H3 Dec + MergeH3 + Merged-Bundle Reload Verify"
  python3 -u scripts/train_fm_gate.py --mode adapt_fm --smoke \
    --pretrain-dir runs/fm_backbone --out-dir runs/_smoke_v85 \
    --new-vae minimax_h3 --graft-enc h3_vit18_wan4x_t2 --graft-dec wan4x_h3_t2 \
    --init-adapter-ckpt runs/fm_adapters_v8/adapter_fm_minimax_h3_ema.pt --freeze-enc \
    --enable-beat65 --unlock-dw-norms --lora-rank 64 --use-cmuon --lr 1.4e-4 \
    --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --basis-lr-mult 0.08 \
    --u-noise-prob 0.15 --u-noise-sigma 0.025 --t0-boost 0.30 --boundary-boost 0.60 \
    --max-gan-w 0.0 --v8-vid-shards 1 --v5-vid-shards 1 --s1-steps 2 --s2-steps 0 --eval-every 2 --save-every 0 \
    --save-name adapter_fm_minimax_h3_dec_v85.pt

  python3 -u scripts/merge_h3_v85.py \
    --enc-ckpt runs/_smoke_v85/adapter_fm_minimax_h3_enc_v85.pt \
    --dec-ckpt runs/_smoke_v85/adapter_fm_minimax_h3_dec_v85.pt \
    --out-ckpt runs/_smoke_v85/adapter_fm_minimax_h3_ema.pt

  python3 - <<PY
import torch, sys
from pathlib import Path
sys.path.insert(0, "src"); sys.path.insert(0, "scripts"); sys.path.insert(0, "/cache/zihaohe/cross_latent_icml27/src")
from train_fm_gate import load_fm_foundation, _load_merged_adapter_bundle
dev = torch.device("npu:0")
bb, kp, cfg = load_fm_foundation(Path("runs/fm_backbone"), dev)
ap = {
    "flux1": Path("runs/_smoke_v85/adapter_fm_flux1_ema.pt"),
    "ltx23": Path("runs/_smoke_v85/adapter_fm_ltx23_ema.pt"),
    "wan22": Path("runs/_smoke_v85/adapter_fm_wan22_ema.pt"),
    "minimax_h3": Path("runs/_smoke_v85/adapter_fm_minimax_h3_ema.pt"),
}
pl, fe, fd, mc = _load_merged_adapter_bundle(bb, kp, ap, cfg, dev)
print("[SMOKE RELOAD VERIFY PASSED!]", {k: pl[k].param_breakdown() for k in ap}, "merge=", mc, flush=True)
PY
  echo ">>> ALL 6 v8.5 SMOKE TESTS PASSED!"

elif [ "${LANE}" = "L1" ]; then
  if [ ! -f runs/fm_adapters_v85/.done_flux1 ]; then
    echo ">>> [L1a] FLUX.1 Dec v8.5 (Wide 2x + Full-Image Source-Consistent + VGG-LPIPS) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v85 \
      --new-vae flux1 --graft-enc flux4x_wan4x --graft-dec wan2x_flux2x --graft2x-wide \
      --source-consistent-2d --use-vgg-lpips \
      --init-enc-ckpt runs/fm_adapters_v8/adapter_fm_flux1_ema.pt --freeze-enc \
      --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.2e-4 --grad-accum 2 \
      --u-noise-prob 0.25 --u-noise-sigma 0.030 --basis-lr-mult 0.10 \
      --w-grid-override 0.80 --max-gan-w 0.015 --s2-lat-w 1.35 --s2-perc-w 0.90 \
      --s1-steps 2200 --s2-steps 1400 --eval-every 600 --save-every 1200
    touch runs/fm_adapters_v85/.done_flux1
  fi

  if [ ! -f runs/fm_adapters_v85/.done_sd21_enc ]; then
    echo ">>> [L1b] SD 2.1 Enc v8.5 (Full-Image Source-Consistent Polish) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v85 \
      --new-vae sd21 --graft-enc sd21_4x_wan4x --graft-dec wan2x_sd21_2x \
      --source-consistent-2d --use-vgg-lpips \
      --init-adapter-ckpt runs/fm_adapters_v8/adapter_fm_sd21_ema.pt --freeze-dec \
      --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 1.4e-4 --grad-accum 2 \
      --basis-lr-mult 0.08 --w-grid-override 0.65 --max-gan-w 0.015 --s2-lat-w 1.35 --s2-perc-w 0.90 \
      --s1-steps 800 --s2-steps 500 --eval-every 400 --save-every 800 \
      --save-name adapter_fm_sd21_enc_v85.pt
    touch runs/fm_adapters_v85/.done_sd21_enc
  fi

  if [ ! -f runs/fm_adapters_v85/.done_sd21 ]; then
    echo ">>> [L1c] SD 2.1 Dec v8.5 (Wide 2x + Full-Image Source-Consistent + VGG-LPIPS) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v85 \
      --new-vae sd21 --graft-enc sd21_4x_wan4x --graft-dec wan2x_sd21_2x --graft2x-wide \
      --source-consistent-2d --use-vgg-lpips \
      --init-enc-ckpt runs/fm_adapters_v85/adapter_fm_sd21_enc_v85.pt --freeze-enc \
      --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.2e-4 --grad-accum 2 \
      --u-noise-prob 0.25 --u-noise-sigma 0.030 --basis-lr-mult 0.10 \
      --w-grid-override 0.65 --max-gan-w 0.015 --s2-lat-w 1.35 --s2-perc-w 0.90 \
      --s1-steps 1600 --s2-steps 1000 --eval-every 550 --save-every 1100
    touch runs/fm_adapters_v85/.done_sd21
  fi

elif [ "${LANE}" = "L2" ]; then
  if [ ! -f runs/fm_adapters_v85/.done_ltx23 ]; then
    echo ">>> [L2] LTX-2.3 Dec v8.5 (Wide 176/288/384 + Direct 33f Unpatchify + 3x AntiGrid + std128 + VGG-LPIPS) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v85 \
      --new-vae ltx23 --graft-enc ltx4x_wan4x_t2 --graft-dec wan4x_ltx4x --ltx-wide \
      --ltx-ultra-loss --use-vgg-lpips \
      --init-enc-ckpt runs/fm_adapters_v8/adapter_fm_ltx23_ema.pt --freeze-enc \
      --unlock-dw-norms --lora-rank 64 --use-cmuon --lr 2.2e-4 --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 \
      --basis-lr-mult 0.10 --u-noise-prob 0.15 --u-noise-sigma 0.025 \
      --t0-boost 0.25 --boundary-boost 0.50 --f01-boost 0.45 --temp-vel-mult 1.45 \
      --max-gan-w 0.025 --s2-lat-w 1.00 --s2-perc-w 0.85 \
      --s1-steps 2400 --s2-steps 1600 --eval-every 600 --save-every 1200
    touch runs/fm_adapters_v85/.done_ltx23
  fi

elif [ "${LANE}" = "L3" ]; then
  if [ ! -f runs/fm_adapters_v85/.done_wan22 ]; then
    echo ">>> [L3a] Wan 2.2 Dec v8.5 (Strict 0.08-sigma DiT-Norm Outlier Crusher + Zero GAN) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v85 \
      --new-vae wan22 --graft-enc wan22_4x_wan4x_t2 --graft-dec wan4x_wan22_8x \
      --init-adapter-ckpt runs/fm_adapters_v8/adapter_fm_wan22_ema.pt --freeze-enc \
      --wan22-dit-norm-w 2.0 --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 1.4e-4 \
      --bs-2d 1 --bs-3d-256 1 --grad-accum 2 --prob-3d 0.55 --basis-lr-mult 0.08 \
      --u-noise-prob 0.25 --u-noise-sigma 0.030 --t0-boost 0.35 --boundary-boost 0.70 --f01-boost 0.65 --temp-vel-mult 1.45 \
      --max-gan-w 0.0 --s2-lat-w 1.40 --s2-perc-w 0.85 \
      --s1-steps 1800 --s2-steps 900 --eval-every 600 --save-every 1350
    touch runs/fm_adapters_v85/.done_wan22
  fi

  if [ ! -f runs/fm_adapters_v85/.done_h3_enc ]; then
    echo ">>> [L3b] MiniMax-H3 Enc v8.5 (Strictly Held-Out-Safe RealDiT [Gen] Mix + 65f) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v85 \
      --new-vae minimax_h3 --graft-enc h3_vit18_wan4x_t2 --graft-dec wan4x_h3_t2 \
      --init-adapter-ckpt runs/fm_adapters_v8/adapter_fm_minimax_h3_ema.pt --freeze-dec \
      --enable-beat65 --h3-realdit-prob 0.28 --unlock-dw-norms --lora-rank 64 --use-cmuon --lr 1.1e-4 \
      --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --basis-lr-mult 0.06 \
      --t0-boost 0.30 --boundary-boost 0.65 --f01-boost 0.50 --temp-vel-mult 1.45 \
      --max-gan-w 0.03 --s2-lat-w 1.10 --s2-perc-w 1.10 \
      --s1-steps 1200 --s2-steps 700 --eval-every 500 --save-every 950 \
      --save-name adapter_fm_minimax_h3_enc_v85.pt
    touch runs/fm_adapters_v85/.done_h3_enc
  fi

elif [ "${LANE}" = "L4" ]; then
  if [ ! -f runs/fm_adapters_v85/.done_cog384_cache ]; then
    echo ">>> [L4_cache] Caching 400 Anchor-Only 384x640 CogVideoX clips — $(date)"
    python3 -u scripts/cache_cogvideox_hr384.py
    touch runs/fm_adapters_v85/.done_cog384_cache
  fi

  if [ ! -f runs/fm_adapters_v85/.done_cogvideox ]; then
    echo ">>> [L4a] CogVideoX Enc v8.5 (256^2 + 384x640 Multi-Scale Polish, Frozen v8 Dec) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v85 \
      --new-vae cogvideox --graft-enc cogvideox_2x_wan4x_t2 --graft-dec wan4x_cogvideox4x \
      --init-adapter-ckpt runs/fm_adapters_v8/adapter_fm_cogvideox_ema.pt --freeze-dec \
      --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 1.5e-4 \
      --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --basis-lr-mult 0.08 \
      --t0-boost 0.30 --boundary-boost 0.60 --f01-boost 0.50 --temp-vel-mult 1.40 \
      --max-gan-w 0.02 --s2-lat-w 1.30 --s2-perc-w 1.00 \
      --s1-steps 1400 --s2-steps 700 --eval-every 500 --save-every 1050
    touch runs/fm_adapters_v85/.done_cogvideox
  fi

  if [ ! -f runs/fm_adapters_v85/.done_h3_dec ]; then
    echo ">>> [L4b] MiniMax-H3 Dec v8.5 (Continuation Polish + 141x Spectral Pullback + 65f) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v85 \
      --new-vae minimax_h3 --graft-enc h3_vit18_wan4x_t2 --graft-dec wan4x_h3_t2 \
      --init-adapter-ckpt runs/fm_adapters_v8/adapter_fm_minimax_h3_ema.pt --freeze-enc \
      --enable-beat65 --unlock-dw-norms --lora-rank 64 --use-cmuon --lr 1.4e-4 \
      --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --basis-lr-mult 0.08 \
      --u-noise-prob 0.15 --u-noise-sigma 0.025 --t0-boost 0.30 --boundary-boost 0.60 \
      --max-gan-w 0.0 --s1-steps 2400 --s2-steps 0 --eval-every 600 --save-every 1200 \
      --save-name adapter_fm_minimax_h3_dec_v85.pt
    touch runs/fm_adapters_v85/.done_h3_dec
  fi

else
  echo "Unknown lane: ${LANE}" >&2
  exit 1
fi

echo "======================================================================"
echo "[FM-v8.5 Lane ${LANE}] COMPLETE at $(date)!"
echo "======================================================================"
