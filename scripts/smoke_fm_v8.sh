#!/usr/bin/env bash
set -euo pipefail
# UniLatent-FM v8 4-NPU Parallel Smoke Test (verifies every new v8 architecture, Ridge R^2, HBM, and ms/it for ETA!)
# Usage: bash scripts/smoke_fm_v8.sh <lane: A|B|C|D> <npu_id>

LANE="${1:?Usage: $0 <A|B|C|D> <npu_id>}"
NPU_ID="${2:?Usage: $0 <A|B|C|D> <npu_id>}"

cd /cache/zihaohe/uni_latent_backbone
export ASCEND_RT_VISIBLE_DEVICES="${NPU_ID}"
source /cache/zihaohe/cross_latent_icml27/env.sh
export TORCH_HOME=/cache/zihaohe/torch_home_iqa_r4
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

mkdir -p runs/_smoke_v8

if [ "${LANE}" = "A" ]; then
  echo "=== [SMOKE A1] H3 Enc Beat65 + Vision-D ==="
  python3 -u scripts/train_fm_gate.py --mode adapt_fm --smoke \
    --pretrain-dir runs/fm_backbone --out-dir runs/_smoke_v8 \
    --new-vae minimax_h3 --graft-enc h3_vit18_wan4x_t2 \
    --init-adapter-ckpt runs/fm_adapters_v7/adapter_fm_minimax_h3_ema.pt --freeze-dec \
    --enable-beat65 --unlock-dw-norms --lora-rank 64 --use-cmuon --lr 1.2e-4 \
    --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --basis-lr-mult 0.06 \
    --t0-boost 0.30 --boundary-boost 0.65 --f01-boost 0.50 --temp-vel-mult 1.45 \
    --max-gan-w 0.04 --s2-lat-w 0.85 --s2-perc-w 1.40 \
    --v5-vid-shards 1 --v8-vid-shards 1 --s1-steps 8 --s2-steps 4 --eval-every 8 \
    --save-name smoke_h3_enc.pt

  echo "=== [SMOKE A2] H3 Dec Wan4x->H3 Inverse-Chunk + 65f ==="
  python3 -u scripts/train_fm_gate.py --mode adapt_fm --smoke \
    --pretrain-dir runs/fm_backbone --out-dir runs/_smoke_v8 \
    --new-vae minimax_h3 --graft-enc h3_vit18_wan4x_t2 --graft-dec wan4x_h3_t2 \
    --init-enc-ckpt runs/_smoke_v8/smoke_h3_enc.pt --freeze-enc \
    --enable-beat65 --unlock-dw-norms --lora-rank 64 --use-cmuon --lr 2.2e-4 \
    --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --basis-lr-mult 0.10 \
    --u-noise-prob 0.30 --u-noise-sigma 0.04 --t0-boost 0.30 --boundary-boost 0.60 \
    --max-gan-w 0.0 --v5-vid-shards 1 --v8-vid-shards 1 --s1-steps 8 --s2-steps 0 --eval-every 8 \
    --save-name smoke_h3_dec.pt

elif [ "${LANE}" = "B" ]; then
  echo "=== [SMOKE B1] Wan 2.2 Dec (t1_emb + f01-boost + Self-Cycle + Vision-D) ==="
  python3 -u scripts/train_fm_gate.py --mode adapt_fm --smoke \
    --pretrain-dir runs/fm_backbone --out-dir runs/_smoke_v8 \
    --new-vae wan22 --graft-enc wan22_4x_wan4x_t2 --graft-dec wan4x_wan22_8x \
    --init-adapter-ckpt runs/fm_adapters_v7/adapter_fm_wan22_ema.pt --freeze-enc \
    --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 1.4e-4 \
    --bs-2d 2 --bs-3d-256 1 --grad-accum 2 --prob-3d 0.78 --basis-lr-mult 0.08 \
    --u-noise-prob 0.35 --u-noise-sigma 0.045 --t0-boost 0.35 --boundary-boost 0.75 --f01-boost 0.65 --temp-vel-mult 1.45 \
    --max-gan-w 0.04 --s2-lat-w 0.85 --s2-perc-w 1.45 \
    --v8-2d-shards 1 --v8-vid-shards 1 --s1-steps 8 --s2-steps 4 --eval-every 8 \
    --save-name smoke_wan22.pt

  echo "=== [SMOKE B3] CogVideoX Symmetric 4x (Warm v7 Enc + NEW wan4x_cogvideox4x Dec) ==="
  python3 -u scripts/train_fm_gate.py --mode adapt_fm --smoke \
    --pretrain-dir runs/fm_backbone --out-dir runs/_smoke_v8 \
    --new-vae cogvideox --graft-enc cogvideox_2x_wan4x_t2 --graft-dec wan4x_cogvideox4x \
    --init-enc-ckpt runs/fm_adapters_v7/adapter_fm_cogvideox_ema.pt \
    --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.0e-4 \
    --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --basis-lr-mult 0.10 \
    --u-noise-prob 0.30 --u-noise-sigma 0.04 --t0-boost 0.30 --boundary-boost 0.60 --f01-boost 0.50 --temp-vel-mult 1.40 \
    --max-gan-w 0.04 --s2-lat-w 0.85 --s2-perc-w 1.40 \
    --v8-vid-shards 1 --s1-steps 8 --s2-steps 4 --eval-every 8 \
    --save-name smoke_cogvideox.pt

elif [ "${LANE}" = "C" ]; then
  echo "=== [SMOKE C1] FLUX.1 Native-2x (wan2x_flux2x + Self-Cycle + Vision-D) ==="
  python3 -u scripts/train_fm_gate.py --mode adapt_fm --smoke \
    --pretrain-dir runs/fm_backbone --out-dir runs/_smoke_v8 \
    --new-vae flux1 --graft-enc flux4x_wan4x --graft-dec wan2x_flux2x \
    --init-enc-ckpt runs/fm_adapters_v5/adapter_fm_flux1_ema.pt --freeze-enc \
    --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.0e-4 \
    --bs-2d 2 --grad-accum 2 --u-noise-prob 0.35 --u-noise-sigma 0.045 --basis-lr-mult 0.10 \
    --max-gan-w 0.06 --s2-lat-w 0.80 --s2-perc-w 1.50 \
    --v8-2d-shards 1 --s1-steps 8 --s2-steps 4 --eval-every 8 \
    --save-name smoke_flux1.pt

  echo "=== [SMOKE C2] DC-AE32 Symmetric (dcae2x_wan4x + wan2x_dcae4x + Vision-D) ==="
  python3 -u scripts/train_fm_gate.py --mode adapt_fm --smoke \
    --pretrain-dir runs/fm_backbone --out-dir runs/_smoke_v8 \
    --new-vae dcae32 --graft-enc dcae2x_wan4x --graft-dec wan2x_dcae4x \
    --init-enc-ckpt runs/fm_adapters_v6/adapter_fm_dcae32_ema.pt \
    --unlock-dw-norms --lora-rank 64 --use-cmuon --lr 1.8e-4 \
    --bs-2d 2 --grad-accum 2 --u-noise-prob 0.30 --u-noise-sigma 0.04 --basis-lr-mult 0.08 \
    --w-grid-override 1.8 --max-gan-w 0.06 --s2-lat-w 0.80 --s2-perc-w 1.50 \
    --v8-2d-shards 1 --s1-steps 8 --s2-steps 4 --eval-every 8 \
    --save-name smoke_dcae32.pt

elif [ "${LANE}" = "D" ]; then
  echo "=== [SMOKE D1a] LTX-2.3 Enc (ltx4x_wan4x_t2 + Vision-D) ==="
  python3 -u scripts/train_fm_gate.py --mode adapt_fm --smoke \
    --pretrain-dir runs/fm_backbone --out-dir runs/_smoke_v8 \
    --new-vae ltx23 --graft-enc ltx4x_wan4x_t2 --freeze-dec \
    --unlock-dw-norms --lora-rank 64 --use-cmuon --lr 2.0e-4 \
    --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --basis-lr-mult 0.10 \
    --t0-boost 0.30 --boundary-boost 0.65 --f01-boost 0.50 --temp-vel-mult 1.45 \
    --max-gan-w 0.05 --s2-lat-w 0.85 --s2-perc-w 1.45 \
    --v5-vid-shards 1 --v8-vid-shards 1 --s1-steps 8 --s2-steps 4 --eval-every 8 \
    --save-name smoke_ltx23_enc.pt

  echo "=== [SMOKE D1b] LTX-2.3 Dec (wan4x_ltx4x + Self-Cycle + Vision-D, Frozen D1a Enc) ==="
  python3 -u scripts/train_fm_gate.py --mode adapt_fm --smoke \
    --pretrain-dir runs/fm_backbone --out-dir runs/_smoke_v8 \
    --new-vae ltx23 --graft-enc ltx4x_wan4x_t2 --graft-dec wan4x_ltx4x \
    --init-enc-ckpt runs/_smoke_v8/smoke_ltx23_enc.pt --freeze-enc \
    --unlock-dw-norms --lora-rank 64 --use-cmuon --lr 2.0e-4 \
    --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --basis-lr-mult 0.10 \
    --u-noise-prob 0.30 --u-noise-sigma 0.04 --t0-boost 0.30 --boundary-boost 0.65 --f01-boost 0.50 --temp-vel-mult 1.45 \
    --max-gan-w 0.05 --s2-lat-w 0.85 --s2-perc-w 1.45 \
    --v5-vid-shards 1 --v8-vid-shards 1 --s1-steps 8 --s2-steps 4 --eval-every 8 \
    --save-name smoke_ltx23.pt

  echo "=== [SMOKE D2] Mochi-1 Pure-Latent (interface-v2 + freeze-dec) ==="
  python3 -u scripts/train_fm_gate.py --mode adapt_fm --smoke \
    --pretrain-dir runs/fm_backbone --out-dir runs/_smoke_v8 \
    --new-vae mochi1 --interface-v2 --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.2e-4 \
    --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --basis-lr-mult 0.12 --freeze-dec \
    --t0-boost 0.25 --boundary-boost 0.50 --temp-vel-mult 1.35 \
    --max-gan-w 0.04 --s2-lat-w 0.85 --s2-perc-w 1.35 \
    --v8-vid-shards 1 --s1-steps 8 --s2-steps 4 --eval-every 8 \
    --save-name smoke_mochi1.pt
fi

echo "=== [SMOKE LANE ${LANE}] PASSED 100%! ==="
