#!/usr/bin/env bash
set -euo pipefail
# UniLatent-FM v8 Parallel Multi-Worker Launcher (supports 1..4 idle NPUs cleanly!)
# Usage: bash scripts/launch_fm_v8_multi.sh <worker: A|B|C|D|GATE> <npu_id>

WORKER="${1:?Usage: $0 <A|B|C|D|GATE> <npu_id>}"
NPU_ID="${2:?Usage: $0 <A|B|C|D|GATE> <npu_id>}"

cd /cache/zihaohe/uni_latent_backbone
export ASCEND_RT_VISIBLE_DEVICES="${NPU_ID}"
source /cache/zihaohe/cross_latent_icml27/env.sh
export TORCH_HOME=/cache/zihaohe/torch_home_iqa_r4
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

mkdir -p runs/fm_adapters_v8 runs/fm_quality_gate_v8 logs

echo "======================================================================"
echo "[FM-v8 Worker ${WORKER}] Starting on 30837 NPU ${NPU_ID} at $(date)"
echo "======================================================================"

if [ "${WORKER}" = "A" ]; then
  # --- Worker A: MiniMax-H3 Full-Beat 65f Enc + High-Precision Pullback Wan4x->H3 Dec ---
  if [ ! -f runs/fm_adapters_v8/.done_h3_enc ]; then
    echo ">>> [A1] MiniMax-H3 Enc v8 (True 65f Full-Beat + Vision-D Polish, Warm v7) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v8 \
      --new-vae minimax_h3 --graft-enc h3_vit18_wan4x_t2 \
      --init-adapter-ckpt runs/fm_adapters_v7/adapter_fm_minimax_h3_ema.pt --freeze-dec \
      --enable-beat65 --unlock-dw-norms --lora-rank 64 --use-cmuon --lr 1.2e-4 \
      --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --basis-lr-mult 0.06 \
      --t0-boost 0.30 --boundary-boost 0.65 --f01-boost 0.50 --temp-vel-mult 1.45 \
      --max-gan-w 0.04 --s2-lat-w 0.85 --s2-perc-w 1.40 \
      --s1-steps 2200 --s2-steps 1600 --eval-every 750 --save-every 1900 \
      --save-name adapter_fm_minimax_h3_enc_v8.pt
    touch runs/fm_adapters_v8/.done_h3_enc
  fi

  if [ ! -f runs/fm_adapters_v8/.done_h3_dec ]; then
    echo ">>> [A2] MiniMax-H3 Dec v8 (Wan4x->H3 Inverse-Chunk + 141x Spectral Pullback + 65f, Frozen A1 Enc) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v8 \
      --new-vae minimax_h3 --graft-enc h3_vit18_wan4x_t2 --graft-dec wan4x_h3_t2 \
      --init-enc-ckpt runs/fm_adapters_v8/adapter_fm_minimax_h3_enc_v8.pt --freeze-enc \
      --enable-beat65 --unlock-dw-norms --lora-rank 64 --use-cmuon --lr 2.2e-4 \
      --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --basis-lr-mult 0.10 \
      --u-noise-prob 0.30 --u-noise-sigma 0.04 --t0-boost 0.30 --boundary-boost 0.60 \
      --max-gan-w 0.0 --s1-steps 4500 --s2-steps 0 --eval-every 900 --save-every 2250
    touch runs/fm_adapters_v8/.done_h3_dec
  fi

elif [ "${WORKER}" = "B" ]; then
  # --- Worker B: Wan 2.2 & Hunyuan f01-Cliff Elimination + Self-Cycle + CogVideoX Symmetric ---
  if [ ! -f runs/fm_adapters_v8/.done_wan22 ]; then
    echo ">>> [B1] Wan 2.2 Dec v8 (t1_emb + f01-Lock + Self-Cycle U-Noise + Vision-D, Frozen v7 Enc) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v8 \
      --new-vae wan22 --graft-enc wan22_4x_wan4x_t2 --graft-dec wan4x_wan22_8x \
      --init-adapter-ckpt runs/fm_adapters_v7/adapter_fm_wan22_ema.pt --freeze-enc \
      --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 1.4e-4 \
      --bs-2d 2 --bs-3d-256 1 --grad-accum 2 --prob-3d 0.78 --basis-lr-mult 0.08 \
      --u-noise-prob 0.35 --u-noise-sigma 0.045 --t0-boost 0.35 --boundary-boost 0.75 --f01-boost 0.65 --temp-vel-mult 1.45 \
      --max-gan-w 0.04 --s2-lat-w 0.85 --s2-perc-w 1.45 \
      --s1-steps 2200 --s2-steps 1400 --eval-every 700 --save-every 1800
    touch runs/fm_adapters_v8/.done_wan22
  fi

  if [ ! -f runs/fm_adapters_v8/.done_hunyuan ]; then
    echo ">>> [B2] Hunyuan Dec v8 (t1_emb + f01-Lock + Self-Cycle U-Noise + Vision-D, Frozen v7 Enc) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v8 \
      --new-vae hunyuan --graft-enc hunyuan_2x_wan4x_t2 --graft-dec wan4x_hunyuan4x \
      --init-adapter-ckpt runs/fm_adapters_v7/adapter_fm_hunyuan_ema.pt --freeze-enc \
      --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 1.4e-4 \
      --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --basis-lr-mult 0.08 \
      --u-noise-prob 0.35 --u-noise-sigma 0.045 --t0-boost 0.35 --boundary-boost 0.75 --f01-boost 0.65 --temp-vel-mult 1.45 \
      --max-gan-w 0.04 --s2-lat-w 0.85 --s2-perc-w 1.45 \
      --s1-steps 2200 --s2-steps 1400 --eval-every 700 --save-every 1800
    touch runs/fm_adapters_v8/.done_hunyuan
  fi

  if [ ! -f runs/fm_adapters_v8/.done_cogvideox ]; then
    echo ">>> [B3] CogVideoX Dec v8 (Frozen v7 Enc 0.9684 + NEW Wan4x->CogVideoX4x Dec + Self-Cycle + Vision-D) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v8 \
      --new-vae cogvideox --graft-enc cogvideox_2x_wan4x_t2 --graft-dec wan4x_cogvideox4x \
      --init-enc-ckpt runs/fm_adapters_v7/adapter_fm_cogvideox_ema.pt --freeze-enc \
      --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.0e-4 \
      --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --basis-lr-mult 0.10 \
      --u-noise-prob 0.30 --u-noise-sigma 0.04 --t0-boost 0.30 --boundary-boost 0.60 --f01-boost 0.50 --temp-vel-mult 1.40 \
      --max-gan-w 0.04 --s2-lat-w 0.85 --s2-perc-w 1.40 \
      --s1-steps 2800 --s2-steps 1200 --eval-every 700 --save-every 2000
    touch runs/fm_adapters_v8/.done_cogvideox
  fi

elif [ "${WORKER}" = "C" ]; then
  # --- Worker C: 2D Perfection (FLUX Native-2x + DC-AE32 Symmetric + SDXL/SD2.1 Native-2x) ---
  if [ ! -f runs/fm_adapters_v8/.done_flux1 ]; then
    echo ">>> [C1] FLUX.1 v8 Native-2x Endpoint (D_W21@2x -> E_FLUX@2x + Self-Cycle + Vision-D, Frozen v5 Enc) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v8 \
      --new-vae flux1 --graft-enc flux4x_wan4x --graft-dec wan2x_flux2x \
      --init-enc-ckpt runs/fm_adapters_v5/adapter_fm_flux1_ema.pt --freeze-enc \
      --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.0e-4 \
      --bs-2d 2 --grad-accum 2 --u-noise-prob 0.35 --u-noise-sigma 0.045 --basis-lr-mult 0.10 \
      --max-gan-w 0.06 --s2-lat-w 0.80 --s2-perc-w 1.50 \
      --s1-steps 3800 --s2-steps 1800 --eval-every 950 --save-every 1900
    touch runs/fm_adapters_v8/.done_flux1
  fi

  if [ ! -f runs/fm_adapters_v8/.done_dcae32 ]; then
    echo ">>> [C2] DC-AE32 v8 Symmetric (Warm v6 Enc + MultiGridFFT/Vision-D + NEW Wan2x->DCAE4x Dec for 8x Comp) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v8 \
      --new-vae dcae32 --graft-enc dcae2x_wan4x --graft-dec wan2x_dcae4x \
      --init-enc-ckpt runs/fm_adapters_v6/adapter_fm_dcae32_ema.pt \
      --unlock-dw-norms --lora-rank 64 --use-cmuon --lr 1.8e-4 \
      --bs-2d 2 --grad-accum 2 --u-noise-prob 0.30 --u-noise-sigma 0.04 --basis-lr-mult 0.08 \
      --w-grid-override 1.8 --max-gan-w 0.06 --s2-lat-w 0.80 --s2-perc-w 1.50 \
      --s1-steps 2600 --s2-steps 1300 --eval-every 650 --save-every 1950
    touch runs/fm_adapters_v8/.done_dcae32
  fi

  if [ ! -f runs/fm_adapters_v8/.done_sdxl ]; then
    echo ">>> [C3] SDXL v8 Native-2x Endpoint (D_W21@2x -> E_SDXL@2x + Self-Cycle + Vision-D, Frozen v7 Enc) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v8 \
      --new-vae sdxl --graft-enc sdxl4x_wan4x --graft-dec wan2x_sdxl2x \
      --init-enc-ckpt runs/fm_adapters_v7/adapter_fm_sdxl_ema.pt --freeze-enc \
      --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.0e-4 \
      --bs-2d 2 --grad-accum 2 --u-noise-prob 0.35 --u-noise-sigma 0.045 --basis-lr-mult 0.10 \
      --max-gan-w 0.05 --s2-lat-w 0.80 --s2-perc-w 1.45 \
      --s1-steps 2400 --s2-steps 1100 --eval-every 600 --save-every 1750
    touch runs/fm_adapters_v8/.done_sdxl
  fi

  if [ ! -f runs/fm_adapters_v8/.done_sd21 ]; then
    echo ">>> [C4] SD 2.1 v8 Native-2x Endpoint (D_W21@2x -> E_SD21@2x + Self-Cycle + Vision-D, Frozen v7 Enc) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v8 \
      --new-vae sd21 --graft-enc sd21_4x_wan4x --graft-dec wan2x_sd21_2x \
      --init-enc-ckpt runs/fm_adapters_v7/adapter_fm_sd21_ema.pt --freeze-enc \
      --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.0e-4 \
      --bs-2d 2 --grad-accum 2 --u-noise-prob 0.35 --u-noise-sigma 0.045 --basis-lr-mult 0.10 \
      --max-gan-w 0.05 --s2-lat-w 0.80 --s2-perc-w 1.40 \
      --s1-steps 2000 --s2-steps 1000 --eval-every 500 --save-every 1500
    touch runs/fm_adapters_v8/.done_sd21
  fi

elif [ "${WORKER}" = "D" ]; then
  # --- Worker D: Full 13-VAE Parity (Sequential Enc->Dec for LTX-2.3/2/0.9.8 for <28GB HBM + Mochi-1) ---
  if [ ! -f runs/fm_adapters_v8/.done_ltx23_enc ]; then
    echo ">>> [D1a] LTX-2.3 v8 Enc (D_LTX@4x -> E_W21@4x_t2 + Vision-D) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v8 \
      --new-vae ltx23 --graft-enc ltx4x_wan4x_t2 --freeze-dec \
      --unlock-dw-norms --lora-rank 64 --use-cmuon --lr 2.0e-4 \
      --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --basis-lr-mult 0.10 \
      --t0-boost 0.30 --boundary-boost 0.65 --f01-boost 0.50 --temp-vel-mult 1.45 \
      --max-gan-w 0.05 --s2-lat-w 0.85 --s2-perc-w 1.45 \
      --s1-steps 2600 --s2-steps 1200 --eval-every 650 --save-every 1900 \
      --save-name adapter_fm_ltx23_enc_v8.pt
    touch runs/fm_adapters_v8/.done_ltx23_enc
  fi

  if [ ! -f runs/fm_adapters_v8/.done_ltx23 ]; then
    echo ">>> [D1b] LTX-2.3 v8 Dec (D_W21@4x_fullt -> E_LTX@4x + Self-Cycle + Vision-D, Frozen D1a Enc) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v8 \
      --new-vae ltx23 --graft-enc ltx4x_wan4x_t2 --graft-dec wan4x_ltx4x \
      --init-enc-ckpt runs/fm_adapters_v8/adapter_fm_ltx23_enc_v8.pt --freeze-enc \
      --unlock-dw-norms --lora-rank 64 --use-cmuon --lr 2.0e-4 \
      --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --basis-lr-mult 0.10 \
      --u-noise-prob 0.30 --u-noise-sigma 0.04 --t0-boost 0.30 --boundary-boost 0.65 --f01-boost 0.50 --temp-vel-mult 1.45 \
      --max-gan-w 0.05 --s2-lat-w 0.85 --s2-perc-w 1.45 \
      --s1-steps 2600 --s2-steps 1200 --eval-every 650 --save-every 1900
    touch runs/fm_adapters_v8/.done_ltx23
  fi

  if [ ! -f runs/fm_adapters_v8/.done_mochi1 ]; then
    echo ">>> [D2] Mochi-1 v8 Pure-Latent (Deliberately Skips Artifact-Prone Mochi-1 Decoder!) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v8 \
      --new-vae mochi1 --interface-v2 --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.2e-4 \
      --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --basis-lr-mult 0.12 --freeze-dec \
      --t0-boost 0.25 --boundary-boost 0.50 --temp-vel-mult 1.35 \
      --max-gan-w 0.04 --s2-lat-w 0.85 --s2-perc-w 1.35 \
      --s1-steps 3000 --s2-steps 1000 --eval-every 750 --save-every 1500
    touch runs/fm_adapters_v8/.done_mochi1
  fi

  if [ ! -f runs/fm_adapters_v8/.done_ltx2_enc ]; then
    echo ">>> [D3a] LTX-2 v8 Enc (D_LTX2@4x -> E_W21@4x_t2) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v8 \
      --new-vae ltx2 --graft-enc ltx4x_wan4x_t2 --freeze-dec \
      --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.0e-4 \
      --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --basis-lr-mult 0.10 \
      --t0-boost 0.25 --boundary-boost 0.50 --f01-boost 0.40 --temp-vel-mult 1.35 \
      --max-gan-w 0.04 --s2-lat-w 0.85 --s2-perc-w 1.35 \
      --s1-steps 1800 --s2-steps 800 --eval-every 600 --save-every 1300 \
      --save-name adapter_fm_ltx2_enc_v8.pt
    touch runs/fm_adapters_v8/.done_ltx2_enc
  fi

  if [ ! -f runs/fm_adapters_v8/.done_ltx2 ]; then
    echo ">>> [D3b] LTX-2 v8 Dec (D_W21@4x_fullt -> E_LTX2@4x, Frozen D3a Enc) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v8 \
      --new-vae ltx2 --graft-enc ltx4x_wan4x_t2 --graft-dec wan4x_ltx4x \
      --init-enc-ckpt runs/fm_adapters_v8/adapter_fm_ltx2_enc_v8.pt --freeze-enc \
      --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.0e-4 \
      --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --basis-lr-mult 0.10 \
      --u-noise-prob 0.25 --u-noise-sigma 0.04 --t0-boost 0.25 --boundary-boost 0.50 --f01-boost 0.40 --temp-vel-mult 1.35 \
      --max-gan-w 0.04 --s2-lat-w 0.85 --s2-perc-w 1.35 \
      --s1-steps 1800 --s2-steps 800 --eval-every 600 --save-every 1300
    touch runs/fm_adapters_v8/.done_ltx2
  fi

  if [ ! -f runs/fm_adapters_v8/.done_ltx_video_enc ]; then
    echo ">>> [D4a] LTX-0.9.8 v8 Enc (D_LTX098@4x -> E_W21@4x_t2) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v8 \
      --new-vae ltx_video --graft-enc ltx4x_wan4x_t2 --freeze-dec \
      --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.0e-4 \
      --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --basis-lr-mult 0.10 \
      --t0-boost 0.25 --boundary-boost 0.50 --f01-boost 0.40 --temp-vel-mult 1.35 \
      --max-gan-w 0.04 --s2-lat-w 0.85 --s2-perc-w 1.35 \
      --s1-steps 1800 --s2-steps 800 --eval-every 600 --save-every 1300 \
      --save-name adapter_fm_ltx_video_enc_v8.pt
    touch runs/fm_adapters_v8/.done_ltx_video_enc
  fi

  if [ ! -f runs/fm_adapters_v8/.done_ltx_video ]; then
    echo ">>> [D4b] LTX-0.9.8 v8 Dec (D_W21@4x_fullt -> E_LTX098@4x, Frozen D4a Enc) — $(date)"
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v8 \
      --new-vae ltx_video --graft-enc ltx4x_wan4x_t2 --graft-dec wan4x_ltx4x \
      --init-enc-ckpt runs/fm_adapters_v8/adapter_fm_ltx_video_enc_v8.pt --freeze-enc \
      --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.0e-4 \
      --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --basis-lr-mult 0.10 \
      --u-noise-prob 0.25 --u-noise-sigma 0.04 --t0-boost 0.25 --boundary-boost 0.50 --f01-boost 0.40 --temp-vel-mult 1.35 \
      --max-gan-w 0.04 --s2-lat-w 0.85 --s2-perc-w 1.35 \
      --s1-steps 1800 --s2-steps 800 --eval-every 600 --save-every 1300
    touch runs/fm_adapters_v8/.done_ltx_video
  fi

elif [ "${WORKER}" = "GATE" ]; then
  echo ">>> [GATE] Full Quality Gate v8 (All 13 VAEs, 0.0ms Merged LoRA) — $(date)"
  python3 -u scripts/train_fm_gate.py --mode eval_gate_fm \
    --pretrain-dir runs/fm_backbone --out-dir runs/fm_quality_gate_v8 \
    --plugins \
      minimax_h3=runs/fm_adapters_v8/adapter_fm_minimax_h3_ema.pt \
      wan22=runs/fm_adapters_v8/adapter_fm_wan22_ema.pt \
      hunyuan=runs/fm_adapters_v8/adapter_fm_hunyuan_ema.pt \
      cogvideox=runs/fm_adapters_v8/adapter_fm_cogvideox_ema.pt \
      flux1=runs/fm_adapters_v8/adapter_fm_flux1_ema.pt \
      dcae32=runs/fm_adapters_v8/adapter_fm_dcae32_ema.pt \
      sdxl=runs/fm_adapters_v8/adapter_fm_sdxl_ema.pt \
      sd21=runs/fm_adapters_v8/adapter_fm_sd21_ema.pt \
      ltx23=runs/fm_adapters_v8/adapter_fm_ltx23_ema.pt \
      mochi1=runs/fm_adapters_v8/adapter_fm_mochi1_ema.pt \
      ltx2=runs/fm_adapters_v8/adapter_fm_ltx2_ema.pt \
      ltx_video=runs/fm_adapters_v8/adapter_fm_ltx_video_ema.pt
else
  echo "Unknown worker: ${WORKER}" >&2
  exit 1
fi

echo "======================================================================"
echo "[FM-v8 Worker ${WORKER}] COMPLETE at $(date)!"
echo "======================================================================"
