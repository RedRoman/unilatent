#!/usr/bin/env bash
set -euo pipefail

cd /cache/zihaohe/uni_latent_backbone
export ASCEND_RT_VISIBLE_DEVICES=7
source /cache/zihaohe/cross_latent_icml27/env.sh
export TORCH_HOME=/cache/zihaohe/torch_home_iqa_r4
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

mkdir -p runs/fm_adapters_v4 runs/fm_quality_gate_v4 logs

echo "======================================================================"
echo "[FM-v4] Starting Complete 5-Stage Breakthrough Pipeline on 30837 NPU 7 at $(date)"
echo "        Frozen 53.98M backbone : runs/fm_backbone/fm_backbone_ema.pt"
echo "        Preserved passing VAEs : flux1/hunyuan/cogvideox (v1), dcae32-Graft8x (v3)"
echo "        Upgraded  v4 pillars   : SDXL (D_Wan2.1@4x -> AliasFreeU-Net -> E_SDXL@4x)"
echo "                                 Wan 2.2 (D_Wan2.2@8x Graft8x, Step-0 R2=0.982!)"
echo "                                 MiniMax-H3 (D_H3@ViT-K18 Graft, Step-0 R2=0.893+!)"
echo "                                 O(1) Universal Canonical-U 2-Step Rectified-Flow Refiner"
echo "======================================================================"

echo ""
echo ">>> [STAGE 1/5] SDXL v4 (D_Wan2.1@4x -> AliasFree 4x Graft U-Net -> E_SDXL@4x->8x, CLEAN S2!) — $(date)"
python3 -u scripts/train_fm_gate.py --mode adapt_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v4 \
  --new-vae sdxl --graft-dec wan4x_sdxl4x --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.2e-4 --bs-2d 4 \
  --u-noise-prob 0.20 --u-noise-sigma 0.03 --basis-lr-mult 0.10 \
  --max-gan-w 0.0 --s2-lat-w 0.85 --s2-perc-w 1.25 \
  --s1-steps 3600 --s2-steps 1600 --eval-every 900 --save-every 1800

echo ""
echo ">>> [STAGE 2/5] Wan 2.2 v4 (D_Wan2.2@8x Mid-Hierarchy Graft, 26x faster than decode, ZERO RGB!) — $(date)"
python3 -u scripts/train_fm_gate.py --mode adapt_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v4 \
  --new-vae wan22 --graft-enc wan22_8x --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.0e-4 \
  --prob-3d 0.80 --t0-boost 0.30 --boundary-boost 0.35 --basis-lr-mult 0.05 --temp-vel-mult 1.4 \
  --grad-accum 2 --bs-3d-256 2 --bs-2d 4 --max-gan-w 0.12 --s2-lat-w 1.15 --s2-perc-w 0.85 \
  --s1-steps 2800 --s2-steps 1000 --eval-every 950 --save-every 1400

echo ""
echo ">>> [STAGE 3/5] MiniMax-H3 v4 (D_H3@ViT-K18 Mid-Depth Graft + CenterUnlockedMotionAlignV3 + Clean Beat65) — $(date)"
python3 -u scripts/train_fm_gate.py --mode adapt_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v4 \
  --new-vae minimax_h3 --graft-enc h3_vit18 --unlock-dw-norms --v2-stem-dim 256 --v2-unet-mid 384 \
  --lora-rank 64 --use-cmuon --lr 1.8e-4 --t0-boost 0.35 --boundary-boost 0.65 \
  --basis-lr-mult 0.03 --temp-vel-mult 1.6 --grad-accum 2 --bs-3d-256 2 --dec-every 4 \
  --max-gan-w 0.12 --s2-lat-w 1.15 --s2-perc-w 0.85 \
  --s1-steps 5000 --s2-steps 1500 --eval-every 1000 --save-every 2500

echo ""
echo ">>> [STAGE 4/5] Pillar 3: O(1) Universal Canonical-U 2-Step Residual Rectified-Flow Refiner (UniLatentFlowU) — $(date)"
python3 -u scripts/train_fm_gate.py --mode train_flow_u \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v4 \
  --plugins \
    minimax_h3=runs/fm_adapters_v4/adapter_fm_minimax_h3_ema.pt \
    wan22=runs/fm_adapters_v4/adapter_fm_wan22_ema.pt \
    dcae32=runs/fm_adapters_v3/adapter_fm_dcae32_ema.pt \
  --lr 2.5e-4 --flow-sigma-init 0.10 --max-gan-w 0.10 --s2-perc-w 0.90 \
  --s1-steps 3500 --s2-steps 2000 --eval-every 1100

echo ""
echo ">>> [STAGE 5/5] Full Quality Gate v4 (Mixed v1+v3+v4 + O(1) FlowU + Base Ablation + 1:1 Zooms + 5f Filmstrips) — $(date)"
python3 -u scripts/train_fm_gate.py --mode eval_gate_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_quality_gate_v4 \
  --plugins \
    minimax_h3=runs/fm_adapters_v4/adapter_fm_minimax_h3_ema.pt \
    wan22=runs/fm_adapters_v4/adapter_fm_wan22_ema.pt \
    sdxl=runs/fm_adapters_v4/adapter_fm_sdxl_ema.pt \
    dcae32=runs/fm_adapters_v3/adapter_fm_dcae32_ema.pt \
    flux1=runs/fm_adapters/adapter_fm_flux1_ema.pt \
    hunyuan=runs/fm_adapters/adapter_fm_hunyuan_ema.pt \
    cogvideox=runs/fm_adapters/adapter_fm_cogvideox_ema.pt \
  --flow-u-ckpt runs/fm_adapters_v4/unilatent_flow_u_best_ema.pt \
  --flow-u-sources minimax_h3,wan22,dcae32

echo ""
echo "======================================================================"
echo "[FM-v4] ALL 5 STAGES COMPLETE at $(date)!"
echo "======================================================================"
