#!/usr/bin/env bash
set -euo pipefail

cd /cache/zihaohe/uni_latent_backbone
export ASCEND_RT_VISIBLE_DEVICES=7
source /cache/zihaohe/cross_latent_icml27/env.sh
export TORCH_HOME=/cache/zihaohe/torch_home_iqa_r4
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

mkdir -p runs/fm_adapters_v2 runs/fm_quality_gate_v2 logs

echo "======================================================================"
echo "[FM-v2] Starting 5-Stage Surgical Upgrade on 30837 NPU 7 at $(date)"
echo "        Frozen 53.98M backbone: runs/fm_backbone/fm_backbone_ema.pt"
echo "        Preserved v1 adapters : flux1, hunyuan, cogvideox"
echo "        Upgraded  v2 adapters : sdxl, dcae32, wan22, minimax_h3"
echo "======================================================================"

echo ""
echo ">>> [STAGE 1/5] SDXL v2 (GAN-free safe S2 + CMuon + bs=4) — $(date)"
python3 -u scripts/train_fm_gate.py --mode adapt_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v2 \
  --new-vae sdxl --lora-rank 48 --use-cmuon --lr 2.0e-4 --bs-2d 4 \
  --max-gan-w 0.0 --s2-lat-w 1.15 --s2-perc-w 0.75 \
  --s1-steps 2600 --s2-steps 1200 --eval-every 650 --save-every 1300

echo ""
echo ">>> [STAGE 2/5] DC-AE32 v2 (FMInterfaceV2 + smooth_2d bilinear base + 32x->16x->8x PixelShuffle + GAN-free S2) — $(date)"
python3 -u scripts/train_fm_gate.py --mode adapt_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v2 \
  --new-vae dcae32 --interface-v2 --lora-rank 64 --use-cmuon --lr 2.2e-4 --bs-2d 4 \
  --max-gan-w 0.0 --s2-lat-w 1.15 --s2-perc-w 0.75 --w-grid-override 1.2 \
  --s1-steps 5500 --s2-steps 1600 --eval-every 1000 --save-every 2500

echo ""
echo ">>> [STAGE 3/5] Wan 2.2 v2 (FMInterfaceV2 + 12-block PhaseCond + 16x<->32x U-Net + t=0 boost + prob3d=0.85) — $(date)"
python3 -u scripts/train_fm_gate.py --mode adapt_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v2 \
  --new-vae wan22 --interface-v2 --lora-rank 48 --use-cmuon --lr 2.0e-4 \
  --prob-3d 0.85 --t0-boost 0.35 --grad-accum 2 --bs-3d-256 2 --bs-2d 4 \
  --max-gan-w 0.15 --s2-lat-w 1.15 --s2-perc-w 0.75 \
  --s1-steps 3000 --s2-steps 1000 --eval-every 1000 --save-every 1500

echo ""
echo ">>> [STAGE 4/5] MiniMax-H3 v2 (FMInterfaceV2 + 12-block PhaseCond + 16x<->32x U-Net + t=0 boost + RealDiT + 1.4 epochs) — $(date)"
python3 -u scripts/train_fm_gate.py --mode adapt_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v2 \
  --new-vae minimax_h3 --interface-v2 --lora-rank 64 --use-cmuon --lr 2.0e-4 \
  --t0-boost 0.35 --grad-accum 2 --bs-3d-256 2 --dec-every 2 \
  --max-gan-w 0.15 --s2-lat-w 1.15 --s2-perc-w 0.75 \
  --s1-steps 7500 --s2-steps 1600 --eval-every 1500 --save-every 2500

echo ""
echo ">>> [STAGE 5/5] Full Quality Gate v2 (Mixed v1 passing + v2 upgraded, 0.0ms merged LoRA + 1:1 zooms + 5-frame filmstrips) — $(date)"
python3 -u scripts/train_fm_gate.py --mode eval_gate_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_quality_gate_v2 \
  --plugins \
    minimax_h3=runs/fm_adapters_v2/adapter_fm_minimax_h3_ema.pt \
    wan22=runs/fm_adapters_v2/adapter_fm_wan22_ema.pt \
    dcae32=runs/fm_adapters_v2/adapter_fm_dcae32_ema.pt \
    sdxl=runs/fm_adapters_v2/adapter_fm_sdxl_ema.pt \
    flux1=runs/fm_adapters/adapter_fm_flux1_ema.pt \
    hunyuan=runs/fm_adapters/adapter_fm_hunyuan_ema.pt \
    cogvideox=runs/fm_adapters/adapter_fm_cogvideox_ema.pt

echo ""
echo "======================================================================"
echo "[FM-v2] ALL 5 STAGES COMPLETE at $(date)!"
echo "======================================================================"
