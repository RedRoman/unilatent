#!/usr/bin/env bash
set -euo pipefail

cd /cache/zihaohe/uni_latent_backbone
export ASCEND_RT_VISIBLE_DEVICES=7
source /cache/zihaohe/cross_latent_icml27/env.sh
export TORCH_HOME=/cache/zihaohe/torch_home_iqa_r4
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

mkdir -p runs/fm_adapters_v3 runs/fm_quality_gate_v3 logs

echo "======================================================================"
echo "[FM-v3] Starting 5-Stage Architectural Upgrade on 30837 NPU 7 at $(date)"
echo "        Frozen 53.98M backbone: runs/fm_backbone/fm_backbone_ema.pt"
echo "        Preserved v1 adapters : flux1, hunyuan, cogvideox"
echo "        Upgraded  v3 adapters : sdxl (Graft4x+U-Noise), dcae32 (Graft8x),"
echo "                                wan22 (CenterUnlocked), minimax_h3 (CenterUnlocked+Beat65)"
echo "======================================================================"

echo ""
echo ">>> [STAGE 1/5] SDXL v3 (Graft4xEndpoint + Step-0 f4_lin Ridge + U-Noise 0.55 + DW-LoRA + GAN-free S2) — $(date)"
python3 -u scripts/train_fm_gate.py --mode adapt_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v3 \
  --new-vae sdxl --graft-dec sdxl4x --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.2e-4 --bs-2d 4 \
  --u-noise-prob 0.55 --u-noise-sigma 0.22 --basis-lr-mult 0.15 \
  --max-gan-w 0.0 --s2-lat-w 0.85 --s2-perc-w 1.15 \
  --s1-steps 2600 --s2-steps 1200 --eval-every 650 --save-every 1300

echo ""
echo ">>> [STAGE 2/5] DC-AE32 v3 (Graft8xInterface D_DCAE@8x + Step-0 f8 Ridge + DW-LoRA) — $(date)"
python3 -u scripts/train_fm_gate.py --mode adapt_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v3 \
  --new-vae dcae32 --graft-enc dcae8x --unlock-dw-norms --lora-rank 64 --use-cmuon --lr 2.2e-4 --bs-2d 4 \
  --basis-lr-mult 0.10 --max-gan-w 0.15 --s2-lat-w 1.15 --s2-perc-w 0.85 --w-grid-override 1.2 \
  --s1-steps 4000 --s2-steps 1500 --eval-every 1000 --save-every 2000

echo ""
echo ">>> [STAGE 3/5] Wan 2.2 v3 (FMInterfaceV2 + CenterUnlockedMotionAlignV3 + DW-LoRA + Boundary-Boost) — $(date)"
python3 -u scripts/train_fm_gate.py --mode adapt_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v3 \
  --new-vae wan22 --interface-v2 --center-unlock --unlock-dw-norms --v2-stem-dim 192 --v2-unet-mid 288 \
  --lora-rank 48 --use-cmuon --lr 2.0e-4 --prob-3d 0.85 --t0-boost 0.35 --boundary-boost 0.50 \
  --basis-lr-mult 0.03 --temp-vel-mult 1.5 --grad-accum 2 --bs-3d-256 2 --bs-2d 4 \
  --max-gan-w 0.12 --s2-lat-w 1.15 --s2-perc-w 0.80 \
  --s1-steps 3000 --s2-steps 1000 --eval-every 1000 --save-every 1500

echo ""
echo ">>> [STAGE 4/5] MiniMax-H3 v3 (FMInterfaceV2 256/384 + CenterUnlockedMotionAlignV3 + DW-LoRA + Clean Beat65) — $(date)"
python3 -u scripts/train_fm_gate.py --mode adapt_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v3 \
  --new-vae minimax_h3 --interface-v2 --center-unlock --unlock-dw-norms --v2-stem-dim 256 --v2-unet-mid 384 \
  --lora-rank 64 --use-cmuon --lr 2.0e-4 --t0-boost 0.35 --boundary-boost 0.65 \
  --basis-lr-mult 0.03 --temp-vel-mult 1.6 --grad-accum 2 --bs-3d-256 2 --dec-every 4 \
  --max-gan-w 0.12 --s2-lat-w 1.15 --s2-perc-w 0.80 \
  --s1-steps 9000 --s2-steps 2000 --eval-every 1500 --save-every 3000

echo ""
echo ">>> [STAGE 5/5] Full Quality Gate v3 (Mixed v1 passing + v3 upgraded, 0.0ms merged LoRA + 1:1 zooms + 5-frame filmstrips) — $(date)"
python3 -u scripts/train_fm_gate.py --mode eval_gate_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_quality_gate_v3 \
  --plugins \
    minimax_h3=runs/fm_adapters_v3/adapter_fm_minimax_h3_ema.pt \
    wan22=runs/fm_adapters_v3/adapter_fm_wan22_ema.pt \
    dcae32=runs/fm_adapters_v3/adapter_fm_dcae32_ema.pt \
    sdxl=runs/fm_adapters_v3/adapter_fm_sdxl_ema.pt \
    flux1=runs/fm_adapters/adapter_fm_flux1_ema.pt \
    hunyuan=runs/fm_adapters/adapter_fm_hunyuan_ema.pt \
    cogvideox=runs/fm_adapters/adapter_fm_cogvideox_ema.pt

echo ""
echo "======================================================================"
echo "[FM-v3] ALL 5 STAGES COMPLETE at $(date)!"
echo "======================================================================"
