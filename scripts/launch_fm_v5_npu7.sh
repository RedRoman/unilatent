#!/usr/bin/env bash
set -euo pipefail

cd /cache/zihaohe/uni_latent_backbone
export ASCEND_RT_VISIBLE_DEVICES=7
source /cache/zihaohe/cross_latent_icml27/env.sh
export TORCH_HOME=/cache/zihaohe/torch_home_iqa_r4
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

mkdir -p runs/fm_adapters_v5 runs/fm_quality_gate_v5 logs

echo "======================================================================"
echo "[FM-v5] Starting Symmetric 4x Mid-Hierarchy 2D Upgrade on 30837 NPU 7 at $(date)"
echo "        Frozen 53.98M backbone : runs/fm_backbone/fm_backbone_ema.pt"
echo "        Preserved passing VAEs : hunyuan/cogvideox (v1), wan22/minimax_h3 (v4)"
echo "        Upgraded  v5 2D VAEs   : FLUX.1  (D_FLUX@4x->E_Wan2.1@4x + D_Wan2.1@4x->E_FLUX@4x, Clean S2 + v8/2d f4)"
echo "                                 DC-AE32 (D_DCAE@4x->E_Wan2.1@4x, Alias-Free GAN-Free Clean S2 + v8/2d f4)"
echo "                                 SDXL    (warm-started v4 + full sharp v8/2d f4 supervision)"
echo "======================================================================"

echo ""
echo ">>> [STAGE 1/4] FLUX.1 v5 (Bidirectional Symmetric 4x Mid-Hierarchy Graft + Sharp v8/2d f4 + Clean S2) — $(date)"
python3 -u scripts/train_fm_gate.py --mode adapt_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v5 \
  --new-vae flux1 --graft-enc flux4x_wan4x --graft-dec wan4x_flux4x \
  --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.2e-4 --bs-2d 2 --grad-accum 2 \
  --u-noise-prob 0.25 --u-noise-sigma 0.04 --basis-lr-mult 0.10 \
  --max-gan-w 0.0 --s2-lat-w 0.85 --s2-perc-w 1.25 \
  --s1-steps 3600 --s2-steps 1600 --eval-every 900 --save-every 1800

echo ""
echo ">>> [STAGE 2/4] DC-AE32 v5 (D_DCAE@4x -> AliasFree 4x U-Net -> E_Wan2.1@4x + Sharp v8/2d f4 + GAN-Free Clean S2) — $(date)"
python3 -u scripts/train_fm_gate.py --mode adapt_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v5 \
  --new-vae dcae32 --graft-enc dcae4x_wan4x \
  --unlock-dw-norms --lora-rank 64 --use-cmuon --lr 2.2e-4 --bs-2d 2 --grad-accum 2 \
  --basis-lr-mult 0.10 --max-gan-w 0.0 --s2-lat-w 0.90 --s2-perc-w 1.25 --w-grid-override 1.0 \
  --s1-steps 3800 --s2-steps 1600 --eval-every 950 --save-every 1900

echo ""
echo ">>> [STAGE 3/4] SDXL v5 (Warm-Start from v4 + Sharp v8/2d f4 Supervision + Clean S2) — $(date)"
python3 -u scripts/train_fm_gate.py --mode adapt_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v5 \
  --new-vae sdxl --graft-dec wan4x_sdxl4x \
  --init-adapter-ckpt runs/fm_adapters_v4/adapter_fm_sdxl_ema.pt \
  --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 1.2e-4 --bs-2d 2 --grad-accum 2 \
  --u-noise-prob 0.20 --u-noise-sigma 0.03 --basis-lr-mult 0.05 \
  --max-gan-w 0.0 --s2-lat-w 0.85 --s2-perc-w 1.25 \
  --s1-steps 1600 --s2-steps 1000 --eval-every 800 --save-every 1600

echo ""
echo ">>> [STAGE 4/4] Full Quality Gate v5 (0.0ms Merged LoRA + Oracle Ceiling Strips + 1:1 Zooms + 5f Filmstrips) — $(date)"
python3 -u scripts/train_fm_gate.py --mode eval_gate_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_quality_gate_v5 \
  --plugins \
    flux1=runs/fm_adapters_v5/adapter_fm_flux1_ema.pt \
    dcae32=runs/fm_adapters_v5/adapter_fm_dcae32_ema.pt \
    sdxl=runs/fm_adapters_v5/adapter_fm_sdxl_ema.pt \
    minimax_h3=runs/fm_adapters_v4/adapter_fm_minimax_h3_ema.pt \
    wan22=runs/fm_adapters_v4/adapter_fm_wan22_ema.pt \
    hunyuan=runs/fm_adapters/adapter_fm_hunyuan_ema.pt \
    cogvideox=runs/fm_adapters/adapter_fm_cogvideox_ema.pt

echo ""
echo "======================================================================"
echo "[FM-v5] ALL 4 STAGES COMPLETE at $(date)!"
echo "======================================================================"
