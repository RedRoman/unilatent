#!/usr/bin/env bash
set -euo pipefail

cd /cache/zihaohe/uni_latent_backbone
export ASCEND_RT_VISIBLE_DEVICES=7
source /cache/zihaohe/cross_latent_icml27/env.sh
export TORCH_HOME=/cache/zihaohe/torch_home_iqa_r4
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

mkdir -p runs/fm_adapters_v7 runs/fm_quality_gate_v7 logs

echo "======================================================================"
echo "[FM-v7] Starting 100% Symmetric 2D+3D Mid-Hierarchy Graft Upgrade on 30837 NPU 7 at $(date)"
echo "        Frozen 53.98M backbone : runs/fm_backbone/fm_backbone_ema.pt"
echo "        Preserved passing VAEs : DC-AE32 (v6), FLUX->U (v5), U->Wan2.2 (v6), U->Hunyuan (v6), U->H3 (v4)"
echo "        Upgraded  v7 VAEs (7)  :"
echo "          1. MiniMax-H3 (H3->U)  : Exact 17f-Chunk 5-Phase ViT-K18 -> E_W21@4x_t2 (ZERO flow, ZERO f17 cliff!)"
echo "          2. Wan 2.2   (W22->U)  : D_W22@4x_t1->t2(2048) -> E_W21@4x_t2 (Frozen v6 U->W22)"
echo "          3. Hunyuan   (HY->U)   : D_HY@2x_t2->4x(2048)  -> E_W21@4x_t2 (Frozen v6 U->HY)"
echo "          4. CogVideoX (CVX->U)  : D_CVX@2x_t1->4x(2048) -> E_W21@4x_t2 (+ warm U->CVX)"
echo "          5. FLUX.1    (U->FLUX) : D_W21@2x->4x(768) -> E_FLUX@4x (Frozen v5 FLUX->U)"
echo "          6. SDXL      (Sym)     : D_SDXL@4x -> E_W21@4x + D_W21@2x->4x(768) -> E_SDXL@4x"
echo "          7. SD 2.1    (Sym)     : D_SD21@4x -> E_W21@4x + D_W21@2x->4x(768) -> E_SD21@4x"
echo "======================================================================"

if [ ! -f runs/fm_adapters_v7/.done_minimax_h3 ]; then
  echo ""
  echo ">>> [STAGE 1/8] MiniMax-H3 v7 (Exact 17f-Chunk 5-Phase ViT-K18 -> E_W21@4x_t2, ZERO Flow, Frozen v4 Dec) — $(date)"
  python3 -u scripts/train_fm_gate.py --mode adapt_fm \
    --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v7 \
    --new-vae minimax_h3 --graft-enc h3_vit18_wan4x_t2 \
    --init-dec-ckpt runs/fm_adapters_v4/adapter_fm_minimax_h3_ema.pt --freeze-dec \
    --unlock-dw-norms --lora-rank 64 --use-cmuon --lr 2.0e-4 --bs-3d-256 1 --grad-accum 2 \
    --prob-3d 1.0 --basis-lr-mult 0.08 --t0-boost 0.30 --boundary-boost 0.65 --temp-vel-mult 1.45 \
    --max-gan-w 0.0 --s2-lat-w 0.85 --s2-perc-w 1.35 \
    --s1-steps 4200 --s2-steps 1600 --eval-every 1050 --save-every 2100
  touch runs/fm_adapters_v7/.done_minimax_h3
fi

if [ ! -f runs/fm_adapters_v7/.done_wan22 ]; then
  echo ""
  echo ">>> [STAGE 2/8] Wan 2.2 v7 (D_W22@4x->t2pack -> E_W21@4x_t2, Frozen v6 Dec) — $(date)"
  python3 -u scripts/train_fm_gate.py --mode adapt_fm \
    --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v7 \
    --new-vae wan22 --graft-enc wan22_4x_wan4x_t2 --graft-dec wan4x_wan22_8x \
    --init-dec-ckpt runs/fm_adapters_v6/adapter_fm_wan22_ema.pt --freeze-dec \
    --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.2e-4 --bs-2d 2 --bs-3d-256 1 --grad-accum 2 \
    --prob-3d 0.72 --basis-lr-mult 0.10 --t0-boost 0.25 --boundary-boost 0.50 --temp-vel-mult 1.35 \
    --max-gan-w 0.0 --s2-lat-w 0.85 --s2-perc-w 1.35 \
    --s1-steps 3000 --s2-steps 1200 --eval-every 750 --save-every 1500
  touch runs/fm_adapters_v7/.done_wan22
fi

if [ ! -f runs/fm_adapters_v7/.done_hunyuan ]; then
  echo ""
  echo ">>> [STAGE 3/8] Hunyuan v7 (D_HY@2x->4x_t2 -> E_W21@4x_t2, Frozen v6 Dec) — $(date)"
  python3 -u scripts/train_fm_gate.py --mode adapt_fm \
    --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v7 \
    --new-vae hunyuan --graft-enc hunyuan_2x_wan4x_t2 --graft-dec wan4x_hunyuan4x \
    --init-dec-ckpt runs/fm_adapters_v6/adapter_fm_hunyuan_ema.pt --freeze-dec \
    --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.2e-4 --bs-3d-256 1 --grad-accum 2 \
    --prob-3d 1.0 --basis-lr-mult 0.10 --t0-boost 0.25 --boundary-boost 0.50 --temp-vel-mult 1.35 \
    --max-gan-w 0.0 --s2-lat-w 0.85 --s2-perc-w 1.35 \
    --s1-steps 2800 --s2-steps 1200 --eval-every 700 --save-every 1400
  touch runs/fm_adapters_v7/.done_hunyuan
fi

if [ ! -f runs/fm_adapters_v7/.done_cogvideox ]; then
  echo ""
  echo ">>> [STAGE 4/8] CogVideoX v7 (D_CVX@2x->4x_t2 -> E_W21@4x_t2 + Warm Endpoint) — $(date)"
  python3 -u scripts/train_fm_gate.py --mode adapt_fm \
    --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v7 \
    --new-vae cogvideox --graft-enc cogvideox_2x_wan4x_t2 \
    --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.2e-4 --bs-3d-256 1 --grad-accum 2 \
    --prob-3d 1.0 --dec-every 4 --basis-lr-mult 0.10 --t0-boost 0.25 --boundary-boost 0.50 --temp-vel-mult 1.35 \
    --max-gan-w 0.0 --s2-lat-w 0.85 --s2-perc-w 1.35 \
    --s1-steps 2600 --s2-steps 1000 --eval-every 650 --save-every 1300
  touch runs/fm_adapters_v7/.done_cogvideox
fi

if [ ! -f runs/fm_adapters_v7/.done_flux1 ]; then
  echo ""
  echo ">>> [STAGE 5/8] FLUX.1 v7 (Frozen v5 Enc + D_W21@2x->4x(768) -> E_FLUX@4x Endpoint) — $(date)"
  python3 -u scripts/train_fm_gate.py --mode adapt_fm \
    --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v7 \
    --new-vae flux1 --graft-enc flux4x_wan4x --graft-dec wan2x_flux4x \
    --init-enc-ckpt runs/fm_adapters_v5/adapter_fm_flux1_ema.pt --freeze-enc \
    --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.2e-4 --bs-2d 2 --grad-accum 2 \
    --u-noise-prob 0.20 --u-noise-sigma 0.03 --basis-lr-mult 0.10 \
    --max-gan-w 0.0 --s2-lat-w 0.75 --s2-perc-w 1.50 \
    --s1-steps 3200 --s2-steps 1500 --eval-every 800 --save-every 1600
  touch runs/fm_adapters_v7/.done_flux1
fi

if [ ! -f runs/fm_adapters_v7/.done_sdxl ]; then
  echo ""
  echo ">>> [STAGE 6/8] SDXL v7 (Symmetric D_SDXL@4x -> E_W21@4x + D_W21@2x->4x(768) -> E_SDXL@4x) — $(date)"
  python3 -u scripts/train_fm_gate.py --mode adapt_fm \
    --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v7 \
    --new-vae sdxl --graft-enc sdxl4x_wan4x --graft-dec wan2x_sdxl4x \
    --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.2e-4 --bs-2d 2 --grad-accum 2 \
    --u-noise-prob 0.20 --u-noise-sigma 0.03 --basis-lr-mult 0.10 \
    --max-gan-w 0.0 --s2-lat-w 0.80 --s2-perc-w 1.40 \
    --s1-steps 3400 --s2-steps 1500 --eval-every 850 --save-every 1700
  touch runs/fm_adapters_v7/.done_sdxl
fi

if [ ! -f runs/fm_adapters_v7/.done_sd21 ]; then
  echo ""
  echo ">>> [STAGE 7/8] SD 2.1 v7 (Symmetric D_SD21@4x -> E_W21@4x + D_W21@2x->4x(768) -> E_SD21@4x) — $(date)"
  python3 -u scripts/train_fm_gate.py --mode adapt_fm \
    --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v7 \
    --new-vae sd21 --graft-enc sd21_4x_wan4x --graft-dec wan2x_sd21_4x \
    --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.2e-4 --bs-2d 2 --grad-accum 2 \
    --u-noise-prob 0.20 --u-noise-sigma 0.03 --basis-lr-mult 0.10 \
    --max-gan-w 0.0 --s2-lat-w 0.80 --s2-perc-w 1.35 \
    --s1-steps 2800 --s2-steps 1200 --eval-every 700 --save-every 1400
  touch runs/fm_adapters_v7/.done_sd21
fi

echo ""
echo ">>> [STAGE 8/8] Full Quality Gate v7 (0.0ms Merged LoRA + 1024^2 + 480p OOD-HR + 1:1 Zooms + 5f Filmstrips + MP4s) — $(date)"
python3 -u scripts/train_fm_gate.py --mode eval_gate_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_quality_gate_v7 \
  --plugins \
    minimax_h3=runs/fm_adapters_v7/adapter_fm_minimax_h3_ema.pt \
    wan22=runs/fm_adapters_v7/adapter_fm_wan22_ema.pt \
    hunyuan=runs/fm_adapters_v7/adapter_fm_hunyuan_ema.pt \
    cogvideox=runs/fm_adapters_v7/adapter_fm_cogvideox_ema.pt \
    flux1=runs/fm_adapters_v7/adapter_fm_flux1_ema.pt \
    sdxl=runs/fm_adapters_v7/adapter_fm_sdxl_ema.pt \
    sd21=runs/fm_adapters_v7/adapter_fm_sd21_ema.pt \
    dcae32=runs/fm_adapters_v6/adapter_fm_dcae32_ema.pt

echo ""
echo "======================================================================"
echo "[FM-v7] ALL 8 STAGES COMPLETE at $(date)!"
echo "======================================================================"
