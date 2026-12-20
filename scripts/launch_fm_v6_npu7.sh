#!/usr/bin/env bash
set -euo pipefail

cd /cache/zihaohe/uni_latent_backbone
export ASCEND_RT_VISIBLE_DEVICES=7
source /cache/zihaohe/cross_latent_icml27/env.sh
export TORCH_HOME=/cache/zihaohe/torch_home_iqa_r4
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

mkdir -p runs/fm_adapters_v6 runs/fm_quality_gate_v6 logs

echo "======================================================================"
echo "[FM-v6] Starting Unified 3D+2D Mid-Hierarchy Graft Upgrade on 30837 NPU 7 at $(date)"
echo "        Frozen 53.98M backbone : runs/fm_backbone/fm_backbone_ema.pt"
echo "        Preserved passing VAEs : FLUX.1/SDXL (v5), MiniMax-H3 (v4), CogVideoX (v1)"
echo "                                 Wan 2.2->U (v4 frozen), Hunyuan->U (v1 frozen)"
echo "        Upgraded  v6 VAEs      : Wan 2.2 (U->Wan2.2: D_W21@4x_t2 -> E_W22@8x_t2, ZERO flow jitter!)"
echo "                                 Hunyuan (U->Hunyuan: D_W21@4x_t2 -> E_HY@4x_t2, full 33f Oracle S2!)"
echo "                                 DC-AE32 (DC->U: D_DCAE@2x->4x(1024) -> E_W21@4x, DCAE32-Oracle S2!)"
echo "======================================================================"

echo ""
echo ">>> [STAGE 1/4] Wan 2.2 v6 (Frozen v4 Enc + Zero-Flow D_W21@4x_t2 -> E_W22@8x_t2 Endpoint + Full 33f Anti-Jitter S2) — $(date)"
python3 -u scripts/train_fm_gate.py --mode adapt_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v6 \
  --new-vae wan22 --graft-enc wan22_8x --graft-dec wan4x_wan22_8x \
  --init-enc-ckpt runs/fm_adapters_v4/adapter_fm_wan22_ema.pt --freeze-enc \
  --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.2e-4 --bs-2d 2 --bs-3d-256 1 --grad-accum 2 \
  --prob-3d 0.72 --u-noise-prob 0.30 --u-noise-sigma 0.05 --basis-lr-mult 0.10 \
  --t0-boost 0.25 --boundary-boost 0.50 --temp-vel-mult 1.35 \
  --max-gan-w 0.0 --s2-lat-w 0.85 --s2-perc-w 1.35 \
  --s1-steps 3200 --s2-steps 1400 --eval-every 800 --save-every 1600

echo ""
echo ">>> [STAGE 2/4] Hunyuan v6 (Frozen v1 Enc + Zero-Flow D_W21@4x_t2 -> E_HY@4x_t2 Endpoint + Full 33f Oracle S2) — $(date)"
python3 -u scripts/train_fm_gate.py --mode adapt_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v6 \
  --new-vae hunyuan --graft-dec wan4x_hunyuan4x \
  --init-enc-ckpt runs/fm_adapters/adapter_fm_hunyuan_ema.pt --freeze-enc \
  --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.2e-4 --bs-3d-256 1 --grad-accum 2 \
  --prob-3d 1.0 --u-noise-prob 0.30 --u-noise-sigma 0.05 --basis-lr-mult 0.10 \
  --t0-boost 0.25 --boundary-boost 0.50 --temp-vel-mult 1.35 \
  --max-gan-w 0.0 --s2-lat-w 0.85 --s2-perc-w 1.35 \
  --s1-steps 3000 --s2-steps 1200 --eval-every 750 --save-every 1500

echo ""
echo ">>> [STAGE 3/4] DC-AE32 v6 (D_DCAE@2x->4x(1024) -> E_W21@4x + DCAE32-Oracle Sharp S2, GAN-Free) — $(date)"
python3 -u scripts/train_fm_gate.py --mode adapt_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_adapters_v6 \
  --new-vae dcae32 --graft-enc dcae2x_wan4x --self-oracle-s2 \
  --unlock-dw-norms --lora-rank 64 --use-cmuon --lr 2.2e-4 --bs-2d 2 --grad-accum 2 \
  --basis-lr-mult 0.10 --max-gan-w 0.0 --s2-lat-w 0.55 --s2-perc-w 1.65 --w-grid-override 1.0 \
  --s1-steps 3600 --s2-steps 1600 --eval-every 900 --save-every 1800

echo ""
echo ">>> [STAGE 4/4] Full Quality Gate v6 (0.0ms Merged LoRA + Oracle Ceiling Strips + 1:1 Zooms + 5f Filmstrips + MP4s) — $(date)"
python3 -u scripts/train_fm_gate.py --mode eval_gate_fm \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_quality_gate_v6 \
  --plugins \
    flux1=runs/fm_adapters_v5/adapter_fm_flux1_ema.pt \
    sdxl=runs/fm_adapters_v5/adapter_fm_sdxl_ema.pt \
    dcae32=runs/fm_adapters_v6/adapter_fm_dcae32_ema.pt \
    wan22=runs/fm_adapters_v6/adapter_fm_wan22_ema.pt \
    hunyuan=runs/fm_adapters_v6/adapter_fm_hunyuan_ema.pt \
    minimax_h3=runs/fm_adapters_v4/adapter_fm_minimax_h3_ema.pt \
    cogvideox=runs/fm_adapters/adapter_fm_cogvideox_ema.pt

echo ""
echo "======================================================================"
echo "[FM-v6] ALL 4 STAGES COMPLETE at $(date)!"
echo "======================================================================"
