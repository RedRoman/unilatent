#!/usr/bin/env bash
set -euo pipefail
# UniLatent-FM v8 Core Paper Ablations (Foundation-Backbone Transfer + Self-Cycle U-Noise + Pure-IO vs Graft Pareto)
# Usage: bash scripts/run_v8_core_ablations.sh <npu_id>

NPU_ID="${1:?Usage: $0 <npu_id>}"
cd /cache/zihaohe/uni_latent_backbone
export ASCEND_RT_VISIBLE_DEVICES="${NPU_ID}"
source /cache/zihaohe/cross_latent_icml27/env.sh
export TORCH_HOME=/cache/zihaohe/torch_home_iqa_r4
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

mkdir -p runs/fm_ablations_v8 logs

echo "=== [Ablation 1] Pretrained Frozen 53.98M Backbone vs Cold-Start No-Backbone (FLUX.1 & Hunyuan, N=50 / 200 / Full) ==="
for N_CAP in 50 200; do
  # Pretrained Frozen Backbone + LoRA on FLUX.1 (few-shot)
  if [ ! -f "runs/fm_ablations_v8/.done_pt_flux_n${N_CAP}" ]; then
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_ablations_v8 \
      --new-vae flux1 --max-train-samples "${N_CAP}" --unlock-dw-norms --lora-rank 48 \
      --use-cmuon --lr 2.2e-4 --bs-2d 2 --grad-accum 2 --s1-steps 1000 --s2-steps 0 --eval-every 500 \
      --save-name "abl_pt_flux1_n${N_CAP}.pt"
    touch "runs/fm_ablations_v8/.done_pt_flux_n${N_CAP}"
  fi
  # Cold-Start Random Backbone (no pretrained foundation) on FLUX.1 (few-shot)
  if [ ! -f "runs/fm_ablations_v8/.done_cs_flux_n${N_CAP}" ]; then
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_ablations_v8 \
      --new-vae flux1 --cold-start --cold-start-full --max-train-samples "${N_CAP}" \
      --use-cmuon --lr 2.2e-4 --bs-2d 2 --grad-accum 2 --s1-steps 1000 --s2-steps 0 --eval-every 500 \
      --save-name "abl_cs_flux1_n${N_CAP}.pt"
    touch "runs/fm_ablations_v8/.done_cs_flux_n${N_CAP}"
  fi
  # Pretrained Frozen Backbone + LoRA on Unseen Hunyuan 3D (few-shot)
  if [ ! -f "runs/fm_ablations_v8/.done_pt_hy_n${N_CAP}" ]; then
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_ablations_v8 \
      --new-vae hunyuan --max-train-samples "${N_CAP}" --unlock-dw-norms --lora-rank 48 \
      --use-cmuon --lr 2.0e-4 --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --s1-steps 1000 --s2-steps 0 --eval-every 500 \
      --save-name "abl_pt_hunyuan_n${N_CAP}.pt"
    touch "runs/fm_ablations_v8/.done_pt_hy_n${N_CAP}"
  fi
  # Cold-Start Random Backbone on Unseen Hunyuan 3D (few-shot)
  if [ ! -f "runs/fm_ablations_v8/.done_cs_hy_n${N_CAP}" ]; then
    python3 -u scripts/train_fm_gate.py --mode adapt_fm \
      --pretrain-dir runs/fm_backbone --out-dir runs/fm_ablations_v8 \
      --new-vae hunyuan --cold-start --cold-start-full --max-train-samples "${N_CAP}" \
      --use-cmuon --lr 2.0e-4 --bs-3d-256 1 --grad-accum 2 --prob-3d 1.0 --s1-steps 1000 --s2-steps 0 --eval-every 500 \
      --save-name "abl_cs_hunyuan_n${N_CAP}.pt"
    touch "runs/fm_ablations_v8/.done_cs_hy_n${N_CAP}"
  fi
done

echo "=== [Ablation 2] Self-Cycle U-Noise Robustness (SDXL Dec: u_noise=0.0 vs v8 u_noise=0.35 on 2-hop DC-AE32/FLUX->SDXL) ==="
if [ ! -f "runs/fm_ablations_v8/.done_sdxl_nonoise" ]; then
  python3 -u scripts/train_fm_gate.py --mode adapt_fm \
    --pretrain-dir runs/fm_backbone --out-dir runs/fm_ablations_v8 \
    --new-vae sdxl --graft-enc sdxl4x_wan4x --graft-dec wan2x_sdxl2x \
    --init-enc-ckpt runs/fm_adapters_v7/adapter_fm_sdxl_ema.pt --freeze-enc \
    --unlock-dw-norms --lora-rank 48 --use-cmuon --lr 2.0e-4 \
    --bs-2d 2 --grad-accum 2 --u-noise-prob 0.0 --u-noise-sigma 0.0 --basis-lr-mult 0.10 \
    --max-gan-w 0.05 --s2-lat-w 0.80 --s2-perc-w 1.45 \
    --s1-steps 1800 --s2-steps 800 --eval-every 900 \
    --save-name "abl_sdxl_nonoise_ema.pt"
  touch "runs/fm_ablations_v8/.done_sdxl_nonoise"
fi

echo "=== [Ablation 3] Quantitative Evaluation of All Ablation Variants ==="
python3 -u scripts/eval_fm_v8_parity_suite.py \
  --pretrain-dir runs/fm_backbone --out-dir runs/fm_ablations_v8/eval_nonoise \
  --tasks core_2d --plugins \
    flux1=runs/fm_adapters_v8/adapter_fm_flux1_ema.pt \
    dcae32=runs/fm_adapters_v8/adapter_fm_dcae32_ema.pt \
    sdxl=runs/fm_ablations_v8/abl_sdxl_nonoise_ema.pt \
    sd21=runs/fm_adapters_v8/adapter_fm_sd21_ema.pt

echo "=== CORE ABLATIONS COMPLETE ==="
