#!/usr/bin/env bash
set -euo pipefail
source /cache/zihaohe/cross_latent_icml27/env_v8.sh
export ASCEND_RT_VISIBLE_DEVICES=4
cd /cache/zihaohe/uni_latent_backbone
OUT="runs/w3_ablations"

echo "=== [NPU 4 STEP 1/4] Exp C Part 2: SDXL 1.0 Base [Gen] 1024^2 Shift Audit ($(date +%H:%M:%S)) ==="
python3 -u scripts/exp_gen_shift_sdxl_p2.py

echo "=== [NPU 4 STEP 2/4] Exp A1: Full Graft Small Independent Scratch (8.17M bb_enc, 800 S1 steps) ($(date +%H:%M:%S)) ==="
python3 -u scripts/train_fm_gate.py \
  --mode adapt_fm --pretrain-dir runs/fm_backbone --out-dir "$OUT" \
  --new-vae minimax_h3 --graft-enc h3_vit18_wan4x_t2 --graft-dec "" --freeze-dec \
  --cold-start --cold-start-full --base-dim 128 --mid-dim 224 --sub-dim 64 \
  --unlock-dw-norms --lora-rank 64 --use-cmuon --lr 1.5e-4 --bs-3d-256 1 --grad-accum 2 \
  --prob-3d 1.0 --basis-lr-mult 0.08 --t0-boost 0.30 --boundary-boost 0.65 --f01-boost 0.50 \
  --temp-vel-mult 1.45 --max-gan-w 0.0 --v8-vid-shards 4 --v5-vid-shards 4 \
  --s1-steps 800 --s2-steps 0 --eval-every 400 --save-every 0 --seed 2027 \
  --save-name w3_enc_small8m.pt

echo "=== [NPU 4 STEP 3/4] Exp A2: Pure-IO Small Independent Scratch (8.17M bb_enc, 600 S1 steps) ($(date +%H:%M:%S)) ==="
python3 -u scripts/train_fm_gate.py \
  --mode adapt_fm --pretrain-dir runs/fm_backbone --out-dir "$OUT" \
  --new-vae minimax_h3 --graft-enc "" --graft-dec "" --freeze-dec \
  --cold-start --cold-start-full --base-dim 128 --mid-dim 224 --sub-dim 64 \
  --unlock-dw-norms --lora-rank 64 --use-cmuon --lr 1.8e-4 --bs-3d-256 2 --grad-accum 2 \
  --prob-3d 1.0 --basis-lr-mult 0.25 --t0-boost 0.30 --boundary-boost 0.65 \
  --max-gan-w 0.0 --v8-vid-shards 4 --v5-vid-shards 4 \
  --s1-steps 600 --s2-steps 0 --eval-every 300 --save-every 0 --seed 2027 \
  --save-name w3_enc_pio_small8m.pt

echo "=== [NPU 4 STEP 4/4] Evaluate Exp A1 + A2 (12-clip 480p 1-hop/2-hop + 65f) ($(date +%H:%M:%S)) ==="
python3 -u scripts/eval_expA_small_scratch.py

echo "=== NPU 4 EXP C-P2 + EXP A ALL DONE ($(date +%H:%M:%S)) ==="
