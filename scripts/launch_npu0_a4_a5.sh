#!/usr/bin/env bash
set -euo pipefail

ROOT="/cache/zihaohe/uni_latent_backbone"
LOGD="$ROOT/runs/logs_phase1"
mkdir -p "$LOGD"

setsid nohup bash -c '
  set -euo pipefail
  export ASCEND_RT_VISIBLE_DEVICES=0
  source /cache/zihaohe/cross_latent_icml27/env.sh
  cd /cache/zihaohe/uni_latent_backbone
  echo "[START $(date)] NPU=0 JOB=pipeA_finish_apps_and_pairwise"

  echo "=== [A4-FIX] KILLER APPS ON V1 UNSEEN FLUX.1 (N=200 PURE-IO!) ==="
  python3 -u scripts/eval_apps_universal.py \
    --backbone-ckpt runs/expA_lo_flux1/backbone_best.pt \
    --new-plugin-ckpt runs/expA_onboard/pure_io_N200/plugin_flux1.pt \
    --comp-src-a flux1 --comp-src-b sdxl --comp-tgt flux1 \
    --run-sdedit --out-dir runs/apps_v1_unseen_flux1_N200

  python3 -u scripts/eval_apps_universal.py \
    --backbone-ckpt runs/expA_lo_flux1/backbone_best.pt \
    --new-plugin-ckpt runs/expA_onboard/pure_io_N2048/plugin_flux1.pt \
    --comp-src-a flux1 --comp-src-b wan22 --comp-tgt flux1 \
    --out-dir runs/apps_v1_unseen_flux1_wan22_comp

  echo "=== [A5] PAIRWISE FROM-SCRATCH FEW-SHOT CURVE (flux1->sdxl & flux1->wan22) ==="
  for N_S in 50:1000 200:1500 2048:2500; do
    N=${N_S%%:*}
    ST=${N_S##*:}
    python3 -u scripts/run_phase1_pilot.py baseline_pairwise \
      --src flux1 --tgt sdxl --n-samples $N --steps $ST --batch-size 8 \
      --base-dim 128 --mid-dim 192 --stem-dim 96 --out-dir runs/base_pairwise
  done
  python3 -u scripts/run_phase1_pilot.py baseline_pairwise \
    --src flux1 --tgt sdxl --n-samples 200 --steps 1500 --batch-size 8 \
    --base-dim 256 --mid-dim 384 --stem-dim 128 --out-dir runs/base_pairwise_big20m

  echo "[ALL_DONE $(date)] NPU=0 JOB=pipeA_finish_apps_and_pairwise"
' > "$LOGD/pipeA_finish_apps_pw.log" 2>&1 < /dev/null &
echo $! > "$LOGD/pipeA_finish_apps_pw.pid"
echo "Launched pipeA_finish_apps_pw on NPU 0 (PID=$(cat "$LOGD/pipeA_finish_apps_pw.pid"))"
