#!/usr/bin/env bash
set -euo pipefail

ROOT="/cache/zihaohe/uni_latent_backbone"
LOGD="$ROOT/runs/logs_final"
mkdir -p "$LOGD"

# NPU 0: Killer Apps on v2 Unseen FLUX.1 (Pure-IO N=200 & N=2048) + v1 Ablation
setsid nohup bash -c '
  set -euo pipefail
  export ASCEND_RT_VISIBLE_DEVICES=0
  source /cache/zihaohe/cross_latent_icml27/env.sh
  cd /cache/zihaohe/uni_latent_backbone
  echo "[START $(date)] NPU=0 JOB=final_killer_apps"

  echo "=== [APP-V2-A] V2 Unseen FLUX.1 (Pure-IO N=200, 6min/1.29M) -> Compositing + Frozen SDXL SDEdit ==="
  python3 -u scripts/eval_apps_universal.py \
    --backbone-ckpt runs/v2_expA_lo_flux1/backbone_best.pt \
    --new-plugin-ckpt runs/v2_expA_onboard/pure_io_N200/plugin_flux1.pt \
    --comp-src-a flux1 --comp-src-b sdxl --comp-tgt flux1 \
    --run-sdedit --out-dir runs/apps_v2_unseen_flux1_N200

  echo "=== [APP-V2-B] V2 Cross-2D/3D Compositing: Unseen FLUX.1 (8x) + Wan 2.2 (16x) -> FLUX.1 ==="
  python3 -u scripts/eval_apps_universal.py \
    --backbone-ckpt runs/v2_expA_lo_flux1/backbone_best.pt \
    --new-plugin-ckpt runs/v2_expA_onboard/pure_io_N2048/plugin_flux1.pt \
    --comp-src-a flux1 --comp-src-b wan22 --comp-tgt flux1 \
    --out-dir runs/apps_v2_comp_flux_wan22

  echo "=== [APP-V2-C] V2 Triple-Heterogeneous Compositing: Unseen FLUX.1 (8x) + DC-AE (32x) -> Wan 2.2 (16x) ==="
  python3 -u scripts/eval_apps_universal.py \
    --backbone-ckpt runs/v2_expA_lo_flux1/backbone_best.pt \
    --new-plugin-ckpt runs/v2_expA_onboard/pure_io_N2048/plugin_flux1.pt \
    --comp-src-a flux1 --comp-src-b dcae32 --comp-tgt wan22 \
    --out-dir runs/apps_v2_comp_triple_flux_dcae_to_wan22

  echo "=== [APP-V1-ABL] V1 Unseen FLUX.1 (Pure-IO N=200) -> Compositing + SDXL SDEdit (Ablation vs V2) ==="
  python3 -u scripts/eval_apps_universal.py \
    --backbone-ckpt runs/expA_lo_flux1/backbone_best.pt \
    --new-plugin-ckpt runs/expA_onboard/pure_io_N200/plugin_flux1.pt \
    --comp-src-a flux1 --comp-src-b sdxl --comp-tgt flux1 \
    --run-sdedit --out-dir runs/apps_v1_unseen_flux1_N200

  echo "[ALL_DONE $(date)] NPU=0 JOB=final_killer_apps"
' > "$LOGD/npu0_killer_apps.log" 2>&1 < /dev/null &
echo $! > "$LOGD/npu0_killer_apps.pid"
echo "Launched npu0_killer_apps (PID=$(cat "$LOGD/npu0_killer_apps.pid"))"

# NPU 1: Complete Pairwise Few-Shot Curves (flux1->sdxl & flux1->wan22)
setsid nohup bash -c '
  set -euo pipefail
  export ASCEND_RT_VISIBLE_DEVICES=1
  source /cache/zihaohe/cross_latent_icml27/env.sh
  cd /cache/zihaohe/uni_latent_backbone
  echo "[START $(date)] NPU=1 JOB=final_pairwise_baselines"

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

  for N_S in 50:1000 200:1500; do
    N=${N_S%%:*}
    ST=${N_S##*:}
    python3 -u scripts/run_phase1_pilot.py baseline_pairwise \
      --src flux1 --tgt wan22 --n-samples $N --steps $ST --batch-size 8 \
      --base-dim 128 --mid-dim 192 --stem-dim 96 --out-dir runs/base_pairwise
  done

  echo "[ALL_DONE $(date)] NPU=1 JOB=final_pairwise_baselines"
' > "$LOGD/npu1_pairwise.log" 2>&1 < /dev/null &
echo $! > "$LOGD/npu1_pairwise.pid"
echo "Launched npu1_pairwise (PID=$(cat "$LOGD/npu1_pairwise.pid"))"
