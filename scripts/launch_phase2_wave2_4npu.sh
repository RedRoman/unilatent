#!/usr/bin/env bash
set -euo pipefail

# UniLatent Phase-2 Wave-2 Launcher (run after Wave-1 pretrain completes on NPU 0 & NPU 7):
#   NPU 0: Unseen MiniMax-H3 (2.6B 3D Transformer) Zero-Pair Onboarding at N=32, 128, 1024
#   NPU 1: Unseen FLUX.1 (2D 16ch) Zero-Pair Onboarding at N=50, 200, 2048
#   NPU 6: Unseen LTX-2.3 (3D 128ch 8t x 32s) Zero-Pair Onboarding at N=32, 128, 1024
#   NPU 7: Unseen MiniMax-H3 Zero-Pair Onboarding on 3D-Only Backbone (N=128, 1024) for 2D+3D vs 3D-Only ablation

ROOT="/cache/zihaohe/uni_latent_backbone"
LOG_DIR="$ROOT/logs_phase2"
mkdir -p "$LOG_DIR"

PRETRAIN_UNI="$ROOT/runs/phase2_unified_8k"
PRETRAIN_3D="$ROOT/runs/phase2_3d_only_8k"

test -f "$PRETRAIN_UNI/backbone_ema.pt" || { echo "[ABORT] Missing $PRETRAIN_UNI/backbone_ema.pt"; exit 1; }

check_idle() {
  local id="$1"
  if ! npu-smi info | grep -q "No running processes found in NPU $id"; then
    echo "[ABORT] NPU $id is NOT idle!"
    return 1
  fi
  return 0
}

launch_job() {
  local npu="$1"
  local name="$2"
  local cmd="$3"
  if check_idle "$npu"; then
    echo "[Launch] NPU $npu -> $name"
    setsid nohup bash -lc "
      export ASCEND_RT_VISIBLE_DEVICES=$npu
      source /cache/zihaohe/cross_latent_icml27/env.sh
      cd $ROOT
      $cmd
    " > "$LOG_DIR/${name}.log" 2>&1 < /dev/null &
    local pid=$!
    echo "$pid" > "$LOG_DIR/${name}.pid"
    echo "  PID=$pid | log=$LOG_DIR/${name}.log"
  fi
}

# NPU 0: Unseen 3D MiniMax-H3 (N=32, 128, 1024)
launch_job 0 "p2_w2_onboard_h3" "
  python3 scripts/run_phase2_unified.py --mode onboard --pretrain-dir $PRETRAIN_UNI --new-vae minimax_h3 --num-samples 32   --steps 1500 --out-dir runs/p2_onboard_h3_N32 &&
  python3 scripts/run_phase2_unified.py --mode onboard --pretrain-dir $PRETRAIN_UNI --new-vae minimax_h3 --num-samples 128  --steps 2000 --out-dir runs/p2_onboard_h3_N128 &&
  python3 scripts/run_phase2_unified.py --mode onboard --pretrain-dir $PRETRAIN_UNI --new-vae minimax_h3 --num-samples 1024 --steps 2500 --out-dir runs/p2_onboard_h3_N1024
"

# NPU 1: Unseen 2D FLUX.1 (N=50, 200, 2048)
launch_job 1 "p2_w2_onboard_flux1" "
  python3 scripts/run_phase2_unified.py --mode onboard --pretrain-dir $PRETRAIN_UNI --new-vae flux1 --num-samples 50   --steps 1500 --out-dir runs/p2_onboard_flux1_N50 &&
  python3 scripts/run_phase2_unified.py --mode onboard --pretrain-dir $PRETRAIN_UNI --new-vae flux1 --num-samples 200  --steps 2000 --out-dir runs/p2_onboard_flux1_N200 &&
  python3 scripts/run_phase2_unified.py --mode onboard --pretrain-dir $PRETRAIN_UNI --new-vae flux1 --num-samples 2048 --steps 2500 --out-dir runs/p2_onboard_flux1_N2048
"

# NPU 6: Unseen 3D LTX-2.3 (N=32, 128, 1024)
launch_job 6 "p2_w2_onboard_ltx23" "
  python3 scripts/run_phase2_unified.py --mode onboard --pretrain-dir $PRETRAIN_UNI --new-vae ltx23 --num-samples 32   --steps 1500 --out-dir runs/p2_onboard_ltx23_N32 &&
  python3 scripts/run_phase2_unified.py --mode onboard --pretrain-dir $PRETRAIN_UNI --new-vae ltx23 --num-samples 128  --steps 2000 --out-dir runs/p2_onboard_ltx23_N128 &&
  python3 scripts/run_phase2_unified.py --mode onboard --pretrain-dir $PRETRAIN_UNI --new-vae ltx23 --num-samples 1024 --steps 2500 --out-dir runs/p2_onboard_ltx23_N1024
"

# NPU 7: Ablation — Unseen 3D MiniMax-H3 on 3D-Only Backbone (N=128, 1024)
if [ -f "$PRETRAIN_3D/backbone_ema.pt" ]; then
  launch_job 7 "p2_w2_onboard_h3_3donly" "
    python3 scripts/run_phase2_unified.py --mode onboard --pretrain-dir $PRETRAIN_3D --new-vae minimax_h3 --num-samples 128  --steps 2000 --out-dir runs/p2_onboard_h3_3donly_N128 &&
    python3 scripts/run_phase2_unified.py --mode onboard --pretrain-dir $PRETRAIN_3D --new-vae minimax_h3 --num-samples 1024 --steps 2500 --out-dir runs/p2_onboard_h3_3donly_N1024
  "
fi

sleep 2
echo "=== ACTIVE PHASE-2 WAVE-2 PIDS ==="
for name in p2_w2_onboard_h3 p2_w2_onboard_flux1 p2_w2_onboard_ltx23 p2_w2_onboard_h3_3donly; do
  if [ -f "$LOG_DIR/${name}.pid" ]; then
    pid=$(cat "$LOG_DIR/${name}.pid")
    ps -p "$pid" -o pid,etime,cmd --no-headers || echo "DEAD: $name ($pid)"
  fi
done
