#!/usr/bin/env bash
set -euo pipefail

ROOT="/cache/zihaohe/uni_latent_backbone"
LOG_DIR="$ROOT/logs_phase2"
mkdir -p "$LOG_DIR"

check_idle() {
  local id="$1"
  if ! npu-smi info | grep -q "No running processes found in NPU $id"; then
    echo "[ABORT] NPU $id is NOT idle! Aborting launch for NPU $id."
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

# 1. NPU 0: Primary Unified 2D+3D Pretrained Backbone (8000 steps)
launch_job 0 "p2_unified_8k" \
  "python3 scripts/run_phase2_unified.py --mode pretrain --out-dir runs/phase2_unified_8k --steps 8000 --batch-vid 2 --batch-img 4 --save-every 2000 --log-every 100"

# 2. NPU 7: Ablation 3D-Only Pretrained Backbone (8000 steps, video-only)
launch_job 7 "p2_3d_only_8k" \
  "python3 scripts/run_phase2_unified.py --mode pretrain --video-only --out-dir runs/phase2_3d_only_8k --steps 8000 --batch-vid 2 --save-every 2000 --log-every 100"

# 3. NPU 1: Fair From-Scratch 3D Pairwise Baseline (minimax_h3 <-> wan21 at N=32,128,1024)
launch_job 1 "p2_pw3d_h3_wan21" \
  "python3 scripts/run_phase2_pairwise_baseline.py --pairs minimax_h3:wan21,wan21:minimax_h3 --budgets 32,128,1024 --steps 2000 --out-dir runs/phase2_pw3d_h3_wan21"

# 4. NPU 6: Fair From-Scratch 3D Pairwise Baseline (ltx23 <-> wan21 at N=32,128,1024)
launch_job 6 "p2_pw3d_ltx23_wan21" \
  "python3 scripts/run_phase2_pairwise_baseline.py --pairs ltx23:wan21,wan21:ltx23 --budgets 32,128,1024 --steps 2000 --out-dir runs/phase2_pw3d_ltx23_wan21"

sleep 2
echo "=== ACTIVE PHASE-2 WAVE-1 PIDS ==="
for f in "$LOG_DIR"/*.pid; do
  pid=$(cat "$f")
  ps -p "$pid" -o pid,etime,cmd --no-headers || echo "DEAD: $f ($pid)"
done
