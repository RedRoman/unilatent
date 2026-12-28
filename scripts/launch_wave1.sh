#!/usr/bin/env bash
set -euo pipefail

ROOT="/cache/zihaohe/uni_latent_backbone"
LOGD="$ROOT/runs/logs_wave1"
mkdir -p "$LOGD"

launch_one() {
  local npu="$1"
  local name="$2"
  local cmd="$3"
  local logf="$LOGD/${name}.log"
  local pidf="$LOGD/${name}.pid"
  setsid nohup bash -c "
    set -euo pipefail
    export ASCEND_RT_VISIBLE_DEVICES=${npu}
    source /cache/zihaohe/cross_latent_icml27/env.sh
    cd ${ROOT}
    echo \"[START \$(date)] NPU=${npu} JOB=${name}\"
    ${cmd}
    echo \"[DONE \$(date)] NPU=${npu} JOB=${name}\"
  " > "$logf" 2>&1 < /dev/null &
  echo $! > "$pidf"
  echo "Launched ${name} on NPU ${npu} (PID=$(cat "$pidf")) -> ${logf}"
}

# NPU 0: Exp-A Pretrain Shared Invariant Backbone (Leave-Out UNSEEN FLUX.1)
launch_one 0 "expA_pretrain_lo_flux1" "
python3 -u scripts/run_phase1_pilot.py pretrain \
  --train-vaes sd21,sdxl,wan22,dcae32 \
  --out-dir runs/expA_lo_flux1 \
  --steps 5000 --batch-size 8 --lr 3e-4 --log-every 250 --val-every 500
"

# NPU 1: Exp-B Pretrain Shared Invariant Backbone (Leave-Out UNSEEN DC-AE 32x)
launch_one 1 "expB_pretrain_lo_dcae32" "
python3 -u scripts/run_phase1_pilot.py pretrain \
  --train-vaes sd21,sdxl,flux1,wan22 \
  --out-dir runs/expB_lo_dcae32 \
  --steps 5000 --batch-size 8 --lr 3e-4 --log-every 250 --val-every 500
"

# NPU 6: Matched-Budget Zero-Param DCT48 Pivot Baselines (N=2048 & N=200)
launch_one 6 "base_dct48_ablation" "
python3 -u scripts/run_phase1_pilot.py baseline_dct48 \
  --vaes sd21,sdxl,flux1,wan22,dcae32 --focus-vae flux1,dcae32 \
  --n-samples 2048 --steps 2000 --batch-size 8 --dim 160 \
  --out-dir runs/base_dct48_N2048
python3 -u scripts/run_phase1_pilot.py baseline_dct48 \
  --vaes sd21,sdxl,flux1,wan22,dcae32 --focus-vae flux1,dcae32 \
  --n-samples 200 --steps 1200 --batch-size 8 --dim 160 \
  --out-dir runs/base_dct48_N200
"

# NPU 7: Fair From-Scratch Pairwise Baselines (Few-Shot Curve N=50, 200, 2048 on flux1->sdxl & dcae32->flux1)
launch_one 7 "base_pairwise_fewshot" "
for N_S in 50:1000 200:1500 2048:2500; do
  N=\${N_S%%:*}
  ST=\${N_S##*:}
  python3 -u scripts/run_phase1_pilot.py baseline_pairwise \
    --src flux1 --tgt sdxl --n-samples \$N --steps \$ST --batch-size 8 \
    --base-dim 128 --mid-dim 192 --stem-dim 96 --out-dir runs/base_pairwise
  python3 -u scripts/run_phase1_pilot.py baseline_pairwise \
    --src dcae32 --tgt flux1 --n-samples \$N --steps \$ST --batch-size 8 \
    --base-dim 128 --mid-dim 192 --stem-dim 96 --out-dir runs/base_pairwise
done
# Also test a large ~20M from-scratch pairwise model at N=200 (tests overfitting of big direct nets in low-data regime!)
python3 -u scripts/run_phase1_pilot.py baseline_pairwise \
  --src flux1 --tgt sdxl --n-samples 200 --steps 1500 --batch-size 8 \
  --base-dim 256 --mid-dim 384 --stem-dim 128 --out-dir runs/base_pairwise_big20m
python3 -u scripts/run_phase1_pilot.py baseline_pairwise \
  --src dcae32 --tgt flux1 --n-samples 200 --steps 1500 --batch-size 8 \
  --base-dim 256 --mid-dim 384 --stem-dim 128 --out-dir runs/base_pairwise_big20m
"

echo "=== ALL 4 WAVE-1 JOBS LAUNCHED ==="
