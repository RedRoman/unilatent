#!/usr/bin/env bash
set -euo pipefail

ROOT="/cache/zihaohe/uni_latent_backbone"
LOGD="$ROOT/runs/logs_v2"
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
    echo \"[ALL_DONE \$(date)] NPU=${npu} JOB=${name}\"
  " > "$logf" 2>&1 < /dev/null &
  echo $! > "$pidf"
  echo "Launched ${name} on NPU ${npu} (PID=$(cat "$pidf")) -> ${logf}"
}

# NPU 6: Exp-A v2 (Asymmetric High-Band C_u=64, Leave-Out UNSEEN FLUX.1)
launch_one 6 "pipeA_v2_asym_flux1" '
python3 -u scripts/run_phase1_v2.py pretrain \
  --train-vaes sd21,sdxl,wan22,dcae32 \
  --out-dir runs/v2_expA_lo_flux1 \
  --steps 7000 --batch-size 8 --lr 3.5e-4 --inv-ch 64 --log-every 250 --val-every 500

for MODE in pure_io split_lora; do
  for N_S in 50:1000 200:1500 2048:2500; do
    N=${N_S%%:*}
    ST=${N_S##*:}
    python3 -u scripts/run_phase1_v2.py onboard \
      --backbone-ckpt runs/v2_expA_lo_flux1/backbone_best.pt \
      --new-vae flux1 --mode $MODE --lora-rank 16 --n-samples $N --steps $ST --batch-size 8 \
      --out-dir runs/v2_expA_onboard/${MODE}_N${N}
  done
done
'

# NPU 7: Exp-B v2 (Asymmetric High-Band C_u=64, Leave-Out UNSEEN DC-AE 32x)
launch_one 7 "pipeB_v2_asym_dcae32" '
python3 -u scripts/run_phase1_v2.py pretrain \
  --train-vaes sd21,sdxl,flux1,wan22 \
  --out-dir runs/v2_expB_lo_dcae32 \
  --steps 7000 --batch-size 8 --lr 3.5e-4 --inv-ch 64 --log-every 250 --val-every 500

for MODE in pure_io split_lora; do
  for N_S in 50:1000 200:1500 2048:2500; do
    N=${N_S%%:*}
    ST=${N_S##*:}
    python3 -u scripts/run_phase1_v2.py onboard \
      --backbone-ckpt runs/v2_expB_lo_dcae32/backbone_best.pt \
      --new-vae dcae32 --mode $MODE --lora-rank 16 --n-samples $N --steps $ST --batch-size 8 \
      --out-dir runs/v2_expB_onboard/${MODE}_N${N}
  done
done
'

echo "=== V2 ASYMMETRIC HIGH-BAND PIPELINES LAUNCHED ON NPU 6 & 7 ==="
