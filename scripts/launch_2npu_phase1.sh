#!/usr/bin/env bash
set -euo pipefail

ROOT="/cache/zihaohe/uni_latent_backbone"
LOGD="$ROOT/runs/logs_phase1"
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

# ==============================================================================
# NPU 0: Pipeline A — Pretrain (Leave-Out UNSEEN FLUX.1) -> Pure-IO & Split-LoRA Onboarding -> Apps -> Pairwise
# ==============================================================================
launch_one 0 "pipeA_unseen_flux1" '
echo "=== [A1] PRETRAIN BACKBONE (Leave-Out FLUX.1) ==="
python3 -u scripts/run_phase1_pilot.py pretrain \
  --train-vaes sd21,sdxl,wan22,dcae32 \
  --out-dir runs/expA_lo_flux1 \
  --steps 5000 --batch-size 8 --lr 3e-4 --log-every 250 --val-every 500

echo "=== [A2] ONBOARD UNSEEN FLUX.1: PURE-IO (N=50, 200, 2048) ==="
for N_S in 50:1000 200:1500 2048:2500; do
  N=${N_S%%:*}
  ST=${N_S##*:}
  python3 -u scripts/run_phase1_pilot.py onboard \
    --backbone-ckpt runs/expA_lo_flux1/backbone_best.pt \
    --new-vae flux1 --mode pure_io --n-samples $N --steps $ST --batch-size 8 \
    --out-dir runs/expA_onboard/pure_io_N${N}
done

echo "=== [A3] ONBOARD UNSEEN FLUX.1: SPLIT-LORA r=16 (N=50, 200, 2048) ==="
for N_S in 50:1000 200:1500 2048:2500; do
  N=${N_S%%:*}
  ST=${N_S##*:}
  python3 -u scripts/run_phase1_pilot.py onboard \
    --backbone-ckpt runs/expA_lo_flux1/backbone_best.pt \
    --new-vae flux1 --mode split_lora --lora-rank 16 --n-samples $N --steps $ST --batch-size 8 \
    --out-dir runs/expA_onboard/split_lora_N${N}
done

echo "=== [A4] KILLER APPS (COMPOSITING + ZERO-DECODE UNSEEN FLUX->SDXL SDEDIT) ==="
python3 -u scripts/run_phase1_pilot.py eval_apps \
  --backbone-ckpt runs/expA_lo_flux1/backbone_best.pt \
  --new-plugin-ckpt runs/expA_onboard/split_lora_N200/plugin_flux1.pt \
  --comp-src-a flux1 --comp-src-b sdxl --comp-tgt flux1 \
  --run-sdedit --out-dir runs/apps_unseen_flux1_N200

python3 -u scripts/run_phase1_pilot.py eval_apps \
  --backbone-ckpt runs/expA_lo_flux1/backbone_best.pt \
  --new-plugin-ckpt runs/expA_onboard/split_lora_N2048/plugin_flux1.pt \
  --comp-src-a flux1 --comp-src-b wan22 --comp-tgt flux1 \
  --out-dir runs/apps_unseen_flux1_wan22_comp

echo "=== [A5] PAIRWISE FROM-SCRATCH FEW-SHOT BASELINES (flux1->sdxl) ==="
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
'

# ==============================================================================
# NPU 1: Pipeline B — Pretrain (Leave-Out UNSEEN DC-AE 32x) -> Pure-IO & Split-LoRA -> DCT48 & Pairwise
# ==============================================================================
launch_one 1 "pipeB_unseen_dcae32" '
echo "=== [B1] PRETRAIN BACKBONE (Leave-Out DC-AE 32x) ==="
python3 -u scripts/run_phase1_pilot.py pretrain \
  --train-vaes sd21,sdxl,flux1,wan22 \
  --out-dir runs/expB_lo_dcae32 \
  --steps 5000 --batch-size 8 --lr 3e-4 --log-every 250 --val-every 500

echo "=== [B2] ONBOARD UNSEEN DC-AE 32x: PURE-IO (N=50, 200, 2048) ==="
for N_S in 50:1000 200:1500 2048:2500; do
  N=${N_S%%:*}
  ST=${N_S##*:}
  python3 -u scripts/run_phase1_pilot.py onboard \
    --backbone-ckpt runs/expB_lo_dcae32/backbone_best.pt \
    --new-vae dcae32 --mode pure_io --n-samples $N --steps $ST --batch-size 8 \
    --out-dir runs/expB_onboard/pure_io_N${N}
done

echo "=== [B3] ONBOARD UNSEEN DC-AE 32x: SPLIT-LORA r=16 (N=50, 200, 2048) + r=32 CEILING ==="
for N_S in 50:1000 200:1500 2048:2500; do
  N=${N_S%%:*}
  ST=${N_S##*:}
  python3 -u scripts/run_phase1_pilot.py onboard \
    --backbone-ckpt runs/expB_lo_dcae32/backbone_best.pt \
    --new-vae dcae32 --mode split_lora --lora-rank 16 --n-samples $N --steps $ST --batch-size 8 \
    --out-dir runs/expB_onboard/split_lora_N${N}
done
python3 -u scripts/run_phase1_pilot.py onboard \
  --backbone-ckpt runs/expB_lo_dcae32/backbone_best.pt \
  --new-vae dcae32 --mode split_lora --lora-rank 32 --n-samples 2048 --steps 2500 --batch-size 8 \
  --out-dir runs/expB_onboard/split_lora_r32_N2048

echo "=== [B4] MATCHED-BUDGET ZERO-PARAM DCT48 PIVOT ABLATION ==="
python3 -u scripts/run_phase1_pilot.py baseline_dct48 \
  --vaes sd21,sdxl,flux1,wan22,dcae32 --focus-vae flux1,dcae32 \
  --n-samples 2048 --steps 2000 --batch-size 8 --dim 160 \
  --out-dir runs/base_dct48_N2048
python3 -u scripts/run_phase1_pilot.py baseline_dct48 \
  --vaes sd21,sdxl,flux1,wan22,dcae32 --focus-vae flux1,dcae32 \
  --n-samples 200 --steps 1200 --batch-size 8 --dim 160 \
  --out-dir runs/base_dct48_N200

echo "=== [B5] PAIRWISE FROM-SCRATCH FEW-SHOT BASELINES (dcae32->flux1) ==="
for N_S in 50:1000 200:1500 2048:2500; do
  N=${N_S%%:*}
  ST=${N_S##*:}
  python3 -u scripts/run_phase1_pilot.py baseline_pairwise \
    --src dcae32 --tgt flux1 --n-samples $N --steps $ST --batch-size 8 \
    --base-dim 128 --mid-dim 192 --stem-dim 96 --out-dir runs/base_pairwise
done
python3 -u scripts/run_phase1_pilot.py baseline_pairwise \
  --src dcae32 --tgt flux1 --n-samples 200 --steps 1500 --batch-size 8 \
  --base-dim 256 --mid-dim 384 --stem-dim 128 --out-dir runs/base_pairwise_big20m
'

echo "=== 2-NPU PHASE-1 PIPELINES LAUNCHED ==="
