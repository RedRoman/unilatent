#!/usr/bin/env bash
set -euo pipefail

ROOT="/cache/zihaohe/uni_latent_backbone"
LOGD="$ROOT/runs/logs_wave2"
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

# NPU 0: Unseen FLUX.1 Onboarding — Pure-IO (N=50, 200, 2048)
launch_one 0 "w2_flux1_pure_io" "
for N_S in 50:1000 200:1500 2048:2500; do
  N=\${N_S%%:*}
  ST=\${N_S##*:}
  python3 -u scripts/run_phase1_pilot.py onboard \
    --backbone-ckpt runs/expA_lo_flux1/backbone_best.pt \
    --new-vae flux1 --mode pure_io --n-samples \$N --steps \$ST --batch-size 8 \
    --out-dir runs/expA_onboard/pure_io_N\${N}
done
"

# NPU 1: Unseen FLUX.1 Onboarding — Split-LoRA (N=50, 200, 2048) + Killer Apps (Compositing & Zero-Decode SDXL SDEdit)
launch_one 1 "w2_flux1_split_lora_and_apps" "
for N_S in 50:1000 200:1500 2048:2500; do
  N=\${N_S%%:*}
  ST=\${N_S##*:}
  python3 -u scripts/run_phase1_pilot.py onboard \
    --backbone-ckpt runs/expA_lo_flux1/backbone_best.pt \
    --new-vae flux1 --mode split_lora --lora-rank 16 --n-samples \$N --steps \$ST --batch-size 8 \
    --out-dir runs/expA_onboard/split_lora_N\${N}
done
# App 1 & App 2 on 200-sample (few-shot!) onboarded UNSEEN FLUX.1 -> SDXL/Wan2.2
python3 -u scripts/run_phase1_pilot.py eval_apps \
  --backbone-ckpt runs/expA_lo_flux1/backbone_best.pt \
  --new-plugin-ckpt runs/expA_onboard/split_lora_N200/plugin_flux1.pt \
  --comp-src-a flux1 --comp-src-b sdxl --comp-tgt flux1 \
  --run-sdedit --out-dir runs/apps_unseen_flux1_N200
# Also test cross-architecture compositing: Unseen FLUX.1 (8x) + Wan 2.2 (16x 3D) -> FLUX.1
python3 -u scripts/run_phase1_pilot.py eval_apps \
  --backbone-ckpt runs/expA_lo_flux1/backbone_best.pt \
  --new-plugin-ckpt runs/expA_onboard/split_lora_N2048/plugin_flux1.pt \
  --comp-src-a flux1 --comp-src-b wan22 --comp-tgt flux1 \
  --out-dir runs/apps_unseen_flux1_wan22_comp
"

# NPU 6: Unseen DC-AE 32x Onboarding — Pure-IO (N=50, 200, 2048)
launch_one 6 "w2_dcae32_pure_io" "
for N_S in 50:1000 200:1500 2048:2500; do
  N=\${N_S%%:*}
  ST=\${N_S##*:}
  python3 -u scripts/run_phase1_pilot.py onboard \
    --backbone-ckpt runs/expB_lo_dcae32/backbone_best.pt \
    --new-vae dcae32 --mode pure_io --n-samples \$N --steps \$ST --batch-size 8 \
    --out-dir runs/expB_onboard/pure_io_N\${N}
done
"

# NPU 7: Unseen DC-AE 32x Onboarding — Split-LoRA (N=50, 200, 2048, plus r=32 ceiling probe)
launch_one 7 "w2_dcae32_split_lora" "
for N_S in 50:1000 200:1500 2048:2500; do
  N=\${N_S%%:*}
  ST=\${N_S##*:}
  python3 -u scripts/run_phase1_pilot.py onboard \
    --backbone-ckpt runs/expB_lo_dcae32/backbone_best.pt \
    --new-vae dcae32 --mode split_lora --lora-rank 16 --n-samples \$N --steps \$ST --batch-size 8 \
    --out-dir runs/expB_onboard/split_lora_N\${N}
done
python3 -u scripts/run_phase1_pilot.py onboard \
  --backbone-ckpt runs/expB_lo_dcae32/backbone_best.pt \
  --new-vae dcae32 --mode split_lora --lora-rank 32 --n-samples 2048 --steps 2500 --batch-size 8 \
  --out-dir runs/expB_onboard/split_lora_r32_N2048
"

echo "=== ALL 4 WAVE-2 JOBS LAUNCHED ==="
