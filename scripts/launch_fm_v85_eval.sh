#!/usr/bin/env bash
set -euo pipefail
# UniLatent-FM v8.5 4-NPU Full 1:1 Parity & Visual Gate Evaluation Launcher
# Strictly writes ONLY to runs/fm_parity_v85/ and runs/fm_quality_gate_v85/
# Usage: bash scripts/launch_fm_v85_eval.sh <E1|E2|E3|E4> <npu_id>

LANE="${1:?Usage: $0 <E1|E2|E3|E4> <npu_id>}"
NPU_ID="${2:?Usage: $0 <E1|E2|E3|E4> <npu_id>}"

cd /cache/zihaohe/uni_latent_backbone
export ASCEND_RT_VISIBLE_DEVICES="${NPU_ID}"
source /cache/zihaohe/cross_latent_icml27/env.sh
export TORCH_HOME=/cache/zihaohe/torch_home_iqa_r4
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

mkdir -p runs/fm_parity_v85 runs/fm_quality_gate_v85 logs

PLUGINS_V85=(
  minimax_h3=runs/fm_adapters_v85/adapter_fm_minimax_h3_ema.pt
  wan22=runs/fm_adapters_v85/adapter_fm_wan22_ema.pt
  hunyuan=runs/fm_adapters_v8/adapter_fm_hunyuan_ema.pt
  cogvideox=runs/fm_adapters_v85/adapter_fm_cogvideox_ema.pt
  flux1=runs/fm_adapters_v85/adapter_fm_flux1_ema.pt
  dcae32=runs/fm_adapters_v8/adapter_fm_dcae32_ema.pt
  sdxl=runs/fm_adapters_v8/adapter_fm_sdxl_ema.pt
  sd21=runs/fm_adapters_v85/adapter_fm_sd21_ema.pt
  ltx23=runs/fm_adapters_v85/adapter_fm_ltx23_ema.pt
  mochi1=runs/fm_adapters_v8/adapter_fm_mochi1_ema.pt
  ltx2=runs/fm_adapters_v8/adapter_fm_ltx2_ema.pt
  ltx_video=runs/fm_adapters_v8/adapter_fm_ltx_video_ema.pt
)

echo "======================================================================"
echo "[FM-v8.5 Eval ${LANE}] Starting on 30837 NPU ${NPU_ID} at $(date)"
echo "======================================================================"

if [ "${LANE}" = "E1" ]; then
  python3 -u scripts/eval_fm_v8_parity_suite.py \
    --pretrain-dir runs/fm_backbone --out-dir runs/fm_parity_v85 \
    --tasks core_2d --plugins "${PLUGINS_V85[@]}"
  touch runs/fm_parity_v85/.done_E1_core_2d

  python3 -u scripts/eval_fm_v8_parity_suite.py \
    --pretrain-dir runs/fm_backbone --out-dir runs/fm_parity_v85 \
    --tasks resources --plugins "${PLUGINS_V85[@]}"
  touch runs/fm_parity_v85/.done_E1_resources

  python3 -u scripts/eval_fm_v8_parity_suite.py \
    --pretrain-dir runs/fm_backbone --out-dir runs/fm_parity_v85 \
    --tasks edit_comp --plugins "${PLUGINS_V85[@]}"
  touch runs/fm_parity_v85/.done_E1

elif [ "${LANE}" = "E2" ]; then
  python3 -u scripts/eval_fm_v8_parity_suite.py \
    --pretrain-dir runs/fm_backbone --out-dir runs/fm_parity_v85 \
    --tasks core_3d --plugins "${PLUGINS_V85[@]}"
  touch runs/fm_parity_v85/.done_E2

elif [ "${LANE}" = "E3" ]; then
  python3 -u scripts/eval_fm_v8_parity_suite.py \
    --pretrain-dir runs/fm_backbone --out-dir runs/fm_parity_v85 \
    --tasks ti2v_5b --plugins "${PLUGINS_V85[@]}"
  touch runs/fm_parity_v85/.done_E3

elif [ "${LANE}" = "E4" ]; then
  python3 -u scripts/eval_fm_v8_parity_suite.py \
    --pretrain-dir runs/fm_backbone --out-dir runs/fm_parity_v85 \
    --tasks flash_sr --plugins "${PLUGINS_V85[@]}"
  touch runs/fm_parity_v85/.done_E4_flash_sr

  python3 -u scripts/train_fm_gate.py --mode eval_gate_fm \
    --pretrain-dir runs/fm_backbone --out-dir runs/fm_quality_gate_v85 \
    --plugins "${PLUGINS_V85[@]}"
  touch runs/fm_parity_v85/.done_E4

else
  echo "Unknown LANE=${LANE}"
  exit 1
fi

echo "======================================================================"
echo "[FM-v8.5 Eval ${LANE}] COMPLETE at $(date)!"
echo "======================================================================"
