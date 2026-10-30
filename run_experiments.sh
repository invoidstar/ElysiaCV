#!/bin/bash
# ElysiaCV CropAndWeed YOLO Experiments — sequential on GPU 7
# 26 experiments: 2-class(10) + 9-class(8) + 84-class(8)
# Default: 50 epochs, AdamW lr=0.001, batch=16, 640×640, seed=42
# v12/v26: batch=4 + grad_accum=4 (A2C2F global attention OOM mitigation)

set -euo pipefail

GPU=7
export CUDA_VISIBLE_DEVICES=$GPU
CONDA_ENV="CV"
BASE_CONFIG="configs/detection/_base_/cropweed_base.yaml"
LOG_DIR="./experiment_logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# ── helpers ──
log()   { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MAIN_LOG"; }
header(){ echo ""; echo "══════════════════════════════════════════════════════"; echo "$*"; echo "══════════════════════════════════════════════════════"; }

mkdir -p "$LOG_DIR"
MAIN_LOG="$LOG_DIR/run_${TIMESTAMP}.log"

log "Starting 26-experiment CropAndWeed YOLO benchmark on GPU $GPU"
log "Log: $MAIN_LOG"

# Activate conda
source /data/hdd3/chuqi/anaconda3/etc/profile.d/conda.sh
conda activate "$CONDA_ENV"
export PYTHONPATH=src

# ── per-model OOM mitigation ──
# v12/v26 use A2C2F global attention → O(n²) memory on large feature maps
oom_extra_args() {
    local variant=$1
    if [[ "$variant" =~ ^yolov12 ]] || [[ "$variant" =~ ^yolov26 ]]; then
        echo "data.train.batch_size=4 engine.optimization.gradient_accumulation_steps=4"
        log "    (OOM mitigation: batch=4, grad_accum=4 → effective batch=16)"
    fi
}

# ── single-experiment runner ──
run_exp() {
    local variant=$1 name=$2 outdir=$3 nclass=$4 label=$5
    header "  ⇒ ${variant} (${label})"
    log "    variant=${variant}  classes=${nclass}  label=${label}"

    local extra
    extra=$(oom_extra_args "$variant")

    python tools/train.py "$BASE_CONFIG" \
        --set model.variant=${variant} \
             model.num_classes=${nclass} \
             data.train.label_mode=${label} \
             data.val.label_mode=${label} \
             run.name=${name} \
             run.output_dir=${outdir} \
             ${extra} \
             2>&1 | tee -a "$MAIN_LOG"

    log "    ✅ ${variant} done"
}

# ═══════════════════════════════════════════════════════════════
#  Group 1: 2-class (crop_or_weed2) — 10 experiments
# ═══════════════════════════════════════════════════════════════
header "GROUP 1: 2-class (crop vs weed)"
LABEL=crop_or_weed2
NCLASS=2

for variant in yolov11n yolov11s yolov10n yolov10s yolov12n yolov12s yolov26n yolov26s hdms_yolov11n hdms_yolov11s; do
    run_exp "$variant" "${variant}_2cls" "./outputs/checkpoints/2cls/${variant}" "$NCLASS" "$LABEL"
done

# ═══════════════════════════════════════════════════════════════
#  Group 2: 9-class (crop_or_weed9) — 8 experiments (skip HDMS)
# ═══════════════════════════════════════════════════════════════
header "GROUP 2: 9-class"

LABEL=crop_or_weed9
NCLASS=9

for variant in yolov11n yolov11s yolov10n yolov10s yolov12n yolov12s yolov26n yolov26s; do
    run_exp "$variant" "${variant}_9cls" "./outputs/checkpoints/9cls/${variant}" "$NCLASS" "$LABEL"
done

# ═══════════════════════════════════════════════════════════════
#  Group 3: 84-class (full) — 8 experiments (skip HDMS)
# ═══════════════════════════════════════════════════════════════
header "GROUP 3: 84-class (full)"

LABEL=full
NCLASS=84

for variant in yolov11n yolov11s yolov10n yolov10s yolov12n yolov12s yolov26n yolov26s; do
    run_exp "$variant" "${variant}_84cls" "./outputs/checkpoints/84cls/${variant}" "$NCLASS" "$LABEL"
done

# ═══════════════════════════════════════════════════════════════
header "ALL 26 EXPERIMENTS COMPLETE 🎉"
log "Log saved to: $MAIN_LOG"