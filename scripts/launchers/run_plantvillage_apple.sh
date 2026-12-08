#!/usr/bin/env bash
# =============================================================================
# PlantVillage Apple experiments — batch launcher
#
# Runs 8 models on GPU 2 & 4 in parallel (sequential per GPU).
#
# Usage:
#   bash scripts/run_plantvillage_apple.sh
#
# Allocation:
#   GPU 2 (light → heavy):  MLP → SimpleCNN → ResNet-34 → HERBS-Tiny   (~6.5 h)
#   GPU 4 (medium → heavy): ResNet-50 → ViT-B/16 → ViT-L/16 → HERBS-Base (~14 h)
# =============================================================================
set -uo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

CONDA_ENV="CV"

DATE_TAG="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$PROJECT_ROOT/logs/plantvillage_apple/$DATE_TAG"
mkdir -p "$LOG_DIR"

# ── GPU 2 experiments (lighter) ──────────────────────────────────────────
GPU2_MODELS=(
    "mlp"
    "simple_cnn"
    "resnet34"
    "herbs_swin_tiny"
)

# ── GPU 4 experiments (heavier) ──────────────────────────────────────────
GPU4_MODELS=(
    "resnet50"
    "vit_b16"
    "vit_l16"
    "herbs_swin_base"
)

# ── Main launcher ────────────────────────────────────────────────────────
run_on_gpu() {
    local gpu_id="$1"
    shift
    local models=("$@")

    (
        export CUDA_VISIBLE_DEVICES="$gpu_id"

        for model in "${models[@]}"; do
            local config="configs/experiments/plantvillage_apple/${model}.yaml"
            local log_file="$LOG_DIR/gpu${gpu_id}_${model}.log"

            echo "========================================"
            echo "[GPU $gpu_id] Starting: $model"
            echo "  Config: $config"
            echo "  Log:    $log_file"
            echo "  Time:   $(date '+%Y-%m-%d %H:%M:%S')"
            echo "========================================"

            conda run -n "$CONDA_ENV" --live-stream python -u tools/train.py "$config" 2>&1 | tee "$log_file" || echo "[GPU $gpu_id] WARNING: $model FAILED (exit code $?) — continuing"

            echo ""
            echo "[GPU $gpu_id] Finished: $model at $(date '+%Y-%m-%d %H:%M:%S')"
            echo ""
        done

        echo "[GPU $gpu_id] ALL DONE at $(date '+%Y-%m-%d %H:%M:%S')"
    ) &
}

# ── Launch both GPUs in parallel ─────────────────────────────────────────
echo "======================================================================"
echo " PlantVillage Apple — Full Experiment Suite"
echo " Launch time: $(date '+%Y-%m-%d %H:%M:%S')"
echo " Logs:        $LOG_DIR"
echo ""
echo " GPU 2: ${GPU2_MODELS[*]}"
echo " GPU 4: ${GPU4_MODELS[*]}"
echo "======================================================================"
echo ""

run_on_gpu 2 "${GPU2_MODELS[@]}"
run_on_gpu 4 "${GPU4_MODELS[@]}"

# Wait for both to finish
wait

echo ""
echo "======================================================================"
echo " ALL EXPERIMENTS COMPLETE at $(date '+%Y-%m-%d %H:%M:%S')"
echo "======================================================================"

# ── Quick summary ────────────────────────────────────────────────────────
echo ""
echo "Results summary (best accuracy):"
for gpu in 2 4; do
    if [[ $gpu -eq 2 ]]; then
        models=("${GPU2_MODELS[@]}")
    else
        models=("${GPU4_MODELS[@]}")
    fi
    for model in "${models[@]}"; do
        ckpt_dir="outputs/checkpoints/plantvillage_apple/$model"
        if [[ -d "$ckpt_dir" ]]; then
            best=$(find "$ckpt_dir" -name "best_*.pth" 2>/dev/null | head -1)
            if [[ -n "$best" ]]; then
                echo "  [$gpu] $model: $(basename "$best")"
            else
                echo "  [$gpu] $model: (no best checkpoint yet)"
            fi
        else
            echo "  [$gpu] $model: (not started)"
        fi
    done
done