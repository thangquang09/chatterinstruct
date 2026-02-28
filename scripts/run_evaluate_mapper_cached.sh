#!/bin/bash
set -e

# ============================================================
# Evaluate Mapper Performance using Cached Test Data
# ============================================================

# CONFIGURATION
MAPPER_PATH="checkpoints/mapper_meanpool/best_model.pt"
MAPPER_TYPE="meanpool"  # Options: "attention" or "meanpool"
CACHE_DIR="cache/emocaptts_test"
OUTPUT_PATH="results/mapper_eval_${MAPPER_TYPE}.json"

# Optional: Limit number of samples for quick testing
# MAX_SAMPLES="--max_samples 100"
MAX_SAMPLES=""

# Device
DEVICE="cuda"

# ============================================================

echo "============================================================"
echo "Mapper Evaluation (Cached Mode)"
echo "============================================================"
echo "Mapper Path:  ${MAPPER_PATH}"
echo "Mapper Type:  ${MAPPER_TYPE}"
echo "Cache Dir:    ${CACHE_DIR}"
echo "Output:       ${OUTPUT_PATH}"
echo "============================================================"

# Create output directory
mkdir -p $(dirname ${OUTPUT_PATH})

# Run evaluation
python scripts/evaluate_mapper_cached.py \
    --mapper_path ${MAPPER_PATH} \
    --mapper_type ${MAPPER_TYPE} \
    --cache_dir ${CACHE_DIR} \
    --output_path ${OUTPUT_PATH} \
    --device ${DEVICE} \
    ${MAX_SAMPLES}

echo "============================================================"
echo "Evaluation complete!"
echo "Results saved to: ${OUTPUT_PATH}"
echo "============================================================"
