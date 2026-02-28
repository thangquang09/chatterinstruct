#!/bin/bash
# ==============================================================================
# Preprocess and Cache T3 Training Data
# ==============================================================================
# Run this BEFORE t3_finetune.sh to generate cached data.
# Caching speeds up data loading by 10-100x.
#
# Usage:
#   bash scripts/preprocess_training_cache.sh [dataset_name]
#
# Examples:
#   bash scripts/preprocess_training_cache.sh emocaptts
#   bash scripts/preprocess_training_cache.sh acccaptts
# ==============================================================================

set -e

# =================== Configuration ===================



# Build paths based on dataset name
TRAIN_MANIFEST="data/final_data_emocaptts_train.txt"
VAL_MANIFEST="data/final_data_emocaptts_val.txt"

# Cache output directories
TRAIN_CACHE_DIR="cache/t3_train_emocaptts"
VAL_CACHE_DIR="cache/t3_val_emocaptts"

# =================== Run Preprocessing ===================

echo "=============================================="
echo "  Preprocessing T3 Training Data"
echo "=============================================="
echo ""

# Create cache directories
mkdir -p "$TRAIN_CACHE_DIR"
mkdir -p "$VAL_CACHE_DIR"

# Process training data
echo "📦 Caching TRAINING data..."
echo "   Source: $TRAIN_MANIFEST"
echo "   Output: $TRAIN_CACHE_DIR"
echo ""

# Use parallel script for potentially large training set
if [ -f "scripts/gpu_parallel_preprocess.sh" ]; then
    echo "🚀 Using multi-GPU parallel preprocessing..."
    # You can adjust GPUs in the script or pass them if functionality added, 
    # but here we use the script's defaults/configs
    bash scripts/gpu_parallel_preprocess.sh "$TRAIN_MANIFEST" "$TRAIN_CACHE_DIR"
else
    echo "⚠️ Parallel script not found. Running single process (slow)..."
    python scripts/preprocess_cache.py \
        --metadata_file "$TRAIN_MANIFEST" \
        --output_dir "$TRAIN_CACHE_DIR" \
        --batch_save_size 1000
fi

echo ""
echo "✅ Training cache complete!"
echo ""

# Process validation data (Single process usually sufficient for val)
echo "📦 Caching VALIDATION data..."
echo "   Source: $VAL_MANIFEST"
echo "   Output: $VAL_CACHE_DIR"
echo ""

python scripts/preprocess_cache.py \
    --metadata_file "$VAL_MANIFEST" \
    --output_dir "$VAL_CACHE_DIR" \
    --batch_save_size 1000

echo ""
echo "=============================================="
echo "  Preprocessing Complete!"
echo "=============================================="
echo ""
echo "Cache locations:"
echo "  - Train: $TRAIN_CACHE_DIR"
echo "  - Val:   $VAL_CACHE_DIR"
echo ""
echo "Now run t3_finetune.sh with cache enabled:"
echo "  bash scripts/t3_finetune.sh"
echo ""
