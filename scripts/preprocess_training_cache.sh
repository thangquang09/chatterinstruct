#!/bin/bash
# ==============================================================================
# Preprocess and Cache T3 Training Data
# ==============================================================================
# Run this BEFORE training to generate cached data.
# Caching speeds up data loading by 10-100x.
#
# Usage:
#   bash scripts/preprocess_training_cache.sh
# ==============================================================================

set -e

# =================== Configuration ===================

# Metadata files (pipe-separated: audio_path|text|instruction|filename)
TRAIN_MANIFEST="data/final_data_train.txt"
VAL_MANIFEST="data/final_data_val.txt"

# Cache output directories
TRAIN_CACHE_DIR="cache/t3_train"
VAL_CACHE_DIR="cache/t3_val"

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
echo "Next steps:"
echo "  1. Train mapper:  bash scripts/run_slice_training.sh"
echo "  2. Finetune T3:   bash scripts/t3_finetune_ddp_2query.sh"
echo ""
