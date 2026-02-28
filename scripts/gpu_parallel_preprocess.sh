#!/bin/bash
# =============================================================================
# Multi-GPU Parallel Preprocessing Script for Chatterbox
# =============================================================================
# Runs parallel caching processes across multiple GPUs.
# Configuration: Default is set to use available GPUs.
#
# Usage:
#   bash scripts/gpu_parallel_preprocess.sh [METADATA_FILE] [OUTPUT_DIR]
# =============================================================================

set -e

# CONFIGURATION
METADATA_FILE=${1:-"/data1/speech/nhandt23/06_thang/instruct-tts-chatterbox/final_data.txt"}
OUTPUT_DIR=${2:-"./cache/t3_train"}
# Configure your GPUs here. For example: "0 1 2 3" or "0 1"
GPU_LIST=(0 1 2 3)
PROCS_PER_GPU=2

NUM_GPUS=${#GPU_LIST[@]}
TOTAL_SHARDS=$((NUM_GPUS * PROCS_PER_GPU))

echo "============================================================"
echo "MULTI-GPU PARALLEL CACHING (CHATTERBOX)"
echo "============================================================"
echo "Metadata:      ${METADATA_FILE}"
echo "Output:        ${OUTPUT_DIR}"
echo "GPUs:          ${GPU_LIST[*]}"
echo "Procs per GPU: ${PROCS_PER_GPU}"
echo "Total Shards:  ${TOTAL_SHARDS}"
echo "============================================================"

# Create output directory
mkdir -p ${OUTPUT_DIR}

CURRENT_SHARD=0

# Loop over GPUs
for gpu_id in "${GPU_LIST[@]}"; do
    echo "Launching ${PROCS_PER_GPU} processes on GPU ${gpu_id}..."
    
    # Loop over processes for this GPU
    for ((proc=0; proc<PROCS_PER_GPU; proc++)); do
        echo "  - Starting shard ${CURRENT_SHARD}/${TOTAL_SHARDS} on GPU ${gpu_id}"
        
        # Run in background with specific CUDA device
        # Note: we use 'python' assuming env is active, or 'uv run python' if needed. 
        # Using 'python' as per standard usage, adjusting if environment requires.
        CUDA_VISIBLE_DEVICES=${gpu_id} python scripts/preprocess_cache.py \
            --metadata_file "${METADATA_FILE}" \
            --output_dir "${OUTPUT_DIR}" \
            --device cuda \
            --num_shards ${TOTAL_SHARDS} \
            --shard_id ${CURRENT_SHARD} \
            --batch_save_size 1000 \
            > ${OUTPUT_DIR}/shard_${CURRENT_SHARD}.log 2>&1 &
            
        CURRENT_SHARD=$((CURRENT_SHARD + 1))
    done
done

echo ""
echo "All ${CURRENT_SHARD} processes launched!"
echo "Monitor progress with: tail -f ${OUTPUT_DIR}/shard_*.log"
echo ""
echo "Waiting for all processes to complete..."

# Wait for all background processes
wait

echo ""
echo "============================================================"
echo "MULTI-GPU CACHING COMPLETE!"
echo "Output: ${OUTPUT_DIR}"
echo "============================================================"

# Count cached files
NUM_CACHE_FILES=$(ls -1 ${OUTPUT_DIR}/cache_batch_*.pt 2>/dev/null | wc -l)
echo "Total cache files: ${NUM_CACHE_FILES}"

# Optional: Consolidate cache metadata
echo "Consolidating metadata..."
python -c "
import torch
from pathlib import Path
output_dir = Path('${OUTPUT_DIR}')
shard_metas = sorted(output_dir.glob('cache_meta_shard*.pt'))
total_items = 0
errors = 0
for p in shard_metas:
    m = torch.load(p)
    total_items += m.get('total_items_in_shard', 0)
    errors += m.get('errors', 0)

final_meta = {
    'total_items': total_items,
    'errors': errors,
    'source': '${METADATA_FILE}'
}
torch.save(final_meta, output_dir / 'cache_meta.pt')
print(f'Final consolidated metadata saved. Total items: {total_items}, Errors: {errors}')
"
