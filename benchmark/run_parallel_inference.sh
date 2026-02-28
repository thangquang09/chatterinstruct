#!/bin/bash
#
# Parallel Inference Script for InstructionChatterBox
# Runs 1 process per GPU
#
# Usage:
#   bash run_parallel_inference.sh <txt_path> <output_wavs_path> <ckpt_dir> <gpu_indices>
#
# Arguments:
#   txt_path          - Path to input txt file
#   output_wavs_path  - Output directory for generated wavs
#   ckpt_dir          - Checkpoint directory
#   gpu_indices       - Comma-separated GPU indices (e.g., "0,1,2,3" or "0,2")
#
# Examples:
#   # Use all 4 GPUs (1 process per GPU)
#   bash run_parallel_inference.sh data/final_data_test.txt output_wavs/run1 checkpoints/t3 "0,1,2,3"
#
#   # Use only GPU 0 and 2 (1 process per GPU)
#   bash run_parallel_inference.sh data/final_data_test.txt output_wavs/run1 checkpoints/t3 "0,2"
#

set -e

# Check arguments
if [ "$#" -lt 4 ]; then
    echo "Usage: $0 <txt_path> <output_wavs_path> <ckpt_dir> <gpu_indices>"
    echo ""
    echo "Arguments:"
    echo "  txt_path          - Path to input txt file"
    echo "  output_wavs_path  - Output directory for generated wavs"
    echo "  ckpt_dir          - Checkpoint directory"
    echo "  gpu_indices       - Comma-separated GPU indices (e.g., \"0,1,2,3\" or \"0,2\")"
    echo ""
    echo "Examples:"
    echo "  $0 data/final_data_test.txt output_wavs/run1 checkpoints/t3 \"0,1,2,3\""
    echo "  $0 data/final_data_test.txt output_wavs/run1 checkpoints/t3 \"0,2\""
    exit 1
fi

TXT_PATH=$1
OUTPUT_WAVS_PATH=$2
CKPT_DIR=$3
GPU_INDICES=$4

# Parse GPU indices into array
IFS=',' read -ra GPU_ARRAY <<< "$GPU_INDICES"
NUM_GPUS=${#GPU_ARRAY[@]}
TOTAL_PARTS=$NUM_GPUS  # 1 process per GPU

# Inference parameters
CFG_WEIGHT=0.5
TEMPERATURE=0.8

echo "=========================================="
echo "Parallel Inference Configuration"
echo "=========================================="
echo "TXT Path:         $TXT_PATH"
echo "Output Path:      $OUTPUT_WAVS_PATH"
echo "Checkpoint:       $CKPT_DIR"
echo "GPU Indices:      ${GPU_ARRAY[@]}"
echo "Num GPUs:         $NUM_GPUS"
echo "Total Processes:  $TOTAL_PARTS (1 per GPU)"
echo "=========================================="
echo ""

# Create output directory
mkdir -p "$OUTPUT_WAVS_PATH"

# Create log directory
LOG_DIR="$OUTPUT_WAVS_PATH/logs"
mkdir -p "$LOG_DIR"

# Launch processes
PIDS=()
part_id=0

for gpu_idx in "${GPU_ARRAY[@]}"; do
    # Log file
    log_file="$LOG_DIR/gpu_${gpu_idx}_part_${part_id}.log"
    
    echo "[GPU $gpu_idx] Launching part_id=$part_id (log: $log_file)"
    
    # Launch process in background
    CUDA_VISIBLE_DEVICES=$gpu_idx python benchmark/inference_wavs.py \
        --txt_path "$TXT_PATH" \
        --output_wavs_path "$OUTPUT_WAVS_PATH" \
        --num_parts $TOTAL_PARTS \
        --part_id $part_id \
        --ckpt_dir "$CKPT_DIR" \
        --cfg_weight $CFG_WEIGHT \
        --temperature $TEMPERATURE \
        > "$log_file" 2>&1 &
    
    # Store PID
    PIDS+=($!)
    
    # Increment part_id
    part_id=$((part_id + 1))
    
    # Small delay to avoid race conditions
    sleep 1
done

echo ""
echo "=========================================="
echo "All $TOTAL_PARTS processes launched!"
echo "=========================================="
echo "PIDs: ${PIDS[@]}"
echo ""
echo "Monitoring progress (Ctrl+C to stop monitoring, processes will continue)..."
echo "You can check individual logs in: $LOG_DIR"
echo "Kill all processes: kill ${PIDS[@]}"
echo ""

# Function to check if all processes are done
check_all_done() {
    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            return 1  # At least one process is still running
        fi
    done
    return 0  # All processes are done
}

# Monitor progress
while ! check_all_done; do
    echo -n "$(date '+%Y-%m-%d %H:%M:%S') - Running processes: "
    
    running_count=0
    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            running_count=$((running_count + 1))
        fi
    done
    
    echo "$running_count/$TOTAL_PARTS"
    sleep 30  # Check every 30 seconds
done

echo ""
echo "=========================================="
echo "✓ All processes completed!"
echo "=========================================="
echo "Output directory: $OUTPUT_WAVS_PATH"
echo "Logs directory:   $LOG_DIR"
echo ""

# Check for errors in logs
echo "Checking for errors in logs..."
error_count=0
for log_file in "$LOG_DIR"/part_*.log; do
    if grep -q "ERROR" "$log_file"; then
        echo "  [!] Errors found in: $log_file"
        error_count=$((error_count + 1))
    fi
done

if [ $error_count -eq 0 ]; then
    echo "  ✓ No errors found in logs"
else
    echo "  [!] $error_count log files contain errors"
fi

echo ""
echo "Done!"
