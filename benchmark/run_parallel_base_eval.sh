#!/bin/bash
#
# Parallel Base Evaluation Script
# Runs 1 process per GPU for basic tags extraction
#
# Usage:
#   bash run_parallel_base_eval.sh <txt_path> <output_wavs_path> <result_path> <gpu_indices>
#
# Arguments:
#   txt_path          - Path to input txt file
#   output_wavs_path  - Directory of generated wav files
#   result_path       - Path to save result CSV file
#   gpu_indices       - Comma-separated GPU indices (e.g., "0,1,2,3" or "0,2")
#
# Examples:
#   # Use all 4 GPUs (1 process per GPU)
#   bash run_parallel_base_eval.sh data/final_data_test.txt output_wavs/run1 results/base_eval.csv "0,1,2,3"
#
#   # Use only GPU 0 and 2 (1 process per GPU)
#   bash run_parallel_base_eval.sh data/final_data_test.txt output_wavs/run1 results/base_eval.csv "0,2"
#

set -e

# Check arguments
if [ "$#" -lt 4 ]; then
    echo "Usage: $0 <txt_path> <output_wavs_path> <result_path> <gpu_indices>"
    echo ""
    echo "Arguments:"
    echo "  txt_path          - Path to input txt file"
    echo "  output_wavs_path  - Directory of generated wav files"
    echo "  result_path       - Path to save result CSV file"
    echo "  gpu_indices       - Comma-separated GPU indices (e.g., \"0,1,2,3\" or \"0,2\")"
    echo ""
    echo "Examples:"
    echo "  $0 data/final_data_test.txt output_wavs/run1 results/base_eval.csv \"0,1,2,3\""
    echo "  $0 data/final_data_test.txt output_wavs/run1 results/base_eval.csv \"0,2\""
    exit 1
fi

TXT_PATH=$1
OUTPUT_WAVS_PATH=$2
RESULT_PATH=$3
GPU_INDICES=$4

# Parse GPU indices into array
IFS=',' read -ra GPU_ARRAY <<< "$GPU_INDICES"
NUM_GPUS=${#GPU_ARRAY[@]}
TOTAL_PARTS=$NUM_GPUS  # 1 process per GPU

echo "=========================================="
echo "Parallel Base Evaluation Configuration"
echo "=========================================="
echo "TXT Path:         $TXT_PATH"
echo "Output Wavs:      $OUTPUT_WAVS_PATH"
echo "Result Path:      $RESULT_PATH"
echo "GPU Indices:      ${GPU_ARRAY[@]}"
echo "Num GPUs:         $NUM_GPUS"
echo "Total Processes:  $TOTAL_PARTS (1 per GPU)"
echo "=========================================="
echo ""

# Create result directory
RESULT_DIR=$(dirname "$RESULT_PATH")
mkdir -p "$RESULT_DIR"

# Create log directory
LOG_DIR="$RESULT_DIR/logs_base_eval"
mkdir -p "$LOG_DIR"

# Create temporary directory for partial results
TEMP_DIR="$RESULT_DIR/temp_base_eval"
mkdir -p "$TEMP_DIR"

# Launch processes
PIDS=()
part_id=0

for gpu_idx in "${GPU_ARRAY[@]}"; do
    # Partial result file
    partial_result="$TEMP_DIR/part_${part_id}.csv"
    
    # Log file
    log_file="$LOG_DIR/gpu_${gpu_idx}_part_${part_id}.log"
    
    echo "[GPU $gpu_idx] Launching part_id=$part_id (log: $log_file)"
    
    # Launch process in background
    CUDA_VISIBLE_DEVICES=$gpu_idx python benchmark/run_base_eval.py \
        --txt_path "$TXT_PATH" \
        --output_wavs_path "$OUTPUT_WAVS_PATH" \
        --result_path "$partial_result" \
        --num_parts $TOTAL_PARTS \
        --part_id $part_id \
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

# Check for errors in logs
echo "Checking for errors in logs..."
error_count=0
for log_file in "$LOG_DIR"/gpu_*.log; do
    if grep -q "ERROR\|Error\|error" "$log_file"; then
        echo "  [!] Errors found in: $log_file"
        error_count=$((error_count + 1))
    fi
done

if [ $error_count -eq 0 ]; then
    echo "  ✓ No errors found in logs"
else
    echo "  [!] $error_count log files contain errors"
fi

# Merge partial results
echo ""
echo "Merging partial results..."

# Check if any partial results exist
partial_files=("$TEMP_DIR"/part_*.csv)
if [ ! -e "${partial_files[0]}" ]; then
    echo "  [!] No partial results found!"
    exit 1
fi

# Merge all partial CSVs
# First file with header
first_file=true
for partial_file in "$TEMP_DIR"/part_*.csv; do
    if [ -f "$partial_file" ]; then
        if [ "$first_file" = true ]; then
            # Copy first file with header
            cat "$partial_file" > "$RESULT_PATH"
            first_file=false
            echo "  ✓ Added: $(basename $partial_file) (with header)"
        else
            # Append without header
            tail -n +2 "$partial_file" >> "$RESULT_PATH"
            echo "  ✓ Added: $(basename $partial_file)"
        fi
    fi
done

# Count total lines
total_lines=$(wc -l < "$RESULT_PATH")
total_samples=$((total_lines - 1))  # Subtract header

echo ""
echo "=========================================="
echo "✓ Merge completed!"
echo "=========================================="
echo "Total samples:    $total_samples"
echo "Result file:      $RESULT_PATH"
echo "Logs directory:   $LOG_DIR"
echo ""

# Optional: Clean up temp directory
read -p "Delete temporary files? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    rm -rf "$TEMP_DIR"
    echo "✓ Temporary files deleted"
else
    echo "Temporary files kept in: $TEMP_DIR"
fi

echo ""
echo "Done!"
