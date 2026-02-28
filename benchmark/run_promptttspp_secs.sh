#!/bin/bash
# PromptTTS++ SECS Benchmark Pipeline
# This script runs the full pipeline:
# 1. Generate audio using PromptTTS++
# 2. Calculate SECS (Speaker Embedding Cosine Similarity)

set -e

# Configuration - Edit these paths
DATA_PATH="data/captts_libritts-r.txt"
OUTPUT_WAVS_PATH="output_wavs/promptttspp"
RESULTS_PATH="results/secs_promptttspp.csv"

# PromptTTS++ checkpoint paths
# Download from: https://huggingface.co/spaces/line-corporation/promptttspp
# After downloading, place files in the following structure:
#   promptttspp/pretrained_model/checkpoint/proposed/last.ckpt
#   promptttspp/pretrained_model/checkpoint/bigvgan_f0_full/last.ckpt
#   promptttspp/pretrained_model/checkpoint/stats.yaml

# Parse arguments
SKIP_INFERENCE=false
SKIP_SECS=false
NUM_PARTS=1
PART_ID=0

while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-inference)
            SKIP_INFERENCE=true
            shift
            ;;
        --skip-secs)
            SKIP_SECS=true
            shift
            ;;
        --num-parts)
            NUM_PARTS="$2"
            shift 2
            ;;
        --part-id)
            PART_ID="$2"
            shift 2
            ;;
        --data)
            DATA_PATH="$2"
            shift 2
            ;;
        --output)
            OUTPUT_WAVS_PATH="$2"
            shift 2
            ;;
        --results)
            RESULTS_PATH="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --skip-inference    Skip audio generation step"
            echo "  --skip-secs         Skip SECS calculation step"
            echo "  --num-parts N       Total number of parts for parallel processing"
            echo "  --part-id N         Part ID to process (0-indexed)"
            echo "  --data PATH         Path to input data file"
            echo "  --output PATH       Path to output wavs directory"
            echo "  --results PATH      Path to results CSV file"
            echo ""
            echo "Examples:"
            echo "  # Full pipeline"
            echo "  $0 --data data/captts_libritts-r.txt --output output_wavs/promptttspp"
            echo ""
            echo "  # Skip inference (only run SECS)"
            echo "  $0 --skip-inference --output output_wavs/promptttspp"
            echo ""
            echo "  # Multi-GPU parallel processing"
            echo "  CUDA_VISIBLE_DEVICES=0 $0 --num-parts 4 --part-id 0 &"
            echo "  CUDA_VISIBLE_DEVICES=1 $0 --num-parts 4 --part-id 1 &"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

echo "=========================================="
echo "PromptTTS++ SECS Benchmark Pipeline"
echo "=========================================="
echo "Data path:      $DATA_PATH"
echo "Output wavs:    $OUTPUT_WAVS_PATH"
echo "Results:        $RESULTS_PATH"
echo "Num parts:      $NUM_PARTS"
echo "Part ID:        $PART_ID"
echo "=========================================="

# Change to instruct-tts-chatterbox directory
cd "$(dirname "$0")/.."

# Step 1: Generate audio
if [ "$SKIP_INFERENCE" = false ]; then
    echo ""
    echo "[Step 1/2] Generating audio with PromptTTS++..."
    echo ""

    python benchmark/inference_promptttspp.py \
        --txt_path "$DATA_PATH" \
        --output_wavs_path "$OUTPUT_WAVS_PATH" \
        --num_parts "$NUM_PARTS" \
        --part_id "$PART_ID"

    echo ""
    echo "Audio generation completed!"
else
    echo ""
    echo "[Step 1/2] Skipping audio generation (--skip-inference)"
fi

# Step 2: Calculate SECS (only run on part 0 or if all parts are done)
if [ "$SKIP_SECS" = false ]; then
    # Only run SECS on part 0 or if single part
    if [ "$PART_ID" -eq 0 ]; then
        echo ""
        echo "[Step 2/2] Calculating SECS..."
        echo ""

        python benchmark/secs_benchmark.py \
            --txt_path "$DATA_PATH" \
            --output_wavs_path "$OUTPUT_WAVS_PATH" \
            --results_path "$RESULTS_PATH" \
            --batch_size 8 \
            --save_embeddings

        echo ""
        echo "SECS calculation completed!"
    else
        echo ""
        echo "[Step 2/2] Skipping SECS (will run on part 0)"
    fi
else
    echo ""
    echo "[Step 2/2] Skipping SECS calculation (--skip-secs)"
fi

echo ""
echo "=========================================="
echo "Pipeline completed!"
if [ "$PART_ID" -eq 0 ]; then
    echo "Results saved to: $RESULTS_PATH"
fi
echo "=========================================="
