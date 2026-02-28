#!/usr/bin/env python3
"""
Base Evaluation Script - Extract basic tags (gender, pitch, monotony, speed)
Supports parallel processing by partitioning data.

Usage:
    # Single process
    python run_base_eval.py \
        --txt_path data/final_data_test.txt \
        --output_wavs_path output_wavs/run1 \
        --result_path results/base_eval.csv

    # Parallel processing (called by bash wrapper)
    python run_base_eval.py \
        --txt_path data/final_data_test.txt \
        --output_wavs_path output_wavs/run1 \
        --result_path results/base_eval.csv \
        --num_parts 4 \
        --part_id 0
"""

import argparse
import os
import sys
import pandas as pd
import torch
import torchaudio
import torchaudio.transforms as T
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.base_eval import process_base_eval
from benchmark.utils import convert_txt_to_jsonl, partition_data


def parse_args():
    parser = argparse.ArgumentParser(description="Base Evaluation - Basic Tags")

    parser.add_argument(
        "--txt_path",
        type=str,
        required=True,
        help="Path to input txt file with format: audio_path|text|instruction|raw_name",
    )

    parser.add_argument(
        "--output_wavs_path",
        type=str,
        required=True,
        help="Directory of generated wav files",
    )

    parser.add_argument(
        "--result_path",
        type=str,
        required=True,
        help="Path to save result CSV file",
    )

    parser.add_argument(
        "--num_parts",
        type=int,
        default=1,
        help="Total number of parts to split the data (for multi-GPU processing)",
    )

    parser.add_argument(
        "--part_id",
        type=int,
        default=0,
        help="Part ID to process (0-indexed, must be < num_parts)",
    )

    args = parser.parse_args()

    # Validation
    if args.part_id >= args.num_parts:
        raise ValueError(
            f"part_id ({args.part_id}) must be < num_parts ({args.num_parts})"
        )

    if args.part_id < 0:
        raise ValueError(f"part_id must be >= 0, got {args.part_id}")

    return args


def main():
    args = parse_args()

    print("=" * 80)
    print("Base Evaluation - Basic Tags")
    print("=" * 80)
    print(f"TXT Path:         {args.txt_path}")
    print(f"Output Wavs:      {args.output_wavs_path}")
    print(f"Result Path:      {args.result_path}")
    print(f"Num Parts:        {args.num_parts}")
    print(f"Part ID:          {args.part_id}")
    print("=" * 80)

    # Load and convert data
    print("\n[1/3] Loading and converting data...")
    jsonl_data = convert_txt_to_jsonl(args.txt_path, args.output_wavs_path)
    print(f"Total samples: {len(jsonl_data)}")

    # Partition data if needed
    if args.num_parts > 1:
        print(f"\n[2/3] Partitioning data (part {args.part_id}/{args.num_parts})...")
        start_idx, end_idx, partitioned_data = partition_data(
            jsonl_data, args.num_parts, args.part_id
        )
        print(
            f"Processing samples [{start_idx}:{end_idx}] ({len(partitioned_data)} samples)"
        )
    else:
        partitioned_data = jsonl_data
        start_idx = 0
        end_idx = len(jsonl_data)

    if len(partitioned_data) == 0:
        print("No samples to process for this partition. Exiting.")
        return

    # Check for already processed files (resume support)
    processed_paths = set()
    if os.path.exists(args.result_path):
        try:
            existing_df = pd.read_csv(args.result_path, sep="|")
            processed_paths = set(existing_df["pred_path"].unique())
            print(
                f"Found existing results: {len(processed_paths)} files already processed"
            )
        except Exception as e:
            print(f"Note: Could not read existing results file: {e}")

    # Filter out already processed files
    data_to_process = [
        item for item in partitioned_data if item["pred_path"] not in processed_paths
    ]

    if len(data_to_process) == 0:
        print("All files in this partition have been processed!")
        return

    print(
        f"\n[3/3] Processing {len(data_to_process)} files (skipping {len(partitioned_data) - len(data_to_process)} already processed)..."
    )

    # Resampler cache
    resampler_cache = {}

    # Process each file
    with torch.inference_mode():
        for item in tqdm(data_to_process, desc=f"Part {args.part_id}"):
            wav_path = item["pred_path"]
            raw_name = item["raw_name"]

            if not os.path.exists(wav_path):
                print(f"\nWarning: File not found: {wav_path}")
                continue

            try:
                # 1. Load audio
                waveform, sr = torchaudio.load(str(wav_path))  # [channels, samples]

                # Convert to mono if stereo
                if waveform.shape[0] > 1:
                    waveform = waveform.mean(dim=0, keepdim=True)

                # 2. Resample to 16kHz if needed
                if sr != 16000:
                    if sr not in resampler_cache:
                        resampler_cache[sr] = T.Resample(sr, 16000)
                    waveform = resampler_cache[sr](waveform)

                # Convert to numpy (16kHz, mono)
                wav_16k_np = waveform.squeeze(0).numpy()

                # 3. Base Eval
                base_eval_results = process_base_eval(wav_16k_np)

                # Create result dictionary
                res_dict = {
                    # Audio Info
                    **item,
                    # Base Eval
                    **base_eval_results,
                }

                # Save to CSV (append mode)
                res_df = pd.DataFrame([res_dict])
                res_df.to_csv(
                    args.result_path,
                    mode="a",
                    index=False,
                    sep="|",
                    header=not os.path.exists(args.result_path),
                )

            except Exception as e:
                print(f"\nError processing {raw_name}: {e}")
                import traceback

                traceback.print_exc()

    print("\n" + "=" * 80)
    print(f"✓ Completed! Processed {len(data_to_process)} samples.")
    print(f"  Results saved to: {args.result_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
