"""
Script để extract các tags từ groundtruth audio trong data/final_data_test.txt (Parallel Version)

Usage:
    python extract_gt_tags.py --txt_path data/input.txt \
                              --output_csv results/output.csv \
                              --num_parts 8 \
                              --part_id 0
"""

import argparse

import os
import sys

import librosa
import pandas as pd
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.utils import convert_txt_to_jsonl, partition_data
from benchmark.base_eval import process_base_eval


def parse_args():
    parser = argparse.ArgumentParser(description="Extract GT Tags (Parallel)")

    parser.add_argument(
        "--txt_path",
        type=str,
        required=True,
        help="Path to input txt file with format: audio_path|text|instruction|raw_name",
    )

    parser.add_argument(
        "--output_csv",
        type=str,
        required=True,
        help="Path to save result csv file (will append _part_{id} if parallel)",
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


def process_audio(audio_path):
    """Xử lý một file audio và trả về tất cả các đặc tính."""
    try:
        waveform, _ = librosa.load(audio_path, sr=16000)
    except Exception as e:
        print(f"Error loading {audio_path}: {e}")
        return None

    json_result = process_base_eval(waveform)

    return {
        "pitch": json_result["pred_pitch"],
        "speech_monotony": json_result["pred_speech_monotony"],
        "speaking_rate": json_result["pred_speaking_rate"],
        "age": json_result["pred_age"],
        "gender": json_result["pred_gender"],
    }


def main():
    args = parse_args()

    print("=" * 80)
    print("GT Tags Extraction (Parallel)")
    print("=" * 80)
    print(f"Input TXT:    {args.txt_path}")
    print(f"Output CSV:   {args.output_csv}")
    print(f"Num Parts:    {args.num_parts}")
    print(f"Part ID:      {args.part_id}")
    print("=" * 80)

    # Determine output file for this part
    if args.num_parts > 1:
        base, ext = os.path.splitext(args.output_csv)
        save_path = f"{base}_part_{args.part_id}{ext}"
    else:
        save_path = args.output_csv

    # Ensure output directory exists
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

    # Step 1: Load and convert data
    print("\n[1/3] Loading and converting data...")
    # NOTE: convert_txt_to_jsonl requires output_wavs_path (for pred_path),
    # but we just need audio_path. Passing a dummy path or current dir.
    dummy_output_wavs = os.path.join(os.path.dirname(args.output_csv), "dummy_wavs")
    try:
        jsonl_data = convert_txt_to_jsonl(args.txt_path, dummy_output_wavs)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    print(f"Total samples: {len(jsonl_data)}")

    # Step 2: Partition data
    print(f"\n[2/3] Partitioning data (part {args.part_id}/{args.num_parts})...")
    start_idx, end_idx, partitioned_data = partition_data(
        jsonl_data, args.num_parts, args.part_id
    )
    print(
        f"Processing samples [{start_idx}:{end_idx}] ({len(partitioned_data)} samples)"
    )

    if len(partitioned_data) == 0:
        print("No samples to process for this partition. Exiting.")
        return

    # Check for existing results to resume
    processed_paths = set()
    if os.path.exists(save_path):
        try:
            existing_df = pd.read_csv(save_path, sep="|")
            if "audio_path" in existing_df.columns:
                processed_paths = set(existing_df["audio_path"].unique())
                print(
                    f"Found existing file. Resuming from {len(processed_paths)} processed files."
                )
        except Exception as e:
            print(f"Warning reading existing file: {e}")

    # Prepare data to process
    data_to_process = [
        d for d in partitioned_data if d["audio_path"] not in processed_paths
    ]

    if not data_to_process:
        print("All items in this partition are already processed.")
        return

    print(f"Processing {len(data_to_process)} remaining samples...")

    # Step 3: Process loop
    print("\n[3/3] Extracting tags...")

    # Write header if file doesn't exist

    for idx, item in enumerate(tqdm(data_to_process, desc=f"Part {args.part_id}")):
        audio_path = item["audio_path"]

        if os.path.exists(audio_path):
            try:
                # Extract tags
                gt_result = process_audio(audio_path)

                if gt_result is None:
                    continue

                # Create result dict
                res_dict = {
                    "audio_path": audio_path,
                    "gt_pitch": gt_result["pitch"],
                    "gt_speech_monotony": gt_result["speech_monotony"],
                    "gt_speaking_rate": gt_result["speaking_rate"],
                    "gt_age": gt_result["age"],
                    "gt_gender": gt_result["gender"],
                }

                # Save to CSV immediately
                res_df = pd.DataFrame([res_dict])

                # Check file existence again to determine header writing
                # strict append mode
                res_df.to_csv(
                    save_path,
                    mode="a",
                    index=False,
                    sep="|",
                    header=not os.path.exists(save_path),
                )

            except Exception as e:
                tqdm.write(f"Error processing {audio_path}: {e}")
        else:
            tqdm.write(f"File not found: {audio_path}")

    print("\n" + "=" * 80)
    print(f"✓ Part {args.part_id} completed!")
    print(f"  Results saved to: {save_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
