#!/usr/bin/env python3
"""
Batch Inference Script for InstructionChatterBox
Supports multi-GPU parallel processing by partitioning data.

Usage:
    python inference_wavs.py --txt_path data/final_data_test.txt \
                             --output_wavs_path output_wavs/run1 \
                             --num_parts 4 \
                             --part_id 0

For 4 GPUs (1 process per GPU):
    GPU 0: part_id 0
    GPU 1: part_id 1
    GPU 2: part_id 2
    GPU 3: part_id 3
"""

import argparse
import os
import sys
import random
import numpy as np
import torch
import torchaudio
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.utils import convert_txt_to_jsonl, partition_data
from src.chatterbox.tts import InstructionChatterBox


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch inference for InstructionChatterBox"
    )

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
        help="Directory to save generated wav files",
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

    parser.add_argument(
        "--ckpt_dir",
        type=str,
        default="/data1/speech/nhandt23/06_thang/instruct-tts-chatterbox/checkpoints/t3_instruct_ddp_2query_agentts",
        help="Path to T3 checkpoint directory",
    )

    parser.add_argument(
        "--mapper_path",
        type=str,
        default=None,
        help="Path to mapper.pt file (default: {ckpt_dir}/mapper.pt)",
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (default: auto-detect cuda/cpu)",
    )

    parser.add_argument(
        "--cfg_weight",
        type=float,
        default=0.5,
        help="Classifier-Free Guidance weight (higher = better style adherence)",
    )

    parser.add_argument(
        "--temperature", type=float, default=0.8, help="Sampling temperature"
    )

    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )

    args = parser.parse_args()

    # Validation
    if args.part_id >= args.num_parts:
        raise ValueError(
            f"part_id ({args.part_id}) must be < num_parts ({args.num_parts})"
        )

    if args.part_id < 0:
        raise ValueError(f"part_id must be >= 0, got {args.part_id}")

    # Set default mapper path
    if args.mapper_path is None:
        args.mapper_path = os.path.join(args.ckpt_dir, "mapper.pt")

    # Set default device
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    return args


def load_tts_model(t3_ckpt_dir, mapper_ckpt_path, device):
    """Load TTS model once and cache it."""
    model = InstructionChatterBox.from_local(
        t3_ckpt_dir=t3_ckpt_dir,
        mapper_ckpt_path=mapper_ckpt_path,
        device=device,
    )
    return model


def main():
    args = parse_args()

    # Set seed for reproducibility
    set_seed(args.seed)

    print("=" * 80)
    print("Inference for InstructionChatterBox")
    print("=" * 80)
    print(f"Input TXT:        {args.txt_path}")
    print(f"Output Directory: {args.output_wavs_path}")
    print(f"Checkpoint:       {args.ckpt_dir}")
    print(f"Mapper:           {args.mapper_path}")
    print(f"Device:           {args.device}")
    print(f"Num Parts:        {args.num_parts}")
    print(f"Part ID:          {args.part_id}")
    print(f"CFG Weight:       {args.cfg_weight}")
    print(f"Temperature:      {args.temperature}")
    print(f"Seed:             {args.seed}")
    print("=" * 80)

    # Step 1: Load and convert data
    print("\n[1/4] Loading and converting data...")
    jsonl_data = convert_txt_to_jsonl(args.txt_path, args.output_wavs_path)
    print(f"Total samples: {len(jsonl_data)}")

    # Step 2: Partition data
    print(f"\n[2/4] Partitioning data (part {args.part_id}/{args.num_parts})...")
    start_idx, end_idx, partitioned_data = partition_data(
        jsonl_data, args.num_parts, args.part_id
    )
    print(
        f"Processing samples [{start_idx}:{end_idx}] ({len(partitioned_data)} samples)"
    )

    if len(partitioned_data) == 0:
        print("No samples to process for this partition. Exiting.")
        return

    # Step 3: Load model
    print(f"\n[3/4] Loading model on {args.device}...")
    model = load_tts_model(args.ckpt_dir, args.mapper_path, args.device)

    print("Model loaded successfully!")

    # Step 4: Generate audio
    print(f"\n[4/4] Generating audio for {len(partitioned_data)} samples...")

    for idx, data in enumerate(tqdm(partitioned_data, desc=f"Part {args.part_id}")):
        global_idx = start_idx + idx

        # Retry loop
        max_retries = 2
        for attempt in range(max_retries + 1):
            try:
                # check if audio exist => continue
                output_path = data["pred_path"]
                if os.path.exists(output_path):
                    break

                # Generate waveform
                wav = model.generate(
                    text=data["text"],
                    instruction=data["instruction"],
                    cfg_weight=args.cfg_weight,
                    temperature=args.temperature,
                )

                audio_data = wav.cpu()
                sample_rate = model.sr

                # Save audio
                # Ensure output directory exists
                os.makedirs(os.path.dirname(output_path), exist_ok=True)

                torchaudio.save(output_path, audio_data, sample_rate)

                print(f"[{global_idx}/{len(jsonl_data)}] Saved: {output_path}")

                # Success, potential break out of retry loop
                break

            except Exception as e:
                if attempt < max_retries:
                    tqdm.write(
                        f"[WARN] Error on sample {global_idx} (attempt {attempt + 1}/{max_retries + 1}): {e}. Retrying..."
                    )
                    continue
                else:
                    tqdm.write(
                        f"[ERROR] Failed to process sample {global_idx} ({data['raw_name']}) after {max_retries + 1} attempts: {e}"
                    )
            continue

    print("\n" + "=" * 80)
    print(f"✓ Completed! Processed {len(partitioned_data)} samples.")
    print(f"  Output directory: {args.output_wavs_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
