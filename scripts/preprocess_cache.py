#!/usr/bin/env python3
"""
Preprocess and Cache Data for T3 Finetuning
=============================================
This script pre-computes expensive tokenization and embedding operations
to speed up training data loading.

Cached items per sample:
- speech_tokens: S3 Tokenizer output
- cond_prompt_tokens: First 3s prompt tokens
- speaker_emb: VoiceEncoder output (256-dim)
- x_vector: CAMPPlus speaker embedding (192-dim)
- instruction_ids: T5 Tokenizer output
- text: Original text (for text tokenization at load time)

Usage:
    python scripts/preprocess_cache.py \
        --metadata_file final_data.txt \
        --output_dir ./cache/t3_train \
        --num_shards 1 \
        --shard_id 0
"""

import argparse
import csv
import os
import sys
from pathlib import Path
from multiprocessing import Pool, cpu_count
from functools import partial
import logging
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import librosa
from tqdm import tqdm
from transformers import AutoTokenizer

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from chatterbox.tts import ChatterboxTTS
from chatterbox.models.s3tokenizer import S3_SR

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_models(device="cuda"):
    """Load models needed for preprocessing."""
    logger.info("Loading ChatterboxTTS model...")
    chatterbox = ChatterboxTTS.from_pretrained(device=device)
    # Ensure speaker encoder is in eval mode
    chatterbox.s3gen.speaker_encoder.eval()

    logger.info("Loading T5 Tokenizer...")
    instruction_tokenizer = AutoTokenizer.from_pretrained(
        "google/flan-t5-large", use_fast=True
    )

    return chatterbox, instruction_tokenizer


def process_single_item(args, chatterbox, instruction_tokenizer, t3_config, device):
    """Process a single item and return cached data."""
    idx, audio_path, text, instruction = args

    try:
        # Load audio
        wav_16k, _ = librosa.load(audio_path, sr=S3_SR, mono=True)
        if len(wav_16k) == 0:
            return None, f"Empty audio: {audio_path}"

        # Speaker embedding (VoiceEncoder)
        speaker_emb_np = chatterbox.ve.embeds_from_wavs([wav_16k], sample_rate=S3_SR)
        speaker_emb = torch.from_numpy(speaker_emb_np[0]).float()

        # X-Vector (CAMPPlus Speaker Encoder)
        wav_tensor = torch.from_numpy(wav_16k).unsqueeze(0).to(device)
        with torch.no_grad():
            x_vector = (
                chatterbox.s3gen.speaker_encoder.inference(wav_tensor).cpu().squeeze(0)
            )

        # Full speech tokens
        with torch.no_grad():
            raw_tokens, lengths = chatterbox.s3gen.tokenizer.forward([wav_16k])
            if raw_tokens is None:
                return None, f"Tokenization failed: {audio_path}"
            speech_tokens = raw_tokens.squeeze(0)[: lengths.squeeze(0).item()].cpu()

        # Prompt tokens (first 3s)
        prompt_len_samples = int(3.0 * S3_SR)
        cond_audio = wav_16k[:prompt_len_samples]

        if len(cond_audio) > 0:
            with torch.no_grad():
                cond_tokens, _ = chatterbox.s3gen.tokenizer.forward(
                    [cond_audio], max_len=t3_config.speech_cond_prompt_len
                )
                if cond_tokens is not None:
                    cond_prompt_tokens = cond_tokens.squeeze(0).cpu()
                else:
                    cond_prompt_tokens = torch.zeros(
                        t3_config.speech_cond_prompt_len, dtype=torch.long
                    )
        else:
            cond_prompt_tokens = torch.zeros(
                t3_config.speech_cond_prompt_len, dtype=torch.long
            )

        # Pad/truncate cond_prompt_tokens
        target_len = t3_config.speech_cond_prompt_len
        if cond_prompt_tokens.size(0) > target_len:
            cond_prompt_tokens = cond_prompt_tokens[:target_len]
        elif cond_prompt_tokens.size(0) < target_len:
            cond_prompt_tokens = torch.nn.functional.pad(
                cond_prompt_tokens,
                (0, target_len - cond_prompt_tokens.size(0)),
                value=0,
            )

        # Instruction tokens
        instruction_ids = instruction_tokenizer(
            instruction if instruction else "",
            return_tensors="pt",
            truncation=True,
            max_length=512,
            add_special_tokens=True,
        ).input_ids.squeeze(0)

        cached_item = {
            "idx": idx,
            "audio_path": audio_path,
            "text": text,
            "instruction": instruction,
            "speech_tokens": speech_tokens,
            "cond_prompt_tokens": cond_prompt_tokens,
            "speaker_emb": speaker_emb,
            "x_vector": x_vector,
            "instruction_ids": instruction_ids,
        }

        return cached_item, None

    except Exception as e:
        return None, f"Error processing {audio_path}: {e}"


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess and cache T3 training data"
    )
    parser.add_argument(
        "--metadata_file",
        type=str,
        required=True,
        help="Path to metadata file (format: audio|text|instruction)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save cached .pt files",
    )
    parser.add_argument(
        "--device", type=str, default="cuda", help="Device for model inference"
    )
    parser.add_argument(
        "--batch_save_size", type=int, default=1000, help="Number of items per .pt file"
    )
    parser.add_argument(
        "--start_idx", type=int, default=0, help="Start index for resuming"
    )
    parser.add_argument(
        "--num_shards",
        type=int,
        default=1,
        help="Total number of parallel processes (shards)",
    )
    parser.add_argument(
        "--shard_id", type=int, default=0, help="ID of this shard (0 to num_shards-1)"
    )
    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load metadata
    logger.info(f"Loading metadata from {args.metadata_file}...")
    metadata_path = Path(args.metadata_file)
    dataset_root = metadata_path.parent

    items = []
    with open(metadata_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="|")
        for idx, parts in enumerate(reader):
            if not parts or len(parts) < 2:
                continue
            audio_file = parts[0]
            # audio_file = parts[0].replace("data1", "mnt")

            text = parts[1]
            instruction = parts[2] if len(parts) > 2 else ""

            audio_path = (
                Path(audio_file)
                if Path(audio_file).is_absolute()
                else dataset_root / audio_file
            )
            if audio_path.exists():
                items.append((idx, str(audio_path), text, instruction))

    logger.info(f"Found {len(items)} valid items")

    # Apply sharding for parallel processing
    if args.num_shards > 1:
        total_items = len(items)
        shard_size = (total_items + args.num_shards - 1) // args.num_shards
        start_idx = args.shard_id * shard_size
        end_idx = min(start_idx + shard_size, total_items)
        items = items[start_idx:end_idx]
        logger.info(
            f"Shard {args.shard_id}/{args.num_shards}: Processing items {start_idx} to {end_idx} ({len(items)} items)"
        )

    # Load models
    chatterbox, instruction_tokenizer = load_models(args.device)
    t3_config = chatterbox.t3.hp

    # Process items
    logger.info(f"Processing items on {args.device}...")
    cached_items = []
    errors = []

    # Adjust items based on start_idx argument if provided (for resuming within a shard)
    # Note: args.start_idx is relative to the current shard's items list
    items_to_process = items[args.start_idx :]

    for i, item in enumerate(
        tqdm(items_to_process, desc=f"Caching (Shard {args.shard_id})")
    ):
        result, error = process_single_item(
            item, chatterbox, instruction_tokenizer, t3_config, args.device
        )
        if result:
            cached_items.append(result)
        else:
            errors.append(error)

        # Save batch
        if len(cached_items) >= args.batch_save_size:
            # Calculate a unique batch index
            # If sharded, use sharding info to avoid collisions
            global_batch_idx = (args.start_idx + i) // args.batch_save_size

            if args.num_shards > 1:
                save_path = (
                    output_dir
                    / f"cache_batch_shard{args.shard_id:02d}_{global_batch_idx:05d}.pt"
                )
            else:
                save_path = output_dir / f"cache_batch_{global_batch_idx:05d}.pt"

            torch.save(cached_items, save_path)
            logger.info(f"Saved {len(cached_items)} items to {save_path}")
            cached_items = []

    # Save remaining
    if cached_items:
        global_batch_idx = (
            args.start_idx + len(items_to_process)
        ) // args.batch_save_size
        if args.num_shards > 1:
            save_path = (
                output_dir
                / f"cache_batch_shard{args.shard_id:02d}_{global_batch_idx:05d}.pt"
            )
        else:
            save_path = output_dir / f"cache_batch_{global_batch_idx:05d}.pt"

        torch.save(cached_items, save_path)
        logger.info(f"Saved {len(cached_items)} items to {save_path}")

    # Save metadata about cache (only if shard 0, or just let them overwrite safely)
    # If parallel, this might have race conditions, but it's just metadata.
    # We'll save a shard-specific metadata file if sharded.

    cache_meta = {
        "total_items_in_shard": len(items) - len(errors),
        "errors": len(errors),
        "batch_size": args.batch_save_size,
        "source_metadata": str(args.metadata_file),
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
    }

    if args.num_shards > 1:
        torch.save(cache_meta, output_dir / f"cache_meta_shard{args.shard_id:02d}.pt")
    else:
        torch.save(cache_meta, output_dir / "cache_meta.pt")

    # Log errors
    if errors:
        logger.warning(f"Encountered {len(errors)} errors:")
        for err in errors[:10]:
            logger.warning(f"  - {err}")
        if len(errors) > 10:
            logger.warning(f"  ... and {len(errors) - 10} more")

        # Save error log
        error_log_path = (
            output_dir / f"errors_shard{args.shard_id:02d}.txt"
            if args.num_shards > 1
            else output_dir / "errors.txt"
        )
        with open(error_log_path, "w") as f:
            f.write("\n".join(errors))

    logger.info(f"Done! Cache saved to {output_dir}")
    logger.info(f"  - Valid items in shard: {len(items) - len(errors)}")
    logger.info(f"  - Errors: {len(errors)}")


if __name__ == "__main__":
    main()
