#!/usr/bin/env python3
"""
Convert a training checkpoint to inference-ready format.

This script:
1. Converts pytorch_model.bin to t3_cfg.safetensors (strips "t3." prefix)
2. Copies required files (mapper.pt, s3gen.safetensors, etc.) from parent directory

Usage:
    python scripts/convert_checkpoint_for_inference.py checkpoints/xxx/checkpoint-5510
    python scripts/convert_checkpoint_for_inference.py checkpoints/xxx/checkpoint-5510 --use-symlinks
"""

import argparse
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file


def convert_pytorch_to_safetensors(checkpoint_dir: Path) -> None:
    """Convert pytorch_model.bin to t3_cfg.safetensors."""
    pytorch_model_path = checkpoint_dir / "pytorch_model.bin"
    output_path = checkpoint_dir / "t3_cfg.safetensors"

    if output_path.exists():
        print(f"  [SKIP] t3_cfg.safetensors already exists")
        return

    if not pytorch_model_path.exists():
        raise FileNotFoundError(f"pytorch_model.bin not found in {checkpoint_dir}")

    print(f"  [LOAD] Loading pytorch_model.bin...")
    ckpt = torch.load(pytorch_model_path, map_location="cpu", weights_only=True)

    # Extract T3 weights and remove "t3." prefix
    print(f"  [CONVERT] Extracting T3 weights (removing 't3.' prefix)...")
    t3_state = {
        k.replace("t3.", "", 1): v for k, v in ckpt.items() if k.startswith("t3.")
    }

    if not t3_state:
        raise ValueError("No keys starting with 't3.' found in checkpoint")

    # Filter out frozen T5 weights (keep only trained weights)
    original_keys = len(t3_state)
    t3_state = {
        k: v
        for k, v in t3_state.items()
        if not k.startswith("instr_encoder.")
        or k.startswith("instr_encoder.style_")
    }
    filtered_keys = len(t3_state)
    print(f"  [FILTER] Removed frozen T5 weights: {original_keys} -> {filtered_keys} keys")

    # Save as safetensors
    print(f"  [SAVE] Saving t3_cfg.safetensors...")
    save_file(t3_state, output_path)

    # Report size
    size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"  [DONE] Saved t3_cfg.safetensors ({size_mb:.1f} MB)")


def copy_or_link_files(checkpoint_dir: Path, parent_dir: Path, use_symlinks: bool) -> None:
    """Copy or symlink required files from parent directory."""
    files_to_copy = [
        "mapper.pt",
        "s3gen.safetensors",
        "tokenizer.json",
        "ve.safetensors",
        "conds.pt",
    ]

    for fname in files_to_copy:
        src = parent_dir / fname
        dst = checkpoint_dir / fname

        if dst.exists() or dst.is_symlink():
            print(f"  [SKIP] {fname} already exists")
            continue

        if not src.exists():
            print(f"  [WARN] {fname} not found in parent directory, skipping")
            continue

        if use_symlinks:
            # Create relative symlink
            relative_src = Path("..") / fname
            dst.symlink_to(relative_src)
            print(f"  [LINK] {fname} -> {relative_src}")
        else:
            shutil.copy2(src, dst)
            size_mb = dst.stat().st_size / 1024 / 1024
            print(f"  [COPY] {fname} ({size_mb:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(
        description="Convert training checkpoint to inference-ready format"
    )
    parser.add_argument(
        "checkpoint_dir",
        type=str,
        help="Path to checkpoint directory (e.g., checkpoints/xxx/checkpoint-5510)",
    )
    parser.add_argument(
        "--use-symlinks",
        action="store_true",
        help="Use symlinks instead of copying files (saves disk space)",
    )
    args = parser.parse_args()

    checkpoint_dir = Path(args.checkpoint_dir).resolve()
    parent_dir = checkpoint_dir.parent

    print(f"=" * 60)
    print(f"Converting checkpoint for inference")
    print(f"=" * 60)
    print(f"Checkpoint: {checkpoint_dir}")
    print(f"Parent dir: {parent_dir}")
    print(f"Use symlinks: {args.use_symlinks}")
    print()

    # Validate
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")

    if not (checkpoint_dir / "pytorch_model.bin").exists():
        raise FileNotFoundError(f"pytorch_model.bin not found in {checkpoint_dir}")

    # Step 1: Convert pytorch_model.bin to t3_cfg.safetensors
    print("[Step 1] Converting pytorch_model.bin to t3_cfg.safetensors...")
    convert_pytorch_to_safetensors(checkpoint_dir)
    print()

    # Step 2: Copy/link required files from parent directory
    print("[Step 2] Copying required files from parent directory...")
    copy_or_link_files(checkpoint_dir, parent_dir, args.use_symlinks)
    print()

    # Verify all required files exist
    print("[Step 3] Verifying checkpoint completeness...")
    required_files = [
        "t3_cfg.safetensors",
        "mapper.pt",
        "s3gen.safetensors",
        "tokenizer.json",
        "ve.safetensors",
    ]
    optional_files = ["conds.pt"]

    all_ok = True
    for fname in required_files:
        fpath = checkpoint_dir / fname
        if fpath.exists() or fpath.is_symlink():
            print(f"  [OK] {fname}")
        else:
            print(f"  [MISSING] {fname}")
            all_ok = False

    for fname in optional_files:
        fpath = checkpoint_dir / fname
        if fpath.exists() or fpath.is_symlink():
            print(f"  [OK] {fname} (optional)")
        else:
            print(f"  [MISSING] {fname} (optional)")

    print()
    if all_ok:
        print("=" * 60)
        print("SUCCESS! Checkpoint is ready for inference.")
        print("=" * 60)
        print()
        print("Usage example:")
        print(f'  from chatterbox.tts import InstructionChatterBox')
        print()
        print(f'  model = InstructionChatterBox.from_local(')
        print(f'      t3_ckpt_dir="{checkpoint_dir}",')
        print(f'      mapper_ckpt_path="{checkpoint_dir}/mapper.pt",')
        print(f'      device="cuda"')
        print(f'  )')
    else:
        print("=" * 60)
        print("WARNING: Some required files are missing!")
        print("=" * 60)
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
