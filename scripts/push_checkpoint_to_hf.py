#!/usr/bin/env python3
"""
push_checkpoint_to_hf.py
========================
Push InstructionChatterBox checkpoint files to HuggingFace Hub.

Usage:
    # Push with default settings (private repo)
    python scripts/push_checkpoint_to_hf.py \
        --repo_id thangquang09/instruct-chatterbox \
        --t3_ckpt_dir checkpoints/t3_instruct_ddp_2query_captts

    # Push as public repo
    python scripts/push_checkpoint_to_hf.py \
        --repo_id thangquang09/instruct-chatterbox \
        --t3_ckpt_dir checkpoints/t3_instruct_ddp_2query_captts \
        --public

    # With explicit token
    python scripts/push_checkpoint_to_hf.py \
        --repo_id thangquang09/instruct-chatterbox \
        --t3_ckpt_dir checkpoints/t3_instruct_ddp_2query_captts \
        --token hf_xxxxx

Required files in t3_ckpt_dir:
    - t3_cfg.safetensors     (~2.7 GB)  T3 model weights
    - s3gen.safetensors      (~1.0 GB)  S3Gen vocoder weights
    - mapper_weights.pt      (~42 MB)   InstructionMapper weights
    - identity_encoder_keys.pt (~32 MB) Attention pooling keys
    - tokenizer.json         (~25 KB)   Text tokenizer

Optional files (uploaded if present):
    - ve.safetensors         (~5.4 MB)  VoiceEncoder
    - conds.pt               (~107 KB)  Built-in voice conditionals
    - config.json                       Model config metadata
"""

import argparse
import os
import sys
from pathlib import Path

# Load .env for HF_TOKEN
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def main():
    parser = argparse.ArgumentParser(
        description="Push InstructionChatterBox checkpoint to HuggingFace Hub"
    )
    parser.add_argument(
        "--repo_id",
        type=str,
        required=True,
        help="HuggingFace repo ID (e.g., thangquang09/instruct-chatterbox)",
    )
    parser.add_argument(
        "--t3_ckpt_dir",
        type=str,
        required=True,
        help="Directory containing checkpoint files",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="HuggingFace API token (default: reads HF_TOKEN env var)",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Create a public repo (default: private)",
    )
    parser.add_argument(
        "--commit_message",
        type=str,
        default="Upload InstructionChatterBox checkpoint",
        help="Commit message for the upload",
    )
    args = parser.parse_args()

    # Resolve token
    token = args.token or os.environ.get("HF_TOKEN")
    if not token:
        print("ERROR: No HuggingFace token found.")
        print("Either pass --token or set HF_TOKEN environment variable.")
        print("You can also add HF_TOKEN=hf_xxx to .env file.")
        sys.exit(1)

    # Validate directory
    t3_ckpt_dir = Path(args.t3_ckpt_dir)
    if not t3_ckpt_dir.exists():
        print(f"ERROR: Directory not found: {t3_ckpt_dir}")
        sys.exit(1)

    # Check required files
    required_files = [
        "t3_cfg.safetensors",
        "s3gen.safetensors",
        "mapper_weights.pt",
        "identity_encoder_keys.pt",
        "tokenizer.json",
    ]
    missing = [f for f in required_files if not (t3_ckpt_dir / f).exists()]
    if missing:
        print(f"ERROR: Missing required files in {t3_ckpt_dir}:")
        for f in missing:
            print(f"  - {f}")
        sys.exit(1)

    # Display file sizes
    print(f"\n📂 Checkpoint directory: {t3_ckpt_dir}")
    print(f"📦 Target repo: {args.repo_id}")
    print(f"🔒 Private: {not args.public}\n")

    all_files = required_files + ["ve.safetensors", "conds.pt", "config.json"]
    total_size = 0
    for f in all_files:
        fpath = t3_ckpt_dir / f
        if fpath.exists():
            size_mb = fpath.stat().st_size / 1024 / 1024
            total_size += size_mb
            status = "✅" if f in required_files else "📎"
            print(f"  {status} {f:30s} {size_mb:>10.1f} MB")
        elif f in required_files:
            print(f"  ❌ {f:30s} MISSING!")

    print(f"\n  Total: {total_size:.1f} MB\n")

    # Import and call push_to_hub
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from chatterbox.tts import InstructionChatterBox

    InstructionChatterBox.push_to_hub(
        repo_id=args.repo_id,
        t3_ckpt_dir=str(t3_ckpt_dir),
        token=token,
        private=not args.public,
        commit_message=args.commit_message,
    )


if __name__ == "__main__":
    main()
