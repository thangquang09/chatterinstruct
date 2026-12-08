#!/usr/bin/env python3
"""
Ablation Study Inference for InstructTTSEval EN.

Runs 3 ablation configs on a random subset of InstructTTSEval EN:
  1. full        — Full model (baseline)
  2. no_style    — Disable AdaRMSNorm style injection (identity only)
  3. shared_query — Use mapper's query for T3 (no disentanglement)

Usage:
    python benchmark/run_ablation_instructtseval.py \
        --ckpt_dir checkpoints/t3_instruct_ddp_2query_captts \
        --mapper_path checkpoints/mapper_flow/best_model.pt \
        --n_samples 100 --seed 42

    # Single config only:
    python benchmark/run_ablation_instructtseval.py \
        --configs no_style \
        --n_samples 100
"""

import argparse
import json
import os
import sys
import random
import traceback

import numpy as np
import pandas as pd
import torch
import torchaudio
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.chatterbox.tts import InstructionChatterBox


NEUTRAL_INSTRUCTION = "A person speaks."

ABLATION_CONFIGS = {
    "full": {"ablation_no_style": False, "ablation_shared_query": False, "style_instruction": None},
    "neutral_style": {"ablation_no_style": True, "ablation_shared_query": False, "style_instruction": NEUTRAL_INSTRUCTION},
    "shared_query": {"ablation_no_style": False, "ablation_shared_query": True, "style_instruction": None},
}


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)


def parse_args():
    p = argparse.ArgumentParser(description="Ablation inference on InstructTTSEval EN subset")
    p.add_argument("--ckpt_dir", type=str,
                    default="checkpoints/t3_instruct_ddp_2query_captts")
    p.add_argument("--mapper_path", type=str, default=None,
                    help="Path to mapper.pt (default: {ckpt_dir}/mapper.pt)")
    p.add_argument("--output_dir", type=str,
                    default="benchmark/ablation_output",
                    help="Root output directory for ablation results")
    p.add_argument("--n_samples", type=int, default=100,
                    help="Number of samples to randomly select from InstructTTSEval EN")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--configs", type=str, nargs="+",
                    default=list(ABLATION_CONFIGS.keys()),
                    choices=list(ABLATION_CONFIGS.keys()),
                    help="Which ablation configs to run")
    p.add_argument("--cfg_weight", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=0.8)
    return p.parse_args()


def load_instructtseval_subset(n_samples: int, seed: int):
    """Load InstructTTSEval EN and return a random subset."""
    df = pd.read_parquet(
        "hf://datasets/CaasiHUANG/InstructTTSEval/en.parquet",
        columns=["id", "text", "APS", "DSD", "RP"],
    )
    if n_samples < len(df):
        df = df.sample(n=n_samples, random_state=seed).reset_index(drop=True)
    print(f"Loaded {len(df)} samples from InstructTTSEval EN")
    return df


def run_config(model, df, config_name, config_flags, output_dir, cfg_weight, temperature):
    """Generate wavs for a single ablation config."""
    config_dir = os.path.join(output_dir, config_name)
    jsonl_path = os.path.join(output_dir, f"{config_name}.jsonl")

    for subdir in ["aps", "dsd", "rp"]:
        os.makedirs(os.path.join(config_dir, subdir), exist_ok=True)

    results = []

    with torch.inference_mode():
        for idx, row in tqdm(df.iterrows(), total=len(df),
                             desc=f"[{config_name}]"):
            pairs = [
                ("aps", row["APS"]),
                ("dsd", row["DSD"]),
                ("rp", row["RP"]),
            ]

            entry = {"id": row["id"], "text": row["text"]}

            for task, instruction in pairs:
                output_path = os.path.abspath(
                    os.path.join(config_dir, task, f"{row['id']}.wav")
                )

                if not os.path.exists(output_path):
                    try:
                        wav = model.generate(
                            text=row["text"],
                            instruction=instruction,
                            cfg_weight=cfg_weight,
                            temperature=temperature,
                            **config_flags,
                        )
                        torchaudio.save(output_path, wav.cpu(), sample_rate=model.sr)
                    except Exception as e:
                        # A CUDA device-side assert poisons the context, so every
                        # later generate() fails too. Print the traceback to make
                        # the first failure identifiable.
                        traceback.print_exc()
                        tqdm.write(f"  [ERROR] {config_name}/{task}/{row['id']}: {e}")
                        continue

                entry[task.upper()] = {
                    "instruction": instruction,
                    "gen_path": output_path,
                }

            results.append(entry)

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for entry in results:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"  -> Saved JSONL: {jsonl_path}")
    return jsonl_path


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.mapper_path is None:
        args.mapper_path = os.path.join(args.ckpt_dir, "mapper.pt")
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 70)
    print("Ablation Study — InstructTTSEval EN")
    print("=" * 70)
    print(f"  Configs:    {args.configs}")
    print(f"  N samples:  {args.n_samples}")
    print(f"  Seed:       {args.seed}")
    print(f"  Checkpoint: {args.ckpt_dir}")
    print(f"  Output:     {args.output_dir}")
    print("=" * 70)

    # Load dataset subset
    df = load_instructtseval_subset(args.n_samples, args.seed)

    # Save sample IDs for reproducibility
    ids_path = os.path.join(args.output_dir, "sample_ids.json")
    with open(ids_path, "w") as f:
        json.dump(df["id"].tolist(), f)
    print(f"Sample IDs saved to {ids_path}")

    # Load model once
    print("\nLoading model...")
    model = InstructionChatterBox.from_local(
        t3_ckpt_dir=args.ckpt_dir,
        mapper_ckpt_path=args.mapper_path,
        device=args.device,
    )
    print("Model loaded.\n")

    # Run each ablation config
    for config_name in args.configs:
        config_flags = ABLATION_CONFIGS[config_name]
        print(f"\n--- Config: {config_name} ---")
        print(f"    Flags: {config_flags}")
        run_config(model, df, config_name, config_flags,
                   args.output_dir, args.cfg_weight, args.temperature)

    print("\n" + "=" * 70)
    print("All ablation configs complete!")
    print(f"Output directory: {args.output_dir}")
    print("\nNext step: run Gemini eval on each JSONL:")
    for config_name in args.configs:
        print(f"  python benchmark/InstructTTSEval/eval/gemini_eval.py \\")
        print(f"    --input_jsonl {args.output_dir}/{config_name}.jsonl \\")
        print(f"    --output_jsonl {args.output_dir}/{config_name}_scored.jsonl \\")
        print(f"    --prompt_file benchmark/InstructTTSEval/eval/eval_prompt.txt \\")
        print(f"    --api_key $GENAI_API_KEY")
    print("=" * 70)


if __name__ == "__main__":
    main()
