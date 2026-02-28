#!/usr/bin/env python3
"""
Evaluate Mapper Performance using Cached Test Data
===================================================
Fast mapper evaluation using pre-cached ground-truth embeddings.

This script:
1. Loads cached test data (ground-truth embeddings)
2. Runs mapper inference on instructions
3. Computes cosine similarity between predicted and GT embeddings
4. Reports aggregate metrics and per-sample results

Usage:
    python scripts/evaluate_mapper_cached.py \
        --mapper_path checkpoints/mapper_meanpool/best_model.pt \
        --mapper_type meanpool \
        --cache_dir cache/emocaptts_test \
        --output_path results/mapper_eval_meanpool.json
"""

import argparse
import json
import os
import sys
from pathlib import Path
import logging

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from chatterbox.models.t3.modules.instruction_encoder import (
    InstructionEncoderT5,
    InstructionEncoderT5MeanPooling,
)
from chatterbox.models.t3.modules.instruction_mapper_slice import InstructionMapper

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_mapper_and_encoder(mapper_path, mapper_type, device="cuda"):
    """
    Load trained mapper and encoder from checkpoint.

    Args:
        mapper_path: Path to mapper checkpoint (.pt file)
        mapper_type: Either "attention" or "meanpool"
        device: Device to load models on

    Returns:
        encoder, mapper (both on device and in eval mode)
    """
    logger.info(f"Loading mapper from: {mapper_path}")
    logger.info(f"Mapper type: {mapper_type}")

    checkpoint = torch.load(mapper_path, map_location=device)

    # Load encoder based on type
    if mapper_type == "attention":
        encoder = InstructionEncoderT5(model_name="google/flan-t5-large")
        logger.info("Using Attention Pooling Encoder")
    elif mapper_type == "meanpool":
        encoder = InstructionEncoderT5MeanPooling(model_name="google/flan-t5-large")
        logger.info("Using Mean Pooling Encoder")
    else:
        raise ValueError(
            f"Invalid mapper_type: {mapper_type}. Must be 'attention' or 'meanpool'"
        )

    # Load mapper
    mapper = InstructionMapper(
        input_dim=1024, internal_dim=448, spk_emb_dim=256, xvec_dim=192, depth=6
    )

    # Load state dicts
    encoder.load_state_dict(checkpoint["encoder"])
    mapper.load_state_dict(checkpoint["mapper"])

    # Move to device and set eval mode
    encoder = encoder.to(device)
    mapper = mapper.to(device)
    encoder.eval()
    mapper.eval()

    logger.info(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    logger.info(f"Best validation cos: {checkpoint.get('best_cos', 'unknown'):.4f}")

    return encoder, mapper


def load_cached_test_data(cache_dir):
    """
    Load pre-cached test data containing ground-truth embeddings.

    Args:
        cache_dir: Directory containing cache_batch_*.pt files

    Returns:
        list of dict with keys: audio_path, instruction, speaker_emb, x_vector
    """
    cache_path = Path(cache_dir)
    if not cache_path.exists():
        raise ValueError(f"Cache directory not found: {cache_dir}")

    batch_files = sorted(cache_path.glob("cache_batch_*.pt"))
    logger.info(f"Loading cache from {len(batch_files)} batch files...")

    items = []
    for batch_file in batch_files:
        batch_items = torch.load(batch_file)
        items.extend(batch_items)

    logger.info(f"Loaded {len(items)} cached test samples")
    return items


def predict_embeddings(instruction, encoder, mapper, tokenizer, mapper_type, device="cuda"):
    """
    Predict speaker embeddings from instruction text using mapper.

    Args:
        instruction: Instruction text string
        encoder: InstructionEncoder model
        mapper: InstructionMapper model
        tokenizer: T5 tokenizer
        mapper_type: Either "attention" or "meanpool"
        device: Device for inference

    Returns:
        pred_spk_emb (torch.Tensor): [256] predicted speaker embedding
        pred_x_vector (torch.Tensor): [192] predicted x-vector
    """
    # Tokenize instruction
    tokens = tokenizer(
        instruction,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=256,
    ).to(device)

    with torch.no_grad():
        # Encode instruction
        if mapper_type == "attention":
            style_emb = encoder(
                tokens["input_ids"], tokens["attention_mask"], use_for="mapper"
            )
        else:  # meanpool
            style_emb = encoder(
                tokens["input_ids"], tokens["attention_mask"], use_for=None
            )

        # Predict embeddings via Flow Matching ODE
        pred_spk_emb, pred_x_vector = mapper.inference(style_emb)

    return pred_spk_emb.squeeze(0), pred_x_vector.squeeze(0)


def compute_cosine_similarity(pred, gt):
    """
    Compute cosine similarity between predicted and ground-truth embeddings.

    Args:
        pred (torch.Tensor): [D] predicted embedding
        gt (torch.Tensor): [D] ground-truth embedding

    Returns:
        float: Cosine similarity
    """
    return F.cosine_similarity(pred.unsqueeze(0), gt.unsqueeze(0), dim=-1).item()


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Mapper using Cached Test Data"
    )
    parser.add_argument(
        "--mapper_path",
        type=str,
        required=True,
        help="Path to trained mapper checkpoint (.pt file)",
    )
    parser.add_argument(
        "--mapper_type",
        type=str,
        required=True,
        choices=["attention", "meanpool"],
        help="Mapper type: 'attention' or 'meanpool'",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        required=True,
        help="Path to cached test data directory (contains cache_batch_*.pt files)",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="results/mapper_eval.json",
        help="Path to save evaluation results (JSON)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run evaluation on",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum number of samples to evaluate (for quick testing)",
    )
    args = parser.parse_args()

    logger.info("=" * 80)
    logger.info("Mapper Evaluation Script (Cached Mode)")
    logger.info("=" * 80)
    logger.info(f"Mapper path: {args.mapper_path}")
    logger.info(f"Mapper type: {args.mapper_type}")
    logger.info(f"Cache dir: {args.cache_dir}")
    logger.info(f"Output path: {args.output_path}")
    logger.info(f"Device: {args.device}")
    logger.info("=" * 80)

    # Create output directory
    os.makedirs(Path(args.output_path).parent, exist_ok=True)

    # Load tokenizer
    logger.info("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-large")

    # Load mapper and encoder
    logger.info("\nLoading mapper and encoder...")
    encoder, mapper = load_mapper_and_encoder(
        args.mapper_path, args.mapper_type, device=args.device
    )

    # Load cached test data
    logger.info("\nLoading cached test data...")
    test_samples = load_cached_test_data(args.cache_dir)

    if args.max_samples:
        test_samples = test_samples[: args.max_samples]
        logger.info(f"Limited to {args.max_samples} samples for testing")

    logger.info(f"Evaluating on {len(test_samples)} samples")

    # Evaluate
    logger.info("\nRunning mapper inference and computing similarities...")
    results = {
        "mapper_path": args.mapper_path,
        "mapper_type": args.mapper_type,
        "cache_dir": args.cache_dir,
        "num_samples": len(test_samples),
        "samples": [],
        "metrics": {"spk_cos": [], "xvec_cos": [], "avg_cos": []},
    }

    for sample in tqdm(test_samples, desc="Evaluating"):
        instruction = sample.get("instruction", "")
        audio_path = sample.get("audio_path", "unknown")
        basename = sample.get("basename", Path(audio_path).name)

        # Ground-truth embeddings from cache
        gt_spk_emb = sample["speaker_emb"].to(args.device)
        gt_x_vector = sample["x_vector"].to(args.device)

        # Normalize x-vector (same as training)
        gt_x_vector = F.normalize(gt_x_vector, p=2, dim=-1)

        try:
            # Predict embeddings from instruction
            pred_spk_emb, pred_x_vector = predict_embeddings(
                instruction, encoder, mapper, tokenizer, args.mapper_type, device=args.device
            )

            # Compute cosine similarities
            spk_cos = compute_cosine_similarity(pred_spk_emb, gt_spk_emb)
            xvec_cos = compute_cosine_similarity(pred_x_vector, gt_x_vector)
            avg_cos = (spk_cos + xvec_cos) / 2

            # Store results
            results["samples"].append(
                {
                    "basename": basename,
                    "audio_path": audio_path,
                    "instruction": instruction,
                    "spk_cos": spk_cos,
                    "xvec_cos": xvec_cos,
                    "avg_cos": avg_cos,
                }
            )

            results["metrics"]["spk_cos"].append(spk_cos)
            results["metrics"]["xvec_cos"].append(xvec_cos)
            results["metrics"]["avg_cos"].append(avg_cos)

        except Exception as e:
            logger.warning(f"Error processing {basename}: {e}")
            continue

    # Compute aggregate metrics
    if results["metrics"]["spk_cos"]:
        results["aggregate"] = {
            "mean_spk_cos": sum(results["metrics"]["spk_cos"])
            / len(results["metrics"]["spk_cos"]),
            "mean_xvec_cos": sum(results["metrics"]["xvec_cos"])
            / len(results["metrics"]["xvec_cos"]),
            "mean_avg_cos": sum(results["metrics"]["avg_cos"])
            / len(results["metrics"]["avg_cos"]),
            "std_spk_cos": torch.tensor(results["metrics"]["spk_cos"]).std().item(),
            "std_xvec_cos": torch.tensor(results["metrics"]["xvec_cos"]).std().item(),
            "std_avg_cos": torch.tensor(results["metrics"]["avg_cos"]).std().item(),
            "min_avg_cos": min(results["metrics"]["avg_cos"]),
            "max_avg_cos": max(results["metrics"]["avg_cos"]),
        }
    else:
        logger.error("No samples were successfully evaluated!")
        return

    # Save results
    logger.info(f"\nSaving results to {args.output_path}...")
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Print summary
    logger.info("\n" + "=" * 80)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 80)
    logger.info(f"Mapper Type: {args.mapper_type}")
    logger.info(f"Samples Evaluated: {len(results['samples'])}")
    logger.info("-" * 80)
    logger.info(
        f"Mean Speaker Embedding Cosine Similarity:  {results['aggregate']['mean_spk_cos']:.4f} ± {results['aggregate']['std_spk_cos']:.4f}"
    )
    logger.info(
        f"Mean X-Vector Cosine Similarity:           {results['aggregate']['mean_xvec_cos']:.4f} ± {results['aggregate']['std_xvec_cos']:.4f}"
    )
    logger.info(
        f"Mean Average Cosine Similarity:            {results['aggregate']['mean_avg_cos']:.4f} ± {results['aggregate']['std_avg_cos']:.4f}"
    )
    logger.info(
        f"Range: [{results['aggregate']['min_avg_cos']:.4f}, {results['aggregate']['max_avg_cos']:.4f}]"
    )
    logger.info("=" * 80)

    # Find best and worst samples
    sorted_samples = sorted(
        results["samples"], key=lambda x: x["avg_cos"], reverse=True
    )

    logger.info("\nTop 5 Best Predictions:")
    for i, sample in enumerate(sorted_samples[:5], 1):
        logger.info(
            f"{i}. {sample['basename']} (avg_cos={sample['avg_cos']:.4f}, spk={sample['spk_cos']:.4f}, xvec={sample['xvec_cos']:.4f})"
        )
        logger.info(f"   Instruction: {sample['instruction'][:100]}...")

    logger.info("\nTop 5 Worst Predictions:")
    for i, sample in enumerate(sorted_samples[-5:], 1):
        logger.info(
            f"{i}. {sample['basename']} (avg_cos={sample['avg_cos']:.4f}, spk={sample['spk_cos']:.4f}, xvec={sample['xvec_cos']:.4f})"
        )
        logger.info(f"   Instruction: {sample['instruction'][:100]}...")

    logger.info(f"\nFull results saved to: {args.output_path}")


if __name__ == "__main__":
    main()
