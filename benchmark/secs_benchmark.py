#!/usr/bin/env python3
"""
SECS (Speaker Embedding Cosine Similarity) Benchmark Script.

Calculates the cosine similarity between speaker embeddings of:
1. Ground truth audio
2. Generated audio (from PromptTTS++ or other TTS models)

Usage:
    # Step 1: Generate audio with inference script
    python inference_promptttspp.py --txt_path data/captts_libritts-r.txt \
                                    --output_wavs_path output_wavs/promptttspp

    # Step 2: Run SECS evaluation
    python secs_benchmark.py --txt_path data/captts_libritts-r.txt \
                             --output_wavs_path output_wavs/promptttspp \
                             --results_path results/secs_promptttspp.csv
"""

import argparse
import os
import sys

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.utils import convert_txt_to_jsonl

# Global model instances (loaded once)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Calculate SECS (Speaker Embedding Cosine Similarity)"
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
        help="Path to directory containing generated wav files",
    )

    parser.add_argument(
        "--results_path",
        type=str,
        default="results/secs_results.csv",
        help="Path to save results CSV file",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Batch size for embedding extraction",
    )

    parser.add_argument(
        "--save_embeddings",
        action="store_true",
        help="Save embeddings to file for later analysis",
    )

    parser.add_argument(
        "--embeddings_path",
        type=str,
        default=None,
        help="Path to save embeddings (default: {results_path}_embeddings.pt)",
    )

    return parser.parse_args()


def load_wavlm_model():
    """Load WavLM speaker verification model."""
    model_name = "microsoft/wavlm-base-plus-sv"
    print(f"Loading WavLM model: {model_name}...")

    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
    model = WavLMForXVector.from_pretrained(model_name)
    model.to(DEVICE)
    model.eval()

    print("WavLM model loaded successfully!")
    return model, feature_extractor


def load_audio(audio_path, target_sr=16000):
    """Load and resample audio to 16kHz."""
    try:
        audio, sr = librosa.load(audio_path, sr=target_sr)
        return audio
    except Exception as e:
        print(f"Error loading {audio_path}: {e}")
        return None


def extract_embeddings_batch(audio_list, model, feature_extractor):
    """Extract normalized speaker embeddings from a batch of audio."""
    # Process inputs
    inputs = feature_extractor(
        audio_list, sampling_rate=16000, padding=True, return_tensors="pt"
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    # Extract embeddings
    with torch.no_grad():
        outputs = model(**inputs)
        embeddings = outputs.embeddings
        # Normalize embeddings
        embeddings = F.normalize(embeddings, dim=-1)

    return embeddings.cpu()


def compute_secs(emb_gt, emb_pred):
    """Compute cosine similarity between GT and predicted embeddings."""
    return F.cosine_similarity(emb_gt.unsqueeze(0), emb_pred.unsqueeze(0)).item()


def main():
    args = parse_args()

    print("=" * 80)
    print("SECS (Speaker Embedding Cosine Similarity) Benchmark")
    print("=" * 80)
    print(f"Input TXT:        {args.txt_path}")
    print(f"Generated Wavs:   {args.output_wavs_path}")
    print(f"Results Path:     {args.results_path}")
    print(f"Batch Size:       {args.batch_size}")
    print(f"Device:           {DEVICE}")
    print("=" * 80)

    # Create results directory
    os.makedirs(os.path.dirname(args.results_path), exist_ok=True)

    # Load data
    print("\n[1/4] Loading data...")
    jsonl_data = convert_txt_to_jsonl(args.txt_path, args.output_wavs_path)
    print(f"Total samples: {len(jsonl_data)}")

    # Filter to existing pairs only
    valid_pairs = []
    for item in jsonl_data:
        gt_path = item["audio_path"]
        pred_path = item["pred_path"]

        if os.path.exists(gt_path) and os.path.exists(pred_path):
            valid_pairs.append(item)

    print(f"Valid pairs (both GT and Pred exist): {len(valid_pairs)}")

    if len(valid_pairs) == 0:
        print("\n[ERROR] No valid pairs found!")
        print("Make sure you have:")
        print("  1. Run inference to generate audio in output_wavs_path")
        print("  2. GT audio files exist at paths specified in txt_path")
        sys.exit(1)

    # Load WavLM model
    print("\n[2/4] Loading WavLM model...")
    wavlm_model, feature_extractor = load_wavlm_model()

    # Extract embeddings in batches
    print("\n[3/4] Extracting embeddings...")

    results = []
    all_gt_embeddings = []
    all_pred_embeddings = []

    for i in tqdm(range(0, len(valid_pairs), args.batch_size), desc="Processing batches"):
        batch_items = valid_pairs[i : i + args.batch_size]

        # Load GT audio
        gt_audio_list = []
        pred_audio_list = []
        valid_batch_items = []

        for item in batch_items:
            gt_audio = load_audio(item["audio_path"])
            pred_audio = load_audio(item["pred_path"])

            if gt_audio is not None and pred_audio is not None:
                gt_audio_list.append(gt_audio)
                pred_audio_list.append(pred_audio)
                valid_batch_items.append(item)

        if not valid_batch_items:
            continue

        # Extract embeddings
        gt_embeddings = extract_embeddings_batch(gt_audio_list, wavlm_model, feature_extractor)
        pred_embeddings = extract_embeddings_batch(pred_audio_list, wavlm_model, feature_extractor)

        # Compute SECS for each pair
        for idx, item in enumerate(valid_batch_items):
            secs = compute_secs(gt_embeddings[idx], pred_embeddings[idx])

            results.append({
                "raw_name": item["raw_name"],
                "gt_path": item["audio_path"],
                "pred_path": item["pred_path"],
                "text": item["text"][:100] + "..." if len(item["text"]) > 100 else item["text"],
                "instruction": item["instruction"][:100] + "..." if len(item["instruction"]) > 100 else item["instruction"],
                "secs": secs,
            })

            all_gt_embeddings.append(gt_embeddings[idx])
            all_pred_embeddings.append(pred_embeddings[idx])

    # Create results DataFrame
    print("\n[4/4] Computing statistics and saving results...")
    results_df = pd.DataFrame(results)

    # Compute statistics
    secs_values = results_df["secs"].values
    mean_secs = np.mean(secs_values)
    std_secs = np.std(secs_values)
    median_secs = np.median(secs_values)
    min_secs = np.min(secs_values)
    max_secs = np.max(secs_values)

    # Save results
    results_df.to_csv(args.results_path, index=False)
    print(f"Results saved to: {args.results_path}")

    # Save embeddings if requested
    if args.save_embeddings:
        embeddings_path = args.embeddings_path or args.results_path.replace(".csv", "_embeddings.pt")
        torch.save({
            "gt_embeddings": torch.stack(all_gt_embeddings),
            "pred_embeddings": torch.stack(all_pred_embeddings),
            "metadata": results,
        }, embeddings_path)
        print(f"Embeddings saved to: {embeddings_path}")

    # Print summary
    print("\n" + "=" * 80)
    print("SECS Results Summary")
    print("=" * 80)
    print(f"Total pairs evaluated:  {len(results)}")
    print(f"Mean SECS:              {mean_secs:.4f}")
    print(f"Std SECS:               {std_secs:.4f}")
    print(f"Median SECS:            {median_secs:.4f}")
    print(f"Min SECS:               {min_secs:.4f}")
    print(f"Max SECS:               {max_secs:.4f}")
    print("=" * 80)

    # Distribution summary
    print("\nSECS Distribution:")
    bins = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0]
    for i in range(len(bins) - 1):
        count = np.sum((secs_values >= bins[i]) & (secs_values < bins[i + 1]))
        pct = count / len(secs_values) * 100
        print(f"  [{bins[i]:.1f}, {bins[i + 1]:.1f}): {count:5d} ({pct:5.1f}%)")

    # Save summary statistics
    summary_path = args.results_path.replace(".csv", "_summary.txt")
    with open(summary_path, "w") as f:
        f.write("SECS Results Summary\n")
        f.write("=" * 50 + "\n")
        f.write(f"Total pairs evaluated:  {len(results)}\n")
        f.write(f"Mean SECS:              {mean_secs:.4f}\n")
        f.write(f"Std SECS:               {std_secs:.4f}\n")
        f.write(f"Median SECS:            {median_secs:.4f}\n")
        f.write(f"Min SECS:               {min_secs:.4f}\n")
        f.write(f"Max SECS:               {max_secs:.4f}\n")
        f.write("=" * 50 + "\n")
        f.write("\nSECS Distribution:\n")
        for i in range(len(bins) - 1):
            count = np.sum((secs_values >= bins[i]) & (secs_values < bins[i + 1]))
            pct = count / len(secs_values) * 100
            f.write(f"  [{bins[i]:.1f}, {bins[i + 1]:.1f}): {count:5d} ({pct:5.1f}%)\n")
    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    main()
