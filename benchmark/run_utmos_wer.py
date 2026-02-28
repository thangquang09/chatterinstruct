#!/usr/bin/env python3
"""
UTMOS + WER Evaluation Script
- UTMOS: Runs in parallel using directory-level prediction
- WER/CER: Runs sequentially using Whisper

Usage:
    python run_utmos_wer.py \
        --txt_path data/final_data_test.txt \
        --output_wavs_path output_wavs/run1 \
        --result_path results/utmos_wer.csv
"""

import argparse
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torchaudio
import torchaudio.transforms as T
import utmosv2
import whisper
from jiwer import cer as calculate_cer
from jiwer import wer as calculate_wer
import concurrent.futures
from tqdm import tqdm
from whisper.normalizers import EnglishTextNormalizer

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.utils import convert_txt_to_jsonl


def parse_args():
    parser = argparse.ArgumentParser(description="UTMOS + WER Evaluation")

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
        "--skip_utmos",
        action="store_true",
        help="Skip UTMOS evaluation",
    )

    parser.add_argument(
        "--skip_wer",
        action="store_true",
        help="Skip WER/CER evaluation",
    )

    args = parser.parse_args()
    return args


# === WER ===
def calculate_wer_metrics(waveform_np, gt_text, whisper_model, normalizer, device):
    """Calculate WER/CER from numpy waveform."""
    result = whisper_model.transcribe(
        waveform_np, fp16=(device.type == "cuda"), language="en"
    )
    pred_text = normalizer(result["text"].strip())
    gt_text_normalized = normalizer(gt_text)

    wer_score = round(calculate_wer(gt_text_normalized, pred_text), 4)
    cer_score = round(calculate_cer(gt_text_normalized, pred_text), 4)

    return {
        "pred_asr_text": pred_text,
        "pred_wer": wer_score,
        "pred_cer": cer_score,
    }


# === UTMOSv2 ===
def run_utmos_dir(input_dir):
    """Run UTMOS prediction on a directory in parallel."""
    print(f"\n[Parallel Task] Starting UTMOS evaluation on {input_dir}...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model = utmosv2.create_model(pretrained=True, device=device)
        # predict returns list of dicts: [{'file_path': ..., 'predicted_mos': ...}]
        mos_predictions = model.predict(input_dir=input_dir)
        print(
            f"\n[Parallel Task] UTMOS evaluation completed for {len(mos_predictions)} files."
        )
        return mos_predictions
    except Exception as e:
        print(f"\n[Parallel Task] UTMOS evaluation failed: {e}")
        import traceback

        traceback.print_exc()
        return []


def main():
    args = parse_args()

    print("=" * 80)
    print("UTMOS + WER Evaluation")
    print("=" * 80)
    print(f"TXT Path:         {args.txt_path}")
    print(f"Output Wavs:      {args.output_wavs_path}")
    print(f"Result Path:      {args.result_path}")
    print(f"Skip UTMOS:       {args.skip_utmos}")
    print(f"Skip WER:         {args.skip_wer}")
    print("=" * 80)

    # Load data
    print("\n[1/4] Loading and converting data...")
    jsonl_data = convert_txt_to_jsonl(args.txt_path, args.output_wavs_path)
    print(f"Total samples: {len(jsonl_data)}")

    # Start UTMOS in a separate thread if not skipped
    utmos_future = None
    executor = None
    if not args.skip_utmos:
        print("\n[2/4] Starting UTMOS evaluation in parallel thread...")
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        utmos_future = executor.submit(run_utmos_dir, args.output_wavs_path)
    else:
        print("\n[2/4] Skipping UTMOS evaluation")

    # WER/CER evaluation
    if not args.skip_wer:
        print("\n[3/4] Starting WER/CER evaluation...")
        DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load Whisper Model
        print("Loading Whisper Model (large-v3-turbo)...")
        whisper_model = whisper.load_model("large-v3-turbo", device=DEVICE)
        normalizer = EnglishTextNormalizer()

        resampler_cache = {}
        processed_count = 0

        with torch.inference_mode():
            for item in tqdm(jsonl_data, desc="Processing WER/CER"):
                text = item["text"]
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

                    # 3. WER/CER
                    wer_results = calculate_wer_metrics(
                        wav_16k_np, text, whisper_model, normalizer, DEVICE
                    )

                    res_dict = {
                        # Audio Info
                        **item,
                        # WER
                        **wer_results,
                    }

                    res_df = pd.DataFrame([res_dict])
                    res_df.to_csv(
                        args.result_path,
                        mode="a",
                        index=False,
                        sep="|",
                        header=not os.path.exists(args.result_path),
                    )
                    processed_count += 1

                except Exception as e:
                    print(f"\nError processing {raw_name}: {e}")
                    import traceback

                    traceback.print_exc()

        print(f"WER/CER evaluation completed for {processed_count} files")
    else:
        print("\n[3/4] Skipping WER/CER evaluation")
        processed_count = 0

    # Wait for UTMOS to finish and merge results
    if not args.skip_utmos and utmos_future is not None:
        print("\n[4/4] Waiting for UTMOS parallel task to finish...")
        utmos_results_list = utmos_future.result()
        executor.shutdown()

        if utmos_results_list:
            print("Merging UTMOS results into CSV...")
            try:
                # Load the existing CSV or create new one
                if os.path.exists(args.result_path):
                    df = pd.read_csv(args.result_path, sep="|")
                else:
                    # Create from jsonl_data
                    df = pd.DataFrame(jsonl_data)

                # Create a lookup dictionary for UTMOS scores
                utmos_lookup = {}
                for u_res in utmos_results_list:
                    # Ensure path is string and absolute for robust matching
                    p = str(Path(u_res["file_path"]).resolve())
                    utmos_lookup[p] = u_res["predicted_mos"]

                # Also try matching by basename if full path fails (optional robustness)
                utmos_lookup_basename = {
                    os.path.basename(p): s for p, s in utmos_lookup.items()
                }

                def get_mos(row):
                    p_abs = str(Path(row["pred_path"]).resolve())
                    if p_abs in utmos_lookup:
                        return utmos_lookup[p_abs]
                    # Fallback to basename
                    p_base = os.path.basename(row["pred_path"])
                    if p_base in utmos_lookup_basename:
                        return utmos_lookup_basename[p_base]
                    return None

                df["pred_utmos"] = df.apply(get_mos, axis=1)

                # Round for cleanliness
                df["pred_utmos"] = df["pred_utmos"].astype(float).round(4)

                # Save back
                df.to_csv(args.result_path, index=False, sep="|")
                print(f"Results updated with UTMOS scores. Saved to {args.result_path}")

            except Exception as e:
                print(f"Failed to merge UTMOS results: {e}")
                import traceback

                traceback.print_exc()
        else:
            print("No UTMOS results to merge")
    else:
        print("\n[4/4] Skipping UTMOS merge")

    print("\n" + "=" * 80)
    print("✓ Evaluation completed!")
    print(f"  Results saved to: {args.result_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
