#!/usr/bin/env python3
"""
WER/CER Evaluation for InstructTTSEval EN

Transcribes generated audio with Whisper and computes WER/CER against
ground-truth text from the JSONL. Supports multiple TTS models and
instruction types (APS, DSD, RP).

Audio directory must follow the structure:
    <audio_dir>/{aps,dsd,rp}/<id>.wav

Usage:
    # Single model
    python benchmark/run_wer_instructtseval.py \
        --jsonl_path benchmark/instructttseval_en.jsonl \
        --audio_dir benchmark/output_wavs/instructtseval_en \
        --model_name chatterbox \
        --batch_size 32 \
        --result_path benchmark/results/wer_instructtseval_chatterbox.csv

    # All 3 models in one run
    python benchmark/run_wer_instructtseval.py \
        --jsonl_path benchmark/instructttseval_en.jsonl \
        --models chatterbox:benchmark/output_wavs/instructtseval_en \
                 VoxInstruct/benchmark/output_wavs/instructtseval_en \
                 parler-tts/benchmark/output_wavs/instructtseval_en \
        --batch_size 32 \
        --result_path benchmark/results/wer_instructtseval_all.csv
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torchaudio
import torchaudio.transforms as T
import whisper
from jiwer import cer as calculate_cer
from jiwer import wer as calculate_wer
from tqdm import tqdm
from whisper.normalizers import EnglishTextNormalizer


INSTRUCTION_TYPES = ["aps", "dsd", "rp"]
TARGET_SR = 16000


def parse_args():
    parser = argparse.ArgumentParser(
        description="WER/CER Evaluation for InstructTTSEval EN"
    )
    parser.add_argument(
        "--jsonl_path",
        type=str,
        required=True,
        help="Path to instructttseval_en.jsonl",
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--audio_dir",
        type=str,
        help="Base audio directory (use with --model_name for single model)",
    )
    group.add_argument(
        "--models",
        type=str,
        nargs="+",
        help="Model specs: name:audio_dir  or  audio_dir (name derived from path)",
    )

    parser.add_argument(
        "--model_name",
        type=str,
        default="model",
        help="Model name label (only used with --audio_dir)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Write results to disk every batch_size files",
    )
    parser.add_argument(
        "--result_path",
        type=str,
        required=True,
        help="Path to save result CSV",
    )
    parser.add_argument(
        "--instruction_types",
        type=str,
        nargs="+",
        default=INSTRUCTION_TYPES,
        choices=INSTRUCTION_TYPES,
        help="Instruction types to evaluate (default: aps dsd rp)",
    )
    parser.add_argument(
        "--whisper_model",
        type=str,
        default="large-v3-turbo",
        help="Whisper model size (default: large-v3-turbo)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device (default: auto-detect cuda/cpu)",
    )

    args = parser.parse_args()

    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    return args


def load_jsonl(jsonl_path):
    data = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def resolve_model_specs(args):
    """Return list of (model_name, audio_dir) tuples.

    Accepts two formats:
      - name:audio_dir   (explicit)
      - audio_dir         (name = first path component)
    """
    if args.models:
        specs = []
        for spec in args.models:
            if ":" in spec:
                name, audio_dir = spec.split(":", 1)
            else:
                name = spec.split("/")[0]
                audio_dir = spec
            specs.append((name, audio_dir))
        return specs
    return [(args.model_name, args.audio_dir)]


def load_audio(wav_path):
    waveform, sr = torchaudio.load(wav_path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != TARGET_SR:
        resampler = T.Resample(sr, TARGET_SR)
        waveform = resampler(waveform)
    return waveform.squeeze(0).numpy()


def build_file_list(jsonl_data, model_name, audio_dir, instruction_types):
    entries = []
    missing = 0
    for item in jsonl_data:
        sample_id = item["id"]
        for inst_type in instruction_types:
            wav_path = os.path.join(audio_dir, inst_type, f"{sample_id}.wav")
            if os.path.exists(wav_path):
                entries.append(
                    {
                        "id": sample_id,
                        "text": item["text"],
                        "instruction_type": inst_type.upper(),
                        "model": model_name,
                        "wav_path": wav_path,
                    }
                )
            else:
                missing += 1
    return entries, missing


def evaluate_wer(file_entries, whisper_model, normalizer, device, batch_size, result_path):
    """Run Whisper transcription and compute WER/CER, saving incrementally."""
    results = []
    header_written = os.path.exists(result_path)

    for idx, entry in enumerate(tqdm(file_entries, desc="WER/CER")):
        try:
            wav_np = load_audio(entry["wav_path"])

            result = whisper_model.transcribe(
                wav_np, fp16=(device.type == "cuda"), language="en"
            )
            pred_text = normalizer(result["text"].strip())
            gt_text = normalizer(entry["text"])

            wer_score = round(calculate_wer(gt_text, pred_text), 4)
            cer_score = round(calculate_cer(gt_text, pred_text), 4)

            results.append(
                {
                    "id": entry["id"],
                    "text": entry["text"],
                    "instruction_type": entry["instruction_type"],
                    "model": entry["model"],
                    "wav_path": entry["wav_path"],
                    "pred_text": pred_text,
                    "wer": wer_score,
                    "cer": cer_score,
                }
            )

            if len(results) >= batch_size:
                df_batch = pd.DataFrame(results)
                df_batch.to_csv(
                    result_path,
                    mode="a",
                    index=False,
                    header=not header_written,
                )
                header_written = True
                results = []

        except Exception as e:
            tqdm.write(f"  [WARN] Failed on {entry['wav_path']}: {e}")

    if results:
        df_batch = pd.DataFrame(results)
        df_batch.to_csv(
            result_path,
            mode="a",
            index=False,
            header=not header_written,
        )

    return header_written


def print_summary(df):
    models = df["model"].unique()
    inst_types = df["instruction_type"].unique()

    for model_name in sorted(models):
        model_df = df[df["model"] == model_name]
        print(f"\n  [{model_name}]")
        for inst in sorted(inst_types):
            subset = model_df[model_df["instruction_type"] == inst]
            if len(subset) > 0:
                print(
                    f"    {inst:>3s}: WER={subset['wer'].mean():.4f}  "
                    f"CER={subset['cer'].mean():.4f}  n={len(subset)}"
                )
        print(
            f"    ALL: WER={model_df['wer'].mean():.4f}  "
            f"CER={model_df['cer'].mean():.4f}  n={len(model_df)}"
        )


def main():
    args = parse_args()
    model_specs = resolve_model_specs(args)
    device = torch.device(args.device)

    print("=" * 80)
    print("WER/CER Evaluation — InstructTTSEval EN")
    print("=" * 80)
    print(f"  JSONL:          {args.jsonl_path}")
    print(f"  Models:         {[name for name, _ in model_specs]}")
    print(f"  Whisper:        {args.whisper_model}")
    print(f"  Batch Size:     {args.batch_size}")
    print(f"  Inst. Types:    {args.instruction_types}")
    print(f"  Device:         {args.device}")
    print(f"  Result Path:    {args.result_path}")
    print("=" * 80)

    # --- Load JSONL ---
    print("\n[1/3] Loading JSONL data...")
    jsonl_data = load_jsonl(args.jsonl_path)
    print(f"  Total samples in JSONL: {len(jsonl_data)}")

    # --- Load Whisper ---
    print(f"\n[2/3] Loading Whisper model ({args.whisper_model})...")
    whisper_model = whisper.load_model(args.whisper_model, device=device)
    normalizer = EnglishTextNormalizer()
    print("  Whisper model loaded.")

    # --- Evaluate each model ---
    print("\n[3/3] Running evaluation...")

    os.makedirs(os.path.dirname(os.path.abspath(args.result_path)), exist_ok=True)
    if os.path.exists(args.result_path):
        os.remove(args.result_path)

    for model_name, audio_dir in model_specs:
        print(f"\n{'─' * 60}")
        print(f"  Model: {model_name}")
        print(f"  Audio: {audio_dir}")

        file_entries, missing = build_file_list(
            jsonl_data, model_name, audio_dir, args.instruction_types
        )
        print(f"  Files found: {len(file_entries)}, missing: {missing}")

        if not file_entries:
            print("  [SKIP] No audio files found.")
            continue

        with torch.inference_mode():
            evaluate_wer(
                file_entries, whisper_model, normalizer, device,
                args.batch_size, args.result_path,
            )

    # --- Summary ---
    if os.path.exists(args.result_path):
        df = pd.read_csv(args.result_path)
        print("\n" + "=" * 80)
        print("Results Summary")
        print("=" * 80)
        print_summary(df)
        print(f"\nSaved to: {args.result_path}")
        print("=" * 80)
    else:
        print("\nNo results to save.")


if __name__ == "__main__":
    main()
