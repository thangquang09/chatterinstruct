#!/usr/bin/env python3
"""Inter-caption SECS: diversity control for the CP-SECS claim.

Computes the mean pairwise WavLM-Base-Plus speaker-embedding cosine similarity
between outputs generated from *different* captions. A mapper that collapses to
one voice gives ~1.0; a diverse mapper gives a lower value.

Usage:
    python scripts/inter_caption_secs.py \
        --wav_dir benchmark/ablation_output/full/aps \
        --out_csv benchmark/ablation_output/inter_caption_secs.csv

Reference: a constant-voice mapper scores 1.0 by construction. Report the
observed value next to intra-caption consistency (0.894) and CP-SECS (0.852).
"""
import argparse
import csv
import os

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector

MODEL_NAME = "microsoft/wavlm-base-plus-sv"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--wav_dir", required=True)
    p.add_argument("--out_csv", default="inter_caption_secs.csv")
    # WavLM pads each batch to its longest clip; 4 keeps a 48 GB GPU comfortable.
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--device", default=None)
    p.add_argument("--max_files", type=int, default=0)
    return p.parse_args()


def embed(paths, model, extractor, device, batch_size):
    embs = []
    for i in range(0, len(paths), batch_size):
        batch = paths[i : i + batch_size]
        wavs, keep = [], []
        for path in batch:
            try:
                audio, _ = librosa.load(path, sr=16000)
                wavs.append(audio)
                keep.append(path)
            except Exception as exc:  # noqa: BLE001
                print(f"[skip] {path}: {exc}")
        if not wavs:
            continue
        inputs = extractor(wavs, sampling_rate=16000, padding=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**inputs).embeddings
            out = F.normalize(out, dim=-1).cpu().numpy()
        embs.extend(zip(keep, out))
    return embs


def main() -> None:
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    paths = sorted(
        os.path.join(args.wav_dir, f)
        for f in os.listdir(args.wav_dir)
        if f.lower().endswith(".wav")
    )
    if args.max_files:
        paths = paths[: args.max_files]
    if len(paths) < 2:
        raise SystemExit(f"need >=2 wav files in {args.wav_dir}, found {len(paths)}")

    print(f"loading {MODEL_NAME} on {device}")
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)
    model = WavLMForXVector.from_pretrained(MODEL_NAME).to(device).eval()

    items = embed(paths, model, extractor, device, args.batch_size)
    names = [n for n, _ in items]
    emb = np.stack([e for _, e in items])
    sim = emb @ emb.T
    n = len(names)
    off_diag = (sim.sum() - np.trace(sim)) / (n * (n - 1))
    per_item = (sim.sum(axis=1) - 1.0) / (n - 1)

    print(f"\nfiles: {n}")
    print(f"inter-caption SECS (mean pairwise, different captions): {off_diag:.4f}")
    print(f"per-item mean: {per_item.mean():.4f} +/- {per_item.std():.4f}")
    print(f"percentiles: p10={np.percentile(per_item,10):.4f} "
          f"p50={np.percentile(per_item,50):.4f} "
          f"p90={np.percentile(per_item,90):.4f}")
    print("constant-voice reference: 1.0000 (by construction)")

    with open(args.out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "mean_sim_to_other_captions"])
        for name, value in zip(names, per_item):
            writer.writerow([os.path.basename(name), f"{value:.6f}"])
    print(f"wrote {args.out_csv}")


if __name__ == "__main__":
    main()
