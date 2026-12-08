#!/usr/bin/env python3
"""
Intra-speaker SECS (Speaker Embedding Cosine Similarity) for instruction TTS.

Mục tiêu:
    Đo độ ổn định giọng (speaker identity) khi cùng một câu trong manifest
    được sinh ra dưới các chế độ khác nhau (APS / DSD / RP).

Định nghĩa (cho từng dòng trong manifest):
    - Lấy 3 file:
        APS: audio sinh ra từ lệnh APS
        DSD: audio sinh ra từ lệnh DSD
        RP : audio sinh ra từ lệnh RP
    - Tính cosine similarity giữa embedding speaker của 3 cặp:
        APS ↔ DSD
        APS ↔ RP
        DSD ↔ RP
    - Điểm intra-speaker cho dòng đó là trung bình 3 giá trị trên.

Kết quả:
    - CSV chi tiết per-utterance
    - Summary thống kê (mean / std / median / min / max + phân bố)

Ví dụ chạy (với file JSONL đã có mapping APS/DSD/RP như `benchmark/instructttseval_en.jsonl`):
    python benchmark/secs_intra_speaker.py \
        --jsonl_path benchmark/instructttseval_en.jsonl \
        --results_path results/secs_intra_instructtseval_en.csv
"""

import argparse
import os
import sys
from typing import Dict, List, Tuple
import json
import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute intra-speaker SECS (APS/DSD/RP cross-consistency)."
    )

    parser.add_argument(
        "--jsonl_path",
        type=str,
        required=True,
        help=(
            "Path to JSONL file chứa mapping cho từng id: "
            '{"id", "text", "APS": {"instruction", "gen_path"}, '
            '"DSD": {...}, "RP": {...}}'
        ),
    )

    parser.add_argument(
        "--results_path",
        type=str,
        default="results/secs_intra_speaker.csv",
        help="Path to save detailed per-utterance CSV.",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help=(
            "Số dòng (triples APS/DSD/RP) xử lý mỗi batch. Mỗi dòng là 3 wav "
            "được pad tới độ dài lớn nhất, nên batch 64 OOM trên GPU 48 GB."
        ),
    )

    return parser.parse_args()


def load_wavlm_model() -> Tuple[WavLMForXVector, Wav2Vec2FeatureExtractor]:
    """Load WavLM speaker verification model (shared với secs_benchmark)."""
    model_name = "microsoft/wavlm-base-plus-sv"
    print(f"Loading WavLM model: {model_name}...")

    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
    model = WavLMForXVector.from_pretrained(model_name)
    model.to(DEVICE)
    model.eval()

    print("WavLM model loaded successfully!")
    return model, feature_extractor


def load_audio(audio_path: str, target_sr: int = 16000):
    """Load and resample audio to target_sr."""
    try:
        audio, _ = librosa.load(audio_path, sr=target_sr)
        return audio
    except Exception as e:
        print(f"[WARN] Error loading {audio_path}: {e}")
        return None


def extract_embeddings_batch(
    audio_list: List[np.ndarray],
    model: WavLMForXVector,
    feature_extractor: Wav2Vec2FeatureExtractor,
) -> torch.Tensor:
    """Extract normalized speaker embeddings from a batch of audio."""
    inputs = feature_extractor(
        audio_list, sampling_rate=16000, padding=True, return_tensors="pt"
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        embeddings = outputs.embeddings
        embeddings = F.normalize(embeddings, dim=-1)

    return embeddings.cpu()


def cosine_sim(e1: torch.Tensor, e2: torch.Tensor) -> float:
    """Cosine similarity between two 1D embeddings."""
    return F.cosine_similarity(e1.unsqueeze(0), e2.unsqueeze(0)).item()


def build_triples_from_jsonl(jsonl_path: str) -> List[Dict]:
    """
    Đọc file JSONL (instructtseval_en.jsonl) và trả về list các triple:
        (id, text, instruction_aps, path_aps, path_dsd, path_rp)
    """
    triples: List[Dict] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)

            utt_id = data["id"]
            text = data["text"]

            aps = data["APS"]
            dsd = data["DSD"]
            rp = data["RP"]

            def fix_path(p):
                if not os.path.exists(p):
                    return p.replace("data1", "mnt", 1)
                return p

            triples.append(
                {
                    "raw_name": utt_id,
                    "text": text,
                    "instruction": aps.get("instruction", ""),
                    "paths": {
                        "APS": fix_path(aps["gen_path"]),
                        "DSD": fix_path(dsd["gen_path"]),
                        "RP": fix_path(rp["gen_path"]),
                    },
                }
            )

    return triples


def main():
    args = parse_args()

    print("=" * 80)
    print("Intra-speaker SECS (APS / DSD / RP cross-consistency)")
    print("=" * 80)
    print(f"Input JSONL:      {args.jsonl_path}")
    print(f"Results Path:     {args.results_path}")
    print(f"Batch Size(lines):{args.batch_size}")
    print(f"Device:           {DEVICE}")
    print("=" * 80)

    os.makedirs(os.path.dirname(args.results_path), exist_ok=True)

    print("\n[1/4] Building APS/DSD/RP triples from JSONL manifest...")
    triples = build_triples_from_jsonl(args.jsonl_path)
    print(f"Total manifest lines: {len(triples)}")

    # Filter to triples where all 3 wavs exist
    existing_triples = []
    for t in triples:
        paths = t["paths"]
        if all(os.path.exists(p) for p in paths.values()):
            existing_triples.append(t)
        else:
            missing = [k for k, p in paths.items() if not os.path.exists(p)]
            print(
                f"[WARN] Missing files for raw_name={t['raw_name']}: "
                + ", ".join(missing)
            )

    print(f"Triples with all 3 files present: {len(existing_triples)}")
    if not existing_triples:
        print("[ERROR] No valid triples with all APS/DSD/RP files found. Abort.")
        return

    print("\n[2/4] Loading WavLM model...")
    wavlm_model, feature_extractor = load_wavlm_model()

    print("\n[3/4] Extracting embeddings and computing intra-speaker SECS...")

    # raw_name -> { 'text', 'instruction', 'embs': {'APS': emb, 'DSD': emb, 'RP': emb} }
    grouped_embeddings: Dict[str, Dict] = {}

    for i in tqdm(
        range(0, len(existing_triples), args.batch_size),
        desc="Processing batches (by lines)",
    ):
        batch_triples = existing_triples[i : i + args.batch_size]

        audio_list: List[np.ndarray] = []
        meta_list: List[Dict] = []

        for t in batch_triples:
            raw_name = t["raw_name"]
            text = t["text"]
            instruction = t["instruction"]
            paths = t["paths"]

            # load 3 audios; nếu 1 cái lỗi thì bỏ cả triple đó
            aps_audio = load_audio(paths["APS"])
            dsd_audio = load_audio(paths["DSD"])
            rp_audio = load_audio(paths["RP"])

            if aps_audio is None or dsd_audio is None or rp_audio is None:
                print(
                    f"[WARN] Skipping raw_name={raw_name} due to load error in one of APS/DSD/RP."
                )
                continue

            for cond, audio in zip(
                ["APS", "DSD", "RP"],
                [aps_audio, dsd_audio, rp_audio],
            ):
                audio_list.append(audio)
                meta_list.append(
                    {
                        "raw_name": raw_name,
                        "text": text,
                        "instruction": instruction,
                        "cond": cond,
                    }
                )

        if not audio_list:
            continue

        embeddings = extract_embeddings_batch(audio_list, wavlm_model, feature_extractor)

        # Group vào dict theo raw_name + cond
        for emb, meta in zip(embeddings, meta_list):
            rn = meta["raw_name"]
            cond = meta["cond"]
            entry = grouped_embeddings.setdefault(
                rn,
                {
                    "text": meta["text"],
                    "instruction": meta["instruction"],
                    "embs": {},
                },
            )
            entry["embs"][cond] = emb

    print("\n[4/4] Computing SECS for each triple and saving results...")

    records = []
    for raw_name, info in grouped_embeddings.items():
        embs = info["embs"]
        if not all(k in embs for k in ["APS", "DSD", "RP"]):
            # thiếu 1 trong 3; có thể do lỗi load ở batch trên
            continue

        e_aps = embs["APS"]
        e_dsd = embs["DSD"]
        e_rp = embs["RP"]

        secs_aps_dsd = cosine_sim(e_aps, e_dsd)
        secs_aps_rp = cosine_sim(e_aps, e_rp)
        secs_dsd_rp = cosine_sim(e_dsd, e_rp)

        secs_mean = (secs_aps_dsd + secs_aps_rp + secs_dsd_rp) / 3.0

        records.append(
            {
                "raw_name": raw_name,
                "text": info["text"],
                "instruction": info["instruction"],
                "secs_APS_DSD": secs_aps_dsd,
                "secs_APS_RP": secs_aps_rp,
                "secs_DSD_RP": secs_dsd_rp,
                "secs_intra_mean": secs_mean,
            }
        )

    if not records:
        print("[ERROR] No valid records with all 3 embeddings. Abort.")
        return

    df = pd.DataFrame(records)
    df.to_csv(args.results_path, index=False)
    print(f"Detailed results saved to: {args.results_path}")

    # Summary statistics
    secs_values = df["secs_intra_mean"].values
    mean_secs = float(np.mean(secs_values))
    std_secs = float(np.std(secs_values))
    median_secs = float(np.median(secs_values))
    min_secs = float(np.min(secs_values))
    max_secs = float(np.max(secs_values))

    print("\n" + "=" * 80)
    print("Intra-speaker SECS Summary")
    print("=" * 80)
    print(f"Total triples evaluated: {len(df)}")
    print(f"Mean SECS:              {mean_secs:.4f}")
    print(f"Std SECS:               {std_secs:.4f}")
    print(f"Median SECS:            {median_secs:.4f}")
    print(f"Min SECS:               {min_secs:.4f}")
    print(f"Max SECS:               {max_secs:.4f}")
    print("=" * 80)

    # Distribution
    print("\nSECS Distribution (secs_intra_mean):")
    bins = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0]
    for i in range(len(bins) - 1):
        count = int(np.sum((secs_values >= bins[i]) & (secs_values < bins[i + 1])))
        pct = count / len(secs_values) * 100
        print(f"  [{bins[i]:.1f}, {bins[i + 1]:.1f}): {count:5d} ({pct:5.1f}%)")

    # Save summary to txt
    summary_path = args.results_path.replace(".csv", "_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Intra-speaker SECS Summary\n")
        f.write("=" * 50 + "\n")
        f.write(f"Total triples evaluated:  {len(df)}\n")
        f.write(f"Mean SECS:                {mean_secs:.4f}\n")
        f.write(f"Std SECS:                 {std_secs:.4f}\n")
        f.write(f"Median SECS:              {median_secs:.4f}\n")
        f.write(f"Min SECS:                 {min_secs:.4f}\n")
        f.write(f"Max SECS:                 {max_secs:.4f}\n")
        f.write("=" * 50 + "\n")
        f.write("\nSECS Distribution (secs_intra_mean):\n")
        for i in range(len(bins) - 1):
            count = int(
                np.sum((secs_values >= bins[i]) & (secs_values < bins[i + 1]))
            )
            pct = count / len(secs_values) * 100
            f.write(
                f"  [{bins[i]:.1f}, {bins[i + 1]:.1f}): {count:5d} ({pct:5.1f}%)\n"
            )
    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    main()

