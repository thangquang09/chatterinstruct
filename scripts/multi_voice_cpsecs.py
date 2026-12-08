#!/usr/bin/env python3
"""Multi-voice, multi-style CP-SECS.

Generates the same text for each (voice, style) pair, with a fixed initial
noise (torch.manual_seed before every generate), then measures:
  - per-voice CP-SECS: pairwise SECS across styles for the same voice
  - cross-voice SECS: pairwise SECS across voices (sanity check that the
    voice description actually changes identity)

Usage (from the repo root):
    python ../../scripts/multi_voice_cpsecs.py \
        --ckpt_dir ../../checkpoints/instruct-chatterbox \
        --mapper_path ../../checkpoints/instruct-chatterbox/mapper_weights.pt \
        --out_dir benchmark/multi_voice \
        --config ../../scripts/multi_voice_config.json

The exact instruction strings matter. Fill the JSON config with the prompts
used in Sec. 4.5 before reporting numbers.
"""
import argparse
import json
import os
import sys

import librosa
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector

# Works both inside this repo (scripts/../src/chatterbox) and in the
# standalone handoff layout (<root>/scripts + <root>/code/chatterinstruct).
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_CANDIDATES = [
    os.path.abspath(os.path.join(_HERE, "..")),
    os.path.abspath(os.path.join(_HERE, "..", "code", "chatterinstruct")),
]
REPO = os.environ.get("CHATTERINSTRUCT_REPO") or next(
    p for p in _REPO_CANDIDATES
    if os.path.isdir(os.path.join(p, "src", "chatterbox"))
)
sys.path.insert(0, REPO)

MODEL_NAME = "microsoft/wavlm-base-plus-sv"

DEFAULT_CONFIG = {
    "voices": [
        "A young woman with a bright, cheerful voice",
        "An older man with a deep, raspy voice",
        "A teenage girl with a soft, breathy voice",
    ],
    "styles": [
        "Speaks in a neutral tone.",
        "Speaks in a melancholic tone.",
        "Speaks aggressively.",
        "Speaks cheerfully.",
        "Speaks in a whisper.",
    ],
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--mapper_path", required=True)
    p.add_argument("--out_dir", default="benchmark/multi_voice")
    p.add_argument("--config", default=None, help="JSON with voices/styles")
    p.add_argument("--template", default="{voice}. {style}")
    p.add_argument("--text", default="The quick brown fox jumps over the lazy dog.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cfg_weight", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=0.8)
    return p.parse_args()


def load_config(path):
    if not path:
        return DEFAULT_CONFIG
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    if "voices" not in cfg or "styles" not in cfg:
        raise SystemExit("config must contain 'voices' and 'styles'")
    return cfg


def embed(paths, extractor, model, device):
    embs = []
    for path in paths:
        audio, _ = librosa.load(path, sr=16000)
        inputs = extractor([audio], sampling_rate=16000, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**inputs).embeddings
            out = F.normalize(out, dim=-1).cpu().numpy()[0]
        embs.append(out)
    return np.stack(embs)


def pairwise_mean(emb):
    sim = emb @ emb.T
    n = len(emb)
    return (sim.sum() - np.trace(sim)) / (n * (n - 1))


def main():
    args = parse_args()
    cfg = load_config(args.config)
    voices, styles = cfg["voices"], cfg["styles"]
    os.makedirs(args.out_dir, exist_ok=True)

    from src.chatterbox.tts import InstructionChatterBox

    print(f"loading model on {args.device} ...")
    tts = InstructionChatterBox.from_local(
        t3_ckpt_dir=args.ckpt_dir,
        mapper_ckpt_path=args.mapper_path,
        device=args.device,
        quantize_t5=False,
    )

    paths = []
    for vi, voice in enumerate(voices):
        for si, style in enumerate(styles):
            instruction = args.template.format(voice=voice, style=style)
            path = os.path.join(args.out_dir, f"v{vi}_s{si}.wav")
            if not os.path.exists(path):
                # Fix the initial noise for every generation.
                torch.manual_seed(args.seed)
                wav = tts.generate(
                    args.text,
                    instruction,
                    cfg_weight=args.cfg_weight,
                    temperature=args.temperature,
                )
                torchaudio.save(path, wav.cpu(), tts.sr)
            paths.append(path)
        print(f"  voice {vi}: {voice}")

    print(f"loading {MODEL_NAME} ...")
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)
    wavlm = WavLMForXVector.from_pretrained(MODEL_NAME).to(args.device).eval()
    emb = embed(paths, extractor, wavlm, args.device)
    emb = emb.reshape(len(voices), len(styles), -1)

    per_voice = [pairwise_mean(emb[vi]) for vi in range(len(voices))]
    # Cross-voice: mean pairwise SECS between different voices (all styles).
    flat = emb.reshape(-1, emb.shape[-1])
    voice_ids = np.repeat(np.arange(len(voices)), len(styles))
    cross = [flat[i] @ flat[j] for i in range(len(flat)) for j in range(i + 1, len(flat))
             if voice_ids[i] != voice_ids[j]]
    cross_voice = float(np.mean(cross)) if cross else float("nan")

    print("\nper-voice CP-SECS (across styles):")
    for vi, value in enumerate(per_voice):
        print(f"  voice {vi}: {value:.4f}")
    print(f"mean CP-SECS: {np.mean(per_voice):.4f} +/- {np.std(per_voice):.4f}")
    print(f"cross-voice SECS (lower is better): {cross_voice:.4f}")

    with open(os.path.join(args.out_dir, "cpsecs.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "voices": voices,
                "styles": styles,
                "template": args.template,
                "text": args.text,
                "seed": args.seed,
                "per_voice_cpsecs": per_voice,
                "mean_cpsecs": float(np.mean(per_voice)),
                "std_cpsecs": float(np.std(per_voice)),
                "cross_voice_secs": cross_voice,
            },
            fh,
            indent=2,
        )
    print(f"wrote {os.path.join(args.out_dir, 'cpsecs.json')}")


if __name__ == "__main__":
    main()
