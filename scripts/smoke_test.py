#!/usr/bin/env python3
"""Load the checkpoint and generate one wav. Fast end-to-end check."""
import argparse
import os
import sys

import torch
import torchaudio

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

from src.chatterbox.tts import InstructionChatterBox  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--mapper_path", required=True)
    p.add_argument("--out", default="smoke.wav")
    p.add_argument("--device", default="cuda")
    p.add_argument("--text", default="Hello, this is a smoke test of instruction TTS.")
    p.add_argument(
        "--instruction",
        default="A young woman with a bright, cheerful voice, speaking in a neutral tone.",
    )
    args = p.parse_args()

    print(f"loading model on {args.device} ...")
    tts = InstructionChatterBox.from_local(
        t3_ckpt_dir=args.ckpt_dir,
        mapper_ckpt_path=args.mapper_path,
        device=args.device,
        quantize_t5=False,
    )
    torch.manual_seed(42)
    wav = tts.generate(args.text, args.instruction)
    torchaudio.save(args.out, wav.cpu(), tts.sr)
    print(f"ok: {args.out} shape={tuple(wav.shape)} sr={tts.sr}")


if __name__ == "__main__":
    main()
