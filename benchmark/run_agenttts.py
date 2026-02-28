import os
import sys
import random
from pathlib import Path

import numpy as np
import torch
import torchaudio.transforms as T
import pandas as pd
from tqdm import tqdm
import whisper
from whisper.normalizers import EnglishTextNormalizer
from jiwer import wer as calculate_wer
from jiwer import cer as calculate_cer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import utmosv2
from chatterbox.tts import InstructionChatterBox

BASE_DIR = Path(__file__).parent.absolute()

# =================== SEED FOR REPRODUCIBILITY ===================
SEED = 42


def set_seed(seed):
    """Set seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =================== GLOBAL MODELS ===================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
whisper_model = whisper.load_model("large-v3-turbo", device=DEVICE)
normalizer = EnglishTextNormalizer()
utmos_model = utmosv2.create_model(pretrained=True, device=str(DEVICE))


def load_test_cases_from_txt(txt_path):
    test_cases = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("|")
            if len(parts) != 4:
                print(f"Warning: Skipping malformed line: {line[:50]}...")
                continue
            audio_name, content, instruction, text = parts
            test_cases.append(
                {
                    "audio_name": audio_name,
                    "content": content,
                    "instruction": instruction,
                    "text": text,
                }
            )
    return test_cases


def calculate_utmos_score(waveform_np, sample_rate):
    """Calculate UTMOS from numpy waveform."""
    mos_result = utmos_model.predict(data=waveform_np, sr=sample_rate)

    if isinstance(mos_result, (torch.Tensor, np.ndarray)):
        mos_score = float(np.array(mos_result).squeeze())
    else:
        mos_score = float(mos_result)

    return round(mos_score, 4)


def calculate_wer_metrics(waveform_np, gt_text):
    """Calculate WER/CER from numpy waveform."""
    # Ensure audio is float32 and 1D
    waveform_np = waveform_np.astype(np.float32).squeeze()

    result = whisper_model.transcribe(
        waveform_np,
        fp16=(DEVICE.type == "cuda"),
        language="en",
        beam_size=1,
        best_of=1,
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


def main():
    # Set seed for reproducibility
    set_seed(SEED)
    print(f"Seed set to: {SEED}")

    TXT_PATH = "data/agenttts_val.txt"
    MAPPER_CKPT = "checkpoints/mapper_flow/best_model.pt"
    T3_CKPT_DIR = "checkpoints/t3_instruct_ddp_2query_agentts"

    # Output CSV
    OUTPUT_DIR = BASE_DIR / "results"
    OUTPUT_DIR.mkdir(exist_ok=True)
    OUTPUT_CSV = OUTPUT_DIR / "agenttts_eval.csv"

    print("=" * 60)
    print("AGENTTTS EVALUATION")
    print("=" * 60)
    print(f"  Input TXT:   {TXT_PATH}")
    print(f"  Output CSV:  {OUTPUT_CSV}")
    print(f"  Device:      {DEVICE}")
    print("=" * 60)

    all_test_cases = load_test_cases_from_txt(TXT_PATH)
    total_samples = len(all_test_cases)
    print(f"Total samples in TXT: {total_samples}")

    print("\nLoading model...")
    model = InstructionChatterBox.from_local(
        t3_ckpt_dir=T3_CKPT_DIR,
        mapper_ckpt_path=MAPPER_CKPT,
        device=DEVICE,
    )

    results = []

    # TTS model outputs at 24kHz, Whisper/UTMOS need 16kHz
    TTS_SAMPLE_RATE = 24000
    TARGET_SAMPLE_RATE = 16000
    resampler = T.Resample(TTS_SAMPLE_RATE, TARGET_SAMPLE_RATE)

    with torch.inference_mode():
        for i, case in enumerate(tqdm(all_test_cases, desc="Evaluating")):
            try:
                # Generate audio (24kHz)
                wav = model.generate(
                    text=case["text"],
                    instruction=case["instruction"],
                    temperature=0.8,
                    cfg_weight=0.5,
                )

                # Resample to 16kHz for Whisper/UTMOS
                wav_16k = resampler(wav.unsqueeze(0)).squeeze(0)
                wav_16k_np = wav_16k.cpu().numpy()

                # Calculate metrics
                wer_results = calculate_wer_metrics(wav_16k_np, case["text"])
                utmos_score = calculate_utmos_score(wav_16k_np, TARGET_SAMPLE_RATE)

                res_dict = {
                    "audio_name": case["audio_name"],
                    "content": case["content"],
                    "instruction": case["instruction"],
                    "text": case["text"],
                    **wer_results,
                    "pred_utmos": utmos_score,
                }
                results.append(res_dict)

                # Save after each sample (for safety)
                df = pd.DataFrame(results)
                df.to_csv(OUTPUT_CSV, index=False, sep="|")

            except Exception as e:
                print(f"\nError processing {case['audio_name']}: {e}")
                import traceback

                traceback.print_exc()

    # ===== FINAL STATISTICS =====
    print("\n" + "=" * 60)
    print("PROCESSING COMPLETE!")
    print("=" * 60)

    if OUTPUT_CSV.exists():
        final_df = pd.read_csv(OUTPUT_CSV, sep="|")
        print(f"Total samples in results: {len(final_df)}")
        print(f"Results saved to: {OUTPUT_CSV}")

        print("\n--- Average Metrics ---")
        if "pred_wer" in final_df.columns:
            print(f"  Average WER:   {final_df['pred_wer'].mean():.4f}")
        if "pred_cer" in final_df.columns:
            print(f"  Average CER:   {final_df['pred_cer'].mean():.4f}")
        if "pred_utmos" in final_df.columns:
            print(f"  Average UTMOS: {final_df['pred_utmos'].mean():.4f}")


if __name__ == "__main__":
    main()
