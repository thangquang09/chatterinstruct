"""
Script để extract pred_emotion và pred_accent từ predicted audio files

Dựa trên cấu trúc của:
- extract_gt_emotion_accent.py (model loading và inference)
- run_base_eval.py (data processing flow)

Input: txt file với format: audio_path|text|instruction|raw_name
Output: CSV với các cột: audio_path, pred_path, raw_name, pred_emotion, pred_accent
"""

import argparse
import os
import sys
import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from utils import convert_txt_to_jsonl

# --- CẤU HÌNH ĐƯỜNG DẪN ---
BASE_DIR = "/data1/speech/nhandt23/06_thang/instruct-tts-chatterbox/benchmark"
VOX_DIR = os.path.join(BASE_DIR, "vox-profile-release")

if VOX_DIR not in sys.path:
    sys.path.append(VOX_DIR)

try:
    from src.model.emotion.whisper_emotion import WhisperWrapper
    from src.model.accent.wavlm_accent import WavLMWrapper
except ImportError as e:
    print(f"Lỗi Import: {e}. Hãy kiểm tra lại thư mục: {VOX_DIR}")
    sys.exit(1)

# Danh sách nhãn Emotion
emotion_list = [
    "Anger",
    "Contempt",
    "Disgust",
    "Fear",
    "Happiness",
    "Neutral",
    "Sadness",
    "Surprise",
    "Other",
]

# Danh sách nhãn Accent chuẩn của Vox (16 nhãn)
english_accent_list = [
    "East Asia",
    "English",
    "Germanic",
    "Irish",
    "North America",
    "Northern Irish",
    "Oceania",
    "Other",
    "Romance",
    "Scottish",
    "Semitic",
    "Slavic",
    "South African",
    "Southeast Asia",
    "South Asia",
    "Welsh",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Emotion & Accent Evaluation for Predicted Audio"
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
        help="Directory of generated wav files",
    )

    parser.add_argument(
        "--result_path",
        type=str,
        required=True,
        help="Path to save result CSV file",
    )

    args = parser.parse_args()
    return args


def load_audio(path, target_sr=16000, max_duration=15, device="cuda"):
    """
    Chuẩn hóa audio: 16kHz, Mono, tối đa 15 giây.
    """
    waveform, sample_rate = torchaudio.load(path, backend="soundfile")
    waveform = waveform.to(device)

    # Chuyển về Mono
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    # Resample về 16kHz
    if sample_rate != target_sr:
        resampler = T.Resample(sample_rate, target_sr).to(device)
        waveform = resampler(waveform)

    # Cắt audio nếu dài hơn 15 giây
    max_length = int(target_sr * max_duration)
    if waveform.shape[1] > max_length:
        waveform = waveform[:, :max_length]

    return waveform.float()


def get_pred_emotion(data, emotion_model):
    """Dự đoán emotion từ audio data."""
    logits, embedding, _, _, _, _ = emotion_model(data, return_feature=True)
    emotion_prob = F.softmax(logits, dim=1)
    pred_idx = torch.argmax(emotion_prob).detach().cpu().item()
    return emotion_list[pred_idx]


def get_pred_accent(data, accent_model):
    """Dự đoán accent từ audio data."""
    logits, embeddings = accent_model(data, return_feature=True)
    prob = F.softmax(logits, dim=1)
    pred_idx = torch.argmax(prob).detach().cpu().item()
    return english_accent_list[pred_idx]


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load models
    print("--- Đang nạp model Whisper Emotion từ Hugging Face ---")
    emotion_model = WhisperWrapper.from_pretrained(
        "tiantiaf/whisper-large-v3-msp-podcast-emotion"
    ).to(device)
    emotion_model.eval()

    print("--- Đang nạp model WavLM Accent từ Hugging Face ---")
    accent_model = WavLMWrapper.from_pretrained(
        "tiantiaf/wavlm-large-narrow-accent"
    ).to(device)
    accent_model.eval()

    # Load data
    print("\n[1/3] Loading and converting data...")
    data_list = convert_txt_to_jsonl(args.txt_path, args.output_wavs_path)
    print(f"Tổng số file cần xử lý: {len(data_list)}")

    # Kiểm tra kết quả đã xử lý để resume
    processed_paths = set()
    if os.path.exists(args.result_path):
        try:
            existing_df = pd.read_csv(args.result_path, sep="|")
            processed_paths = set(existing_df["pred_path"].unique())
            print(
                f"--- Đã tìm thấy file kết quả cũ. Đã xử lý: {len(processed_paths)} file. ---"
            )
        except Exception as e:
            print(
                f"Lưu ý: File kết quả cũ trống hoặc lỗi, sẽ bắt đầu mới. Chi tiết: {e}"
            )

    # Lọc ra các file chưa xử lý
    data_to_process = [
        item for item in data_list if item["pred_path"] not in processed_paths
    ]

    if len(data_to_process) == 0:
        print("--- Tất cả các file đã được xử lý xong! ---")
        return

    print(
        f"\n[2/3] Đang thực hiện extract emotion/accent cho {len(data_to_process)} file còn lại ---"
    )

    # Process each file
    with torch.inference_mode():
        for item in tqdm(data_to_process, desc="Processing Emotion & Accent"):
            pred_path = item["pred_path"]
            raw_name = item["raw_name"]

            if not os.path.exists(pred_path):
                print(f"\nKhông tìm thấy file: {pred_path}")
                continue

            try:
                # Load audio
                data = load_audio(pred_path, device=device)

                # Inference Emotion và Accent
                pred_emotion = get_pred_emotion(data, emotion_model)
                pred_accent = get_pred_accent(data, accent_model)

                # Tạo dictionary kết quả
                res_dict = {
                    "audio_path": item["audio_path"],
                    "pred_path": pred_path,
                    "raw_name": raw_name,
                    "pred_emotion": pred_emotion,
                    "pred_accent": pred_accent,
                }

                # Ghi vào file CSV (Append mode)
                res_df = pd.DataFrame([res_dict])
                file_exists = os.path.isfile(args.result_path)
                res_df.to_csv(
                    args.result_path,
                    mode="a",
                    index=False,
                    sep="|",
                    header=not file_exists,
                )

            except Exception as e:
                print(f"\nLỗi xử lý file {raw_name}: {e}")
                import traceback

                traceback.print_exc()

    # Thống kê sau khi hoàn thành
    print("\n" + "=" * 60)
    print("Quá trình hoàn tất!")
    print("=" * 60)

    if os.path.exists(args.result_path):
        final_df = pd.read_csv(args.result_path, sep="|")
        print(f"Tổng số file trong kết quả: {len(final_df)}")
        print(f"Kết quả được lưu tại: {args.result_path}")

        # Thống kê phân phối các tags
        print("\n--- Phân phối Emotion ---")
        if "pred_emotion" in final_df.columns:
            print(final_df["pred_emotion"].value_counts().to_string())

        print("\n--- Phân phối Accent ---")
        if "pred_accent" in final_df.columns:
            print(final_df["pred_accent"].value_counts().to_string())


if __name__ == "__main__":
    main()
