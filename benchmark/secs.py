from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector
import torch
import argparse
from tqdm import tqdm
from utils import convert_txt_to_jsonl
import librosa
import os

model_name = "microsoft/wavlm-base-plus-sv"
feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
model = WavLMForXVector.from_pretrained(model_name)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model.to(DEVICE)
model.eval()


def parse_args():
    parser = argparse.ArgumentParser(description="Calculate and Compare SECS")

    parser.add_argument(
        "--txt_path",
        type=str,
        required=True,
        help="Path to input txt file with format: audio_path|text|instruction|raw_name",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=5,
        help="Batch size for processing",
    )

    parser.add_argument(
        "--output_wavs_path",
        type=str,
        default=None,
        help="Path to output wavs path",
    )

    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="Path to output file",
    )
    return parser.parse_args()


def get_exists_audio(jsonl_data, audio_key):
    exists_audio = []
    for item in jsonl_data:
        if os.path.exists(item[audio_key]):
            exists_audio.append(item)
    return exists_audio


def extract_gt_task(
    path_to_txt: str,
    batch_size: int,
    output_file: str,
    output_wavs_path: str = None,
):
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    jsonl_data = convert_txt_to_jsonl(path_to_txt, output_wavs_path)
    audio_col = "pred_path" if output_wavs_path else "audio_path"
    # mock test: first 10 samples
    # jsonl_data = jsonl_data[:10]
    # print(jsonl_data)

    exists_audio = get_exists_audio(jsonl_data, audio_col)
    final_results = []
    print(f"Start processing {len(exists_audio)} items...")

    # Duyệt batch
    for i in tqdm(
        range(0, len(exists_audio), batch_size), desc="Extracting Embeddings"
    ):
        batch_items = exists_audio[i : i + batch_size]
        valid_waveforms = []
        valid_metadata = []

        for item in batch_items:
            path = item[audio_col]
            try:
                audio, _ = librosa.load(path, sr=16000)
                valid_waveforms.append(audio)
                valid_metadata.append(item)
            except Exception as e:
                print(f"Skipping error file {path}: {e}")
                continue

        if not valid_waveforms:
            continue

        inputs = feature_extractor(
            valid_waveforms, sampling_rate=16000, padding=True, return_tensors="pt"
        )

        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            embeddings = outputs.embeddings
            # Normalize
            embeddings = torch.nn.functional.normalize(embeddings, dim=-1)

        current_batch_embeddings = embeddings.cpu()

        for idx, emb_tensor in enumerate(current_batch_embeddings):
            meta_item = valid_metadata[idx]

            record = {
                "embedding": emb_tensor,
                "key_mapping": meta_item.get("raw_name", ""),
                "audio_path": meta_item.get("audio_path", ""),
            }
            final_results.append(record)

    print(f"Saving {len(final_results)} embeddings to {output_file}...")
    torch.save(final_results, output_file)

    return final_results


def main():
    args = parse_args()
    embs = extract_gt_task(
        args.txt_path, args.batch_size, args.output_file, args.output_wavs_path
    )


if __name__ == "__main__":
    main()
