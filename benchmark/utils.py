import os
import re


def sanitize_id(raw_id: str) -> str:
    """Sanitize ID for use as filename.

    Replaces characters that are invalid in filenames with '_'.
    """
    # kiểm tra nếu có ".wav" thì bỏ
    if raw_id.endswith(".wav"):
        raw_id = raw_id[:-4]

    # Replace common problematic characters
    sanitized = raw_id.replace("/", "_").replace("\\", "_").replace(".", "_")
    # Remove or replace other special characters that might cause issues
    sanitized = re.sub(r'[<>:"|?*]', "_", sanitized)
    # Remove leading/trailing whitespace and dots
    sanitized = sanitized.strip().strip(".")
    # Collapse multiple underscores
    sanitized = re.sub(r"_+", "_", sanitized)
    return sanitized + ".wav"


def convert_txt_to_jsonl(txt_path: str, output_wavs_path: str = None):
    """
    Return JSONL data from a text file, it contains fields:
    - audio_path (groundtruth audio path)
    - text (transcript)
    - instruction
    - raw_name (need to santize)
    - pred_path (after santize)
    """
    if output_wavs_path is not None:
        os.makedirs(output_wavs_path, exist_ok=True)
    jsonl_data = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("|")
            # giả sử có 4 parts
            raw_name = parts[3]
            sanitized_name = sanitize_id(raw_name)
            pred_path = (
                os.path.abspath(os.path.join(output_wavs_path, sanitized_name))
                if output_wavs_path
                else sanitized_name
            )
            jsonl_data.append(
                {
                    "audio_path": parts[0],
                    "text": parts[1],
                    "instruction": parts[2],
                    "raw_name": raw_name,
                    "pred_path": pred_path,
                }
            )
    return jsonl_data


def partition_data(jsonl_data, num_parts, part_id):
    """
    Partition data into num_parts and return the slice for part_id.

    Args:
        jsonl_data: List of data samples
        num_parts: Total number of parts
        part_id: Current part ID (0-indexed)

    Returns:
        Tuple of (start_idx, end_idx, partitioned_data)
    """
    total_samples = len(jsonl_data)
    samples_per_part = total_samples // num_parts
    remainder = total_samples % num_parts

    # Distribute remainder evenly across first 'remainder' parts
    if part_id < remainder:
        start_idx = part_id * (samples_per_part + 1)
        end_idx = start_idx + samples_per_part + 1
    else:
        start_idx = part_id * samples_per_part + remainder
        end_idx = start_idx + samples_per_part

    partitioned_data = jsonl_data[start_idx:end_idx]

    return start_idx, end_idx, partitioned_data
