import json
import os
import sys

import pandas as pd
import torch
import torchaudio
from datasets import load_dataset

sys.path.insert(0, "/data1/speech/nhandt23/06_thang/instruct-tts-chatterbox/src")

from chatterbox.tts import InstructionChatterBox

T3_CKPT_DIR = "checkpoints/t3_instruct_ddp_2query_captts"
MAPPER_CKPT = "checkpoints/mapper_flow/best_model.pt"
DEVICE = "cuda"
OUTPUT_DIR = "benchmark/output_wavs/instructtseval_en"
JSONL_OUTPUT = "benchmark/instructttseval_en.jsonl"

df = pd.read_parquet(
    "hf://datasets/CaasiHUANG/InstructTTSEval/en.parquet",
    columns=["id", "text", "APS", "DSD", "RP"],
)

# df = df.head(10)  # mock test

output_jsonl = []


print("Loading model")
model = InstructionChatterBox.from_local(
    t3_ckpt_dir=T3_CKPT_DIR,
    mapper_ckpt_path=MAPPER_CKPT,
    device=DEVICE,
)

os.makedirs(os.path.join(OUTPUT_DIR, "aps"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "dsd"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "rp"), exist_ok=True)

df["aps_path"] = df["id"].apply(
    lambda x: os.path.abspath(os.path.join(OUTPUT_DIR, "aps", f"{x}.wav"))
)
df["dsd_path"] = df["id"].apply(
    lambda x: os.path.abspath(os.path.join(OUTPUT_DIR, "dsd", f"{x}.wav"))
)
df["rp_path"] = df["id"].apply(
    lambda x: os.path.abspath(os.path.join(OUTPUT_DIR, "rp", f"{x}.wav"))
)


# print(df.head())
with open(JSONL_OUTPUT, "w", encoding="utf-8") as f_json, torch.inference_mode():
    for idx, row in df.iterrows():
        print(f"[{idx + 1} / {len(df)}] {row['id']}")

        pairs = [
            {
                "text": row["text"],
                "instruction": row["APS"],
                "output_name": row["aps_path"],
            },
            {
                "text": row["text"],
                "instruction": row["DSD"],
                "output_name": row["dsd_path"],
            },
            {
                "text": row["text"],
                "instruction": row["RP"],
                "output_name": row["rp_path"],
            },
        ]

        for pair in pairs:
            output_path = pair["output_name"]
            if os.path.exists(output_path):
                continue

            wav = model.generate(
                text=pair["text"],
                instruction=pair["instruction"],
            )

            # Save
            torchaudio.save(
                str(output_path),
                wav.cpu(),
                sample_rate=model.sr,
            )
            print(f"  ✓ Gen Saved to: {output_path}")

        json_entry = {
            "id": row["id"],
            "text": row["text"],
            "APS": {"instruction": row["APS"], "gen_path": row["aps_path"]},
            "DSD": {"instruction": row["DSD"], "gen_path": row["dsd_path"]},
            "RP": {"instruction": row["RP"], "gen_path": row["rp_path"]},
        }

        f_json.write(json.dumps(json_entry, ensure_ascii=False) + "\n")
        f_json.flush()

print("All done!")
