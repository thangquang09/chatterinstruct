# Instruct-TTS Chatterbox

Instruction-guided text-to-speech synthesis, extending [ResembleAI's Chatterbox](https://github.com/resemble-ai/chatterbox). Instead of providing reference audio for voice cloning, users describe the desired voice via natural language instructions.

```python
from chatterbox.tts import InstructionChatterBox

model = InstructionChatterBox.from_local(
    t3_ckpt_dir="checkpoints/t3_instruct_ddp_2query_captts",
    mapper_ckpt_path="checkpoints/t3_instruct_ddp_2query_captts/mapper_weights.pt",
    device="cuda"
)

wav = model.generate(
    text="Hello, welcome to instruction TTS.",
    instruction="A young woman with a bright, cheerful voice."
)
```

## Architecture

The system uses a **2-stage training approach**:

**Stage 1 — InstructionMapper (Flow Matching):** Maps instruction text to speaker identity embeddings.
```
Instruction → [T5 Encoder (frozen)] → [Attn Pooling: query/attn] → style_emb (1024)
                                                                       ↓
                                                            [InstructionMapper]
                                                                       ↓
                                                        SpkEmb (256) + XVector (192)
```

**Stage 2 — T3 Finetuning:** Adapts the T3 LLaMA backbone to be modulated by instruction embeddings.
```
Text → [T3 LLaMA 520M] → Speech Tokens → [S3Gen] → Waveform
         ↑ modulated via AdaRMSNorm adapters
         ↑ using style_emb from [T5 Encoder] → [Attn Pooling: style_query/style_attn]
```

> **Key distinction:** The T5 instruction encoder has **two sets** of attention pooling heads:
> - `query` / `attn` — trained in Stage 1 for identity prediction (mapper)
> - `style_query` / `style_attn` — trained in Stage 2 for style modulation (T3 adapters)

## Dataset Format

Training data uses a **pipe-separated** text file with 4 fields:

```
audio_path|transcript|instruction|filename
```

| Field | Description | Example |
|-------|-------------|---------|
| `audio_path` | Absolute path to WAV file | `/data/VCTK/wav48/p345/p345_260.wav` |
| `transcript` | Text content of the audio | `What is so unusual about this case?` |
| `instruction` | Natural language voice description | `An American adult male voice with a dark tone.` |
| `filename` | Audio filename identifier (optional) | `p345_260.wav` |

**Example entries:**
```
/data/VCTK/wav48/p345/p345_260.wav|What is so unusual about this case?|An American adult male voice with a dark tone.|p345_260.wav
/data/VCTK/wav48/p276/p276_020.wav|Many complicated ideas about the rainbow have been formed.|A delightful and sugary teenage girl with an endearing English accent.|p276_020.wav
```

**Required files in `data/`:**
```
data/
├── final_data_train.txt   # Training set (~332K samples)
├── final_data_val.txt     # Validation set
└── final_data_test.txt    # Test set (~19K samples)
```

## Installation

```bash
# Clone repository
git clone <repo-url> && cd instruct-tts-chatterbox

# Install dependencies (using uv)
uv pip install -e .

# Or with pip
pip install -e .
```

**Requirements:** Python 3.10+, PyTorch 2.0+, CUDA-capable GPU (recommended A100 40GB+)

## Reproducing the Project

> **Evaluation / Benchmarks:** For detailed instructions on how to reproduce the evaluation metrics (WER, SECS, Intra-Speaker Consistency) on InstructTTSEval and LibriTTS-R, please refer to [reproduce_benchmarks.md](./reproduce_benchmarks.md).

### Step 0: Download Pretrained Model

The base Chatterbox model is automatically downloaded from HuggingFace on first use:
```bash
# This will be triggered during preprocessing
# Model: ResembleAI/chatterbox
```

### Step 1: Preprocess & Cache Data

Caching pre-computes expensive tokenization and embedding operations, providing **10-100x** speedup during training.

```bash
bash scripts/preprocess_training_cache.sh
```

This generates:
- `cache/t3_train/` — Cached training data (`.pt` shard files)
- `cache/t3_val/` — Cached validation data

**What gets cached per sample:**
| Item | Source | Shape |
|------|--------|-------|
| `speech_tokens` | S3 Tokenizer | Variable length |
| `cond_prompt_tokens` | First 3s prompt → S3 Tokenizer | `[150]` |
| `speaker_emb` | VoiceEncoder | `[256]` |
| `x_vector` | CAMPPlus | `[192]` |
| `instruction_ids` | T5 Tokenizer | Variable length |

**For large datasets, multi-GPU parallel preprocessing is used automatically** via `scripts/gpu_parallel_preprocess.sh`. Configure GPUs inside that script:
```bash
# In scripts/gpu_parallel_preprocess.sh
GPU_LIST=(0 1 2 3)     # Your available GPUs
PROCS_PER_GPU=2         # Processes per GPU
```

### Step 2: Train InstructionMapper (Stage 1)

Trains the flow-matching mapper that converts instruction embeddings to speaker embeddings.

```bash
bash scripts/run_slice_training.sh
```

**Configuration** (edit the script):
```bash
TRAIN_CACHE_DIR="./cache/t3_train"
VAL_CACHE_DIR="./cache/t3_val"
OUTPUT_DIR="./checkpoints/mapper_flow"
EPOCHS=100
BATCH_SIZE=512         # Per GPU
LR="1e-4"
PATIENCE=15            # Early stopping
NUM_GPUS=4
```

**Output:** `checkpoints/mapper_flow/best_model.pt` containing:
- `mapper` — InstructionMapper state_dict
- `encoder` — InstructionEncoder state_dict (query, attn, style_query, style_attn, T5 weights)

### Step 3: Finetune T3 Model (Stage 2)

Finetunes the T3 LLaMA backbone with AdaRMSNorm adapters modulated by instruction embeddings.

```bash
# Full training
bash scripts/t3_finetune_ddp_2query.sh

# Test with 10 steps first
bash scripts/t3_finetune_ddp_2query.sh --mock
```

**Configuration** (edit the script):
```bash
TRAIN_MANIFEST="data/final_data_train.txt"
VAL_MANIFEST="data/final_data_val.txt"
MAPPER_CKPT="checkpoints/mapper_flow/best_model.pt"
OUTPUT_DIR="checkpoints/t3_instruct_ddp_2query"
NUM_GPUS=4
BATCH_SIZE=6              # Per GPU
LEARNING_RATE=1e-4
NUM_EPOCHS=10
FREEZE_T3=true            # Adapter-only training (recommended)
```

**Output:** `checkpoints/t3_instruct_ddp_2query/` containing:
- `t3_cfg.safetensors` — Finetuned T3 weights (includes style_query/style_attn)
- `mapper.pt` — Copied mapper checkpoint
- `s3gen.safetensors` — S3Gen weights (unchanged)
- `tokenizer.json` — Text tokenizer

### Step 4: Inference

```python
import torchaudio
from chatterbox.tts import InstructionChatterBox

model = InstructionChatterBox.from_local(
    t3_ckpt_dir="checkpoints/t3_instruct_ddp_2query",
    mapper_ckpt_path="checkpoints/t3_instruct_ddp_2query/mapper.pt",
    device="cuda",
)

text = "Hello, welcome to instruction text-to-speech."
instruction = "Speak in a happy tone."
wav = model.generate(text, instruction)

torchaudio.save("output.wav", wav.cpu(), model.sr)
```

Or run the Streamlit demo:
```bash
streamlit run streamlit_instruction_tts.py --server.port 7860
```

## Project Structure

```
instruct-tts-chatterbox/
├── src/
│   ├── chatterbox/
│   │   ├── tts.py                          # Main inference classes
│   │   └── models/
│   │       ├── t3/
│   │       │   ├── t3.py                   # T3 model (LLaMA backbone)
│   │       │   ├── modeling_llama_adapter.py # AdaRMSNorm adapters
│   │       │   ├── modules/
│   │       │   │   ├── instruction_encoder.py    # T5 + attention pooling
│   │       │   │   ├── instruction_mapper_slice.py # Flow matching mapper
│   │       │   │   ├── cond_enc.py               # Conditioning encoder
│   │       │   │   └── perceiver.py              # Perceiver resampler
│   │       │   └── inference/
│   │       │       └── t3_hf_backend.py    # HuggingFace generate backend
│   │       └── s3gen/
│   │           └── s3gen.py                # Speech token → Waveform
│   ├── finetune_t3_ddp.py                  # T3 finetuning script (DDP)
│   └── finetune_dataset.py                 # Dataset classes
├── scripts/
│   ├── preprocess_cache.py                 # Data preprocessing
│   ├── preprocess_training_cache.sh        # Preprocess runner
│   ├── gpu_parallel_preprocess.sh          # Multi-GPU preprocessing
│   ├── train_mapper_slice.py               # Mapper training script
│   ├── run_slice_training.sh               # Mapper training runner
│   ├── t3_finetune_ddp_2query.sh           # T3 finetuning runner
│   ├── smoke_test.py                       # Load checkpoint + generate one wav
│   ├── inter_caption_secs.py               # Diversity: inter-caption SECS
│   ├── multi_voice_cpsecs.py               # Multi-voice CP-SECS, fixed noise
│   └── multi_voice_config.json             # Voice/style prompts (placeholder)
├── data/                                   # Training data manifests
├── cache/                                  # Preprocessed cache (gitignored)
└── checkpoints/                            # Model checkpoints (gitignored)
```

## Reproducing the Reviewer Numbers

Three scripts produce the numbers quoted in the author response. All take a
checkpoint directory (`t3_cfg.safetensors`, `s3gen.safetensors`,
`mapper_weights.pt`, `identity_encoder_keys.pt`, `tokenizer.json`).

**Smoke test** — load the checkpoint, generate one wav (~1 min):

```bash
python scripts/smoke_test.py \
  --ckpt_dir checkpoints/instruct-chatterbox \
  --mapper_path checkpoints/instruct-chatterbox/mapper_weights.pt \
  --out /tmp/smoke.wav
```

**Diversity: inter-caption SECS** — mean pairwise WavLM-Base-Plus speaker
cosine similarity between outputs of *different* captions. A mapper that
collapses to one voice gives ~1.0.

```bash
python benchmark/run_ablation_instructtseval.py \
  --ckpt_dir checkpoints/instruct-chatterbox \
  --mapper_path checkpoints/instruct-chatterbox/mapper_weights.pt \
  --n_samples 100 --seed 42 --configs full
python scripts/inter_caption_secs.py \
  --wav_dir benchmark/ablation_output/full/aps \
  --out_csv benchmark/ablation_output/inter_caption_secs.csv
# -> 0.7747 +/- 0.0678 over 100 files (constant-voice reference: 1.0000)
```

**Multi-voice CP-SECS** — per-voice identity stability across styles, and
cross-voice separation. The initial noise is fixed (`torch.manual_seed(seed)`
before every `generate`), so the only thing varying between two styles of the
same voice is the style instruction.

```bash
python scripts/multi_voice_cpsecs.py \
  --ckpt_dir checkpoints/instruct-chatterbox \
  --mapper_path checkpoints/instruct-chatterbox/mapper_weights.pt \
  --out_dir benchmark/multi_voice \
  --config scripts/multi_voice_config.json
# -> per-voice CP-SECS 0.9642 / 0.9443 / 0.9416, mean 0.9500 +/- 0.0101
# -> cross-voice SECS 0.6672
```

`scripts/multi_voice_config.json` holds the voice and style strings. The
committed values are a **placeholder**, not the paper's Sec. 4.5 prompts;
replace them and rerun (≈5 min) before comparing to the paper.

The ablation and CP-SECS pipeline (`benchmark/run_ablation_instructtseval.py`
then `benchmark/secs_intra_speaker.py` for each config) runs the Table 4
protocol; exact values vary by run because the 100-item subset is noisy.
`secs_intra_speaker.py` defaults to `--batch_size 4`; larger batches pad every
triple to the longest clip and exhaust a 48 GB GPU.

## Known Issues

1. **FP16 NaN in T5:** The InstructionEncoder forces FP32 via `torch.amp.autocast('cuda', enabled=False)` to prevent NaN.
2. **Safetensors Tied Weights:** T5 shared weights are cloned before saving.
3. **Batch Inference:** Current implementation is hardcoded for `batch_size=1`.
4. **Out-of-vocabulary speech tokens (fixed):** T3 samples from 8194 classes while S3Gen's `nn.Embedding` has 6561 rows. A sampled id in [6563, 8193] used to reach S3Gen and trip a CUDA `device-side assert` (`srcIndex < srcSelectDimSize`), poisoning the process so every later generation failed. `drop_invalid_tokens` now filters ids ≥ `SPEECH_VOCAB_SIZE`; self-check with `python -c "from chatterbox.models.s3tokenizer import _demo; _demo()"`. Frequency was roughly 1 in 900 generations, so short runs rarely showed it.

## Acknowledgements

Built on top of [Chatterbox TTS](https://github.com/resemble-ai/chatterbox) by ResembleAI. See also:
- [Cosyvoice](https://github.com/FunAudioLLM/CosyVoice)
- [Llama 3](https://github.com/meta-llama/llama3)
- [S3Tokenizer](https://github.com/xingchensong/S3Tokenizer)
- [HiFT-GAN](https://github.com/yl4579/HiFTNet)
