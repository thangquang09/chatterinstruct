# Reproducing Benchmark Results

This document provides step-by-step instructions on how to reproduce the evaluation and benchmark results for the Instruct-TTS Chatterbox model. The evaluation is split into two main sections: **InstructTTSEval** (for instruction following) and **LibriTTS-R** (for speaker consistency and quality).

---

## 1. Evaluation on InstructTTSEval (APS, DSD, RP)

The first part of our evaluation uses the text and instruction prompts defined in the [InstructTTSEval](https://github.com/KexinHUANG19/InstructTTSEval) benchmark. It evaluates 3 types of instructions:
- **APS:** Acoustic-level Prompts
- **DSD:** Description-level Prompts
- **RP:** Role-play Prompts

### Data Generation & Inference
First, you need to generate the audio files for the InstructTTSEval test set using your trained model.

We have a dedicated script that automatically downloads the test dataset from HuggingFace, generates audio for all three instruction levels (APS, DSD, RP) for each text instance, structures them into the required directories, and creates a JSONL mapping file for subsequent evaluations.

Before running, you may need to edit the model path constants inside `benchmark/prepare_instructtseval.py`. Then run:
```bash
python benchmark/prepare_instructtseval.py
```
*Outputs:*
- Audio files generated and sorted into: `benchmark/output_wavs/instructtseval_en/{aps,dsd,rp}/<id>.wav`
- A JSONL mapping file created at: `benchmark/instructttseval_en.jsonl`

### Semantic Evaluation (APS, DSD, RP)
To evaluate how accurately the audio reflects the semantic instructions (using large language models like GPT-4), we leverage the official evaluation repository.
- Please visit [InstructTTSEval GitHub](https://github.com/KexinHUANG19/InstructTTSEval) and follow their instructions to run the semantic evaluation.

### Word Error Rate (WER) & CER
To calculate transcription accuracy (WER and CER) using Whisper:
```bash
python benchmark/run_wer_instructtseval.py \
    --jsonl_path benchmark/instructttseval_en.jsonl \
    --audio_dir benchmark/output_wavs/instructtseval_en \
    --model_name chatterbox \
    --batch_size 32 \
    --result_path benchmark/results/wer_instructtseval_chatterbox.csv
```
*This reads the generated `.wav` files, transcribes them, and compares them against the ground-truth text.*

### Cross-Prompt SECS (Intra-Speaker Consistency)
To calculate SECS (Speaker Embedding Cosine Similarity) across different prompts (evaluating whether the same identity is maintained when prompted via APS vs. DSD vs. RP):
```bash
python benchmark/secs_intra_speaker.py \
    --jsonl_path benchmark/instructttseval_en.jsonl \
    --results_path benchmark/results/secs_intra_speaker.csv
```
*This computes similarities for pairs (APS↔DSD, APS↔RP, DSD↔RP) and saves a detailed summary.*

---

## 2. Evaluation on LibriTTS-R

The second part of the evaluation evaluates the model's reliability, speaker stability, and similarity against ground-truth audio on the LibriTTS-R dataset prompts.

### Data Generation & Inference
You need to generate audio files for the LibriTTS-R test instances using your model.

Use the parallel inference script on the evaluation manifest:
```bash
# Example: Generate audio using 4 GPUs (0,1,2,3)
bash benchmark/run_parallel_inference.sh \
    data/captts_libritts-r.txt \
    benchmark/output_wavs/libritts \
    checkpoints/t3_instruct_ddp_2query \
    "0,1,2,3"
```

### Target SECS Evaluation
To directly compute the Speaker Embedding Cosine Similarity (SECS) between the ground-truth audio and the generated model audio:
```bash
python benchmark/secs_benchmark.py \
    --txt_path data/captts_libritts-r.txt \
    --output_wavs_path benchmark/output_wavs/libritts \
    --results_path benchmark/results/secs_libritts.csv \
    --batch_size 16
```
*(This script computes the similarities, saves the predictions, and outputs a detailed statistical summary distribution).*

### Speaker Consistency (Multiple Samples)
To measure how consistent the voice identity remains when the model generates **multiple different audio samples** for the exact same text and instruction prompt:
```bash
python benchmark/spk_consistency.py \
    --data_path data/captts_libritts-r_with_speakerid.txt \
    --output_path benchmark/results/spk_consistency.csv \
    --n_samples 5 \
    --ckpt_dir checkpoints/t3_instruct_ddp_2query_captts
```
*This script will dynamically run the TTS model to generate `5` samples per speaker, compute their WavLM embeddings, and calculate the intra-speaker similarity matrix.*
