# Benchmark Inference Guide

Hướng dẫn chạy batch inference để tạo audio files cho benchmark evaluation.

## 📋 Tổng quan

Script `inference_wavs.py` hỗ trợ:
- ✅ Batch inference với `InstructionChatterBoxBatch`
- ✅ Chia data theo số GPUs để chạy song song
- ✅ Argument parsing linh hoạt
- ✅ Progress tracking và error handling
- ✅ Tự động tạo output directories

## 🚀 Cách sử dụng

### 1. Chạy đơn lẻ (1 GPU, toàn bộ data)

```bash
python benchmark/inference_wavs.py \
    --txt_path data/final_data_test.txt \
    --output_wavs_path benchmark/output_wavs/run1
```

### 2. Chạy song song trên nhiều GPUs

**Lưu ý:** Mỗi GPU chạy đúng 1 process.

```bash
# Chạy trên 4 GPUs (0,1,2,3) - 4 processes total
bash benchmark/run_parallel_inference.sh \
    data/final_data_test.txt \
    benchmark/output_wavs/run1 \
    checkpoints/t3_instruct_ddp_2query_agentts \
    "0,1,2,3"

# Chỉ dùng GPU 0 và 2 - 2 processes total
bash benchmark/run_parallel_inference.sh \
    data/final_data_test.txt \
    benchmark/output_wavs/run1 \
    checkpoints/t3_instruct_ddp_2query_agentts \
    "0,2"

# Dùng GPU 1,2,3 - 3 processes total
bash benchmark/run_parallel_inference.sh \
    data/final_data_test.txt \
    benchmark/output_wavs/run1 \
    checkpoints/t3_instruct_ddp_2query_agentts \
    "1,2,3"
```

**Arguments:**
- `txt_path`: Đường dẫn file input
- `output_wavs_path`: Thư mục output
- `ckpt_dir`: Thư mục checkpoint
- `gpu_indices`: GPU indices cách nhau bởi dấu phẩy (ví dụ: "0,1,2,3")


## 📊 Evaluation & Metrics Extraction

## 📊 Evaluation & Metrics Extraction

Sau khi generate audio, sử dụng các scripts sau để đánh giá chất lượng.

### 1. Base Evaluation (Gender, Pitch, Monotony, Speed)

Script `run_base_eval.py` trích xuất các basic tags từ audio đã generate. **Hỗ trợ chạy song song để tăng tốc.**

#### Chạy đơn lẻ (1 GPU hoặc CPU):
```bash
python benchmark/run_base_eval.py \
    --txt_path data/final_data_test.txt \
    --output_wavs_path benchmark/output_wavs/run1 \
    --result_path benchmark/results/base_eval.csv
```

#### Chạy song song (Khuyến nghị - Nhanh hơn nhiều):
```bash
# Chạy trên 4 GPUs (1 process per GPU)
bash benchmark/run_parallel_base_eval.sh \
    data/final_data_test.txt \
    benchmark/output_wavs/run1 \
    benchmark/results/base_eval.csv \
    "0,1,2,3"

# Hoặc chỉ dùng GPU 0 và 2
bash benchmark/run_parallel_base_eval.sh \
    data/final_data_test.txt \
    benchmark/output_wavs/run1 \
    benchmark/results/base_eval.csv \
    "0,2"
```

**Output CSV chứa:**
- `pred_pitch` - Cao độ giọng nói
- `pred_speech_monotony` - Độ đơn điệu
- `pred_speaking_rate` - Tốc độ nói
- `pred_age` - Tuổi dự đoán
- `pred_gender` - Giới tính dự đoán

---

### 2. UTMOS + WER Evaluation

Script `run_utmos_wer.py` đánh giá chất lượng audio (UTMOS) và độ chính xác văn bản (WER/CER).

**Đặc điểm:**
- UTMOS chạy song song (parallel thread) - rất nhanh
- WER/CER chạy tuần tự với Whisper large-v3-turbo

```bash
# Chạy cả UTMOS và WER
python benchmark/run_utmos_wer.py \
    --txt_path data/final_data_test.txt \
    --output_wavs_path benchmark/output_wavs/run1 \
    --result_path benchmark/results/utmos_wer.csv

# Chỉ chạy UTMOS (bỏ qua WER)
python benchmark/run_utmos_wer.py \
    --txt_path data/final_data_test.txt \
    --output_wavs_path benchmark/output_wavs/run1 \
    --result_path benchmark/results/utmos_wer.csv \
    --skip_wer

# Chỉ chạy WER (bỏ qua UTMOS)
python benchmark/run_utmos_wer.py \
    --txt_path data/final_data_test.txt \
    --output_wavs_path benchmark/output_wavs/run1 \
    --result_path benchmark/results/utmos_wer.csv \
    --skip_utmos
```

**Output CSV chứa:**
- `pred_utmos` - MOS Score (1-5)
- `pred_wer` - Word Error Rate
- `pred_cer` - Character Error Rate
- `pred_asr_text` - Văn bản ASR dự đoán

---

### 3. Emotion & Accent Evaluation

Script `run_emotion_accent.py` trích xuất emotion và accent từ audio đã generate.

```bash
python benchmark/run_emotion_accent.py \
    --txt_path data/final_data_test.txt \
    --output_wavs_path benchmark/output_wavs/run1 \
    --result_path benchmark/results/emotion_accent.csv
```

**Lưu ý:** Script này yêu cầu `vox-profile-release` library.

**Output CSV chứa:**
- `pred_emotion` - Cảm xúc (Anger, Happiness, Neutral, ...)
- `pred_accent` - Giọng địa phương (North America, English, ...)

---

### 4. Extract Groundtruth Tags

Để so sánh với groundtruth, sử dụng các script extract tương ứng:

#### 4.1. Groundtruth Basic Tags
```bash
python benchmark/extract_gt_tags.py \
    --txt_path data/final_data_test.txt \
    --output_csv benchmark/results/gt_tags.csv
```

#### 4.2. Groundtruth Emotion & Accent
```bash
python benchmark/extract_gt_emotion_accent.py
```
> **Note:** Script này cấu hình cứng đường dẫn trong `main()`. Sửa trực tiếp file nếu cần.

---

### 5. SECS (Speaker Embedding Cosine Similarity)

```bash
# Extract groundtruth embeddings
CUDA_VISIBLE_DEVICES=4 python secs.py \
    --txt_path data/captts_libritts-r.txt \
    --batch_size 64 \
    --output_file secs/gt_embs_libritts-r.pt

# Extract predicted embeddings
CUDA_VISIBLE_DEVICES=4 python secs.py \
    --txt_path data/captts_libritts-r.txt \
    --batch_size 64 \
    --output_file secs/pred_embs_libritts-r.pt \
    --output_wavs_path benchmark/output_wavs/captts
```

---

## 🔄 Workflow Khuyến Nghị

1. **Generate Audio** (Parallel):
   ```bash
   bash benchmark/run_parallel_inference.sh \
       data/test.txt output_wavs/run1 checkpoints/t3 "0,1,2,3"
   ```

2. **Base Evaluation** (Parallel):
   ```bash
   bash benchmark/run_parallel_base_eval.sh \
       data/test.txt output_wavs/run1 results/base_eval.csv "0,1,2,3"
   ```

3. **UTMOS + WER**:
   ```bash
   python benchmark/run_utmos_wer.py \
       --txt_path data/test.txt \
       --output_wavs_path output_wavs/run1 \
       --result_path results/utmos_wer.csv
   ```

4. **Emotion + Accent** (Optional):
   ```bash
   python benchmark/run_emotion_accent.py \
       --txt_path data/test.txt \
       --output_wavs_path output_wavs/run1 \
       --result_path results/emotion_accent.csv
   ```

5. **Merge Results** (nếu cần):
   ```python
   import pandas as pd
   
   df1 = pd.read_csv("results/base_eval.csv", sep="|")
   df2 = pd.read_csv("results/utmos_wer.csv", sep="|")
   df3 = pd.read_csv("results/emotion_accent.csv", sep="|")
   
   # Merge on pred_path
   df_final = df1.merge(df2, on="pred_path", how="outer")
   df_final = df_final.merge(df3, on="pred_path", how="outer")
   
   df_final.to_csv("results/final_results.csv", sep="|", index=False)
   ```

## SECS

```
python secs.py --txt_path /data1/speech/nhandt23/06_thang/instruct-tts-chatterbox/data/captts_libritts-r.txt --output_wavs_path /data1/speech/nhandt23/06_thang/parler-tts/output_wavs --output_file /data1/speech/nhandt23/06_thang/instruct-tts-chatterbox/benchmark/secs/parlertts_embs_libritts-r.pt --batch_size 32
```