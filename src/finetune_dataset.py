import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from dataclasses import field
import datasets
import librosa
import numpy as np
import torch
import torch.nn.functional as F
from chatterbox.models.s3tokenizer import S3_SR
from chatterbox.models.t3.modules.t3_config import T3Config
from chatterbox.tts import ChatterboxTTS, punc_norm
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
)

logger = logging.getLogger(__name__)


@dataclass
class DataArguments:
    dataset_dir: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to the directory containing audio files and text files. Used if dataset_name is not provided."
        },
    )
    metadata_file: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to a training metadata file. Used if dataset_name is not provided."
        },
    )
    eval_metadata_file: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to a validation metadata file. If not provided and do_eval=True, will split from metadata_file using eval_split_size."
        },
    )
    dataset_name: Optional[str] = field(
        default=None,
        metadata={
            "help": "The name of the dataset to use (via the Hugging Face datasets library)."
        },
    )
    dataset_config_name: Optional[str] = field(
        default=None,
        metadata={
            "help": "The configuration name of the dataset to use (via the Hugging Face datasets library)."
        },
    )
    train_split_name: str = field(
        default="train", metadata={"help": "The name of the training data set split."}
    )
    eval_split_name: Optional[str] = field(
        default="validation",
        metadata={"help": "The name of the evaluation data set split."},
    )
    text_column_name: str = field(
        default="text",
        metadata={"help": "The name of the text column in the HF dataset."},
    )
    audio_column_name: str = field(
        default="audio",
        metadata={"help": "The name of the audio column in the HF dataset."},
    )
    max_text_len: int = field(
        default=256,
        metadata={"help": "Maximum length of text tokens (including BOS/EOS)."},
    )
    max_speech_len: int = field(
        default=800,
        metadata={"help": "Maximum length of speech tokens (including BOS/EOS)."},
    )
    audio_prompt_duration_s: float = field(
        default=3.0,
        metadata={
            "help": "Duration of audio (from start) to use for T3 conditioning prompt tokens (in seconds)."
        },
    )
    eval_split_size: float = field(
        default=0.0005,
        metadata={
            "help": "Fraction of data to use for evaluation if splitting manually. Not used if dataset_name provides eval split."
        },
    )
    preprocessing_num_workers: Optional[int] = field(
        default=None,
        metadata={"help": "The number of processes to use for the preprocessing."},
    )
    ignore_verifications: bool = field(
        default=False, metadata={"help": "Set to true to ignore dataset verifications."}
    )

    # Instruction Prompt
    instruction_column_name: str = field(
        default="instruction",
        metadata={
            "help": "The name of the instruction/style column in the dataset. If missing, will use empty string."
        },
    )

    # Cache options (for faster data loading)
    use_cache: bool = field(
        default=False,
        metadata={
            "help": "Use pre-cached data instead of processing on-the-fly. Run scripts/preprocess_cache.py first."
        },
    )
    train_cache_dir: Optional[str] = field(
        default=None,
        metadata={
            "help": "Directory containing cached .pt files for training from preprocess_cache.py"
        },
    )
    eval_cache_dir: Optional[str] = field(
        default=None,
        metadata={
            "help": "Directory containing cached .pt files for evaluation. If not set, uses train_cache_dir."
        },
    )


# --- Dataset Class ---
class SpeechFineTuningDataset(Dataset):
    def __init__(
        self,
        data_args: DataArguments,
        chatterbox_model: ChatterboxTTS,
        t3_config: T3Config,
        hf_dataset: Union[datasets.Dataset, List[Dict[str, str]]],
        is_hf_format: bool,
    ):
        self.data_args = data_args
        self.chatterbox_model = chatterbox_model
        self.chatterbox_t3_config = t3_config
        self.dataset_source = hf_dataset
        self.is_hf_format = is_hf_format

        self.text_tokenizer = chatterbox_model.tokenizer
        self.speech_tokenizer = chatterbox_model.s3gen.tokenizer
        self.voice_encoder = chatterbox_model.ve

        print("Loading T5 Tokenizer for Instructions...")
        self.instruction_tokenizer = AutoTokenizer.from_pretrained(
            "google/flan-t5-large", use_fast=True
        )

        self.s3_sr = S3_SR
        self.enc_cond_audio_len_samples = int(
            data_args.audio_prompt_duration_s * self.s3_sr
        )

    def __len__(self):
        return len(self.dataset_source)

    def _load_audio_text_from_item(self, idx):
        instruction_text = ""

        if self.is_hf_format:
            item = self.dataset_source[idx]
            text = item[self.data_args.text_column_name]

            if self.data_args.instruction_column_name in item:
                val = item[self.data_args.instruction_column_name]
                if val is not None:
                    instruction_text = str(val)

            audio_data = item[self.data_args.audio_column_name]

            if isinstance(audio_data, str):
                wav_array, original_sr = librosa.load(audio_data, sr=None, mono=True)
            elif (
                isinstance(audio_data, dict)
                and "array" in audio_data
                and "sampling_rate" in audio_data
            ):
                wav_array = audio_data["array"]
                original_sr = audio_data["sampling_rate"]
            else:
                logger.error(
                    f"Unexpected audio data format for item {idx}: {type(audio_data)}. Skipping."
                )
                return None, None, None

            if not isinstance(wav_array, np.ndarray):
                logger.error(
                    f"Audio array is not numpy for item {idx}: {type(wav_array)}. Skipping."
                )
                return None, None, None

            if original_sr != self.s3_sr:
                wav_16k = librosa.resample(
                    wav_array, orig_sr=original_sr, target_sr=self.s3_sr
                )
            else:
                wav_16k = wav_array.copy()

            if wav_16k.ndim > 1:
                wav_16k = librosa.to_mono(wav_16k)
            if wav_16k.dtype != np.float32:
                wav_16k = wav_16k.astype(np.float32)

            item_info_for_log = f"Item {idx} (text: '{text[:30]}...', audio_len: {len(wav_16k)}, audio_dtype: {wav_16k.dtype})"

            return wav_16k, text, instruction_text
        else:
            item = self.dataset_source[idx]
            audio_path = item["audio"]
            text = item["text"]

            if "instruction" in item:
                instruction_text = item["instruction"]
            elif self.data_args.instruction_column_name in item:
                instruction_text = item[self.data_args.instruction_column_name]

            try:
                wav_16k, _ = librosa.load(audio_path, sr=self.s3_sr, mono=True)
                return wav_16k, text, instruction_text
            except Exception as e:
                logger.error(f"Error loading audio {audio_path}: {e}")
                return None, None, None

    def __getitem__(self, idx) -> Optional[Dict[str, Union[torch.Tensor, float]]]:
        wav_16k, text, instruction_text = self._load_audio_text_from_item(idx)
        if wav_16k is None or text is None or len(wav_16k) == 0:
            return None

        try:
            speaker_emb_np = self.voice_encoder.embeds_from_wavs(
                [wav_16k], sample_rate=self.s3_sr
            )
            speaker_emb = torch.from_numpy(speaker_emb_np[0])
        except Exception as e:
            logger.error(
                f"Error getting speaker embedding for item {idx}: {e}. Skipping."
            )
            return None

        normalized_text = punc_norm(text)
        raw_text_tokens = self.text_tokenizer.text_to_tokens(normalized_text).squeeze(0)
        text_tokens = F.pad(
            raw_text_tokens, (1, 0), value=self.chatterbox_t3_config.start_text_token
        )
        text_tokens = F.pad(
            text_tokens, (0, 1), value=self.chatterbox_t3_config.stop_text_token
        )
        if len(text_tokens) > self.data_args.max_text_len:
            text_tokens = text_tokens[: self.data_args.max_text_len - 1]
            text_tokens = torch.cat(
                [
                    text_tokens,
                    torch.tensor(
                        [self.chatterbox_t3_config.stop_text_token],
                        device=text_tokens.device,
                    ),
                ]
            )
        text_token_len = torch.tensor(len(text_tokens), dtype=torch.long)

        try:
            raw_speech_tokens_batch, speech_token_lengths_batch = (
                self.speech_tokenizer.forward([wav_16k])
            )
            if raw_speech_tokens_batch is None or speech_token_lengths_batch is None:
                logger.error(f"S3Tokenizer returned None for item {idx}. Skipping.")
                return None
            raw_speech_tokens = raw_speech_tokens_batch.squeeze(0)[
                : speech_token_lengths_batch.squeeze(0).item()
            ]
        except Exception as e:
            logger.error(f"Error getting speech tokens for item {idx}: {e}. Skipping.")
            return None

        speech_tokens = F.pad(
            raw_speech_tokens,
            (1, 0),
            value=self.chatterbox_t3_config.start_speech_token,
        )
        speech_tokens = F.pad(
            speech_tokens, (0, 1), value=self.chatterbox_t3_config.stop_speech_token
        )
        if len(speech_tokens) > self.data_args.max_speech_len:
            speech_tokens = speech_tokens[: self.data_args.max_speech_len - 1]
            speech_tokens = torch.cat(
                [
                    speech_tokens,
                    torch.tensor(
                        [self.chatterbox_t3_config.stop_speech_token],
                        device=speech_tokens.device,
                    ),
                ]
            )
        speech_token_len = torch.tensor(len(speech_tokens), dtype=torch.long)

        # Instruction
        instruction_input_ids = self.instruction_tokenizer(
            instruction_text,
            return_tensors="pt",
            truncation=True,
            max_length=1024,  # T5 max instruction length
            add_special_tokens=True,
        ).input_ids.squeeze(0)  # [Seq_Len]

        cond_audio_segment = wav_16k[: self.enc_cond_audio_len_samples]
        if len(cond_audio_segment) == 0:
            cond_prompt_speech_tokens = torch.zeros(
                self.chatterbox_t3_config.speech_cond_prompt_len, dtype=torch.long
            )
        else:
            try:
                cond_prompt_tokens_batch, _ = self.speech_tokenizer.forward(
                    [cond_audio_segment],
                    max_len=self.chatterbox_t3_config.speech_cond_prompt_len,
                )
                if cond_prompt_tokens_batch is None:
                    #  logger.error(f"S3Tokenizer returned None for cond_prompt for item {idx}. Using zeros.")
                    cond_prompt_speech_tokens = torch.zeros(
                        self.chatterbox_t3_config.speech_cond_prompt_len,
                        dtype=torch.long,
                    )
                else:
                    cond_prompt_speech_tokens = cond_prompt_tokens_batch.squeeze(0)
            except Exception as e:
                # logger.error(f"Error getting cond prompt tokens for item {idx}: {e}. Using zeros.")
                cond_prompt_speech_tokens = torch.zeros(
                    self.chatterbox_t3_config.speech_cond_prompt_len, dtype=torch.long
                )

        if (
            cond_prompt_speech_tokens.size(0)
            != self.chatterbox_t3_config.speech_cond_prompt_len
        ):
            current_len = cond_prompt_speech_tokens.size(0)
            target_len = self.chatterbox_t3_config.speech_cond_prompt_len
            if current_len > target_len:
                cond_prompt_speech_tokens = cond_prompt_speech_tokens[:target_len]
            else:
                cond_prompt_speech_tokens = F.pad(
                    cond_prompt_speech_tokens, (0, target_len - current_len), value=0
                )

        emotion_adv_scalar = 0.5
        emotion_adv_scalar_tensor = torch.tensor(emotion_adv_scalar, dtype=torch.float)

        return_dict = {
            "text_tokens": text_tokens.long(),
            "text_token_lens": text_token_len.long(),
            "speech_tokens": speech_tokens.long(),
            "speech_token_lens": speech_token_len.long(),
            "t3_cond_speaker_emb": speaker_emb.float(),
            "t3_cond_prompt_speech_tokens": cond_prompt_speech_tokens.long(),
            "t3_cond_emotion_adv": emotion_adv_scalar_tensor,
            "instruction_input_ids": instruction_input_ids.long(),
        }

        return return_dict


# --- Cached Dataset Class (Fast Loading) ---
class CachedSpeechDataset(Dataset):
    """
    Dataset that loads from pre-cached .pt files generated by scripts/preprocess_cache.py.
    This is 10-100x faster than SpeechFineTuningDataset since all expensive operations
    (audio loading, resampling, tokenization, embedding) are pre-computed.
    """

    def __init__(
        self,
        data_args: DataArguments,
        chatterbox_model: ChatterboxTTS,
        t3_config: T3Config,
        cache_dir: str,
    ):
        self.data_args = data_args
        self.chatterbox_t3_config = t3_config
        self.text_tokenizer = chatterbox_model.tokenizer

        # Load all cache batches
        cache_path = Path(cache_dir)
        if not cache_path.exists():
            raise ValueError(f"Cache directory not found: {cache_dir}")

        # Load cache metadata
        meta_path = cache_path / "cache_meta.pt"
        if meta_path.exists():
            self.cache_meta = torch.load(meta_path)
            logger.info(f"Loaded cache metadata: {self.cache_meta}")
        else:
            self.cache_meta = {}

        # Load all items from batch files
        self.items = []
        batch_files = sorted(cache_path.glob("cache_batch_*.pt"))
        logger.info(f"Loading cache from {len(batch_files)} batch files...")

        for batch_file in batch_files:
            batch_items = torch.load(batch_file)
            self.items.extend(batch_items)

        logger.info(f"Loaded {len(self.items)} items from cache")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx) -> Optional[Dict[str, Union[torch.Tensor, float]]]:
        item = self.items[idx]

        try:
            # Text tokenization (fast, ~1ms)
            normalized_text = punc_norm(item["text"])
            raw_text_tokens = self.text_tokenizer.text_to_tokens(
                normalized_text
            ).squeeze(0)
            text_tokens = F.pad(
                raw_text_tokens,
                (1, 0),
                value=self.chatterbox_t3_config.start_text_token,
            )
            text_tokens = F.pad(
                text_tokens, (0, 1), value=self.chatterbox_t3_config.stop_text_token
            )

            if len(text_tokens) > self.data_args.max_text_len:
                text_tokens = text_tokens[: self.data_args.max_text_len - 1]
                text_tokens = torch.cat(
                    [
                        text_tokens,
                        torch.tensor([self.chatterbox_t3_config.stop_text_token]),
                    ]
                )
            text_token_len = torch.tensor(len(text_tokens), dtype=torch.long)

            # Speech tokens (from cache)
            raw_speech_tokens = item["speech_tokens"]
            speech_tokens = F.pad(
                raw_speech_tokens,
                (1, 0),
                value=self.chatterbox_t3_config.start_speech_token,
            )
            speech_tokens = F.pad(
                speech_tokens, (0, 1), value=self.chatterbox_t3_config.stop_speech_token
            )

            if len(speech_tokens) > self.data_args.max_speech_len:
                speech_tokens = speech_tokens[: self.data_args.max_speech_len - 1]
                speech_tokens = torch.cat(
                    [
                        speech_tokens,
                        torch.tensor([self.chatterbox_t3_config.stop_speech_token]),
                    ]
                )
            speech_token_len = torch.tensor(len(speech_tokens), dtype=torch.long)

            # All other items directly from cache
            return_dict = {
                "text_tokens": text_tokens.long(),
                "text_token_lens": text_token_len.long(),
                "speech_tokens": speech_tokens.long(),
                "speech_token_lens": speech_token_len.long(),
                "t3_cond_speaker_emb": item["speaker_emb"].float(),
                "t3_cond_prompt_speech_tokens": item["cond_prompt_tokens"].long(),
                "t3_cond_emotion_adv": torch.tensor(0.5, dtype=torch.float),
                "instruction_input_ids": item["instruction_ids"].long(),
            }

            return return_dict

        except Exception as e:
            logger.error(f"Error loading cached item {idx}: {e}")
            return None


# --- Data Collator ---
@dataclass
class SpeechDataCollator:
    t3_config: T3Config  # Chatterbox T3Config
    text_pad_token_id: int
    speech_pad_token_id: int

    instruction_pad_token_id: int = 0

    def __call__(self, features: List[Optional[Dict[str, Any]]]) -> Dict[str, Any]:
        valid_features = [f for f in features if f is not None]

        if not valid_features:
            logger.warning(
                "SpeechDataCollator received no valid features. Returning empty batch."
            )
            return {}
        features = valid_features

        batch_size = len(features)
        text_tokens_list = [f["text_tokens"] for f in features]
        speech_tokens_list = [f["speech_tokens"] for f in features]
        max_text_len = max(len(t) for t in text_tokens_list)
        max_speech_len = max(len(t) for t in speech_tokens_list)

        # Pad text tokens
        padded_text_tokens = torch.stack(
            [
                F.pad(t, (0, max_text_len - len(t)), value=self.text_pad_token_id)
                for t in text_tokens_list
            ]
        )  # shape: (B, max_text_len)

        # Pad speech tokens
        padded_speech_tokens = torch.stack(
            [
                F.pad(s, (0, max_speech_len - len(s)), value=self.speech_pad_token_id)
                for s in speech_tokens_list
            ]
        )  # shape: (B, max_speech_len)

        # Collect lengths
        text_token_lens = torch.stack([f["text_token_lens"] for f in features])  # (B,)
        speech_token_lens = torch.stack(
            [f["speech_token_lens"] for f in features]
        )  # (B,)

        # Collect conditionals
        t3_cond_speaker_emb = torch.stack(
            [f["t3_cond_speaker_emb"] for f in features]
        )  # (B, D_speaker)
        t3_cond_prompt_speech_tokens = torch.stack(
            [f["t3_cond_prompt_speech_tokens"] for f in features]
        )  # (B, prompt_len)
        emotion_adv_scalars = torch.stack(
            [f["t3_cond_emotion_adv"] for f in features]
        )  # (B, 1, 1)
        t3_cond_emotion_adv = emotion_adv_scalars.view(batch_size, 1, 1)

        IGNORE_ID = -100
        prompt_len = self.t3_config.speech_cond_prompt_len

        # --- Build labels_text ---
        # Shift off BOS from padded_text_tokens: new length = max_text_len - 1
        shifted_text = padded_text_tokens[
            :, 1:
        ].contiguous()  # shape: (B, max_text_len - 1)
        T_text = shifted_text.size(1)

        # Mask positions t >= (text_len - 1)
        text_lens_minus_one = (text_token_lens - 1).clamp(min=0)  # (B,)
        arange_text = torch.arange(T_text, device=shifted_text.device)  # (T_text,)
        mask_pad_text = arange_text[None] >= text_lens_minus_one[:, None]  # (B, T_text)

        labels_text = shifted_text.clone()  # (B, T_text)
        labels_text[mask_pad_text] = IGNORE_ID  # set pad/beyond to -100

        # --- Build labels_speech ---
        # Shift off BOS from padded_speech_tokens: new length = max_speech_len - 1
        shifted_speech = padded_speech_tokens[
            :, 1:
        ].contiguous()  # shape: (B, max_speech_len - 1)
        T_speech = shifted_speech.size(1)

        # Mask positions t >= (speech_len - 1)
        speech_lens_minus_one = (speech_token_lens - 1).clamp(min=0)  # (B,)
        arange_speech = torch.arange(
            T_speech, device=shifted_speech.device
        )  # (T_speech,)
        mask_pad_speech = (
            arange_speech[None] >= speech_lens_minus_one[:, None]
        )  # (B, T_speech)

        # Mask positions t < prompt_len
        mask_prompt = (
            arange_speech[None] < prompt_len
        )  # (1, T_speech) -> broadcast to (B, T_speech)
        mask_prompt = mask_prompt.expand(batch_size, T_speech)

        # Combine masks
        mask_speech_total = mask_pad_speech | mask_prompt  # (B, T_speech)

        labels_speech = shifted_speech.clone()  # (B, T_speech)
        labels_speech[mask_speech_total] = IGNORE_ID  # set prompt & pad to -100

        # Pad Instruction Tokens
        instruction_list = [f["instruction_input_ids"] for f in features]
        max_instr_len = max(len(t) for t in instruction_list)

        if max_instr_len == 0:
            max_instr_len = 1

        padded_instruction_ids = torch.stack(
            [
                F.pad(
                    t, (0, max_instr_len - len(t)), value=self.instruction_pad_token_id
                )
                for t in instruction_list
            ]
        )

        instruction_attention_mask = (
            padded_instruction_ids != self.instruction_pad_token_id
        ).long()

        return {
            "text_tokens": padded_text_tokens,
            "text_token_lens": text_token_lens,
            "speech_tokens": padded_speech_tokens,
            "speech_token_lens": speech_token_lens,
            "t3_cond_speaker_emb": t3_cond_speaker_emb,
            "t3_cond_prompt_speech_tokens": t3_cond_prompt_speech_tokens,
            "t3_cond_emotion_adv": t3_cond_emotion_adv,
            "labels_text": labels_text,  # (B, max_text_len - 1) masked with -100
            "labels_speech": labels_speech,  # (B, max_speech_len - 1) masked with -100
            "instruction_input_ids": padded_instruction_ids,
            "instruction_attention_mask": instruction_attention_mask,
        }
