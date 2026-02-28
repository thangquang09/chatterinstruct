import argparse
import csv
import logging
import os
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union, Any

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import librosa
import numpy as np
from dotenv import load_dotenv
from torch.utils.tensorboard import SummaryWriter

from transformers import (
    HfArgumentParser,
    EarlyStoppingCallback,
    set_seed,
    TrainerCallback,
    Trainer,
    PretrainedConfig,
    AutoTokenizer,
)
from transformers import TrainingArguments as HfTrainingArguments
from datasets import load_dataset, DatasetDict, VerificationMode, Audio
import datasets

from chatterbox.tts import ChatterboxTTS, Conditionals, punc_norm, REPO_ID
from chatterbox.models.t3.t3 import T3, T3Cond
from chatterbox.models.t3.modules.t3_config import T3Config

from chatterbox.models.t3.modules.instruction_mapper_slice import InstructionMapper
from chatterbox.models.s3tokenizer import S3_SR, SPEECH_VOCAB_SIZE
from chatterbox.models.s3gen import S3GEN_SR


from finetune_dataset import (
    SpeechFineTuningDataset,
    CachedSpeechDataset,
    SpeechDataCollator,
)

from utils import log_params

os.environ["TOKENIZERS_PARALLELISM"] = "false"


logger = logging.getLogger(__name__)

load_dotenv()


# --- Custom Training Arguments ---
@dataclass
class CustomTrainingArguments(HfTrainingArguments):
    early_stopping_patience: Optional[int] = field(
        default=None,
        metadata={
            "help": "Enable early stopping with specified patience. Default: None (disabled)."
        },
    )


# --- Argument Classes (ModelArguments, DataArguments) ---
@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to pretrained model or model identifier from huggingface.co/models"
        },
    )
    local_model_dir: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to local directory containing ve.safetensors, t3_cfg.safetensors, etc. Overrides model_name_or_path for loading."
        },
    )
    cache_dir: Optional[str] = field(
        default=None,
        metadata={
            "help": "Where do you want to store the pretrained models downloaded from huggingface.co"
        },
    )
    freeze_voice_encoder: bool = field(
        default=True, metadata={"help": "Freeze the Voice Encoder."}
    )
    freeze_s3gen: bool = field(
        default=True,
        metadata={"help": "Freeze the S3Gen model (speech token to waveform)."},
    )
    mapper_ckpt_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to trained InstructionMapper checkpoint (.pt file containing 'encoder' and 'mapper' keys). Required for instruction-only training."
        },
    )
    instruction_dropout_prob: float = field(
        default=0.5,
        metadata={
            "help": "Probability of using instruction-only mode (mapper predicts SpkEmb, prompt=zeros). Default: 0.5 (50/50 split)."
        },
    )
    freeze_t3: bool = field(
        default=False,
        metadata={
            "help": "Freeze T3 backbone (Llama layers), only train AdaRMSNorm adapters. Recommended for small datasets to avoid catastrophic forgetting."
        },
    )
    resume_t3_ckpt_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to a previously finetuned T3 checkpoint directory (containing t3_cfg.safetensors). Used to continue training from a prior finetuning run."
        },
    )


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


# --- Model Wrapper ---
class T3ForFineTuning(torch.nn.Module):
    def __init__(
        self,
        t3_model: T3,
        chatterbox_t3_config: T3Config,
        mapper: Optional[InstructionMapper] = None,
        instruction_dropout_prob: float = 0.5,
    ):
        super().__init__()
        self.t3 = t3_model
        self.chatterbox_t3_config = chatterbox_t3_config
        self.mapper = mapper
        self.instruction_dropout_prob = instruction_dropout_prob

        class HFCompatibleConfig(PretrainedConfig):
            model_type = "chatterbox_t3_finetune"

            def __init__(self, **kwargs):
                super().__init__(**kwargs)

        hf_config_instance = HFCompatibleConfig()
        hf_config_instance.llama_config_name = chatterbox_t3_config.llama_config_name
        hf_config_instance.text_tokens_dict_size = (
            chatterbox_t3_config.text_tokens_dict_size
        )
        hf_config_instance.speech_tokens_dict_size = (
            chatterbox_t3_config.speech_tokens_dict_size
        )
        hf_config_instance.max_text_tokens = chatterbox_t3_config.max_text_tokens
        hf_config_instance.max_speech_tokens = chatterbox_t3_config.max_speech_tokens
        hf_config_instance.speech_cond_prompt_len = (
            chatterbox_t3_config.speech_cond_prompt_len
        )
        hf_config_instance.start_text_token = chatterbox_t3_config.start_text_token
        hf_config_instance.stop_text_token = chatterbox_t3_config.stop_text_token
        hf_config_instance.start_speech_token = chatterbox_t3_config.start_speech_token
        hf_config_instance.stop_speech_token = chatterbox_t3_config.stop_speech_token
        self.config = hf_config_instance

        self._debug_step_count = 0

    def forward(
        self,
        text_tokens,
        text_token_lens,
        speech_tokens,
        speech_token_lens,
        t3_cond_speaker_emb,
        t3_cond_prompt_speech_tokens,
        t3_cond_emotion_adv,
        labels_text=None,
        labels_speech=None,
        instruction_input_ids=None,
        instruction_attention_mask=None,
    ):
        B = t3_cond_speaker_emb.shape[0]
        device = t3_cond_speaker_emb.device

        # ============ 50/50 Mixing Strategy ============
        # Clone inputs to avoid in-place modifications
        final_speaker_emb = t3_cond_speaker_emb.clone()
        final_prompt_tokens = t3_cond_prompt_speech_tokens.clone()
        final_instruction_ids = instruction_input_ids
        final_instruction_mask = (
            instruction_attention_mask.clone()
            if instruction_attention_mask is not None
            else None
        )

        # ============ Smart Instruction Mode Logic ============
        # - Training: Use random mixing based on instruction_dropout_prob
        # - Evaluation: If instruction_dropout_prob >= 1.0, use 100% instruction mode
        #               Otherwise, use 100% audio mode (original behavior)

        use_instruction_mode = self.mapper is not None and (
            self.training  # Always apply during training
            or self.instruction_dropout_prob
            >= 1.0  # During eval, only if 100% instruction mode
        )

        if use_instruction_mode and instruction_input_ids is not None:
            if self.training:
                # Training: Random assignment per sample
                use_instruction = (
                    torch.rand(B, device=device) < self.instruction_dropout_prob
                )  # [B]
            else:
                # Evaluation with 100% instruction mode: All samples use instruction
                use_instruction = torch.ones(B, dtype=torch.bool, device=device)

            # --- Process Instruction-Only samples ---
            if use_instruction.any():
                instr_indices = use_instruction.nonzero(as_tuple=True)[0]

                # Get style_emb via InstructionEncoder (frozen, use mapper's query/attn)
                with torch.no_grad():
                    style_emb = self.t3.instr_encoder(
                        instruction_input_ids[instr_indices].to(device),
                        instruction_attention_mask[instr_indices].to(device)
                        if instruction_attention_mask is not None
                        else None,
                        use_for="mapper",
                    )
                    # Mapper inference -> predict SpkEmb
                    pred_spk, _ = self.mapper.inference(style_emb)

                # Replace GT SpkEmb with predicted SpkEmb
                final_speaker_emb[instr_indices] = pred_spk.to(final_speaker_emb.dtype)
                # Zero out prompt tokens (no reference audio)
                final_prompt_tokens[instr_indices] = 0

            # --- Process Audio-Only samples (only during training with mixed mode) ---
            if self.training and (~use_instruction).any():
                audio_indices = (~use_instruction).nonzero(as_tuple=True)[0]

                # Mask instruction for these samples (set attention_mask to 0)
                if final_instruction_mask is not None:
                    final_instruction_mask[audio_indices] = 0

        # ============ Build T3Cond ============
        current_t3_cond = T3Cond(
            speaker_emb=final_speaker_emb,
            cond_prompt_speech_tokens=final_prompt_tokens,
            cond_prompt_speech_emb=None,
            emotion_adv=t3_cond_emotion_adv,
        ).to(device=self.t3.device)

        # Debug logging
        if self._debug_step_count < 3:
            logger.info(f"[DEBUG] Step {self._debug_step_count}: Checking inputs...")
            logger.info(
                f"[DEBUG] text_tokens: shape={text_tokens.shape}, device={text_tokens.device}, dtype={text_tokens.dtype}"
            )
            logger.info(
                f"[DEBUG] speech_tokens: shape={speech_tokens.shape}, device={speech_tokens.device}, dtype={speech_tokens.dtype}"
            )
            logger.info(
                f"[DEBUG] final_speaker_emb: shape={final_speaker_emb.shape}, has_nan={torch.isnan(final_speaker_emb).any().item()}"
            )
            if final_instruction_ids is not None:
                logger.info(
                    f"[DEBUG] instruction_input_ids: shape={final_instruction_ids.shape}, device={final_instruction_ids.device}"
                )

        loss_text, loss_speech, speech_logits = self.t3.loss(
            t3_cond=current_t3_cond,
            text_tokens=text_tokens,
            text_token_lens=text_token_lens,
            speech_tokens=speech_tokens,
            speech_token_lens=speech_token_lens,
            labels_text=labels_text,
            labels_speech=labels_speech,
            instruction_input_ids=final_instruction_ids,
            instruction_attention_mask=final_instruction_mask,
        )

        total_loss = loss_text + loss_speech

        # Debug logging (only on first few steps)
        if self._debug_step_count < 3:
            logger.info(
                f"[DEBUG] Step {self._debug_step_count}: loss_text={loss_text.item():.6f}, loss_speech={loss_speech.item():.6f}, total_loss={total_loss.item():.6f}"
            )
            logger.info(
                f"[DEBUG] labels_text valid tokens: {(labels_text != -100).sum().item()}, labels_speech valid tokens: {(labels_speech != -100).sum().item()}"
            )
            logger.info(
                f"[DEBUG] speech_logits has_nan: {torch.isnan(speech_logits).any().item()}, has_inf: {torch.isinf(speech_logits).any().item()}"
            )
            self._debug_step_count += 1

        # Return loss and logits in format Trainer expects
        # For HuggingFace Trainer to compute eval_loss, we need to return an object with .loss attribute
        from transformers.modeling_outputs import CausalLMOutputWithPast

        return CausalLMOutputWithPast(
            loss=total_loss,
            logits=speech_logits,  # Using speech logits as primary output
        )


# --- Custom Trainer for T3 (to ensure eval_loss is properly computed) ---
class T3Trainer(Trainer):
    """
    Custom Trainer that ensures eval_loss is properly computed and returned.
    """

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        """
        Override compute_loss to handle our custom model output.
        """
        outputs = model(**inputs)
        loss = outputs.loss

        return (loss, outputs) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """
        Override prediction_step to properly extract loss during evaluation.
        This ensures eval_loss is available in metrics.
        """
        inputs = self._prepare_inputs(inputs)

        with torch.no_grad():
            outputs = model(**inputs)
            loss = outputs.loss

            if loss is not None:
                loss = loss.mean().detach()

        # Return (loss, logits, labels)
        # For our use case, we mainly care about loss
        return (loss, None, None)


trainer_instance: Optional[Trainer] = None


def main():
    global trainer_instance

    parser = HfArgumentParser((ModelArguments, DataArguments, CustomTrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Force ddp_find_unused_parameters=True to handle the custom freezing/unfreezing logic
    # This prevents "Encountered gradient which is undefined" errors in DDP
    training_args.ddp_find_unused_parameters = True

    # FIX: Set ddp_broadcast_buffers=False to avoid buffer sync issues with frozen params
    # This is important when some modules are frozen and have buffers
    if hasattr(training_args, 'ddp_broadcast_buffers'):
        training_args.ddp_broadcast_buffers = False

    # FIX: Reduce bucket size for better gradient sync with partially frozen models
    if hasattr(training_args, 'ddp_bucket_cap_mb'):
        training_args.ddp_bucket_cap_mb = 25

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO if training_args.local_rank in [-1, 0] else logging.WARN,
    )
    logger.info("Training/evaluation parameters %s", training_args)
    logger.info("Model parameters %s", model_args)
    logger.info("Data parameters %s", data_args)
    set_seed(training_args.seed)

    logger.info("Loading ChatterboxTTS model...")

    original_model_dir_for_copy: Optional[Path] = None
    if model_args.local_model_dir:
        logger.info(f"Loading model from local directory: {model_args.local_model_dir}")
        local_dir_path = Path(model_args.local_model_dir)
        chatterbox_model = ChatterboxTTS.from_local(
            ckpt_dir=str(local_dir_path), device="cpu"
        )
        original_model_dir_for_copy = local_dir_path
    else:
        repo_to_download = model_args.model_name_or_path or REPO_ID
        logger.info(f"Loading model from Hugging Face Hub: {repo_to_download}")
        download_dir = Path(training_args.output_dir) / "pretrained_model_download"
        download_dir.mkdir(parents=True, exist_ok=True)
        files_to_download = [
            "ve.safetensors",
            "t3_cfg.safetensors",
            "s3gen.safetensors",
            "tokenizer.json",
        ]

        from huggingface_hub import hf_hub_download as hf_download
        import torch.distributed as dist

        # ============ DDP: Only rank 0 downloads, others wait ============
        is_distributed = dist.is_initialized()
        is_main_process = (not is_distributed) or (dist.get_rank() == 0)

        if is_main_process:
            logger.info("[DDP] Rank 0: Downloading model files from HuggingFace...")
            for f in files_to_download:
                try:
                    hf_download(
                        repo_id=repo_to_download,
                        filename=f,
                        local_dir=download_dir,
                        local_dir_use_symlinks=False,
                        cache_dir=model_args.cache_dir,
                    )
                except Exception as e:
                    logger.warning(
                        f"Could not download {f} from {repo_to_download}: {e}."
                    )

            try:
                hf_download(
                    repo_id=repo_to_download,
                    filename="conds.pt",
                    local_dir=download_dir,
                    local_dir_use_symlinks=False,
                    cache_dir=model_args.cache_dir,
                )
            except:
                logger.info(
                    "conds.pt not found on Hub or failed to download for this model."
                )

        # All ranks wait for rank 0 to finish downloading
        if is_distributed:
            logger.info(
                f"[DDP] Rank {dist.get_rank()}: Waiting at barrier for model download..."
            )
            dist.barrier()
            logger.info(
                f"[DDP] Rank {dist.get_rank()}: Barrier passed, loading model..."
            )

        chatterbox_model = ChatterboxTTS.from_local(ckpt_dir=download_dir, device="cpu")
        original_model_dir_for_copy = download_dir

    t3_model = chatterbox_model.t3

    # ============ Resume from Previously Finetuned T3 Checkpoint (Optional) ============
    if model_args.resume_t3_ckpt_path:
        resume_path = Path(model_args.resume_t3_ckpt_path)
        t3_safetensor_path = resume_path / "t3_cfg.safetensors"

        if not t3_safetensor_path.exists():
            raise ValueError(
                f"Cannot resume: t3_cfg.safetensors not found in {resume_path}. "
                f"Make sure --resume_t3_ckpt_path points to a valid finetuned T3 checkpoint directory."
            )

        logger.info(f"Resuming from finetuned T3 checkpoint: {t3_safetensor_path}")
        from safetensors.torch import load_file as load_safetensors

        finetuned_weights = load_safetensors(t3_safetensor_path)

        # Load finetuned weights with strict=False (checkpoint may not include frozen T5 weights)
        missing_keys, unexpected_keys = t3_model.load_state_dict(
            finetuned_weights, strict=False
        )

        # Log loading results
        loaded_keys = len(finetuned_weights)
        logger.info(f"  -> Loaded {loaded_keys} keys from finetuned checkpoint")
        if missing_keys:
            # Filter out expected missing keys (T5 weights not saved in checkpoint)
            truly_missing = [
                k
                for k in missing_keys
                if not k.startswith("instr_encoder.t5.")
                and not k.startswith("instr_encoder.query")
                and not k.startswith("instr_encoder.attn")
            ]
            if truly_missing:
                logger.warning(
                    f"  -> Missing keys (may need attention): {truly_missing[:10]}..."
                )
            else:
                logger.info(
                    f"  -> Missing keys are expected frozen T5/mapper weights ({len(missing_keys)} keys)"
                )
        if unexpected_keys:
            logger.warning(
                f"  -> Unexpected keys in checkpoint: {unexpected_keys[:10]}..."
            )

        logger.info(
            "Successfully loaded finetuned T3 weights. Continuing training from this checkpoint."
        )
    chatterbox_t3_config_instance = t3_model.hp

    if model_args.freeze_voice_encoder:
        for param in chatterbox_model.ve.parameters():
            param.requires_grad = False
        logger.info("Voice Encoder frozen.")
    if model_args.freeze_s3gen:
        for param in chatterbox_model.s3gen.parameters():
            param.requires_grad = False
        logger.info("S3Gen model frozen.")

    # ============ Load InstructionMapper (if provided) ============
    instruction_mapper = None
    if model_args.mapper_ckpt_path:
        logger.info(f"Loading InstructionMapper from: {model_args.mapper_ckpt_path}")
        mapper_ckpt = torch.load(model_args.mapper_ckpt_path, map_location="cpu")

        # Initialize and load Mapper
        instruction_mapper = InstructionMapper()
        instruction_mapper.load_state_dict(mapper_ckpt["mapper"])
        instruction_mapper.eval()
        for p in instruction_mapper.parameters():
            p.requires_grad = False
        logger.info("InstructionMapper loaded and frozen.")

        # Load InstructionEncoder weights from same checkpoint
        if hasattr(t3_model, "instr_encoder") and "encoder" in mapper_ckpt:
            # Verify what keys we're loading
            encoder_keys = list(mapper_ckpt["encoder"].keys())
            adapter_keys = [k for k in encoder_keys if not k.startswith("t5.")]
            t5_keys = [k for k in encoder_keys if k.startswith("t5.")]
            logger.info(
                f"  -> Mapper Encoder checkpoint contains: {len(t5_keys)} T5 keys, {len(adapter_keys)} adapter keys"
            )
            logger.info(f"  -> Adapter keys: {adapter_keys}")

            # Load with strict=False (T5 weights already loaded from HF, we only need adapters)
            missing, unexpected = t3_model.instr_encoder.load_state_dict(
                mapper_ckpt["encoder"], strict=False
            )
            if missing:
                logger.warning(
                    f"  -> Missing keys (OK if these are new): {missing[:5]}..."
                )
            logger.info("InstructionEncoder weights loaded from Mapper checkpoint.")

            # VERIFY: Check that adapter weights differ from default init
            if hasattr(t3_model.instr_encoder, "query"):
                query_norm = t3_model.instr_encoder.query.data.norm().item()
                logger.info(
                    f"  -> [VERIFY] InstructionEncoder.query L2 norm: {query_norm:.4f} (should be non-zero)"
                )
            if hasattr(t3_model.instr_encoder, "attn"):
                attn_out_norm = (
                    t3_model.instr_encoder.attn.out_proj.weight.data.norm().item()
                )
                logger.info(
                    f"  -> [VERIFY] InstructionEncoder.attn.out_proj L2 norm: {attn_out_norm:.4f}"
                )

            # ============ style_query/style_attn ============
            # These will train from random init (not copied from mapper)
            # User has sufficient data for training from scratch
            if hasattr(t3_model.instr_encoder, "style_query"):
                style_q_norm = t3_model.instr_encoder.style_query.data.norm().item()
                logger.info(
                    f"  -> style_query will train from random init (L2 norm: {style_q_norm:.4f})"
                )
            if hasattr(t3_model.instr_encoder, "style_attn"):
                style_a_norm = (
                    t3_model.instr_encoder.style_attn.out_proj.weight.data.norm().item()
                )
                logger.info(
                    f"  -> style_attn will train from random init (L2 norm: {style_a_norm:.4f})"
                )

    # ============ Set T3 Trainable Parameters ============
    if model_args.freeze_t3:
        # Freeze ALL T3 parameters first
        for param in t3_model.parameters():
            param.requires_grad = False
        logger.info("T3 backbone FROZEN (--freeze_t3 enabled).")

        # Unfreeze ONLY AdaRMSNorm Adapters
        adapter_params = 0
        if hasattr(t3_model, "tfmr") and hasattr(t3_model.tfmr, "layers"):
            for layer in t3_model.tfmr.layers:
                if hasattr(layer, "input_adapter"):
                    for param in layer.input_adapter.parameters():
                        param.requires_grad = True
                        adapter_params += param.numel()
                if hasattr(layer, "post_attention_adapter"):
                    for param in layer.post_attention_adapter.parameters():
                        param.requires_grad = True
                        adapter_params += param.numel()
        logger.info(
            f"AdaRMSNorm Adapters UNFROZEN ({adapter_params:,} trainable params)."
        )
    else:
        # Original behavior: train full T3
        for param in t3_model.parameters():
            param.requires_grad = True
        logger.info("T3 model set to FULLY trainable (--freeze_t3 disabled).")

    # ============ Freeze InstructionEncoder - Except style_query/style_attn ============
    # Freeze T5, query, attn (mapper weights), but train style_query/style_attn (T3 weights)
    if hasattr(t3_model, "instr_encoder"):
        for param in t3_model.instr_encoder.parameters():
            param.requires_grad = False
        instr_enc_params = sum(p.numel() for p in t3_model.instr_encoder.parameters())
        logger.info(f"InstructionEncoder frozen ({instr_enc_params:,} params).")

        # UNFREEZE style_query and style_attn for T3 training
        style_trainable = 0
        if hasattr(t3_model.instr_encoder, "style_query"):
            t3_model.instr_encoder.style_query.requires_grad = True
            style_trainable += t3_model.instr_encoder.style_query.numel()
            logger.info("  -> style_query UNFROZEN (trainable)")

        if hasattr(t3_model.instr_encoder, "style_attn"):
            for param in t3_model.instr_encoder.style_attn.parameters():
                param.requires_grad = True
                style_trainable += param.numel()
            logger.info("  -> style_attn UNFROZEN (trainable)")

        if style_trainable > 0:
            logger.info(f"  -> Total style_* trainable params: {style_trainable:,}")

        # FIX SAFETENSORS ERROR: Unshare weights between t5.shared and t5.encoder.embed_tokens
        # Safetensors does not allow shared tensors. Since we freeze this anyway, cloning is safe.
        if hasattr(t3_model.instr_encoder, "t5"):
            t5_model = t3_model.instr_encoder.t5
            if (
                hasattr(t5_model, "shared")
                and hasattr(t5_model, "encoder")
                and hasattr(t5_model.encoder, "embed_tokens")
            ):
                if (
                    t5_model.shared.weight.data_ptr()
                    == t5_model.encoder.embed_tokens.weight.data_ptr()
                ):
                    logger.info("Unsharing T5 weights to fix Safetensors saving...")
                    t5_model.shared.weight = torch.nn.Parameter(
                        t5_model.shared.weight.clone()
                    )
                    t5_model.shared.weight.requires_grad = (
                        False  # Ensure it remains frozen
                    )

    # ============ Log Trainable Parameters Breakdown ============
    log_params(t3_model)

    logger.info("Loading and processing dataset...")
    raw_datasets = DatasetDict()
    verification_mode = (
        VerificationMode.NO_CHECKS
        if data_args.ignore_verifications
        else VerificationMode.BASIC_CHECKS
    )

    train_hf_dataset: Union[datasets.Dataset, List[Dict[str, str]]]
    eval_hf_dataset: Optional[Union[datasets.Dataset, List[Dict[str, str]]]] = None

    if data_args.dataset_name:
        logger.info(
            f"Loading dataset '{data_args.dataset_name}' from Hugging Face Hub."
        )
        raw_datasets_loaded = load_dataset(  # Use a different var name to avoid conflict with outer raw_datasets
            data_args.dataset_name,
            data_args.dataset_config_name,
            cache_dir=model_args.cache_dir,
            verification_mode=verification_mode,
            # trust_remote_code=True # If dataset script requires it
        )
        if data_args.train_split_name not in raw_datasets_loaded:
            raise ValueError(
                f"Train split '{data_args.train_split_name}' not found. Available: {list(raw_datasets_loaded.keys())}"
            )
        train_hf_dataset = raw_datasets_loaded[data_args.train_split_name]

        if training_args.do_eval:
            if (
                data_args.eval_split_name
                and data_args.eval_split_name in raw_datasets_loaded
            ):
                eval_hf_dataset = raw_datasets_loaded[data_args.eval_split_name]
            elif "validation" in raw_datasets_loaded:
                eval_hf_dataset = raw_datasets_loaded["validation"]
            elif "test" in raw_datasets_loaded:
                eval_hf_dataset = raw_datasets_loaded["test"]
            elif (
                data_args.eval_split_size > 0 and len(train_hf_dataset) > 1
            ):  # Ensure dataset is splittable
                logger.info(
                    f"Splitting train dataset for evaluation with ratio {data_args.eval_split_size}"
                )
                split_dataset = train_hf_dataset.train_test_split(
                    test_size=data_args.eval_split_size, seed=training_args.seed
                )
                train_hf_dataset, eval_hf_dataset = (
                    split_dataset["train"],
                    split_dataset["test"],
                )
                logger.info(f"Evaluation set size: {len(eval_hf_dataset)}")
            else:
                logger.warning(
                    "Evaluation requested but no eval split found/configured or train dataset too small to split. Skipping eval dataset."
                )
        is_hf_format_train, is_hf_format_eval = True, True
    else:
        all_files = []
        if data_args.metadata_file:
            metadata_path = Path(data_args.metadata_file)
            dataset_root = metadata_path.parent
            with open(metadata_path, "r", encoding="utf-8") as f:
                reader = csv.reader(f, delimiter="|")
                for line_idx, parts in enumerate(reader):
                    if not parts:
                        continue

                    if len(parts) >= 2:
                        audio_file = parts[0]
                        text = parts[1]

                        instruction = parts[2] if len(parts) > 2 else ""

                        audio_path = (
                            Path(audio_file)
                            if Path(audio_file).is_absolute()
                            else dataset_root / audio_file
                        )
                        if audio_path.exists():
                            all_files.append(
                                {
                                    "audio": str(audio_path),
                                    "text": text,
                                    "instruction": instruction,
                                }
                            )
                        else:
                            logger.warning(
                                f"Audio file not found: {audio_path} (line {line_idx + 1}). Skipping."
                            )
                    else:
                        logger.warning(
                            f"Skipping malformed line in metadata (line {line_idx + 1}): {parts}"
                        )
        elif data_args.dataset_dir:
            dataset_path = Path(data_args.dataset_dir)
            for audio_file_path in dataset_path.rglob("*.wav"):
                text_file_path = audio_file_path.with_suffix(".txt")
                if text_file_path.exists():
                    with open(text_file_path, "r", encoding="utf-8") as f:
                        text = f.read().strip()
                    all_files.append({"audio": str(audio_file_path), "text": text})
        if not all_files:
            raise ValueError(
                "No data files found from local paths. Check dataset_dir or metadata_file."
            )
        np.random.shuffle(all_files)
        train_hf_dataset = all_files  # type: ignore

        # ============ Handle Validation Data ============
        if training_args.do_eval:
            if data_args.eval_metadata_file:
                # Load validation data from separate file
                eval_files = []
                eval_metadata_path = Path(data_args.eval_metadata_file)
                eval_dataset_root = eval_metadata_path.parent
                with open(eval_metadata_path, "r", encoding="utf-8") as f:
                    reader = csv.reader(f, delimiter="|")
                    for line_idx, parts in enumerate(reader):
                        if not parts:
                            continue
                        if len(parts) >= 2:
                            audio_file = parts[0]
                            text = parts[1]
                            instruction = parts[2] if len(parts) > 2 else ""
                            audio_path = (
                                Path(audio_file)
                                if Path(audio_file).is_absolute()
                                else eval_dataset_root / audio_file
                            )
                            if audio_path.exists():
                                eval_files.append(
                                    {
                                        "audio": str(audio_path),
                                        "text": text,
                                        "instruction": instruction,
                                    }
                                )
                            else:
                                logger.warning(
                                    f"Eval audio file not found: {audio_path} (line {line_idx + 1}). Skipping."
                                )
                        else:
                            logger.warning(
                                f"Skipping malformed line in eval metadata (line {line_idx + 1}): {parts}"
                            )
                if eval_files:
                    eval_hf_dataset = eval_files
                    logger.info(
                        f"Loaded {len(eval_files)} samples from eval_metadata_file: {data_args.eval_metadata_file}"
                    )
                else:
                    logger.warning(
                        "No valid samples found in eval_metadata_file. Skipping evaluation."
                    )
            elif data_args.eval_split_size > 0 and len(all_files) > 1:
                # Fall back to splitting from training data
                split_idx = int(len(all_files) * (1 - data_args.eval_split_size))
                if split_idx == 0:
                    split_idx = 1
                if split_idx == len(all_files):
                    split_idx = len(all_files) - 1
                train_hf_dataset, eval_hf_dataset = (
                    all_files[:split_idx],
                    all_files[split_idx:],
                )
                logger.info(
                    f"Split training data: {len(train_hf_dataset)} train, {len(eval_hf_dataset)} eval"
                )

        is_hf_format_train, is_hf_format_eval = False, False

    # ============ Create Datasets ============
    if data_args.use_cache and data_args.train_cache_dir:
        # Use cached data (10-100x faster)
        logger.info(f"Using CACHED data from: {data_args.train_cache_dir}")
        train_dataset = CachedSpeechDataset(
            data_args,
            chatterbox_model,
            chatterbox_t3_config_instance,
            cache_dir=data_args.train_cache_dir,
        )

        eval_dataset = None
        if training_args.do_eval:
            eval_cache = data_args.eval_cache_dir or data_args.train_cache_dir
            if data_args.eval_cache_dir:
                logger.info(f"Using CACHED eval data from: {eval_cache}")
                eval_dataset = CachedSpeechDataset(
                    data_args,
                    chatterbox_model,
                    chatterbox_t3_config_instance,
                    cache_dir=eval_cache,
                )
            else:
                logger.warning(
                    "No eval_cache_dir specified. Using train cache for eval (not recommended)."
                )
                eval_dataset = train_dataset
    else:
        # Original on-the-fly processing
        train_dataset = SpeechFineTuningDataset(
            data_args,
            chatterbox_model,
            chatterbox_t3_config_instance,
            train_hf_dataset,
            is_hf_format_train,
        )

        eval_dataset = None
        if eval_hf_dataset and training_args.do_eval:
            eval_dataset = SpeechFineTuningDataset(
                data_args,
                chatterbox_model,
                chatterbox_t3_config_instance,
                eval_hf_dataset,
                is_hf_format_eval,
            )

    data_collator = SpeechDataCollator(
        chatterbox_t3_config_instance,
        chatterbox_t3_config_instance.stop_text_token,
        chatterbox_t3_config_instance.stop_speech_token,
    )

    hf_trainable_model = T3ForFineTuning(
        t3_model,
        chatterbox_t3_config_instance,
        mapper=instruction_mapper,
        instruction_dropout_prob=model_args.instruction_dropout_prob,
    )

    callbacks = []
    if (
        training_args.early_stopping_patience is not None
        and training_args.early_stopping_patience > 0
    ):
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=training_args.early_stopping_patience
            )
        )

    trainer_instance = T3Trainer(
        model=hf_trainable_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        callbacks=callbacks if callbacks else None,
    )

    if training_args.label_names is None:
        trainer_instance.label_names = ["labels"]

    if training_args.do_train:
        logger.info("*** Training T3 model ***")
        train_result = trainer_instance.train(
            resume_from_checkpoint=training_args.resume_from_checkpoint
        )
        trainer_instance.save_model()

        logger.info("Saving finetuned T3 model weights for ChatterboxTTS...")
        t3_to_save = (
            trainer_instance.model.t3
            if hasattr(trainer_instance.model, "t3")
            else trainer_instance.model.module.t3
        )
        finetuned_t3_state_dict = t3_to_save.state_dict()

        # ========== OPTIMIZATION: Filter out frozen InstructionEncoder weights ==========
        # InstructionEncoder T5, query, attn are FROZEN (weights come from mapper.pt).
        # BUT style_query/style_attn are TRAINED and must be saved!
        original_keys = len(finetuned_t3_state_dict)
        original_size_mb = (
            sum(v.numel() * v.element_size() for v in finetuned_t3_state_dict.values())
            / 1024
            / 1024
        )

        # Filter: Keep everything EXCEPT instr_encoder.* (but KEEP instr_encoder.style_*)
        finetuned_t3_state_dict = {
            k: v.clone().contiguous()
            for k, v in finetuned_t3_state_dict.items()
            if not k.startswith("instr_encoder.")
            or k.startswith("instr_encoder.style_")  # Keep trained style adapters
        }

        filtered_keys = len(finetuned_t3_state_dict)
        filtered_size_mb = (
            sum(v.numel() * v.element_size() for v in finetuned_t3_state_dict.values())
            / 1024
            / 1024
        )
        logger.info(
            f"  -> Filtered T5 weights: {original_keys} -> {filtered_keys} keys"
        )
        logger.info(
            f"  -> Size reduction: {original_size_mb:.1f} MB -> {filtered_size_mb:.1f} MB (saved {original_size_mb - filtered_size_mb:.1f} MB)"
        )

        output_t3_safetensor_path = (
            Path(training_args.output_dir) / "t3_cfg.safetensors"
        )
        from safetensors.torch import save_file

        save_file(finetuned_t3_state_dict, output_t3_safetensor_path)
        logger.info(f"Finetuned T3 model weights saved to {output_t3_safetensor_path}")

        # Also copy Mapper checkpoint to output dir for convenience
        if model_args.mapper_ckpt_path:
            import shutil

            mapper_dest = Path(training_args.output_dir) / "mapper.pt"
            shutil.copy2(model_args.mapper_ckpt_path, mapper_dest)
            logger.info(f"Mapper checkpoint copied to {mapper_dest}")

        if original_model_dir_for_copy:
            import shutil

            for f_name in ["ve.safetensors", "s3gen.safetensors", "tokenizer.json"]:
                src_path = original_model_dir_for_copy / f_name
                if src_path.exists():
                    shutil.copy2(src_path, Path(training_args.output_dir) / f_name)
            if (original_model_dir_for_copy / "conds.pt").exists():
                shutil.copy2(
                    original_model_dir_for_copy / "conds.pt",
                    Path(training_args.output_dir) / "conds.pt",
                )
            logger.info(
                f"Full model components structured in {training_args.output_dir}"
            )

        metrics = train_result.metrics
        trainer_instance.log_metrics("train", metrics)
        trainer_instance.save_metrics("train", metrics)
        trainer_instance.save_state()

    if training_args.do_eval and eval_dataset:
        logger.info("*** Evaluating T3 model ***")
        metrics = trainer_instance.evaluate()
        trainer_instance.log_metrics("eval", metrics)
        trainer_instance.save_metrics("eval", metrics)

    logger.info("Finetuning script finished.")


if __name__ == "__main__":
    main()
