from dataclasses import dataclass
from pathlib import Path
import shutil
import json

import librosa
import torch
import perth
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, HfApi
from safetensors.torch import load_file, save_file

from .models.t3 import T3
from .models.s3tokenizer import S3_SR, drop_invalid_tokens
from .models.s3gen import S3GEN_SR, S3Gen
from .models.tokenizers import EnTokenizer
from .models.voice_encoder import VoiceEncoder
from .models.t3.modules.cond_enc import T3Cond


REPO_ID = "ResembleAI/chatterbox"


def punc_norm(text: str) -> str:
    """
    Quick cleanup func for punctuation from LLMs or
    containing chars not seen often in the dataset
    """
    if len(text) == 0:
        return "You need to add some text for me to talk."

    # Capitalise first letter
    if text[0].islower():
        text = text[0].upper() + text[1:]

    # Remove multiple space chars
    text = " ".join(text.split())

    # Replace uncommon/llm punc
    punc_to_replace = [
        ("...", ", "),
        ("…", ", "),
        (":", ","),
        (" - ", ", "),
        (";", ", "),
        ("—", "-"),
        ("–", "-"),
        (" ,", ","),
        ("“", '"'),
        ("”", '"'),
        ("‘", "'"),
        ("’", "'"),
    ]
    for old_char_sequence, new_char in punc_to_replace:
        text = text.replace(old_char_sequence, new_char)

    # Add full stop if no ending punc
    text = text.rstrip(" ")
    sentence_enders = {".", "!", "?", "-", ","}
    if not any(text.endswith(p) for p in sentence_enders):
        text += "."

    return text


@dataclass
class Conditionals:
    """
    Conditionals for T3 and S3Gen
    - T3 conditionals:
        - speaker_emb
        - clap_emb
        - cond_prompt_speech_tokens
        - cond_prompt_speech_emb
        - emotion_adv
    - S3Gen conditionals:
        - prompt_token
        - prompt_token_len
        - prompt_feat
        - prompt_feat_len
        - embedding
    """

    t3: T3Cond
    gen: dict

    def to(self, device):
        self.t3 = self.t3.to(device=device)
        for k, v in self.gen.items():
            if torch.is_tensor(v):
                self.gen[k] = v.to(device=device)
        return self

    def save(self, fpath: Path):
        arg_dict = dict(t3=self.t3.__dict__, gen=self.gen)
        torch.save(arg_dict, fpath)

    @classmethod
    def load(cls, fpath, map_location="cpu"):
        if isinstance(map_location, str):
            map_location = torch.device(map_location)
        kwargs = torch.load(fpath, map_location=map_location, weights_only=True)
        return cls(T3Cond(**kwargs["t3"]), kwargs["gen"])


class ChatterboxTTS:
    ENC_COND_LEN = 6 * S3_SR
    DEC_COND_LEN = 10 * S3GEN_SR

    def __init__(
        self,
        t3: T3,
        s3gen: S3Gen,
        ve: VoiceEncoder,
        tokenizer: EnTokenizer,
        device: str,
        conds: Conditionals = None,
    ):
        self.sr = S3GEN_SR  # sample rate of synthesized audio
        self.t3 = t3
        self.s3gen = s3gen
        self.ve = ve
        self.tokenizer = tokenizer
        self.device = device
        self.conds = conds
        self.watermarker = perth.PerthImplicitWatermarker()

    @classmethod
    def from_local(cls, ckpt_dir, device) -> "ChatterboxTTS":
        ckpt_dir = Path(ckpt_dir)

        # Always load to CPU first for non-CUDA devices to handle CUDA-saved models
        if device in ["cpu", "mps"]:
            map_location = torch.device("cpu")
        else:
            map_location = None

        with torch.no_grad():
            ve = VoiceEncoder()
            ve.load_state_dict(load_file(ckpt_dir / "ve.safetensors"))
            ve.to(device).eval()

            t3 = T3()
            t3_state = load_file(ckpt_dir / "t3_cfg.safetensors")
            if "model" in t3_state.keys():
                t3_state = t3_state["model"][0]

            missing_keys, unexpected_keys = t3.load_state_dict(t3_state, strict=False)

            if len(missing_keys) > 0:
                print(
                    f"WARN: Missing keys in state_dict (Normal for Adapters): {len(missing_keys)} keys."
                )

            t3.to(device).eval()

            s3gen = S3Gen()
            s3gen.load_state_dict(load_file(ckpt_dir / "s3gen.safetensors"), strict=False)
            s3gen.to(device).eval()

            tokenizer = EnTokenizer(str(ckpt_dir / "tokenizer.json"))

            conds = None
            if (builtin_voice := ckpt_dir / "conds.pt").exists():
                conds = Conditionals.load(builtin_voice, map_location=map_location).to(
                    device
                )

        return cls(t3, s3gen, ve, tokenizer, device, conds=conds)

    @classmethod
    def from_pretrained(cls, device) -> "ChatterboxTTS":
        # Check if MPS is available on macOS
        if device == "mps" and not torch.backends.mps.is_available():
            if not torch.backends.mps.is_built():
                print(
                    "MPS not available because the current PyTorch install was not built with MPS enabled."
                )
            else:
                print(
                    "MPS not available because the current MacOS version is not 12.3+ and/or you do not have an MPS-enabled device on this machine."
                )
            device = "cpu"

        for fpath in [
            "ve.safetensors",
            "t3_cfg.safetensors",
            "s3gen.safetensors",
            "tokenizer.json",
            "conds.pt",
        ]:
            local_path = hf_hub_download(repo_id=REPO_ID, filename=fpath)

        return cls.from_local(Path(local_path).parent, device)

    def prepare_conditionals(self, wav_fpath, exaggeration=0.5):
        ## Load reference wav
        s3gen_ref_wav, _sr = librosa.load(wav_fpath, sr=S3GEN_SR)

        ref_16k_wav = librosa.resample(s3gen_ref_wav, orig_sr=S3GEN_SR, target_sr=S3_SR)

        s3gen_ref_wav = s3gen_ref_wav[: self.DEC_COND_LEN]
        s3gen_ref_dict = self.s3gen.embed_ref(
            s3gen_ref_wav, S3GEN_SR, device=self.device
        )

        # Speech cond prompt tokens
        if plen := self.t3.hp.speech_cond_prompt_len:
            s3_tokzr = self.s3gen.tokenizer
            t3_cond_prompt_tokens, _ = s3_tokzr.forward(
                [ref_16k_wav[: self.ENC_COND_LEN]], max_len=plen
            )
            t3_cond_prompt_tokens = torch.atleast_2d(t3_cond_prompt_tokens).to(
                self.device
            )

        # Voice-encoder speaker embedding
        ve_embed = torch.from_numpy(
            self.ve.embeds_from_wavs([ref_16k_wav], sample_rate=S3_SR)
        )
        ve_embed = ve_embed.mean(axis=0, keepdim=True).to(self.device)

        t3_cond = T3Cond(
            speaker_emb=ve_embed,
            cond_prompt_speech_tokens=t3_cond_prompt_tokens,
            emotion_adv=exaggeration * torch.ones(1, 1, 1),
        ).to(device=self.device)
        self.conds = Conditionals(t3_cond, s3gen_ref_dict)

    def generate(
        self,
        text,
        audio_prompt_path=None,
        exaggeration=0.5,
        cfg_weight=0.5,
        temperature=0.8,
    ):
        if audio_prompt_path:
            self.prepare_conditionals(audio_prompt_path, exaggeration=exaggeration)
        else:
            assert self.conds is not None, (
                "Please `prepare_conditionals` first or specify `audio_prompt_path`"
            )

        # Update exaggeration if needed
        if exaggeration != self.conds.t3.emotion_adv[0, 0, 0]:
            _cond: T3Cond = self.conds.t3
            self.conds.t3 = T3Cond(
                speaker_emb=_cond.speaker_emb,
                cond_prompt_speech_tokens=_cond.cond_prompt_speech_tokens,
                emotion_adv=exaggeration * torch.ones(1, 1, 1),
            ).to(device=self.device)

        # Norm and tokenize text
        text = punc_norm(text)
        text_tokens = self.tokenizer.text_to_tokens(text).to(self.device)

        if cfg_weight > 0.0:
            text_tokens = torch.cat(
                [text_tokens, text_tokens], dim=0
            )  # Need two seqs for CFG

        sot = self.t3.hp.start_text_token
        eot = self.t3.hp.stop_text_token
        text_tokens = F.pad(text_tokens, (1, 0), value=sot)
        text_tokens = F.pad(text_tokens, (0, 1), value=eot)

        with torch.inference_mode():
            speech_tokens = self.t3.inference(
                t3_cond=self.conds.t3,
                text_tokens=text_tokens,
                max_new_tokens=1000,  # TODO: use the value in config
                temperature=temperature,
                cfg_weight=cfg_weight,
            )
            # Extract only the conditional batch.
            speech_tokens = speech_tokens[0]

            # TODO: output becomes 1D
            speech_tokens = drop_invalid_tokens(speech_tokens)
            speech_tokens = speech_tokens.to(self.device)

            wav, _ = self.s3gen.inference(
                speech_tokens=speech_tokens,
                ref_dict=self.conds.gen,
            )
            wav = wav.squeeze(0).detach().cpu().numpy()
            watermarked_wav = self.watermarker.apply_watermark(wav, sample_rate=self.sr)
        return torch.from_numpy(watermarked_wav).unsqueeze(0)

    def generate_with_instruction(
        self,
        text,
        instruction,
        instruction_tokenizer=None,
        audio_prompt_path=None,
        exaggeration=0.5,
        cfg_weight=0.5,
        temperature=0.8,
        max_instruction_len=1024,
    ):
        """
        Generate speech with style controlled by a text instruction.

        Args:
            text: The text content to synthesize
            instruction: Style instruction (e.g., "Speak happily and excited")
            instruction_tokenizer: T5 tokenizer for encoding instructions.
                                   If None, will auto-load from google/flan-t5-large
            audio_prompt_path: Optional path to reference audio for voice cloning
            exaggeration: Emotion exaggeration factor (0.0 - 1.0)
            cfg_weight: Classifier-free guidance weight
            temperature: Sampling temperature
            max_instruction_len: Maximum instruction token length

        Returns:
            torch.Tensor: Generated waveform
        """
        # Lazy load instruction tokenizer if not provided
        if instruction_tokenizer is None:
            if (
                not hasattr(self, "_instruction_tokenizer")
                or self._instruction_tokenizer is None
            ):
                from transformers import AutoTokenizer

                self._instruction_tokenizer = AutoTokenizer.from_pretrained(
                    "google/flan-t5-large"
                )
            instruction_tokenizer = self._instruction_tokenizer

        if audio_prompt_path:
            self.prepare_conditionals(audio_prompt_path, exaggeration=exaggeration)
        else:
            assert self.conds is not None, (
                "Please `prepare_conditionals` first or specify `audio_prompt_path`"
            )

        # Update exaggeration if needed
        if exaggeration != self.conds.t3.emotion_adv[0, 0, 0]:
            _cond: T3Cond = self.conds.t3
            self.conds.t3 = T3Cond(
                speaker_emb=_cond.speaker_emb,
                cond_prompt_speech_tokens=_cond.cond_prompt_speech_tokens,
                emotion_adv=exaggeration * torch.ones(1, 1, 1),
            ).to(device=self.device)

        # Tokenize instruction
        instruction_inputs = instruction_tokenizer(
            instruction,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_instruction_len,
        )
        instruction_input_ids = instruction_inputs.input_ids.to(self.device)
        instruction_attention_mask = instruction_inputs.attention_mask.to(self.device)

        # Norm and tokenize text
        text = punc_norm(text)
        text_tokens = self.tokenizer.text_to_tokens(text).to(self.device)

        if cfg_weight > 0.0:
            text_tokens = torch.cat([text_tokens, text_tokens], dim=0)

        sot = self.t3.hp.start_text_token
        eot = self.t3.hp.stop_text_token
        text_tokens = F.pad(text_tokens, (1, 0), value=sot)
        text_tokens = F.pad(text_tokens, (0, 1), value=eot)

        with torch.inference_mode():
            speech_tokens = self.t3.inference(
                t3_cond=self.conds.t3,
                text_tokens=text_tokens,
                max_new_tokens=1000,
                temperature=temperature,
                cfg_weight=cfg_weight,
                instruction_input_ids=instruction_input_ids,
                instruction_attention_mask=instruction_attention_mask,
            )
            # Extract only the conditional batch
            speech_tokens = speech_tokens[0]

            speech_tokens = drop_invalid_tokens(speech_tokens)
            speech_tokens = speech_tokens.to(self.device)

            wav, _ = self.s3gen.inference(
                speech_tokens=speech_tokens,
                ref_dict=self.conds.gen,
            )
            wav = wav.squeeze(0).detach().cpu().numpy()
            watermarked_wav = self.watermarker.apply_watermark(wav, sample_rate=self.sr)
        return torch.from_numpy(watermarked_wav).unsqueeze(0)


class InstructionChatterBox:
    """
    Instruction-only TTS: Generate speech from text instructions without reference audio.

    Uses:
    - InstructionMapper to predict speaker_emb (for T3) and x_vector (for S3Gen)
    - T3 (finetuned) for text-to-token generation
    - S3Gen with zero prompts for token-to-waveform generation
    """

    def __init__(
        self,
        t3: T3,
        s3gen: S3Gen,
        tokenizer: EnTokenizer,
        mapper,  # InstructionMapper
        instruction_tokenizer,  # T5 Tokenizer
        device: str,
    ):
        self.sr = S3GEN_SR
        self.t3 = t3
        self.s3gen = s3gen
        self.tokenizer = tokenizer
        self.mapper = mapper
        self.instruction_tokenizer = instruction_tokenizer
        self.device = device
        self.watermarker = perth.PerthImplicitWatermarker()

    @classmethod
    def from_local(
        cls,
        t3_ckpt_dir,  # Dir containing t3_cfg.safetensors, s3gen.safetensors, tokenizer.json
        mapper_ckpt_path,  # Path to mapper checkpoint (.pt)
        device,
        quantize_t5=False,  # Use INT8 quantization for T5 encoder
    ) -> "InstructionChatterBox":
        """
        Load InstructionChatterBox from local checkpoints.

        Args:
            t3_ckpt_dir: Directory containing finetuned T3 weights and other model files
            mapper_ckpt_path: Path to InstructionMapper checkpoint (best_model.pt)
            device: Device to load models on
            quantize_t5: If True, load T5 encoder with INT8 quantization (~75% VRAM reduction)
        """
        from transformers import AutoTokenizer
        from .models.t3.modules.instruction_mapper_slice import InstructionMapper

        t3_ckpt_dir = Path(t3_ckpt_dir)
        mapper_ckpt_path = Path(mapper_ckpt_path)

        with torch.no_grad():
            # Load T3 (finetuned) - includes style_query/style_attn if trained
            print(f"Loading T3 from {t3_ckpt_dir}...")
            t3 = T3(lazy_load_t5=False, quantize_t5=quantize_t5, quantize_device=device)  # T5 needed for instruction-guided inference
            t3_state = load_file(t3_ckpt_dir / "t3_cfg.safetensors")

            missing_keys, unexpected_keys = t3.load_state_dict(t3_state, strict=False)
            if len(missing_keys) > 0:
                print(f"  -> Missing keys (adapter/encoder): {len(missing_keys)}")

            if quantize_t5:
                # Quantized T5 is already on GPU via device_map
                # Pooling layers already moved via move_pooling_to_device() in init
                # Move only non-encoder parts of T3 to device
                for name, module in t3.named_children():
                    if name != "instr_encoder":
                        module.to(device)
                t3.eval()
            else:
                t3.to(device).eval()

            # Load InstructionMapper
            # Optimized: use split files (mapper_weights.pt + identity_encoder_keys.pt)
            # instead of mapper.pt (which contains redundant T5 weights ~1.3GB)
            mapper_weights_path = mapper_ckpt_path.parent / "mapper_weights.pt"
            identity_keys_path = mapper_ckpt_path.parent / "identity_encoder_keys.pt"

            if mapper_weights_path.exists() and identity_keys_path.exists():
                # Optimized path: load only what we need (~74MB vs 1375MB)
                print(f"Loading InstructionMapper (optimized split files)...")
                mapper_state = torch.load(mapper_weights_path, map_location="cpu")
                encoder_keys = torch.load(identity_keys_path, map_location="cpu")

                mapper = InstructionMapper()
                mapper.load_state_dict(mapper_state)
                mapper.to(device).eval()

                # Load encoder attention pooling keys into T3
                if hasattr(t3, "instr_encoder"):
                    # Check which style keys T3 already has (finetuned in Stage 2)
                    t3_style_keys = {
                        k.replace("instr_encoder.", "")
                        for k in t3_state.keys()
                        if k.startswith("instr_encoder.style_")
                    }
                    keys_to_load = {k: v for k, v in encoder_keys.items() if k not in t3_style_keys}
                    skipped = [k for k in encoder_keys if k in t3_style_keys]
                    if skipped:
                        print(f"  -> Skipping {len(skipped)} style keys from mapper (T3 has finetuned versions)")
                    if keys_to_load:
                        t3.instr_encoder.load_state_dict(keys_to_load, strict=False)
                        print(f"  -> Loaded {len(keys_to_load)} encoder keys: {list(keys_to_load.keys())}")
            else:
                # Legacy path: load full mapper.pt (contains redundant T5 weights)
                print(f"Loading InstructionMapper from {mapper_ckpt_path} (legacy)...")
                mapper_ckpt = torch.load(mapper_ckpt_path, map_location="cpu")

                mapper = InstructionMapper()
                mapper.load_state_dict(mapper_ckpt["mapper"])
                mapper.to(device).eval()

                # Load encoder keys from mapper checkpoint
                if "encoder" in mapper_ckpt and hasattr(t3, "instr_encoder"):
                    mapper_encoder_state = mapper_ckpt["encoder"]
                    t3_style_keys = {
                        k.replace("instr_encoder.", "")
                        for k in t3_state.keys()
                        if k.startswith("instr_encoder.style_")
                    }
                    keys_to_load = {}
                    skipped_keys = []
                    for k, v in mapper_encoder_state.items():
                        if k in t3_style_keys:
                            skipped_keys.append(k)
                        else:
                            keys_to_load[k] = v
                    if skipped_keys:
                        print(f"  -> Skipping {len(skipped_keys)} style keys from mapper (T3 has finetuned versions)")
                    if keys_to_load:
                        t3.instr_encoder.load_state_dict(keys_to_load, strict=False)
                        identity_keys = [k for k in keys_to_load if not k.startswith("t5.")]
                        print(f"  -> Loaded {len(keys_to_load)} mapper encoder keys (identity: {identity_keys})")

            # Load S3Gen
            print(f"Loading S3Gen from {t3_ckpt_dir}...")
            s3gen = S3Gen()
            s3gen.load_state_dict(
                load_file(t3_ckpt_dir / "s3gen.safetensors"), strict=False
            )
            s3gen.to(device).eval()

            # Load text tokenizer
            tokenizer = EnTokenizer(str(t3_ckpt_dir / "tokenizer.json"))

        # Load instruction tokenizer (T5)
        print("Loading T5 tokenizer...")
        instruction_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-large")

        print("InstructionChatterBox loaded successfully!")
        return cls(t3, s3gen, tokenizer, mapper, instruction_tokenizer, device)

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        device: str = "cuda",
        quantize_t5: bool = False,
        revision: str = None,
        token: str = None,
    ) -> "InstructionChatterBox":
        """
        Load InstructionChatterBox from a HuggingFace Hub repository.

        Example:
            model = InstructionChatterBox.from_pretrained(
                "thangquang09/instruct-chatterbox",
                device="cuda",
            )

        Args:
            repo_id: HuggingFace repo ID (e.g., "thangquang09/instruct-chatterbox")
            device: Device to load models on
            quantize_t5: Use INT8 quantization for T5 encoder
            revision: Git revision (branch/tag/commit hash)
            token: HuggingFace API token (reads HF_TOKEN env var if not specified)
        """
        required_files = [
            "t3_cfg.safetensors",
            "s3gen.safetensors",
            "mapper_weights.pt",
            "identity_encoder_keys.pt",
            "tokenizer.json",
        ]
        optional_files = [
            "ve.safetensors",
            "conds.pt",
            "config.json",
        ]

        # Download required files
        local_path = None
        for fpath in required_files:
            local_path = hf_hub_download(
                repo_id=repo_id,
                filename=fpath,
                revision=revision,
                token=token,
            )

        # Download optional files (ignore if not found)
        for fpath in optional_files:
            try:
                hf_hub_download(
                    repo_id=repo_id,
                    filename=fpath,
                    revision=revision,
                    token=token,
                )
            except Exception:
                pass

        # All files are cached in the same directory
        ckpt_dir = Path(local_path).parent

        # Mapper weights file is in the same directory
        mapper_ckpt_path = ckpt_dir / "mapper_weights.pt"

        print(f"Loading InstructionChatterBox from HuggingFace: {repo_id}")
        return cls.from_local(
            t3_ckpt_dir=ckpt_dir,
            mapper_ckpt_path=mapper_ckpt_path,
            device=device,
            quantize_t5=quantize_t5,
        )

    def save_pretrained(self, output_dir: str):
        """
        Save all model weights to a local directory in a format that can be
        loaded by from_local() or pushed to HuggingFace Hub.

        Args:
            output_dir: Directory to save checkpoint files into.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"Saving InstructionChatterBox to {output_dir}...")

        # 1. Save T3 state_dict → t3_cfg.safetensors
        t3_state = self.t3.state_dict()
        # Remove T5 encoder weights (they are loaded from HuggingFace separately)
        t3_state_filtered = {
            k: v for k, v in t3_state.items()
            if not k.startswith("instr_encoder.t5.")
        }
        save_file(t3_state_filtered, str(output_dir / "t3_cfg.safetensors"))
        print(f"  ✅ t3_cfg.safetensors ({len(t3_state_filtered)} keys)")

        # 2. Save S3Gen → s3gen.safetensors
        s3gen_state = self.s3gen.state_dict()
        save_file(s3gen_state, str(output_dir / "s3gen.safetensors"))
        print(f"  ✅ s3gen.safetensors ({len(s3gen_state)} keys)")

        # 3. Save InstructionMapper → mapper_weights.pt
        mapper_state = self.mapper.state_dict()
        torch.save(mapper_state, output_dir / "mapper_weights.pt")
        print(f"  ✅ mapper_weights.pt ({len(mapper_state)} keys)")

        # 4. Save encoder identity keys → identity_encoder_keys.pt
        if hasattr(self.t3, "instr_encoder"):
            encoder = self.t3.instr_encoder
            identity_keys = {}
            for name in ["query", "attn.in_proj_weight", "attn.in_proj_bias",
                         "attn.out_proj.weight", "attn.out_proj.bias"]:
                if hasattr(encoder, name.split(".")[0]):
                    param = dict(encoder.named_parameters()).get(name) or \
                            dict(encoder.named_buffers()).get(name)
                    if param is not None:
                        identity_keys[name] = param.data.cpu()
            # Also check state_dict for completeness
            for k, v in encoder.state_dict().items():
                if not k.startswith("t5.") and not k.startswith("style_"):
                    identity_keys[k] = v.cpu()
            torch.save(identity_keys, output_dir / "identity_encoder_keys.pt")
            print(f"  ✅ identity_encoder_keys.pt ({len(identity_keys)} keys)")

        # 5. Save/copy tokenizer.json
        if hasattr(self.tokenizer, 'vocab_file_path') and self.tokenizer.vocab_file_path:
            shutil.copy2(self.tokenizer.vocab_file_path, output_dir / "tokenizer.json")
        print(f"  ✅ tokenizer.json")

        # 6. Save config.json with model metadata
        config = {
            "model_type": "InstructionChatterBox",
            "t3_config": {
                "llama_config_name": self.t3.hp.llama_config_name,
                "speech_cond_prompt_len": self.t3.hp.speech_cond_prompt_len,
                "speaker_embed_size": self.t3.hp.speaker_embed_size,
            },
            "mapper_config": {
                "input_dim": self.mapper.cond_proj.in_features,
                "internal_dim": self.mapper.internal_dim,
                "spk_emb_dim": self.mapper.spk_emb_dim,
                "xvec_dim": self.mapper.xvec_dim,
                "depth": len(self.mapper.blocks),
            },
            "sample_rate": self.sr,
        }
        with open(output_dir / "config.json", "w") as f:
            json.dump(config, f, indent=2)
        print(f"  ✅ config.json")

        print(f"\n📁 Saved all files to: {output_dir}")
        return output_dir

    @staticmethod
    def push_to_hub(
        repo_id: str,
        t3_ckpt_dir: str,
        token: str = None,
        private: bool = True,
        commit_message: str = "Upload InstructionChatterBox checkpoint",
    ):
        """
        Push checkpoint files from a local directory to HuggingFace Hub.

        This is a static method — it does NOT require loading the model first.
        It uploads files directly from the checkpoint directory.

        Example:
            InstructionChatterBox.push_to_hub(
                repo_id="thangquang09/instruct-chatterbox",
                t3_ckpt_dir="checkpoints/t3_instruct_ddp_2query_captts",
                private=True,
            )

        Args:
            repo_id: HuggingFace repo ID (e.g., "thangquang09/instruct-chatterbox")
            t3_ckpt_dir: Local dir with checkpoint files
            token: HuggingFace API token (reads HF_TOKEN env var if not specified)
            private: Whether to create a private repo
            commit_message: Commit message for the upload
        """
        import os
        if token is None:
            token = os.environ.get("HF_TOKEN")

        t3_ckpt_dir = Path(t3_ckpt_dir)
        api = HfApi(token=token)

        # Create repo if it doesn't exist
        api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
        print(f"📦 Repo: https://huggingface.co/{repo_id}")

        # Files to upload (required)
        required_files = {
            "t3_cfg.safetensors": t3_ckpt_dir / "t3_cfg.safetensors",
            "s3gen.safetensors": t3_ckpt_dir / "s3gen.safetensors",
            "mapper_weights.pt": t3_ckpt_dir / "mapper_weights.pt",
            "identity_encoder_keys.pt": t3_ckpt_dir / "identity_encoder_keys.pt",
            "tokenizer.json": t3_ckpt_dir / "tokenizer.json",
        }

        # Optional files
        optional_files = {
            "ve.safetensors": t3_ckpt_dir / "ve.safetensors",
            "conds.pt": t3_ckpt_dir / "conds.pt",
            "config.json": t3_ckpt_dir / "config.json",
        }

        # Validate required files
        missing = [name for name, path in required_files.items() if not path.exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing required checkpoint files: {missing}\n"
                f"Expected in: {t3_ckpt_dir}"
            )

        # Upload required files
        uploaded = []
        for name, local_path in required_files.items():
            size_mb = local_path.stat().st_size / 1024 / 1024
            print(f"  ⬆️  Uploading {name} ({size_mb:.1f} MB)...")
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=name,
                repo_id=repo_id,
                commit_message=f"Upload {name}",
            )
            uploaded.append(name)

        # Upload optional files
        for name, local_path in optional_files.items():
            if local_path.exists():
                size_mb = local_path.stat().st_size / 1024 / 1024
                print(f"  ⬆️  Uploading {name} ({size_mb:.1f} MB)...")
                api.upload_file(
                    path_or_fileobj=str(local_path),
                    path_in_repo=name,
                    repo_id=repo_id,
                    commit_message=f"Upload {name}",
                )
                uploaded.append(name)

        # Create and upload model card (README.md)
        model_card = f"""---
tags:
  - text-to-speech
  - tts
  - instruction-guided
  - chatterbox
license: mit
language:
  - en
---

# InstructionChatterBox

Instruction-guided Text-to-Speech model based on [Chatterbox TTS](https://github.com/resemble-ai/chatterbox).

Generate speech from text using natural language style instructions — no reference audio needed.

## Quick Start

```python
from chatterbox.tts import InstructionChatterBox

model = InstructionChatterBox.from_pretrained(
    "{repo_id}",
    device="cuda",
)

wav = model.generate(
    text="Hello, welcome to instruction text-to-speech.",
    instruction="Speak in a happy, energetic tone.",
)

import torchaudio
torchaudio.save("output.wav", wav.cpu(), model.sr)
```

## Files

| File | Description |
|------|-------------|
| `t3_cfg.safetensors` | T3 model (LLaMA 520M + AdaRMSNorm adapters) |
| `s3gen.safetensors` | S3Gen vocoder (CFM + HiFi-GAN) |
| `mapper_weights.pt` | InstructionMapper (Flow Matching) |
| `identity_encoder_keys.pt` | Attention pooling keys for T5 encoder |
| `tokenizer.json` | English text tokenizer |

## Architecture

```
Instruction → [T5 Encoder (frozen)] → [Attn Pooling] → style_emb (1024)
                                                         ↓
                                              [InstructionMapper (Flow Matching)]
                                                         ↓
                                              SpkEmb (256) + XVector (192)
                                                         ↓
Text → [T3 LLaMA 520M w/ AdaRMSNorm] → Speech Tokens → [S3Gen] → Waveform
```
"""
        api.upload_file(
            path_or_fileobj=model_card.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
            commit_message="Add model card",
        )
        uploaded.append("README.md")

        print(f"\n✅ Successfully uploaded {len(uploaded)} files to {repo_id}")
        print(f"🔗 https://huggingface.co/{repo_id}")
        return uploaded

    @torch.inference_mode()
    def encode_instructions_batch(
        self,
        instructions: list,
        max_instruction_len: int = 1024,
    ):
        """
        Batch-encode multiple instructions through T5 + InstructionMapper.

        This processes all instructions in a single forward pass through T5
        and InstructionMapper, which is 5-6x faster than sequential processing.

        Args:
            instructions: List of instruction strings
            max_instruction_len: Maximum token length per instruction

        Returns:
            spk_embs: Tensor [N, 256] - Speaker embeddings for T3
            x_vectors: Tensor [N, 192] - X-vectors for S3Gen
        """
        # Batch tokenize all instructions with padding
        instruction_inputs = self.instruction_tokenizer(
            instructions,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_instruction_len,
        )
        instruction_ids = instruction_inputs.input_ids.to(self.device)
        attention_mask = instruction_inputs.attention_mask.to(self.device)

        # Batch T5 forward: [N, Seq] -> [N, 1024]
        style_embs = self.t3.instr_encoder(
            instruction_ids, attention_mask, use_for="mapper"
        )

        # Batch InstructionMapper inference: [N, 1024] -> [N, 256], [N, 192]
        spk_embs, x_vectors = self.mapper.inference(style_embs)

        return spk_embs, x_vectors

    @torch.inference_mode()
    def generate(
        self,
        text: str,
        instruction: str,
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        temperature: float = 0.8,
        max_instruction_len: int = 1024,
        # Ablation hooks (used by benchmark/run_ablation_instructtseval.py)
        style_instruction: str = None,
        ablation_shared_query: bool = False,
        ablation_no_style: bool = False,
    ) -> torch.Tensor:
        """
        Generate speech from text and instruction only (no reference audio).

        Args:
            text: Text content to synthesize
            instruction: Style instruction (e.g., "Speak happily and excited")
            exaggeration: Emotion exaggeration factor
            cfg_weight: Classifier-free guidance weight
            temperature: Sampling temperature
            max_instruction_len: Maximum instruction token length

        Returns:
            torch.Tensor: Generated waveform
        """
        # 1. Tokenize instruction
        instruction_inputs = self.instruction_tokenizer(
            instruction,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_instruction_len,
        )
        instruction_ids = instruction_inputs.input_ids.to(self.device)
        attention_mask = instruction_inputs.attention_mask.to(self.device)

        # 2. Get style embedding from InstructionEncoder (use mapper's query/attn)
        style_emb = self.t3.instr_encoder(
            instruction_ids, attention_mask, use_for="mapper"
        )

        # 3. Predict speaker_emb [256] and x_vector [192] from Mapper
        spk_emb, x_vector = self.mapper.inference(style_emb)

        # 3b. Style instruction for T3. Ablations:
        #     neutral_style     -> style_instruction="A person speaks."
        #     shared_query      -> T3 reads q_id instead of q_st
        if ablation_no_style and style_instruction is None:
            style_instruction = "A person speaks."
        style_text = style_instruction if style_instruction is not None else instruction
        if style_text == instruction:
            style_ids, style_mask = instruction_ids, attention_mask
        else:
            style_inputs = self.instruction_tokenizer(
                style_text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_instruction_len,
            )
            style_ids = style_inputs.input_ids.to(self.device)
            style_mask = style_inputs.attention_mask.to(self.device)

        # 4. Build T3 conditioning (with zeros for prompt tokens)
        t3_cond = T3Cond(
            speaker_emb=spk_emb,
            cond_prompt_speech_tokens=torch.zeros(
                1,
                self.t3.hp.speech_cond_prompt_len,
                dtype=torch.long,
                device=self.device,
            ),
            emotion_adv=exaggeration * torch.ones(1, 1, 1, device=self.device),
        ).to(device=self.device)

        # 5. Tokenize text
        text = punc_norm(text)

        # Remove special tags that may cause issues
        # import re

        # text = re.sub(r"<[^>]+>", "", text)  # Remove tags like <laugh>, <breath>
        text = " ".join(text.split())  # Normalize whitespace

        text_tokens = self.tokenizer.text_to_tokens(text).to(self.device)

        # Truncate to max_text_tokens if needed (leave room for SOT/EOT)
        max_tokens = self.t3.hp.max_text_tokens
        if text_tokens.size(-1) > max_tokens:
            text_tokens = text_tokens[:, :max_tokens]

        # CFG: duplicate text_tokens AND t3_cond for batch_size=2
        if cfg_weight > 0.0:
            text_tokens = torch.cat([text_tokens, text_tokens], dim=0)

        sot = self.t3.hp.start_text_token
        eot = self.t3.hp.stop_text_token
        text_tokens = F.pad(text_tokens, (1, 0), value=sot)
        text_tokens = F.pad(text_tokens, (0, 1), value=eot)

        # 6. Generate speech tokens via T3
        speech_tokens = self.t3.inference(
            t3_cond=t3_cond,
            text_tokens=text_tokens,
            max_new_tokens=1000,
            temperature=temperature,
            cfg_weight=cfg_weight,
            instruction_input_ids=style_ids if cfg_weight > 0 else None,
            instruction_attention_mask=style_mask if cfg_weight > 0 else None,
            style_query_mode="mapper" if ablation_shared_query else "t3",
        )
        speech_tokens = speech_tokens[0]  # Extract conditional batch
        speech_tokens = drop_invalid_tokens(speech_tokens)
        speech_tokens = speech_tokens.to(self.device)

        # 7. Build S3Gen ref_dict with predicted x_vector and ZEROS for prompts
        ref_dict = {
            "prompt_token": torch.zeros(1, 1, dtype=torch.long, device=self.device),
            "prompt_token_len": torch.tensor([1], device=self.device),
            "prompt_feat": torch.zeros(1, 1, 80, device=self.device),
            "prompt_feat_len": None,
            "embedding": x_vector,
        }

        # 8. Generate waveform via S3Gen
        wav, _ = self.s3gen.inference(
            speech_tokens=speech_tokens,
            ref_dict=ref_dict,
        )
        wav = wav.squeeze(0).detach().cpu()

        return wav.unsqueeze(0)
