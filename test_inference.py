import torch
import torchaudio

from src.chatterbox.tts import InstructionChatterBox


def load_tts_model(t3_ckpt_dir, mapper_ckpt_path, device):
    """Load TTS model once and cache it."""
    model = InstructionChatterBox.from_local(
        t3_ckpt_dir=t3_ckpt_dir,
        mapper_ckpt_path=mapper_ckpt_path,
        device=device,
        quantize_t5=True,
    )
    return model

if __name__ == "__main__":
    model = load_tts_model(
        t3_ckpt_dir="checkpoints/t3_instruct_ddp_2query_captts",
        mapper_ckpt_path="checkpoints/t3_instruct_ddp_2query_captts/mapper.pt",
        device="cuda",
    )

    text = "Hello, welcome to instruction text-to-speech."
    instruction = "Speak in a happy tone."
    wav = model.generate(text, instruction)
    
    print(wav.shape)

    audio_data = wav.cpu()
    sample_rate = model.sr


    torchaudio.save("test_audio.wav", audio_data, sample_rate)
