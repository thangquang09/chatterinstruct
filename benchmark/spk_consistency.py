"""
Script để tính Intra-Speaker Consistency cho InstructionChatterBox TTS.

Intra-Speaker Consistency đo lường mức độ nhất quán của giọng nói khi 
sinh ra nhiều audio từ cùng một (text, instruction) với cùng một speaker style.

Công thức: consistency = (2 / N(N-1)) * sum_{i<j} cosine(E_i, E_j)
với N = số lần sinh audio, E_i là speaker embedding của audio thứ i.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from loguru import logger
from tqdm import tqdm
from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.chatterbox.tts import InstructionChatterBox

# Set seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Calculate Intra-Speaker Consistency for TTS outputs"
    )
    
    parser.add_argument(
        "--data_path",
        type=str,
        default="/data1/speech/nhandt23/06_thang/instruct-tts-chatterbox/data/captts_libritts-r_with_speakerid.txt",
        help="Path to data file with format: audio_path|text|caption|original_audio_path|speaker_id",
    )
    
    parser.add_argument(
        "--output_path",
        type=str,
        default="results/spk_consistency.csv",
        help="Path to save output CSV file",
    )
    
    parser.add_argument(
        "--n_samples",
        type=int,
        default=5,
        help="Number of audio samples to generate per speaker for consistency calculation",
    )
    
    parser.add_argument(
        "--max_speakers",
        type=int,
        default=None,
        help="Maximum number of speakers to process (None = all speakers)",
    )
    
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        default="/data1/speech/nhandt23/06_thang/instruct-tts-chatterbox/checkpoints/t3_instruct_ddp_2query_captts",
        help="Path to T3 checkpoint directory",
    )
    
    parser.add_argument(
        "--mapper_path",
        type=str,
        default="/data1/speech/nhandt23/06_thang/instruct-tts-chatterbox/checkpoints/mapper_flow/best_model.pt",
        help="Path to mapper.pt file (default: {ckpt_dir}/mapper.pt)",
    )
    
    parser.add_argument(
        "--cfg_weight",
        type=float,
        default=0.5,
        help="Classifier-Free Guidance weight",
    )
    
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature",
    )
    
    args = parser.parse_args()
    
    if args.mapper_path is None:
        args.mapper_path = os.path.join(args.ckpt_dir, "mapper.pt")
    
    return args


def get_exp_data(data_path: str, max_speakers: int | None = None) -> pd.DataFrame:
    """Load data và lấy 1 sample random cho mỗi speaker."""
    df = pd.read_csv(
        data_path, 
        sep="|", 
        header=None, 
        names=["audio_path", "text", "caption", "original_audio_path", "speaker_id"]
    )
    
    # Lấy random 1 sample cho mỗi speaker
    # Note: include_groups=False excludes speaker_id from lambda, but it's preserved in index
    # reset_index(level=0) brings speaker_id back as a column
    new_df = df.groupby("speaker_id").apply(
        lambda x: x.sample(n=1), include_groups=False
    ).reset_index(level=0).reset_index(drop=True)
    
    if max_speakers is not None:
        new_df = new_df.head(max_speakers)
    
    logger.info(f"Loaded {len(new_df)} speakers from {data_path}")
    return new_df


def load_tts_model(ckpt_dir: str, mapper_path: str) -> InstructionChatterBox:
    """Load InstructionChatterBox TTS model."""
    logger.info(f"Loading TTS model from {ckpt_dir}...")
    model = InstructionChatterBox.from_local(
        t3_ckpt_dir=ckpt_dir,
        mapper_ckpt_path=mapper_path,
        device=DEVICE,
    )
    logger.info("TTS model loaded successfully!")
    return model


def load_voice_encoder_model() -> tuple[WavLMForXVector, Wav2Vec2FeatureExtractor]:
    """Load WavLM speaker verification model."""
    model_name = "microsoft/wavlm-base-plus-sv"
    logger.info(f"Loading voice encoder model: {model_name}...")
    
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
    model = WavLMForXVector.from_pretrained(model_name)
    
    model.to(DEVICE)
    model.eval()
    
    logger.info("Voice encoder model loaded successfully!")
    return model, feature_extractor


def extract_embedding(
    audio_waveform: torch.Tensor,
    sample_rate: int,
    voice_encoder: WavLMForXVector,
    feature_extractor: Wav2Vec2FeatureExtractor,
) -> torch.Tensor:
    """Extract normalized speaker embedding from audio waveform."""
    # Ensure audio is 1D numpy array at 16kHz
    if audio_waveform.dim() > 1:
        audio_waveform = audio_waveform.squeeze()
    
    # Resample if needed (WavLM expects 16kHz)
    if sample_rate != 16000:
        import torchaudio
        resampler = torchaudio.transforms.Resample(sample_rate, 16000)
        audio_waveform = resampler(audio_waveform)
    
    audio_np = audio_waveform.cpu().numpy()
    
    # Extract features
    inputs = feature_extractor(
        audio_np, 
        sampling_rate=16000, 
        return_tensors="pt"
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    
    # Get embedding
    with torch.no_grad():
        outputs = voice_encoder(**inputs)
        embedding = outputs.embeddings
        # Normalize embedding
        embedding = F.normalize(embedding, dim=-1)
    
    return embedding.squeeze(0)  # [embed_dim]


def compute_intra_speaker_consistency(embeddings: list[torch.Tensor]) -> float:
    """
    Tính Intra-Speaker Consistency từ list các embeddings.
    
    Công thức: consistency = (2 / N(N-1)) * sum_{i<j} cosine(E_i, E_j)
    
    Args:
        embeddings: List of speaker embeddings [N, embed_dim]
    
    Returns:
        Consistency score in range [-1, 1], higher is better
    """
    n = len(embeddings)
    if n < 2:
        return 1.0  # Perfect consistency with single sample
    
    # Stack embeddings: [N, embed_dim]
    emb_stack = torch.stack(embeddings, dim=0)
    
    # Compute pairwise cosine similarities
    # cosine_sim[i,j] = cosine(E_i, E_j)
    cosine_sim = F.cosine_similarity(
        emb_stack.unsqueeze(1),  # [N, 1, embed_dim]
        emb_stack.unsqueeze(0),  # [1, N, embed_dim]
        dim=-1
    )  # [N, N]
    
    # Extract upper triangle (excluding diagonal)
    # Number of pairs: N*(N-1)/2
    n_pairs = n * (n - 1) // 2
    
    # Sum of upper triangle
    upper_tri_sum = torch.triu(cosine_sim, diagonal=1).sum()
    
    consistency = upper_tri_sum.item() / n_pairs
    
    return consistency


def main():
    args = parse_args()
    
    logger.info("=" * 80)
    logger.info("Intra-Speaker Consistency Calculation")
    logger.info("=" * 80)
    logger.info(f"Data path:    {args.data_path}")
    logger.info(f"Output path:  {args.output_path}")
    logger.info(f"N samples:    {args.n_samples}")
    logger.info(f"Max speakers: {args.max_speakers}")
    logger.info(f"Device:       {DEVICE}")
    logger.info("=" * 80)
    
    # Load data
    if not os.path.exists(args.data_path):
        # raise FileNotFoundError(f"Data file not found: {args.data_path}")
        args.data_path = args.data_path.replace("/data1", "/mnt")
        args.ckpt_dir = args.ckpt_dir.replace("/data1", "/mnt")
        args.mapper_path = args.mapper_path.replace("/data1", "/mnt")

    exp_data = get_exp_data(args.data_path, args.max_speakers)
    
    # Load models
    tts_model = load_tts_model(args.ckpt_dir, args.mapper_path)
    voice_encoder, feature_extractor = load_voice_encoder_model()
    
    # Results storage
    results = []
    
    # Process each speaker
    for idx, row in tqdm(exp_data.iterrows(), total=len(exp_data), desc="Processing speakers"):
        text = row["text"]
        caption = row["caption"]
        speaker_id = row["speaker_id"]
        audio_path = row["audio_path"]
        
        embeddings = []
        
        # Generate N audio samples and extract embeddings
        for i in range(args.n_samples):
            try:
                # Generate audio with TTS model
                wav = tts_model.generate(
                    text=text,
                    instruction=caption,
                    cfg_weight=args.cfg_weight,
                    temperature=args.temperature,
                )
                
                # Extract speaker embedding
                embedding = extract_embedding(
                    wav, 
                    tts_model.sr, 
                    voice_encoder, 
                    feature_extractor
                )
                embeddings.append(embedding)
                
            except Exception as e:
                logger.warning(f"Failed to generate sample {i} for speaker {speaker_id}: {e}")
                continue
        
        # Compute consistency if we have enough samples
        if len(embeddings) >= 2:
            consistency = compute_intra_speaker_consistency(embeddings)
        else:
            logger.warning(f"Not enough samples for speaker {speaker_id}, setting consistency to NaN")
            consistency = float('nan')
        
        results.append({
            "audio_path": audio_path,
            "text": text,
            "caption": caption,
            "speaker_id": speaker_id,
            "n_valid_samples": len(embeddings),
            "consistency": consistency,
        })
        
        logger.info(f"Speaker {speaker_id}: consistency = {consistency:.4f} ({len(embeddings)}/{args.n_samples} samples)")
    
    # Save results
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    results_df = pd.DataFrame(results)
    results_df.to_csv(args.output_path, index=False, sep="|")
    
    # Print summary
    valid_results = results_df[~results_df["consistency"].isna()]
    mean_consistency = valid_results["consistency"].mean()
    std_consistency = valid_results["consistency"].std()
    
    logger.info("=" * 80)
    logger.info("Summary")
    logger.info("=" * 80)
    logger.info(f"Total speakers processed: {len(results_df)}")
    logger.info(f"Valid speakers:           {len(valid_results)}")
    logger.info(f"Mean consistency:         {mean_consistency:.4f} ± {std_consistency:.4f}")
    logger.info(f"Results saved to:         {args.output_path}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()