"""
InstructionEncoder
=============================================
Encodes instruction text into style embeddings using T5 + Attention Pooling.

Architecture:
  Instruction Text → T5 (frozen) → Attention Pooling → style_emb [B, 1024]
"""

import torch
import torch.nn as nn
from transformers import T5EncoderModel, AutoTokenizer


class InstructionEncoderT5(nn.Module):
    """
    Encodes instruction text into a style embedding vector.

    Output: style_emb [Batch, hidden_size=1024] - Raw pooled representation.

    Downstream tasks should apply their own projection heads:
    - InstructionMapper: cond_proj (1024 → 512) for Flow Matching
    - AdaRMSNormAdapter: adapter (1024 → hidden_size) for T3 modulation
    """

    def __init__(self, model_name="google/flan-t5-large"):
        super().__init__()
        print(f"Loading T5 Encoder: {model_name}...")
        self.t5 = T5EncoderModel.from_pretrained(model_name)

        # Fix Safetensors tied weights issue
        if hasattr(self.t5, "shared") and hasattr(self.t5.encoder, "embed_tokens"):
            if (
                self.t5.shared.weight.data_ptr()
                == self.t5.encoder.embed_tokens.weight.data_ptr()
            ):
                print(
                    "Info: Cloning T5 shared embeddings to fix Safetensors saving issue."
                )
                self.t5.encoder.embed_tokens.weight.data = (
                    self.t5.encoder.embed_tokens.weight.data.clone()
                )

        # Freeze T5 - only attention pooling is trainable
        for param in self.t5.parameters():
            param.requires_grad = False

        self.hidden_size = self.t5.config.d_model  # 1024 for flan-t5-large

        # FOR MAPPER: identity only
        # query: Learnable query vector for cross-attention
        self.query = nn.Parameter(
            torch.randn(1, 1, self.hidden_size) * 0.02
        )  # Scaled init

        # attn: Cross-attention to extract style from T5 hidden states
        self.attn = nn.MultiheadAttention(
            embed_dim=self.hidden_size, num_heads=8, batch_first=True
        )

        # FOR T3: extract style only
        self.style_query = nn.Parameter(torch.randn(1, 1, self.hidden_size) * 0.02)
        self.style_attn = nn.MultiheadAttention(
            embed_dim=self.hidden_size, num_heads=8, batch_first=True
        )

        # Proper initialization for stability
        nn.init.xavier_uniform_(self.attn.in_proj_weight)
        nn.init.xavier_uniform_(self.attn.out_proj.weight)
        if self.attn.in_proj_bias is not None:
            nn.init.zeros_(self.attn.in_proj_bias)
        if self.attn.out_proj.bias is not None:
            nn.init.zeros_(self.attn.out_proj.bias)

        nn.init.xavier_uniform_(self.style_attn.in_proj_weight)
        nn.init.xavier_uniform_(self.style_attn.out_proj.weight)
        if self.style_attn.in_proj_bias is not None:
            nn.init.zeros_(self.style_attn.in_proj_bias)
        if self.style_attn.out_proj.bias is not None:
            nn.init.zeros_(self.style_attn.out_proj.bias)

    def forward(self, input_ids, attention_mask, use_for):
        """
        Args:
            input_ids: [Batch, Seq_Len] - Tokenized instruction text
            attention_mask: [Batch, Seq_Len] - 1 for real tokens, 0 for padding
            use_for: str - "mapper" (Identity) or "t3" (Style)

        Returns:
            style_emb: [Batch, hidden_size=1024] - Style embedding vector
        """
        # CRITICAL: Disable autocast for entire forward pass to avoid FP16 NaN issues
        with torch.amp.autocast("cuda", enabled=False):
            # Get T5 encoder output (frozen, no gradient, FP32)
            with torch.no_grad():
                outputs = self.t5(input_ids=input_ids, attention_mask=attention_mask)
                encoder_hidden_states = outputs.last_hidden_state.detach().float()

            # Attention Pooling (trainable, FP32)
            batch_size = input_ids.shape[0]
            query = self.query if use_for == "mapper" else self.style_query
            query = query.float().expand(batch_size, -1, -1)

            # Prepare key_padding_mask for PyTorch MultiheadAttention
            key_padding_mask = (attention_mask == 0).to(
                device=encoder_hidden_states.device
            )

            # Handle edge case: all tokens masked (would cause NaN)
            all_masked = key_padding_mask.all(dim=1)
            if all_masked.any():
                key_padding_mask[all_masked] = False

            # Cross-attention: Query attends to T5 hidden states
            attn = self.attn if use_for == "mapper" else self.style_attn
            style_emb, _ = attn(
                query,
                encoder_hidden_states,
                encoder_hidden_states,
                key_padding_mask=key_padding_mask,
            )

            # Squeeze sequence dimension: [B, 1, D] → [B, D]
            style_emb = style_emb.squeeze(1)

        return style_emb


