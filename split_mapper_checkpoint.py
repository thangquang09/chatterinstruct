"""
split_mapper_checkpoint.py
===========================
Split mapper.pt (1.4GB) into two smaller files:
- mapper_weights.pt (~60MB): InstructionMapper state_dict only
- identity_encoder_keys.pt (~40KB): identity attention pooling keys (query, attn.*)

This avoids loading the full T5 encoder weights (~1.3GB) every time,
since T5 is already loaded separately via from_pretrained.

Usage:
    python split_mapper_checkpoint.py
"""

import torch
from pathlib import Path
import sys

MAPPER_PATH = Path("checkpoints/t3_instruct_ddp_2query_captts/mapper.pt")
OUTPUT_DIR = MAPPER_PATH.parent

def main():
    print(f"Loading {MAPPER_PATH} ({MAPPER_PATH.stat().st_size / 1024/1024:.0f} MB)...")
    ckpt = torch.load(MAPPER_PATH, map_location="cpu")
    
    print(f"\nTop-level keys: {list(ckpt.keys())}")
    
    # Analyze each section
    for key in ckpt:
        if isinstance(ckpt[key], dict):
            n = len(ckpt[key])
            sz = sum(v.numel() * v.element_size() for v in ckpt[key].values()) / 1024 / 1024
            t5_keys = [k for k in ckpt[key] if k.startswith("t5.")]
            non_t5_keys = [k for k in ckpt[key] if not k.startswith("t5.")]
            print(f"\n  '{key}': {n} keys ({sz:.1f} MB)")
            print(f"    T5 keys: {len(t5_keys)}")
            print(f"    Non-T5 keys ({len(non_t5_keys)}): {non_t5_keys}")
        else:
            print(f"\n  '{key}': {type(ckpt[key]).__name__}")

    # --- Split ---
    print("\n" + "=" * 60)
    print("Splitting mapper.pt...")
    
    # 1. Mapper weights (InstructionMapper state_dict)
    mapper_state = ckpt["mapper"]
    mapper_sz = sum(v.numel() * v.element_size() for v in mapper_state.values()) / 1024 / 1024
    print(f"\n1) mapper_weights.pt: {len(mapper_state)} keys, {mapper_sz:.1f} MB")
    
    # 2. Identity encoder keys (non-T5 keys from encoder)
    if "encoder" in ckpt:
        encoder_state = ckpt["encoder"]
        identity_keys = {k: v for k, v in encoder_state.items() if not k.startswith("t5.")}
        identity_sz = sum(v.numel() * v.element_size() for v in identity_keys.values()) / 1024 / 1024
        print(f"2) identity_encoder_keys.pt: {len(identity_keys)} keys, {identity_sz:.4f} MB")
        print(f"   Keys: {list(identity_keys.keys())}")
    else:
        print("WARNING: No 'encoder' key found in checkpoint!")
        identity_keys = {}

    # Save
    mapper_out = OUTPUT_DIR / "mapper_weights.pt"
    identity_out = OUTPUT_DIR / "identity_encoder_keys.pt"
    
    torch.save(mapper_state, mapper_out)
    print(f"\nSaved: {mapper_out} ({mapper_out.stat().st_size / 1024/1024:.1f} MB)")
    
    torch.save(identity_keys, identity_out)
    print(f"Saved: {identity_out} ({identity_out.stat().st_size / 1024:.1f} KB)")
    
    # Verify
    print("\n" + "=" * 60)
    print("Verifying split files...")
    
    mapper_loaded = torch.load(mapper_out, map_location="cpu")
    identity_loaded = torch.load(identity_out, map_location="cpu")
    
    # Check mapper keys match
    assert set(mapper_loaded.keys()) == set(mapper_state.keys()), "Mapper keys mismatch!"
    for k in mapper_state:
        assert torch.equal(mapper_loaded[k], mapper_state[k]), f"Mapper value mismatch: {k}"
    print("✅ mapper_weights.pt verified")
    
    # Check identity keys match
    assert set(identity_loaded.keys()) == set(identity_keys.keys()), "Identity keys mismatch!"
    for k in identity_keys:
        assert torch.equal(identity_loaded[k], identity_keys[k]), f"Identity value mismatch: {k}"
    print("✅ identity_encoder_keys.pt verified")
    
    # Summary
    original_sz = MAPPER_PATH.stat().st_size / 1024 / 1024
    new_sz = mapper_out.stat().st_size / 1024 / 1024 + identity_out.stat().st_size / 1024 / 1024
    print(f"\n📊 Summary:")
    print(f"   Original: mapper.pt = {original_sz:.0f} MB")
    print(f"   New: mapper_weights.pt + identity_encoder_keys.pt = {new_sz:.1f} MB")
    print(f"   Saved: {original_sz - new_sz:.0f} MB ({(1 - new_sz/original_sz)*100:.0f}% reduction)")
    print(f"\n✅ Done! You can now update from_local() to use the new files.")

if __name__ == "__main__":
    main()
