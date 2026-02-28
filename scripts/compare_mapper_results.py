#!/usr/bin/env python3
"""
Compare Mapper Results (Attention vs Mean Pooling)
==================================================
Load and compare evaluation results from two mapper types.

Usage:
    python scripts/compare_mapper_results.py \
        --attention_results results/mapper_eval_attention.json \
        --meanpool_results results/mapper_eval_meanpool.json \
        --output_path results/mapper_comparison.md
"""

import argparse
import json
from pathlib import Path


def load_results(path):
    """Load evaluation results from JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def print_comparison(attention_results, meanpool_results):
    """Print comparison table."""
    att_agg = attention_results["aggregate"]
    mean_agg = meanpool_results["aggregate"]

    print("\n" + "=" * 100)
    print("MAPPER ABLATION STUDY: Attention Pooling vs Mean Pooling")
    print("=" * 100)
    print()
    print(f"{'Metric':<40} {'Attention Pooling':>20} {'Mean Pooling':>20} {'Difference':>15}")
    print("-" * 100)

    # Speaker Embedding Cosine
    spk_diff = att_agg["mean_spk_cos"] - mean_agg["mean_spk_cos"]
    spk_pct = (spk_diff / mean_agg["mean_spk_cos"]) * 100
    print(
        f"{'Speaker Embedding Cosine Similarity':<40} "
        f"{att_agg['mean_spk_cos']:>20.4f} "
        f"{mean_agg['mean_spk_cos']:>20.4f} "
        f"{spk_diff:>+15.4f} ({spk_pct:+.1f}%)"
    )

    # X-Vector Cosine
    xvec_diff = att_agg["mean_xvec_cos"] - mean_agg["mean_xvec_cos"]
    xvec_pct = (xvec_diff / mean_agg["mean_xvec_cos"]) * 100
    print(
        f"{'X-Vector Cosine Similarity':<40} "
        f"{att_agg['mean_xvec_cos']:>20.4f} "
        f"{mean_agg['mean_xvec_cos']:>20.4f} "
        f"{xvec_diff:>+15.4f} ({xvec_pct:+.1f}%)"
    )

    # Average Cosine
    avg_diff = att_agg["mean_avg_cos"] - mean_agg["mean_avg_cos"]
    avg_pct = (avg_diff / mean_agg["mean_avg_cos"]) * 100
    print(
        f"{'Average Cosine Similarity':<40} "
        f"{att_agg['mean_avg_cos']:>20.4f} "
        f"{mean_agg['mean_avg_cos']:>20.4f} "
        f"{avg_diff:>+15.4f} ({avg_pct:+.1f}%)"
    )

    print("-" * 100)

    # Standard deviations
    print(
        f"{'Std Dev (Speaker)':<40} "
        f"{att_agg['std_spk_cos']:>20.4f} "
        f"{mean_agg['std_spk_cos']:>20.4f}"
    )
    print(
        f"{'Std Dev (X-Vector)':<40} "
        f"{att_agg['std_xvec_cos']:>20.4f} "
        f"{mean_agg['std_xvec_cos']:>20.4f}"
    )
    print(
        f"{'Std Dev (Average)':<40} "
        f"{att_agg['std_avg_cos']:>20.4f} "
        f"{mean_agg['std_avg_cos']:>20.4f}"
    )

    print("-" * 100)

    # Ranges
    print(
        f"{'Min Average Cosine':<40} "
        f"{att_agg['min_avg_cos']:>20.4f} "
        f"{mean_agg['min_avg_cos']:>20.4f}"
    )
    print(
        f"{'Max Average Cosine':<40} "
        f"{att_agg['max_avg_cos']:>20.4f} "
        f"{mean_agg['max_avg_cos']:>20.4f}"
    )

    print("=" * 100)

    # Summary
    print("\nSUMMARY:")
    if avg_diff > 0:
        print(
            f"✓ Attention Pooling outperforms Mean Pooling by {avg_diff:.4f} ({avg_pct:+.1f}%)"
        )
    elif avg_diff < 0:
        print(
            f"✗ Mean Pooling outperforms Attention Pooling by {-avg_diff:.4f} ({-avg_pct:+.1f}%)"
        )
    else:
        print("- Both methods perform equally")

    print(f"\nSamples evaluated: {attention_results['num_samples']} (Attention), {meanpool_results['num_samples']} (Mean Pooling)")
    print()


def save_markdown_report(attention_results, meanpool_results, output_path):
    """Save comparison as markdown report."""
    att_agg = attention_results["aggregate"]
    mean_agg = meanpool_results["aggregate"]

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# Mapper Ablation Study: Attention Pooling vs Mean Pooling\n\n")

        f.write("## Overview\n\n")
        f.write(
            f"- **Attention Pooling Model**: `{attention_results['mapper_path']}`\n"
        )
        f.write(f"- **Mean Pooling Model**: `{meanpool_results['mapper_path']}`\n")
        f.write(f"- **Samples Evaluated**: {attention_results['num_samples']}\n\n")

        f.write("## Results\n\n")
        f.write("| Metric | Attention Pooling | Mean Pooling | Difference |\n")
        f.write("|--------|-------------------|--------------|------------|\n")

        # Speaker Embedding
        spk_diff = att_agg["mean_spk_cos"] - mean_agg["mean_spk_cos"]
        spk_pct = (spk_diff / mean_agg["mean_spk_cos"]) * 100
        f.write(
            f"| Speaker Embedding Cosine | {att_agg['mean_spk_cos']:.4f} | "
            f"{mean_agg['mean_spk_cos']:.4f} | {spk_diff:+.4f} ({spk_pct:+.1f}%) |\n"
        )

        # X-Vector
        xvec_diff = att_agg["mean_xvec_cos"] - mean_agg["mean_xvec_cos"]
        xvec_pct = (xvec_diff / mean_agg["mean_xvec_cos"]) * 100
        f.write(
            f"| X-Vector Cosine | {att_agg['mean_xvec_cos']:.4f} | "
            f"{mean_agg['mean_xvec_cos']:.4f} | {xvec_diff:+.4f} ({xvec_pct:+.1f}%) |\n"
        )

        # Average
        avg_diff = att_agg["mean_avg_cos"] - mean_agg["mean_avg_cos"]
        avg_pct = (avg_diff / mean_agg["mean_avg_cos"]) * 100
        f.write(
            f"| **Average Cosine** | **{att_agg['mean_avg_cos']:.4f}** | "
            f"**{mean_agg['mean_avg_cos']:.4f}** | **{avg_diff:+.4f} ({avg_pct:+.1f}%)** |\n\n"
        )

        f.write("## Analysis\n\n")
        if avg_diff > 0:
            f.write(
                f"**Attention Pooling** outperforms **Mean Pooling** by **{avg_diff:.4f}** "
                f"({avg_pct:+.1f}%) in average cosine similarity.\n\n"
            )
            f.write(
                "This demonstrates that learnable query-based attention pooling is more effective "
                "at extracting speaker-specific representations from instruction text compared to "
                "simple mean pooling.\n"
            )
        else:
            f.write(
                "Surprisingly, **Mean Pooling** achieves comparable or better performance than "
                "**Attention Pooling**. This suggests that:\n"
                "- The instruction text may be uniformly informative across all tokens\n"
                "- The attention mechanism may not have converged properly\n"
                "- Further investigation is needed\n"
            )

        f.write("\n## Detailed Statistics\n\n")
        f.write("| Metric | Attention Pooling | Mean Pooling |\n")
        f.write("|--------|-------------------|------------|\n")
        f.write(
            f"| Std Dev (Speaker) | {att_agg['std_spk_cos']:.4f} | {mean_agg['std_spk_cos']:.4f} |\n"
        )
        f.write(
            f"| Std Dev (X-Vector) | {att_agg['std_xvec_cos']:.4f} | {mean_agg['std_xvec_cos']:.4f} |\n"
        )
        f.write(
            f"| Std Dev (Average) | {att_agg['std_avg_cos']:.4f} | {mean_agg['std_avg_cos']:.4f} |\n"
        )
        f.write(
            f"| Min Average Cosine | {att_agg['min_avg_cos']:.4f} | {mean_agg['min_avg_cos']:.4f} |\n"
        )
        f.write(
            f"| Max Average Cosine | {att_agg['max_avg_cos']:.4f} | {mean_agg['max_avg_cos']:.4f} |\n"
        )

    print(f"\nMarkdown report saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Compare Mapper Results")
    parser.add_argument(
        "--attention_results",
        type=str,
        required=True,
        help="Path to attention pooling results JSON",
    )
    parser.add_argument(
        "--meanpool_results",
        type=str,
        required=True,
        help="Path to mean pooling results JSON",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="results/mapper_comparison.md",
        help="Path to save comparison report (Markdown)",
    )
    args = parser.parse_args()

    # Load results
    print(f"Loading attention pooling results from: {args.attention_results}")
    attention_results = load_results(args.attention_results)

    print(f"Loading mean pooling results from: {args.meanpool_results}")
    meanpool_results = load_results(args.meanpool_results)

    # Print comparison
    print_comparison(attention_results, meanpool_results)

    # Save markdown report
    save_markdown_report(attention_results, meanpool_results, args.output_path)


if __name__ == "__main__":
    main()
