import argparse
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Batch inference for ParlerTTS")

    parser.add_argument(
        "--base",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--emo_acc",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--utmos_wer",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--base_gt",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--emo_acc_gt",
        type=str,
        required=True,
    )

    return parser.parse_args()


def format_percentage(score):
    return f"{score * 100:.1f}%"


def main():
    args = parse_args()

    base_gt_df = pd.read_csv(args.base_gt, sep="|")
    emo_acc_gt_df = pd.read_csv(args.emo_acc_gt, sep="|")

    base_df = pd.read_csv(args.base, sep="|")

    utmos_wer_df = pd.read_csv(args.utmos_wer, sep="|")

    emo_acc_df = pd.read_csv(args.emo_acc, sep="|")

    dfs = [base_df, emo_acc_df, base_gt_df, emo_acc_gt_df]
    from functools import reduce

    df_merge = reduce(
        lambda left, right: pd.merge(left, right, on="audio_path", how="inner"), dfs
    )

    print("Len df_merge:", len(df_merge))

    utmos_score = utmos_wer_df["pred_utmos"].mean()
    wer_score = utmos_wer_df["pred_wer"].mean()

    print("Len utmos wer df:", len(utmos_wer_df))

    basic_tags = [
        "gender",
        "pitch",
        "age",
        "speaking_rate",
        "speech_monotony",
        "emotion",
        "accent",
    ]
    basic_scores = []

    for idx, tag in enumerate(basic_tags):
        tag_acc = (df_merge[f"gt_{tag}"] == df_merge[f"pred_{tag}"]).mean()
        basic_scores.append(tag_acc)

    for tag, score in zip(basic_tags, basic_scores):
        print(f"{tag}: {format_percentage(score)}")
    print("=" * 50)
    print(f"Style Acc: {format_percentage(sum(basic_scores) / len(basic_scores))}")
    print(f"UTMOS: {utmos_score:.2f}")
    print(f"WER: {format_percentage(wer_score)}")
    print("=" * 50)


if __name__ == "__main__":
    main()
