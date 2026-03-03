"""
Đọc kết quả chấm MOS từ mos/results/ (mỗi file = 1 user) và tính Q-MOS, I-MOS với 95% CI.
Chạy: python compute_mos.py
"""

import csv
import math
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MOS_DIR = BASE_DIR / "mos"
RESULTS_DIR = MOS_DIR / "results"
OUT_PATH = MOS_DIR / "mos_summary.csv"

SCORE_Q_KEY = "score_q"
SCORE_I_KEY = "score_i"


def load_all_results():
    """Đọc tất cả file CSV trong mos/results/ (mỗi file = 1 user)."""
    rows = []
    if not RESULTS_DIR.exists():
        return rows
    for csv_file in sorted(RESULTS_DIR.glob("*.csv")):
        user_id = csv_file.stem
        with open(csv_file, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                sq = row.get(SCORE_Q_KEY, "").strip()
                si = row.get(SCORE_I_KEY, "").strip()
                row["score_q"] = int(sq) if sq else None
                row["score_i"] = int(si) if si else None
                row["user_id"] = user_id
                rows.append(row)
    return rows


def compute_stats(scores):
    scores = [s for s in scores if s is not None]
    if not scores:
        return None
    n = len(scores)
    mean = sum(scores) / n
    variance = sum((x - mean) ** 2 for x in scores) / (n - 1) if n > 1 else 0.0
    std = variance ** 0.5
    ci95 = 1.96 * std / math.sqrt(n) if n > 1 else 0.0
    return {"n": n, "mean": mean, "std": std, "ci95": ci95}


def run_metric(rows, metric_key, metric_name, model_order, summary_rows):
    by_model = defaultdict(list)
    by_model_instruction = defaultdict(list)
    for r in rows:
        v = r.get(metric_key)
        if v is None:
            continue
        by_model[r["model"]].append(v)
        by_model_instruction[(r["model"], r["instruction_type"])].append(v)

    print("=" * 75)
    print(f"{metric_name} THEO MODEL (tổng hợp mọi instruction type)")
    print("=" * 75)
    for model in model_order:
        if model not in by_model:
            continue
        st = compute_stats(by_model[model])
        if st:
            if model == "Chatterbox":
                model = "ChatterInstruct"
            print(f"  {model:15}  {metric_name} = {st['mean']:.3f} ± {st['ci95']:.3f}  (n = {st['n']}, std = {st['std']:.3f})")
            summary_rows.append(
                {"model": model, "instruction_type": "all", "metric": metric_name,
                 "n": st["n"], "mean": round(st["mean"], 4), "std": round(st["std"], 4),
                 "ci95": round(st["ci95"], 4)}
            )

    print()
    print("=" * 75)
    print(f"{metric_name} THEO MODEL VÀ INSTRUCTION TYPE (APS / DSD / RP)")
    print("=" * 75)
    for model in model_order:
        for itype in ["APS", "DSD", "RP"]:
            key = (model, itype)
            if key not in by_model_instruction:
                continue
            st = compute_stats(by_model_instruction[key])
            if st:
                print(f"  {model:15}  {itype:5}  {metric_name} = {st['mean']:.3f} ± {st['ci95']:.3f}  (n = {st['n']}, std = {st['std']:.3f})")
                summary_rows.append(
                    {"model": model, "instruction_type": itype, "metric": metric_name,
                     "n": st["n"], "mean": round(st["mean"], 4), "std": round(st["std"], 4),
                     "ci95": round(st["ci95"], 4)}
                )


TOTAL_SAMPLES = 90  # 10 IDs × 3 instruction types × 3 models

IMAGES_DIR = BASE_DIR / "images"

MODEL_DISPLAY = {"Chatterbox": "ChatterInstruct", "VoxInstruct": "VoxInstruct", "ParlerTTS": "ParlerTTS"}
MODEL_COLORS = {"ChatterInstruct": "#f8a4b8", "VoxInstruct": "#a4c8f0", "ParlerTTS": "#a8d8a8"}


def _draw_violin_ax(ax, sub, display_order, title, show_xlabel=True):
    """Draw violin + box + mean marker on a single axes."""
    if sub.empty:
        ax.set_visible(False)
        return
    palette = {m: MODEL_COLORS[m] for m in display_order if m in sub["model"].unique()}
    sns.violinplot(
        data=sub, x="model", y="score", hue="model", order=display_order,
        hue_order=display_order, palette=palette, inner=None, linewidth=1,
        cut=0, ax=ax, saturation=0.7, legend=False,
    )
    sns.boxplot(
        data=sub, x="model", y="score", order=display_order,
        width=0.15, boxprops=dict(facecolor="white", edgecolor="black", linewidth=1.2),
        whiskerprops=dict(color="black", linewidth=1.2),
        capprops=dict(color="black", linewidth=1.2),
        medianprops=dict(color="black", linewidth=1.5),
        showfliers=False, ax=ax,
    )
    for i, model in enumerate(display_order):
        scores = sub.loc[sub["model"] == model, "score"]
        if scores.empty:
            continue
        mean_val = scores.mean()
        ax.scatter(i, mean_val, color="white", edgecolor="black", zorder=5, s=50, linewidth=1.2)
        ax.annotate(
            f"{mean_val:.2f}", (i, mean_val), textcoords="offset points",
            xytext=(-28, 0), fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.8),
        )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0.5, 5.5)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.tick_params(axis="x", labelsize=10 if show_xlabel else 8)
    ax.grid(axis="y", alpha=0.3, linestyle="--")


def _build_df_and_panels(rows, metric_key, model_order):
    records = []
    for r in rows:
        v = r.get(metric_key)
        if v is None:
            continue
        display = MODEL_DISPLAY.get(r["model"], r["model"])
        records.append({"model": display, "instruction_type": r["instruction_type"], "score": v})
    if not records:
        return None, None, None
    df = pd.DataFrame(records)
    display_order = [MODEL_DISPLAY.get(m, m) for m in model_order]
    panels = [
        ("APS", df[df["instruction_type"] == "APS"]),
        ("DSD", df[df["instruction_type"] == "DSD"]),
        ("RP", df[df["instruction_type"] == "RP"]),
        ("OVERALL", df),
    ]
    return df, display_order, panels


def plot_metric(rows, metric_key, metric_name, model_order):
    """Draw a 2x2 violin+box chart (APS, DSD, RP, Overall) for one metric."""
    df, display_order, panels = _build_df_and_panels(rows, metric_key, model_order)
    if df is None:
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(f"{metric_name} — Violin Plot by Model", fontsize=16, fontweight="bold", y=0.98)

    for ax, (title, sub) in zip(axes.flat, panels):
        _draw_violin_ax(ax, sub, display_order, title)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = IMAGES_DIR / f"{metric_name.lower().replace('-', '_')}_violin.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_combined(rows, model_order):
    """Draw a wide 2-row x 4-col chart: top row = Q-MOS, bottom row = I-MOS."""
    q_data = _build_df_and_panels(rows, "score_q", model_order)
    i_data = _build_df_and_panels(rows, "score_i", model_order)
    if q_data[0] is None and i_data[0] is None:
        return

    fig, axes = plt.subplots(2, 4, figsize=(22, 9))
    fig.suptitle("MOS Evaluation — Violin Plot by Model", fontsize=18, fontweight="bold", y=1.0)

    for row_idx, (metric_name, data) in enumerate([("Q-MOS", q_data), ("I-MOS", i_data)]):
        _, display_order, panels = data
        if panels is None:
            continue
        for col_idx, (title, sub) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            label = f"{metric_name} — {title}"
            _draw_violin_ax(ax, sub, display_order, label, show_xlabel=(row_idx == 1))
            if row_idx == 0:
                ax.set_xticklabels([])
            if col_idx > 0:
                ax.set_ylabel("")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = IMAGES_DIR / "mos_combined_violin.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def main():
    rows = load_all_results()
    if not rows:
        print(f"Không có dữ liệu trong {RESULTS_DIR}/")
        return

    # Log user: samples / 90 (chỉ user có file trong results/)
    by_user = defaultdict(int)
    for r in rows:
        by_user[r["user_id"]] += 1
    print("User: samples đã làm / 90")
    for uid in sorted(by_user.keys(), key=lambda x: (int(x) if str(x).isdigit() else 999, str(x))):
        print(f"  {uid}: {by_user[uid]} / {TOTAL_SAMPLES}")
    print()

    user_ids = sorted(set(r["user_id"] for r in rows))
    print(f"Tìm thấy {len(rows)} ratings từ {len(user_ids)} user(s): {', '.join(user_ids)}")
    print()

    model_order = ["Chatterbox", "VoxInstruct", "ParlerTTS"]
    summary_rows = []

    run_metric(rows, "score_q", "Q-MOS", model_order, summary_rows)
    print()
    run_metric(rows, "score_i", "I-MOS", model_order, summary_rows)

    if summary_rows:
        with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["model", "instruction_type", "metric", "n", "mean", "std", "ci95"])
            writer.writeheader()
            writer.writerows(summary_rows)
        print()
        print(f"Đã lưu bảng tổng hợp vào: {OUT_PATH}")

    print()
    print("Generating violin plots ...")
    plot_metric(rows, "score_q", "Q-MOS", model_order)
    plot_metric(rows, "score_i", "I-MOS", model_order)
    plot_combined(rows, model_order)


if __name__ == "__main__":
    main()
