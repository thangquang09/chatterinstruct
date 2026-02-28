#!/usr/bin/env python3
"""
Visualization script for Chatterbox-Instruct results.
Creates bar plots for presentation slides with a clean, professional style.
Comparing Open-Source models against the Closed-Source Benchmark average.
"""

import matplotlib.pyplot as plt
import numpy as np
import os

# Create output directory
OUTPUT_DIR = "images"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Set style for clean presentation
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.edgecolor': '#333333',
    'axes.linewidth': 1.2,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
})

# Color palette
COLORS = {
    'ours': '#E31837',          # VinBigData red (Our model)
    'open_source': '#6B7280',   # Gray (Other open-source models)
    'closed_source': '#1F2937', # Dark Gray/Black (Closed-Source Benchmark)
    'accent_blue': '#3B82F6',   # For APS
    'accent_green': '#10B981',  # For DSD
    'accent_yellow': '#F59E0B', # For RP
}

# Data Definitions
# Closed-Source Avg calculated from: Gemini-flash, Gemini-pro, GPT-4o-mini, Hume
# APS: 84.8 | DSD: 82.4 | RP: 64.1 | Avg: 77.2
MODELS = ['PromptStyle', 'Parler-TTS\nlarge', 'Parler-TTS\nmini', 'PromptTTS', 'VoxInstruct', 'Closed-Source\n(Avg)']
AVG_SCORES = [38.2, 45.7, 46.9, 47.6, 50.4, 77.2]


def plot_benchmark_gap():
    """Plot InstructTTSEval Average scores: Open-Source vs Closed-Source Gap."""

    # Assign colors: Gray for Open-Source, Dark for Closed-Source
    bar_colors = [COLORS['open_source']] * 5 + [COLORS['closed_source']]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(MODELS, AVG_SCORES, color=bar_colors, edgecolor='white', linewidth=1.5)

    # Add value labels
    for bar, score in zip(bars, AVG_SCORES):
        height = bar.get_height()
        ax.annotate(f'{score:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=12, fontweight='bold',
                    color=COLORS['closed_source'] if score == max(AVG_SCORES) else '#333333')

    ax.set_ylabel('Average Score', fontweight='bold')
    ax.set_title('The Performance Gap: Open-Source vs Closed-Source', fontweight='bold', pad=15)
    ax.set_ylim(0, 90)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Add text annotation for the gap
    best_os_score = 50.4 # VoxInstruct
    closed_score = 77.2
    gap = closed_score - best_os_score

    # Draw arrow/bracket
    ax.annotate(f'Gap: +{gap:.1f} pts',
                xy=(4, best_os_score + 2),
                xytext=(4.5, (best_os_score + closed_score)/2),
                arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=8),
                fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/benchmark_gap.png', dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved: {OUTPUT_DIR}/benchmark_gap.png")
    plt.close()


def plot_detailed_breakdown_gap():
    """Plot detailed breakdown (APS, DSD, RP) for ALL Open-Source models vs Closed-Source Avg."""

    # Models list (Sorted roughly by capability/avg score)
    models_subset = ['PromptStyle', 'Parler-TTS\nLarge', 'Parler-TTS\nMini', 'PromptTTS', 'VoxInstruct', 'Closed-Source\n(Avg)']

    # Data (APS, DSD, RP) corresponding to the list above
    # PromptStyle: 57.4, 46.4, 30.9
    # Parler-L:    60.0, 45.9, 31.2
    # Parler-M:    63.4, 48.7, 28.6
    # PromptTTS:   64.3, 47.2, 31.4
    # VoxInstruct: 54.9, 57.0, 39.3
    # CS Avg:      84.8, 82.4, 64.1

    aps = [57.4, 60.0, 63.4, 64.3, 54.9, 84.8]
    dsd = [46.4, 45.9, 48.7, 47.2, 57.0, 82.4]
    rp  = [30.9, 31.2, 28.6, 31.4, 39.3, 64.1]

    x = np.arange(len(models_subset))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 7))  # Increased width to fit all models

    # Create bars
    bars1 = ax.bar(x - width, aps, width, label='APS (Acoustic Param)', color=COLORS['accent_blue'], edgecolor='white')
    bars2 = ax.bar(x, dsd, width, label='DSD (Descriptive Style)', color=COLORS['accent_green'], edgecolor='white')
    bars3 = ax.bar(x + width, rp, width, label='RP (Role-Play)', color=COLORS['accent_yellow'], edgecolor='white')

    # Add value labels
    def add_labels(bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom',
                        fontsize=9, fontweight='bold', rotation=0)

    add_labels(bars1)
    add_labels(bars2)
    add_labels(bars3)

    ax.set_ylabel('Score', fontweight='bold')
    ax.set_title('Detailed Task Breakdown: Open-Source Models vs Industry Standard', fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(models_subset, fontweight='bold', fontsize=11)
    ax.legend(loc='upper left', framealpha=0.9, ncol=3)
    ax.set_ylim(0, 100)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Highlight RP failure gap
    # Draw a line or box highlighting the low RP scores of Open Source vs Closed Source
    # Let's just put a text annotation pointing out the contrast
    ax.annotate("Role-Play Gap\n(~30 pts)",
                xy=(5.25, 64.1), xycoords='data',
                xytext=(4.5, 80), textcoords='data',
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=.2", color='red', lw=1.5),
                color='red', fontweight='bold', fontsize=11, ha='center')

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/benchmark_breakdown.png', dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved: {OUTPUT_DIR}/benchmark_breakdown.png")
    plt.close()


def plot_our_result_comparison():
    """Comparing Our Model vs Best Open Source vs Closed Source."""

    models = ['VoxInstruct\n(Best OS)', 'ChatterInstruct\n(Ours)', 'Closed-Source\n(Avg)']
    avg_scores = [50.4, 70.5, 77.2]

    colors = [COLORS['open_source'], COLORS['ours'], COLORS['closed_source']]

    fig, ax = plt.subplots(figsize=(8, 6))

    bars = ax.bar(models, avg_scores, color=colors, edgecolor='white', width=0.6)

    for bar, score in zip(bars, avg_scores):
        height = bar.get_height()
        ax.annotate(f'{score:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=14, fontweight='bold',
                    color=COLORS['ours'] if score == 70.5 else '#333333')

    ax.set_ylabel('Average Score', fontweight='bold')
    ax.set_title('Bridging the Gap', fontweight='bold', pad=15)
    ax.set_ylim(0, 90)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Arrow from OS to Ours
    ax.annotate('Huge Leap\n(+20.1 pts)',
                xy=(1, 70.5),
                xytext=(0.1, 65),
                arrowprops=dict(arrowstyle='->', connectionstyle="arc3,rad=-0.2", color=COLORS['ours'], lw=2),
                fontsize=11, fontweight='bold', color=COLORS['ours'])

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/our_results_gap.png', dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved: {OUTPUT_DIR}/our_results_gap.png")
    plt.close()


import matplotlib.pyplot as plt
import numpy as np

def draw_tts_evaluation_chart():
    # 1. Dữ liệu (Đã bao gồm gpt-4o-mini-tts lấy từ Table 5)
    models = [
        'VoxInstruct', 
        'Parler-TTS-large', 
        'Parler-TTS-mini', 
        'PromptTTS', 
        'gpt-4o-mini-tts',  # <--- Dữ liệu mới được thêm vào đây
        'ChatterInstruct (Ours)'
    ]

    # Dữ liệu APS (Blue)
    aps_scores = [54.9, 60.0, 63.4, 64.3, 76.4, 75.4]
    
    # Dữ liệu DSD (Green)
    dsd_scores = [57.0, 45.9, 48.7, 47.2, 74.3, 76.4]
    
    # Dữ liệu RP (Orange)
    rp_scores  = [39.3, 31.2, 28.6, 31.4, 54.8, 59.6]

    # 2. Thiết lập thông số biểu đồ
    x = np.arange(len(models))  # Vị trí các nhãn trên trục X
    width = 0.25  # Độ rộng của mỗi cột

    fig, ax = plt.subplots(figsize=(14, 7))

    # Màu sắc (Lấy gần giống hình gốc)
    color_aps = '#3b82f6' # Xanh dương
    color_dsd = '#10b981' # Xanh lá (Teal)
    color_rp  = '#f59e0b' # Cam

    # 3. Vẽ các cột
    rects1 = ax.bar(x - width, aps_scores, width, label='APS', color=color_aps, edgecolor='white')
    rects2 = ax.bar(x,        dsd_scores, width, label='DSD', color=color_dsd, edgecolor='white')
    rects3 = ax.bar(x + width, rp_scores,  width, label='RP',  color=color_rp,  edgecolor='white')

    # 4. Thêm số liệu trên đầu cột (Data Labels)
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom',
                        fontsize=10, fontweight='bold')

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    # 5. Trang trí biểu đồ (Labels, Title, Grid)
    ax.set_ylabel('Score', fontsize=14, fontweight='bold')
    ax.set_title('InstructTTSEval - Task-wise Comparison', fontsize=18, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11, fontweight='bold')
    ax.legend(loc='upper left', fontsize=12)

    # Thêm lưới ngang nét đứt
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    
    # Thiết lập giới hạn trục Y để thoáng hơn (max value khoảng 80, để 95 là đẹp)
    ax.set_ylim(0, 95)

    # 6. Tô nền hồng cho cột "Chatterbox (Ours)" (Mô phỏng hình gốc)
    # Vì Chatterbox là phần tử cuối cùng (index 5)
    highlight_index = 5 
    # Tính toán tọa độ vùng tô sáng
    x_center = highlight_index
    # Vẽ hình chữ nhật mờ phía sau
    ax.axvspan(x_center - width*2, x_center + width*2, color='pink', alpha=0.2, zorder=0)

    # Tinh chỉnh layout
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()

    # Hiển thị hoặc lưu biểu đồ
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/new_task_img.png', dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved: {OUTPUT_DIR}/new_task_img.png")
    plt.close()

# Gọi hàm để chạy

if __name__ == "__main__":
    print("Generating Benchmark Visualizations...")
    print("=" * 50)

    plot_benchmark_gap()
    plot_detailed_breakdown_gap()
    plot_our_result_comparison()
    draw_tts_evaluation_chart()
    

    print("=" * 50)
    print("All plots generated successfully!")
    print(f"Check the '{OUTPUT_DIR}/' folder for output files.")
