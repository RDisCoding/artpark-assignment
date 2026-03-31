"""
plot_efficiency_curve.py
─────────────────────────
Reads WER results from a CSV log (produced by train.py or W&B export)
and plots the data-efficiency curve with the point of diminishing returns.

Usage:
    python scripts/plot_efficiency_curve.py \
        --csv_path ./logs/efficiency_results.csv \
        --output   ./logs/efficiency_curve.png

Expected CSV columns:
    train_hours, id_test_wer, [baseline_wer]
"""

import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path


def find_diminishing_returns(hours, wers, threshold: float = 0.02):
    """
    Identify the first point where the WER improvement per additional
    hour of data drops below *threshold* (absolute WER reduction / hour).
    Returns the index (and corresponding hours value).
    """
    deltas = []
    for i in range(1, len(hours)):
        d_wer  = wers[i - 1] - wers[i]          # improvement (positive = better)
        d_hrs  = hours[i] - hours[i - 1]
        deltas.append(d_wer / max(d_hrs, 1e-6))

    for i, delta in enumerate(deltas):
        if delta < threshold:
            return i + 1, hours[i + 1]

    return len(hours) - 1, hours[-1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv_path", required=True)
    p.add_argument("--output",   default="./logs/efficiency_curve.png")
    p.add_argument("--threshold", type=float, default=0.015,
                   help="Min WER/h improvement to count as meaningful")
    args = p.parse_args()

    df = pd.read_csv(args.csv_path)
    # Sort by hours
    df = df.sort_values("train_hours").reset_index(drop=True)

    hours    = df["train_hours"].tolist()
    id_wers  = df["id_test_wer"].tolist()
    baseline = df["baseline_wer"].iloc[0] if "baseline_wer" in df.columns else None

    dr_idx, dr_hrs = find_diminishing_returns(hours, id_wers, threshold=args.threshold)

    # ── Plot ── #
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    # Grid
    ax.grid(color="#21262d", linewidth=0.8, linestyle="--", alpha=0.8)

    # Baseline line
    if baseline is not None:
        ax.axhline(baseline, color="#f78166", linewidth=1.4, linestyle=":",
                   label=f"Zero-shot baseline  WER={baseline:.3f}", zorder=2)

    # WER curve
    ax.plot(hours, id_wers, color="#58a6ff", linewidth=2.5,
            marker="o", markersize=8, zorder=4, label="ID test WER")

    # Fill under curve
    ax.fill_between(hours, id_wers, alpha=0.12, color="#58a6ff")

    # Annotate each point
    for h, w in zip(hours, id_wers):
        ax.annotate(f"{w:.3f}",
                    xy=(h, w), xytext=(0, 10),
                    textcoords="offset points",
                    ha="center", fontsize=9, color="#e6edf3")

    # Diminishing returns marker
    ax.axvline(dr_hrs, color="#3fb950", linewidth=1.6, linestyle="--", alpha=0.9,
               label=f"Diminishing returns @ {dr_hrs} h", zorder=3)
    ax.annotate(f"Diminishing\nreturns",
                xy=(dr_hrs, id_wers[dr_idx]),
                xytext=(dr_hrs + 1, id_wers[dr_idx] + 0.03),
                color="#3fb950", fontsize=9,
                arrowprops=dict(arrowstyle="->", color="#3fb950", lw=1.2))

    # Styling
    ax.set_xlabel("Training Data (hours)", color="#e6edf3", fontsize=12)
    ax.set_ylabel("Word Error Rate (WER)", color="#e6edf3", fontsize=12)
    ax.set_title("Data Efficiency Curve — Whisper-small LoRA on Vaani Hindi",
                 color="#e6edf3", fontsize=13, pad=14)
    ax.tick_params(colors="#8b949e", labelsize=10)
    for spine in ax.spines.values():
        spine.set_color("#30363d")
    ax.legend(facecolor="#161b22", edgecolor="#30363d",
              labelcolor="#e6edf3", fontsize=9)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"✅  Curve saved to {args.output}")


if __name__ == "__main__":
    main()
