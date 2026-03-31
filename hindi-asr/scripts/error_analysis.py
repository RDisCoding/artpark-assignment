"""
error_analysis.py
─────────────────
Task 3 — Spontaneous Speech Error Analysis

Uses jiwer to align Whisper predictions against Vaani ground truth
at the word level, then:
  (a) Categorises errors as substitution / deletion / insertion
  (b) Analyses sentence-final drop rate (deletions at end vs. middle)
  (c) Bins clips by Vaani noise tag and computes WER per bin

Usage:
    python scripts/error_analysis.py \
        --data_dir     ./data/vaani_hindi \
        --adapter_dir  ./checkpoints/whisper-small-hi-lora-50h/final_adapter \
        --output_dir   ./logs/error_analysis \
        --split        id_test \
        --seed         42

Outputs:
  error_counts.csv          — per-error-class counts + proportions
  positional_errors.csv     — deletion positions (final vs middle)
  noise_wer.csv             — WER per noise quality bin
  error_analysis_plots.png  — combined figure
"""

import argparse
import csv
import os
import random
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import torch
from datasets import load_from_disk
from jiwer import process_words, cer
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor
import evaluate

wer_metric = evaluate.load("wer")


# ─────────────────────────────── Model helpers ─────────────────────────── #

def load_model_processor(adapter_dir: str):
    processor = WhisperProcessor.from_pretrained(adapter_dir, language="hi", task="transcribe")
    base      = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
    model     = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return model, processor


def transcribe_batch(model, processor, examples, device):
    """Transcribe a list of examples, return (preds, refs, metadata)."""
    preds, refs, meta = [], [], []
    for ex in examples:
        inputs = processor(
            ex["audio"]["array"],
            sampling_rate=16_000,
            return_tensors="pt",
        ).input_features.to(device)

        with torch.no_grad():
            pred_ids = model.generate(inputs, language="hi", task="transcribe")

        pred = processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
        ref  = ex["transcription"].strip()
        preds.append(pred)
        refs.append(ref)
        meta.append({
            "district":   ex.get("district", ""),
            "noise_tag":  ex.get("noise_tag", ""),         # Vaani noise quality field
            "snr_db":     ex.get("snr_db", None),          # numeric SNR if available
        })

    return preds, refs, meta


# ─────────────────────────────── Error categorisation ──────────────────── #

class ErrorCounter:
    """Accumulate substitution / deletion / insertion counts from jiwer alignments."""

    def __init__(self):
        self.subs   = 0
        self.dels   = 0
        self.ins    = 0
        self.hits   = 0

        # Positional: (position_index, utterance_length, error_type)
        self.positional_deletions = []   # (normalised_position 0–1)

    def update(self, reference: str, hypothesis: str):
        out = process_words(reference, hypothesis)

        ref_words  = reference.split()
        utt_len    = max(len(ref_words), 1)

        for chunk in out.alignments[0]:
            if chunk.type == "equal":
                self.hits += chunk.ref_end_idx - chunk.ref_start_idx
            elif chunk.type == "substitute":
                self.subs += chunk.ref_end_idx - chunk.ref_start_idx
            elif chunk.type == "delete":
                n_del = chunk.ref_end_idx - chunk.ref_start_idx
                self.dels += n_del
                # Record normalised position of each deleted token
                for pos in range(chunk.ref_start_idx, chunk.ref_end_idx):
                    self.positional_deletions.append(pos / utt_len)
            elif chunk.type == "insert":
                self.ins += chunk.hyp_end_idx - chunk.hyp_start_idx

    def summary(self):
        total_errors = self.subs + self.dels + self.ins
        return {
            "substitutions":  self.subs,
            "deletions":      self.dels,
            "insertions":     self.ins,
            "total_errors":   total_errors,
            "hits":           self.hits,
            "sub_pct":  self.subs / max(total_errors, 1),
            "del_pct":  self.dels / max(total_errors, 1),
            "ins_pct":  self.ins  / max(total_errors, 1),
        }


# ─────────────────────────────── Positional analysis ───────────────────── #

FINAL_THRESHOLD = 0.80   # last 20% of utterance tokens = "sentence-final"

def positional_analysis(positional_deletions):
    """
    Bin normalised deletion positions into 'sentence-final' (≥0.80)
    vs 'middle' (<0.80).
    """
    positions = np.array(positional_deletions)
    final_count  = int((positions >= FINAL_THRESHOLD).sum())
    middle_count = int((positions <  FINAL_THRESHOLD).sum())
    total        = len(positions)

    final_rate   = final_count  / max(total, 1)
    middle_rate  = middle_count / max(total, 1)

    print("\n── Sentence-Final Drop Analysis ─────────────────────")
    print(f"  Deletion tokens in FINAL   position (≥{FINAL_THRESHOLD:.0%}): "
          f"{final_count:>5}  ({final_rate:.1%})")
    print(f"  Deletion tokens in MIDDLE  position (<{FINAL_THRESHOLD:.0%}): "
          f"{middle_count:>5}  ({middle_rate:.1%})")

    # Excess sentence-final rate vs expected uniform
    uniform_final_rate = 1 - FINAL_THRESHOLD   # = 20%
    excess = final_rate - uniform_final_rate
    print(f"  Excess final-deletion rate vs. uniform expectation: {excess:+.1%}")

    return {
        "final_count":  final_count,
        "middle_count": middle_count,
        "final_rate":   final_rate,
        "middle_rate":  middle_rate,
        "excess_rate":  excess,
    }


# ─────────────────────────────── Noise analysis ────────────────────────── #

def classify_noise(noise_tag: str, snr_db) -> str:
    """
    Map Vaani noise_tag (string) to low / medium / high quality bin.
    Falls back to SNR decile if tag is absent.
    """
    tag = str(noise_tag).lower()
    if "clean" in tag or "low" in tag:
        return "high_quality"
    elif "medium" in tag or "mod" in tag:
        return "medium_quality"
    elif "high" in tag or "noisy" in tag or "loud" in tag:
        return "low_quality"

    # Fallback: use SNR
    if snr_db is not None:
        try:
            snr = float(snr_db)
            if snr >= 20:   return "high_quality"
            elif snr >= 10: return "medium_quality"
            else:           return "low_quality"
        except (ValueError, TypeError):
            pass

    return "medium_quality"   # default if no info


def noise_wer_analysis(preds, refs, meta):
    """Compute WER per noise quality bin."""
    bins = defaultdict(lambda: {"preds": [], "refs": []})

    for pred, ref, m in zip(preds, refs, meta):
        quality = classify_noise(m["noise_tag"], m.get("snr_db"))
        bins[quality]["preds"].append(pred)
        bins[quality]["refs"].append(ref)

    results = {}
    print("\n── Noise-Quality WER Analysis ────────────────────────")
    for quality in ["high_quality", "medium_quality", "low_quality"]:
        data = bins.get(quality, {"preds": [], "refs": []})
        if not data["preds"]:
            print(f"  {quality:20s}: N/A  (0 clips)")
            continue
        wer = wer_metric.compute(predictions=data["preds"], references=data["refs"])
        n   = len(data["preds"])
        print(f"  {quality:20s}: WER={wer:.4f}  (n={n})")
        results[quality] = {"wer": wer, "n": n}

    return results


# ─────────────────────────────── Plotting ──────────────────────────────── #

def make_plots(error_summary, pos_analysis, noise_results, output_dir: Path):
    fig = plt.figure(figsize=(15, 5))
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.4)
    fig.patch.set_facecolor("#0d1117")
    ax_color = "#0d1117"
    text_color = "#e6edf3"
    accent_colors = ["#58a6ff", "#3fb950", "#f78166"]

    # ── (a) Error breakdown pie ── #
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor(ax_color)
    labels = ["Substitutions", "Deletions", "Insertions"]
    sizes  = [error_summary["sub_pct"], error_summary["del_pct"], error_summary["ins_pct"]]
    wedges, texts, autotexts = ax1.pie(
        sizes, labels=labels, autopct="%1.1f%%",
        colors=accent_colors, startangle=90,
        textprops={"color": text_color, "fontsize": 9},
    )
    for at in autotexts:
        at.set_fontsize(8)
        at.set_color("#0d1117")
    ax1.set_title("Error Type Distribution", color=text_color, fontsize=11, pad=12)

    # ── (b) Positional deletion histogram ── #
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor(ax_color)
    ax2.spines["bottom"].set_color("#30363d")
    ax2.spines["left"].set_color("#30363d")
    ax2.tick_params(colors=text_color, labelsize=8)
    ax2.set_xlabel("Normalised Position in Utterance", color=text_color, fontsize=9)
    ax2.set_ylabel("Deletion Count", color=text_color, fontsize=9)
    ax2.set_title("Deletion Position Distribution", color=text_color, fontsize=11, pad=12)

    if pos_analysis and "final_count" in pos_analysis:
        bars = ax2.bar(
            ["Middle\n(<80%)", "Sentence-Final\n(≥80%)"],
            [pos_analysis["middle_count"], pos_analysis["final_count"]],
            color=[accent_colors[1], accent_colors[2]],
            edgecolor="#30363d",
        )
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., h + h*0.02,
                     f"{int(h):,}", ha="center", va="bottom",
                     color=text_color, fontsize=8)

    # ── (c) Noise WER bar chart ── #
    ax3 = fig.add_subplot(gs[2])
    ax3.set_facecolor(ax_color)
    ax3.spines["bottom"].set_color("#30363d")
    ax3.spines["left"].set_color("#30363d")
    ax3.tick_params(colors=text_color, labelsize=8)
    ax3.set_xlabel("Noise Quality Bin", color=text_color, fontsize=9)
    ax3.set_ylabel("WER", color=text_color, fontsize=9)
    ax3.set_title("WER vs. Noise Quality", color=text_color, fontsize=11, pad=12)

    bins_ordered = ["high_quality", "medium_quality", "low_quality"]
    labels_nice  = ["High Quality", "Medium Quality", "Low Quality"]
    wers         = [noise_results.get(b, {}).get("wer", 0) for b in bins_ordered]
    counts       = [noise_results.get(b, {}).get("n", 0)   for b in bins_ordered]

    bars3 = ax3.bar(labels_nice, wers, color=accent_colors, edgecolor="#30363d")
    for bar, n in zip(bars3, counts):
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., h + 0.002,
                 f"n={n}", ha="center", va="bottom", color=text_color, fontsize=7)

    plt.savefig(output_dir / "error_analysis_plots.png",
                dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n✅  Plots saved to {output_dir / 'error_analysis_plots.png'}")


# ─────────────────────────────── Main ──────────────────────────────────── #

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",    required=True)
    p.add_argument("--adapter_dir", required=True)
    p.add_argument("--output_dir",  default="./logs/error_analysis")
    p.add_argument("--split",       default="id_test",
                   choices=["id_test", "ood_test", "val"])
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--max_clips",   type=int, default=None,
                   help="Limit clips for faster debugging (None = all)")
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Load ── #
    ds    = load_from_disk(args.data_dir)
    split = ds[args.split]
    if args.max_clips:
        split = split.select(range(min(args.max_clips, len(split))))

    model, processor = load_model_and_processor(args.adapter_dir)
    model.to(device)

    # ── Transcribe ── #
    print(f"\nTranscribing {len(split)} clips from split '{args.split}' …")
    preds, refs, meta = transcribe_batch(model, processor, split, device)

    # ── Error counting (jiwer) ── #
    print("\n── Word-Level Error Analysis ─────────────────────────")
    counter = ErrorCounter()
    for pred, ref in zip(preds, refs):
        if ref.strip():
            counter.update(ref, pred)

    summary = counter.summary()
    print(f"  Substitutions : {summary['substitutions']:>6}  ({summary['sub_pct']:.1%})")
    print(f"  Deletions     : {summary['deletions']:>6}  ({summary['del_pct']:.1%})")
    print(f"  Insertions    : {summary['insertions']:>6}  ({summary['ins_pct']:.1%})")
    print(f"  Total errors  : {summary['total_errors']:>6}")
    print(f"  Correct hits  : {summary['hits']:>6}")

    # ── Positional analysis ── #
    pos_analysis = positional_analysis(counter.positional_deletions)

    # ── Noise analysis ── #
    noise_results = noise_wer_analysis(preds, refs, meta)

    # ── Save CSVs ── #
    # Error counts
    with open(output_dir / "error_counts.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    # Positional
    with open(output_dir / "positional_errors.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(pos_analysis.keys()))
        writer.writeheader()
        writer.writerow(pos_analysis)

    # Noise WER
    noise_rows = []
    for bin_name, res in noise_results.items():
        noise_rows.append({"quality_bin": bin_name, **res})
    pd.DataFrame(noise_rows).to_csv(output_dir / "noise_wer.csv", index=False)

    # ── Plots ── #
    make_plots(summary, pos_analysis, noise_results, output_dir)

    print(f"\n✅  All error analysis outputs saved to {output_dir}")


if __name__ == "__main__":
    main()
