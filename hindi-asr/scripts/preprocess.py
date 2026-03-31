"""
preprocess.py
─────────────
Shared preprocessing utilities:
  - WhisperFeatureExtractor wrapper
  - DataCollator for CTC-style batching
  - Duration-based subsetting (for data efficiency experiments)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from transformers import WhisperFeatureExtractor, WhisperTokenizer


TARGET_SR = 16_000


# ─────────────────────────────── Feature prep ──────────────────────────── #

def prepare_dataset(batch, feature_extractor: WhisperFeatureExtractor, tokenizer: WhisperTokenizer):
    """Map function: converts raw audio + transcript to model inputs."""
    audio = batch["audio"]
    # Compute log-mel spectrogram
    batch["input_features"] = feature_extractor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
        return_tensors="pt",
    ).input_features[0]

    # Tokenise reference transcript
    batch["labels"] = tokenizer(batch["transcription"]).input_ids
    return batch


def get_clip_duration(example) -> float:
    """Return clip duration in seconds."""
    arr = example["audio"]["array"]
    sr  = example["audio"]["sampling_rate"]
    return len(arr) / sr


# ─────────────────────────────── Subsetting ────────────────────────────── #

def subset_by_hours(
    dataset,
    target_hours: float,
    seed: int = 42,
) -> Any:
    """
    Sample clips from *dataset* until their cumulative duration reaches
    *target_hours*.  Returns a HuggingFace Dataset object.

    Sampling is done WITHOUT replacement; clips are shuffled before
    greedy selection so the subset is reproducible but varied.
    """
    rng = random.Random(seed)
    indices = list(range(len(dataset)))
    rng.shuffle(indices)

    selected = []
    total_secs = 0.0
    target_secs = target_hours * 3600

    for idx in indices:
        ex  = dataset[idx]
        dur = get_clip_duration(ex)
        if total_secs + dur <= target_secs:
            selected.append(idx)
            total_secs += dur
        if total_secs >= target_secs:
            break

    print(f"  Subset: {len(selected):,} clips  ({total_secs/3600:.2f} h) for target {target_hours} h")
    return dataset.select(selected)


# ─────────────────────────────── Data Collator ─────────────────────────── #

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """
    Pads input features (log-mel) to the max length in the batch,
    and pads label sequences, replacing padding token id with -100
    so they are ignored in loss computation.
    """
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # ── Input features ── #
        input_features = [
            {"input_features": f["input_features"]} for f in features
        ]
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )

        # ── Labels ── #
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch   = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )

        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Strip the BOS token from labels if it's prepended
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch
