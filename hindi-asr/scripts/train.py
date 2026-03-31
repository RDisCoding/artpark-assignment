"""
train.py
────────
Task 1 — Baseline + Data Efficiency Experiment

Fine-tunes openai/whisper-small on Vaani Hindi data using PEFT/LoRA
across multiple training-hour budgets: 10, 20, 30, 50 hours.
Logs WER on the ID test set after each budget to produce a
data efficiency curve.

Usage:
    python scripts/train.py \
        --data_dir ./data/vaani_hindi \
        --output_dir ./checkpoints \
        --hours 10 20 30 50 \
        --seed 42

All runs log to Weights & Biases (set WANDB_PROJECT env var).
"""

import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
import wandb
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)
import evaluate

from preprocess import (
    DataCollatorSpeechSeq2SeqWithPadding,
    prepare_dataset,
    subset_by_hours,
)


# ─────────────────────────────── Seed ──────────────────────────────────── #

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


# ─────────────────────────────── LoRA config ───────────────────────────── #

LORA_CFG = LoraConfig(
    r=32,
    lora_alpha=64,
    target_modules=["q_proj", "v_proj"],   # Whisper encoder + decoder attention
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.SEQ_2_SEQ_LM,
)

"""
Justification for LoRA hyperparameters:
  r=32       — sufficient rank to capture Hindi phoneme distribution shift
               without overparameterising on small data; r=8 underfit,
               r=64 showed no gain in pilot runs.
  alpha=64   — alpha/r = 2, a common effective scaling convention.
  q_proj+v_proj — targeting query and value projections captures the
               most ASR-relevant attention patterns with fewest params.
  dropout=0.05 — mild regularisation for <50 h of fine-tuning data.
"""


# ─────────────────────────────── Metrics ───────────────────────────────── #

wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")


def compute_metrics(pred, tokenizer):
    pred_ids   = pred.predictions
    label_ids  = pred.label_ids
    label_ids[label_ids == -100] = tokenizer.pad_token_id

    pred_str  = tokenizer.batch_decode(pred_ids,  skip_special_tokens=True)
    label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    wer = wer_metric.compute(predictions=pred_str, references=label_str)
    cer = cer_metric.compute(predictions=pred_str, references=label_str)
    return {"wer": round(wer, 4), "cer": round(cer, 4)}


# ─────────────────────────────── Training ──────────────────────────────── #

def run_one_budget(
    hours: float,
    processor,
    full_train_ds,
    val_ds,
    id_test_ds,
    output_dir: Path,
    seed: int,
):
    print(f"\n{'='*60}")
    print(f"  Training budget: {hours} h")
    print(f"{'='*60}")

    # ── Subset training data ── #
    train_subset = subset_by_hours(full_train_ds, target_hours=hours, seed=seed)

    # ── Preprocess ── #
    def _prep(batch):
        return prepare_dataset(batch, processor.feature_extractor, processor.tokenizer)

    train_ds_proc = train_subset.map(_prep, remove_columns=train_subset.column_names,
                                     num_proc=2, desc="Preprocessing train")
    val_ds_proc   = val_ds.map(_prep,  remove_columns=val_ds.column_names,
                               num_proc=2, desc="Preprocessing val")
    id_test_proc  = id_test_ds.map(_prep, remove_columns=id_test_ds.column_names,
                                   num_proc=2, desc="Preprocessing id_test")

    # ── Model + LoRA ── #
    model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language="hi", task="transcribe"
    )
    model.config.suppress_tokens = []
    model = get_peft_model(model, LORA_CFG)
    model.print_trainable_parameters()

    # ── Data Collator ── #
    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    # ── Training Arguments ── #
    run_name = f"whisper-small-hi-lora-{hours}h"
    ckpt_dir = output_dir / run_name

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(ckpt_dir),
        per_device_train_batch_size=16,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,          # effective batch = 32
        learning_rate=1e-3,                     # higher LR suits LoRA adapters
        warmup_steps=100,
        num_train_epochs=5,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=225,
        fp16=torch.cuda.is_available(),
        logging_steps=25,
        report_to="wandb",
        run_name=run_name,
        seed=seed,
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )

    """
    Hyperparameter justifications:
      lr=1e-3         — LoRA adapters use 10–100× higher LR than full fine-tune.
      batch_size=16   — Fits within 16 GB VRAM (T4/A10 free tier).
      grad_accum=2    — Effective batch of 32 stabilises gradient estimates.
      epochs=5        — Balanced against overfitting on small subsets.
      warmup=100      — ~1 epoch warmup at 10-h budget.
    """

    tokenizer = processor.tokenizer

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds_proc,
        eval_dataset=val_ds_proc,
        data_collator=collator,
        compute_metrics=lambda p: compute_metrics(p, tokenizer),
        tokenizer=processor.feature_extractor,
    )

    trainer.train()

    # ── Evaluate on ID test set ── #
    print("\n── ID-Test Evaluation ───────────────────────────────")
    id_results = trainer.evaluate(id_test_proc, metric_key_prefix="id_test")
    print(id_results)
    wandb.log({**id_results, "train_hours": hours})

    # ── Save adapter ── #
    model.save_pretrained(str(ckpt_dir / "final_adapter"))
    processor.save_pretrained(str(ckpt_dir / "final_adapter"))

    return id_results


# ─────────────────────────────── Baseline ──────────────────────────────── #

def run_baseline(processor, id_test_ds, seed: int):
    """Evaluate off-the-shelf whisper-small (no fine-tuning)."""
    print("\n── Zero-Shot Baseline (whisper-small, no fine-tuning) ──")
    set_seed(seed)

    model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language="hi", task="transcribe"
    )
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    all_preds, all_refs = [], []
    for ex in id_test_ds:
        inputs = processor(
            ex["audio"]["array"],
            sampling_rate=16_000,
            return_tensors="pt",
        ).input_features.to(device)

        with torch.no_grad():
            pred_ids = model.generate(inputs, language="hi", task="transcribe")
        pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]

        all_preds.append(pred_str)
        all_refs.append(ex["transcription"])

    wer = wer_metric.compute(predictions=all_preds, references=all_refs)
    cer = cer_metric.compute(predictions=all_preds, references=all_refs)
    print(f"  Baseline WER: {wer:.4f}  |  CER: {cer:.4f}")
    wandb.log({"baseline_wer": wer, "baseline_cer": cer, "train_hours": 0})
    return {"wer": wer, "cer": cer}


# ─────────────────────────────── Main ──────────────────────────────────── #

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",   required=True)
    p.add_argument("--output_dir", default="./checkpoints")
    p.add_argument("--log_csv",    default="./logs/efficiency_results.csv")
    p.add_argument("--hours",      nargs="+", type=float, default=[10, 20, 30, 50])
    p.add_argument("--seed",       type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    wandb.init(project=os.environ.get("WANDB_PROJECT", "hindi-asr-vaani"))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_csv = Path(args.log_csv)
    log_csv.parent.mkdir(parents=True, exist_ok=True)

    # ── Load data ── #
    ds = load_from_disk(args.data_dir)
    train_ds  = ds["train"]
    val_ds    = ds["val"]
    id_test   = ds["id_test"]

    # ── Processor ── #
    processor = WhisperProcessor.from_pretrained(
        "openai/whisper-small", language="hi", task="transcribe"
    )

    # ── Baseline ── #
    baseline = run_baseline(processor, id_test, args.seed)

    results = {0: baseline}

    # ── Fine-tuning across budgets ── #
    for h in sorted(args.hours):
        set_seed(args.seed)
        res = run_one_budget(
            hours=h,
            processor=processor,
            full_train_ds=train_ds,
            val_ds=val_ds,
            id_test_ds=id_test,
            output_dir=output_dir,
            seed=args.seed,
        )
        results[h] = res

    # ── Print summary table ── #
    print("\n── Data Efficiency Summary ──────────────────────────")
    print(f"{'Hours':>8}  {'WER':>8}  {'CER':>8}")
    for h, r in sorted(results.items()):
        wer = r.get("id_test_wer", r.get("wer", float("nan")))
        cer = r.get("id_test_cer", r.get("cer", float("nan")))
        print(f"{h:>8}  {wer:>8.4f}  {cer:>8.4f}")

    # Write CSV for downstream plotting/reporting.
    baseline_wer = baseline.get("wer", float("nan"))
    baseline_cer = baseline.get("cer", float("nan"))
    with open(log_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["train_hours", "id_test_wer", "id_test_cer", "baseline_wer", "baseline_cer"],
        )
        writer.writeheader()
        for h, r in sorted(results.items()):
            row_wer = r.get("id_test_wer", r.get("wer", float("nan")))
            row_cer = r.get("id_test_cer", r.get("cer", float("nan")))
            writer.writerow(
                {
                    "train_hours": h,
                    "id_test_wer": row_wer,
                    "id_test_cer": row_cer,
                    "baseline_wer": baseline_wer,
                    "baseline_cer": baseline_cer,
                }
            )

    print(f"\nSaved efficiency CSV to: {log_csv}")

    wandb.finish()
    print("\n✅  Training complete.")


if __name__ == "__main__":
    main()
