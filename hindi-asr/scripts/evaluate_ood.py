"""
evaluate_ood.py
───────────────
Task 2 — Cross-District Generalisation

Evaluates the best Task-1 checkpoint on OOD test districts,
computes the generalisation gap, then attempts mitigation by
injecting ≤200 clips per OOD district back into training and
re-evaluating.

Usage:
    python scripts/evaluate_ood.py \
        --data_dir      ./data/vaani_hindi \
        --adapter_dir   ./checkpoints/whisper-small-hi-lora-50h/final_adapter \
        --output_dir    ./checkpoints/ood_mitigation \
        --seed          42
"""

import argparse
import csv
import os
import random
from pathlib import Path

import torch
import wandb
from datasets import load_from_disk, concatenate_datasets
from peft import PeftModel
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
)
from train import compute_metrics, set_seed


wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")

OOD_SAMPLE_PER_DISTRICT = 200   # ≤200 clips per OOD district for mitigation


# ─────────────────────────────── Helpers ───────────────────────────────── #

def load_model_and_processor(adapter_dir: str):
    processor = WhisperProcessor.from_pretrained(adapter_dir, language="hi", task="transcribe")
    base      = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
    model     = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return model, processor


def evaluate_on_split(model, processor, dataset, device, desc="eval"):
    """Run greedy decoding on *dataset* and return WER + CER."""
    preds, refs = [], []

    for ex in dataset:
        inputs = processor(
            ex["audio"]["array"],
            sampling_rate=16_000,
            return_tensors="pt",
        ).input_features.to(device)

        with torch.no_grad():
            pred_ids = model.generate(inputs, language="hi", task="transcribe")

        pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
        preds.append(pred_str)
        refs.append(ex["transcription"])

    wer = wer_metric.compute(predictions=preds, references=refs)
    cer = cer_metric.compute(predictions=preds, references=refs)
    print(f"  [{desc}]  WER={wer:.4f}  CER={cer:.4f}  (n={len(preds)})")
    return {"wer": wer, "cer": cer}


def evaluate_by_district(model, processor, ood_ds, device):
    """Evaluate separately per district."""
    districts = list(set(ood_ds["district"]))
    results   = {}
    for dist in districts:
        sub = ood_ds.filter(lambda ex: ex["district"] == dist)
        print(f"\n  District: {dist}  ({len(sub)} clips)")
        res = evaluate_on_split(model, processor, sub, device, desc=dist)
        results[dist] = res
    return results


# ─────────────────────────────── Mitigation ────────────────────────────── #

def mitigate_with_ood_samples(
    train_ds,
    ood_test_ds,
    id_test_ds,
    val_ds,
    adapter_dir: str,
    output_dir: Path,
    processor,
    seed: int,
):
    """
    Add ≤200 clips per OOD district to the training set,
    fine-tune for 3 more epochs, and re-evaluate.
    """
    print(f"\n── OOD Mitigation: injecting ≤{OOD_SAMPLE_PER_DISTRICT} clips per district ──")

    # Sample OOD clips for adaptation and keep disjoint remainder for fair evaluation.
    districts = list(set(ood_test_ds["district"]))
    rng = random.Random(seed)
    ood_samples = []
    ood_eval_parts = []
    for dist in districts:
        sub = ood_test_ds.filter(lambda ex, d=dist: ex["district"] == d)
        n = min(OOD_SAMPLE_PER_DISTRICT, len(sub))
        all_idxs = list(range(len(sub)))
        rng.shuffle(all_idxs)
        adapt_idxs = all_idxs[:n]
        eval_idxs = all_idxs[n:]

        if adapt_idxs:
            ood_samples.append(sub.select(adapt_idxs))
        if eval_idxs:
            ood_eval_parts.append(sub.select(eval_idxs))

        print(f"  Sampled {n} clips from {dist}; held out {len(eval_idxs)} clips for OOD evaluation")

    if not ood_eval_parts:
        raise ValueError(
            "No OOD clips left for fair evaluation after mitigation sampling. "
            "Use fewer adaptation clips or larger OOD districts."
        )

    ood_sample_ds   = concatenate_datasets(ood_samples)
    ood_eval_ds     = concatenate_datasets(ood_eval_parts)
    augmented_train = concatenate_datasets([train_ds, ood_sample_ds]).shuffle(seed=seed)

    # Evaluate the pre-mitigation model on the same disjoint OOD eval subset.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    eval_base = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
    eval_model = PeftModel.from_pretrained(eval_base, adapter_dir)
    eval_model.to(device)
    eval_model.eval()
    print("\n── OOD Evaluation on held-out mitigation subset (before) ──")
    ood_before = evaluate_on_split(eval_model, processor, ood_eval_ds, device, desc="ood_eval_before")

    # Preprocess
    def _prep(batch):
        return prepare_dataset(batch, processor.feature_extractor, processor.tokenizer)

    aug_train_proc = augmented_train.map(_prep, remove_columns=augmented_train.column_names,
                                         num_proc=2, desc="Preprocessing augmented train")
    val_proc       = val_ds.map(_prep, remove_columns=val_ds.column_names,
                                num_proc=2, desc="Preprocessing val")
    id_test_proc   = id_test_ds.map(_prep, remove_columns=id_test_ds.column_names,
                                    num_proc=2, desc="Preprocessing id_test")
    ood_eval_proc  = ood_eval_ds.map(_prep, remove_columns=ood_eval_ds.column_names,
                                     num_proc=2, desc="Preprocessing ood_eval")

    # Re-load and continue fine-tuning
    base  = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.train()
    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(language="hi", task="transcribe")
    model.config.suppress_tokens    = []

    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir / "ood_mitigated"),
        per_device_train_batch_size=16,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=5e-4,               # lower LR for continued fine-tuning
        num_train_epochs=3,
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
        run_name="ood-mitigation",
        seed=seed,
        remove_unused_columns=False,
    )

    tokenizer = processor.tokenizer
    trainer   = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=aug_train_proc,
        eval_dataset=val_proc,
        data_collator=collator,
        compute_metrics=lambda p: compute_metrics(p, tokenizer),
        tokenizer=processor.feature_extractor,
    )
    trainer.train()

    # Evaluate after mitigation
    print("\n── Post-mitigation Evaluation ───────────────────────")
    id_after  = trainer.evaluate(id_test_proc, metric_key_prefix="id_after")
    ood_after = trainer.evaluate(ood_eval_proc, metric_key_prefix="ood_after")
    print("  ID  test:", id_after)
    print("  OOD eval (held-out):", ood_after)

    model.save_pretrained(str(output_dir / "ood_mitigated" / "final_adapter"))
    processor.save_pretrained(str(output_dir / "ood_mitigated" / "final_adapter"))

    return id_after, ood_before, ood_after


# ─────────────────────────────── Main ──────────────────────────────────── #

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",    required=True)
    p.add_argument("--adapter_dir", required=True)
    p.add_argument("--output_dir",  default="./checkpoints/ood_mitigation")
    p.add_argument("--seed",        type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    wandb.init(project=os.environ.get("WANDB_PROJECT", "hindi-asr-vaani"),
               name="ood-evaluation")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ── #
    ds       = load_from_disk(args.data_dir)
    train_ds = ds["train"]
    val_ds   = ds["val"]
    id_test  = ds["id_test"]
    ood_test = ds["ood_test"]

    # ── Load best Task-1 model ── #
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_model_and_processor(args.adapter_dir)
    model.to(device)

    # ── Task 2a: Evaluate per OOD district ── #
    print("\n── OOD Evaluation (before mitigation) ──────────────")
    ood_by_district = evaluate_by_district(model, processor, ood_test, device)

    print("\n── ID  Evaluation (reference) ───────────────────────")
    id_res  = evaluate_on_split(model, processor, id_test, device, desc="id_test")

    # Compute generalisation gaps
    print("\n── Generalisation Gaps ──────────────────────────────")
    for dist, res in ood_by_district.items():
        gap = res["wer"] - id_res["wer"]
        print(f"  {dist}: OOD WER={res['wer']:.4f}, Gap={gap:+.4f}")
        wandb.log({f"ood_wer_{dist}": res["wer"], f"gap_{dist}": gap})
    wandb.log({"id_wer": id_res["wer"]})

    # ── Task 2b: OOD mitigation ── #
    id_after, ood_before_eval, ood_after = mitigate_with_ood_samples(
        train_ds=train_ds,
        ood_test_ds=ood_test,
        id_test_ds=id_test,
        val_ds=val_ds,
        adapter_dir=args.adapter_dir,
        output_dir=output_dir,
        processor=processor,
        seed=args.seed,
    )

    # ── Delta-WER report ── #
    ood_wer_before = ood_before_eval.get("wer", float("nan"))
    ood_wer_after  = ood_after.get("ood_after_wer", float("nan"))
    delta_wer      = ood_wer_after - ood_wer_before

    print("\n── Delta-WER Summary ────────────────────────────────")
    print(f"  OOD WER before mitigation (held-out eval subset): {ood_wer_before:.4f}")
    print(f"  OOD WER after  mitigation (held-out eval subset): {ood_wer_after:.4f}")
    print(f"  ΔWER                      : {delta_wer:+.4f}")
    wandb.log({"ood_wer_before": ood_wer_before, "ood_wer_after": ood_wer_after,
               "delta_wer": delta_wer})

    # ── Save results CSV ── #
    csv_path = output_dir / "ood_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["district", "wer_before", "cer_before", "generalisation_gap"])
        writer.writeheader()
        for dist, res in ood_by_district.items():
            writer.writerow({
                "district": dist,
                "wer_before": res["wer"],
                "cer_before": res["cer"],
                "generalisation_gap": res["wer"] - id_res["wer"],
            })

    print(f"\n✅  OOD results saved to {csv_path}")
    wandb.finish()


if __name__ == "__main__":
    main()
