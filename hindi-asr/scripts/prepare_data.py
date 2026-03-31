"""
prepare_data.py
───────────────
Downloads the Vaani Hindi subset from HuggingFace, splits it into
Training / Validation / ID-Test / OOD-Test, resamples to 16 kHz,
and saves sharded Arrow files locally.

Usage:
    python scripts/prepare_data.py \
        --token YOUR_HF_TOKEN \
        --train_districts "Varanasi,Patna,Jaipur,Lucknow" \
        --ood_districts "Bhopal,Nagpur" \
        --output_dir ./data \
        --seed 42
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset, Audio, DatasetDict
from tqdm import tqdm


# ─────────────────────────────── helpers ───────────────────────────────── #

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args():
    p = argparse.ArgumentParser(description="Vaani dataset preparation")
    p.add_argument("--token",            required=True,  help="HuggingFace access token")
    p.add_argument("--train_districts",  required=True,  help="Comma-separated list of 4 train districts")
    p.add_argument("--ood_districts",    required=True,  help="Comma-separated list of 2 OOD districts")
    p.add_argument("--output_dir",       default="./data")
    p.add_argument("--val_frac",         type=float, default=0.10,
                   help="Validation fraction per in-distribution district (assignment default: 0.10)")
    p.add_argument("--seed",             type=int,   default=42)
    return p.parse_args()


# ─────────────────────────────── main ──────────────────────────────────── #

def main():
    args = parse_args()
    set_seed(args.seed)

    train_districts = [d.strip() for d in args.train_districts.split(",")]
    ood_districts   = [d.strip() for d in args.ood_districts.split(",")]
    assert len(train_districts) == 4, "Provide exactly 4 training districts"
    assert len(ood_districts)   == 2, "Provide exactly 2 OOD districts"

    print("⏳  Loading Vaani dataset (Hindi) from HuggingFace Hub …")
    raw = load_dataset(
        "ARTPARK-IISc/Vaani-transcription-part",
        "Hindi",
        token=args.token,
        trust_remote_code=True,
    )

    # ── Resample all audio to 16 kHz ── #
    raw = raw.cast_column("audio", Audio(sampling_rate=16_000))

    # ── Filter by district ── #
    def filter_district(ds, districts):
        return ds.filter(
            lambda ex: ex["district"] in districts,
            desc=f"Filtering {districts}",
            num_proc=4,
        )

    all_districts = train_districts + ood_districts
    full_split = filter_district(raw["train"], all_districts)

    train_pool = filter_district(full_split, train_districts)
    ood_pool   = filter_district(full_split, ood_districts)

    # Hold out 2 x val_frac from in-distribution districts,
    # then split that holdout evenly into val and id_test.
    holdout_frac = args.val_frac * 2.0
    if holdout_frac <= 0 or holdout_frac >= 1:
        raise ValueError("val_frac must satisfy 0 < 2*val_frac < 1")

    splits = train_pool.train_test_split(
        test_size=holdout_frac,
        seed=args.seed,
        stratify_by_column="district",
    )
    train_ds = splits["train"]
    heldout_ds = splits["test"]

    # 50/50 split: val_frac for validation, val_frac for ID test.
    val_id_split = heldout_ds.train_test_split(
        test_size=0.5,
        seed=args.seed,
        stratify_by_column="district",
    )
    val_ds_final = val_id_split["train"]
    id_test_ds   = val_id_split["test"]

    # ── OOD-Test: keep ALL OOD clips (never seen during training) ── #
    ood_test_ds = ood_pool

    # ── Save ── #
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    dataset_dict = DatasetDict({
        "train":    train_ds,
        "val":      val_ds_final,
        "id_test":  id_test_ds,
        "ood_test": ood_test_ds,
    })
    dataset_dict.save_to_disk(str(out / "vaani_hindi"))

    # ── Summary ── #
    print("\n── Dataset Summary ──────────────────────────────────")
    for split_name, ds in dataset_dict.items():
        dur_h = sum(
            len(ex["audio"]["array"]) / ex["audio"]["sampling_rate"]
            for ex in tqdm(ds, desc=split_name, leave=False)
        ) / 3600
        print(f"  {split_name:10s}: {len(ds):>7,} clips  (~{dur_h:.1f} h)")
    print("─────────────────────────────────────────────────────")
    print(f"✅  Saved to {out / 'vaani_hindi'}")


if __name__ == "__main__":
    main()
