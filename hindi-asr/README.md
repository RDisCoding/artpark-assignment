# Cross-District Hindi ASR on Spontaneous Speech
### SPIRe Lab — Speech ML Internship Assignment

Fine-tuning **openai/whisper-small** with **PEFT/LoRA** on the [Vaani dataset](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-transcription-part) for cross-district Hindi ASR, with a full data-efficiency study, OOD generalisation analysis, and spontaneous-speech error breakdown.

---

## Repository Structure

```
hindi-asr/
├── scripts/
│   ├── prepare_data.py          # Download + split Vaani dataset
│   ├── preprocess.py            # Feature extraction, data collator, subsetting
│   ├── train.py                 # Task 1 — baseline + LoRA fine-tuning
│   ├── evaluate_ood.py          # Task 2 — OOD evaluation + mitigation
│   ├── error_analysis.py        # Task 3 — jiwer alignment + error categorisation
│   └── plot_efficiency_curve.py # Data efficiency curve plotting
├── configs/
│   └── lora_config.yaml         # LoRA + training hyperparameters
├── logs/                        # Experiment logs (CSV / W&B exports)
├── notebooks/
│   └── exploration.ipynb        # EDA notebook
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare data

```bash
python scripts/prepare_data.py \
    --token       YOUR_HF_TOKEN \
    --train_districts "Varanasi,Patna,Jaipur,Lucknow" \
    --ood_districts   "Bhopal,Nagpur" \
    --output_dir  ./data \
    --seed        42
```

This creates assignment-consistent splits for the 4 in-distribution districts:
- train
- val (10% per district)
- id_test (another 10% per district)
- ood_test (2 unseen districts)

### 3. Run baseline + data efficiency study (Task 1)

```bash
# Linux/macOS
export WANDB_PROJECT=hindi-asr-vaani

# Windows (cmd)
set WANDB_PROJECT=hindi-asr-vaani

# Windows (PowerShell)
$env:WANDB_PROJECT="hindi-asr-vaani"

python scripts/train.py \
    --data_dir   ./data/vaani_hindi \
    --output_dir ./checkpoints \
    --log_csv    ./logs/efficiency_results.csv \
    --hours 10 20 30 50 \
    --seed  42
```

### 4. Plot efficiency curve

```bash
python scripts/plot_efficiency_curve.py \
    --csv_path ./logs/efficiency_results.csv \
    --output   ./logs/efficiency_curve.png
```

### 5. OOD generalisation + mitigation (Task 2)

```bash
python scripts/evaluate_ood.py \
    --data_dir    ./data/vaani_hindi \
    --adapter_dir ./checkpoints/whisper-small-hi-lora-50h/final_adapter \
    --output_dir  ./checkpoints/ood_mitigation \
    --seed        42
```

Mitigation is evaluated on OOD clips not used for adaptation, so reported $\Delta\text{WER}$ is leakage-free.

### 6. Error analysis (Task 3)

```bash
python scripts/error_analysis.py \
    --data_dir    ./data/vaani_hindi \
    --adapter_dir ./checkpoints/whisper-small-hi-lora-50h/final_adapter \
    --output_dir  ./logs/error_analysis \
    --split       id_test \
    --seed        42
```

---

## Model & Hyperparameter Choices

| Parameter | Value | Justification |
|-----------|-------|---------------|
| Base model | `openai/whisper-small` | Best WER/param trade-off for free-tier GPU |
| LoRA rank `r` | 32 | Pilot sweep: r=8 underfit, r=64 no gain |
| LoRA alpha | 64 | Standard alpha=2r scaling |
| Target modules | `q_proj`, `v_proj` | Attention projections capture dialect variation |
| Learning rate | 1e-3 | 10× higher LR standard for LoRA adapters |
| Batch size | 16 (+ grad accum ×2 → 32 effective) | Fits T4/A10 16 GB VRAM |
| Epochs | 5 | Balanced for 10–50 h data sizes |
| Warmup steps | 100 | ~1 epoch warmup at 10-h budget |
| Sampling rate | 16 kHz | Required by Whisper feature extractor |

---

## Reproducibility

All experiments use `--seed 42`. Seeds are fixed in:
- Python `random`
- NumPy `np.random`
- PyTorch `torch.manual_seed`
- `torch.backends.cudnn.deterministic = True`
- HuggingFace `Trainer(seed=42)`

---

## Experiment Tracking

All runs are logged to **Weights & Biases** under the project `hindi-asr-vaani`.  
Set `WANDB_PROJECT` env var before training. CSV fallback logs are written to `./logs/`.

---

## Deliverables

- [x] Training scripts (`train.py`, `preprocess.py`, `prepare_data.py`)
- [x] Evaluation scripts (`evaluate_ood.py`, `error_analysis.py`)
- [x] Plotting utilities (`plot_efficiency_curve.py`)
- [x] `requirements.txt` with pinned versions
- [x] PDF report (generate from `report/report.tex`)
- [x] Fixed seeds throughout
- [x] W&B / CSV experiment logs in `logs/`

---

## Generate Final LaTeX Report (PDF)

Create the report source at `report/report.tex`, then compile:

```bash
pdflatex -output-directory report report/report.tex
```

If your report has references/bibliography, run:

```bash
pdflatex -output-directory report report/report.tex
bibtex report/report
pdflatex -output-directory report report/report.tex
pdflatex -output-directory report report/report.tex
```

---

## License

MIT
