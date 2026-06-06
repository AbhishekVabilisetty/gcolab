# Prompt For Ubuntu Codex Session

Paste this into the new Codex session after copying the project to Ubuntu:

```text
You are working in my Handwritten Notes OCR project copied from Windows to Ubuntu.

Goal: fine-tune TrOCR base on the prepared SMHD line-crop dataset and report validation/test CER/WER.

Important project state:
- Active dataset is `data/smhd_lines`.
- If this project was transferred with GitHub, the large local `models/best_trocr_base_handwritten/model.safetensors` file is intentionally not included. Use `microsoft/trocr-base-handwritten` as the `--model` value so Transformers downloads the base model on Ubuntu.
- Do not use IAM; IAM and old smoke/output runs were moved to `archive/handoff_unused_2026-06-06`.
- `data/smhd_lines/dataset_summary.json` says the prepared SMHD dataset has 918 clean line pairs from 84 source pages:
  - train: 675 lines
  - validation: 169 lines
  - test: 74 lines
- Pages with detector/transcript count mismatches were skipped and are listed in `data/smhd_lines/mismatch_review.csv`.
- Base model for GitHub/Ubuntu training: `microsoft/trocr-base-handwritten`.
- Fine-tuning script is `scripts/fine_tune_trocr_smhd.py`.
- The script saves the best checkpoint to `models/trocr_base_smhd_finetuned/model`, metrics to `models/trocr_base_smhd_finetuned/metrics.json`, and a manifest to `models/trocr_base_smhd_finetuned/trocr_smhd_model.pkl`.

Please do the following:
1. Inspect the project structure and confirm `data/smhd_lines` exists.
2. Create/activate a Python venv if needed.
3. Install fine-tuning dependencies from `requirements-finetune.txt`. If the machine has an NVIDIA GPU, verify PyTorch sees CUDA before training.
4. Run a tiny training smoke test first, ideally one very small epoch or a minimal trainer sanity check, without damaging the real output directory.
5. If the smoke test passes, run:

python scripts/fine_tune_trocr_smhd.py \
  --dataset data/smhd_lines \
  --model microsoft/trocr-base-handwritten \
  --output models/trocr_base_smhd_finetuned \
  --epochs 5 \
  --batch-size 2 \
  --gradient-accumulation-steps 4

6. After training, open `models/trocr_base_smhd_finetuned/metrics.json` and summarize train, validation, and test CER/WER.
7. Do not use the test split for model selection; use validation CER for selection and report test CER only at the end.
```
