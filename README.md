# Handwritten Notes OCR

This project converts a photographed or scanned handwritten notes page into digital
text using two specialized models:

```text
Notes image
  -> PaddleOCR text detection
  -> ordered line crops
  -> TrOCR handwriting recognition
  -> TXT and JSON results
```

The detector and recognizer run in separate Python processes. This avoids a Windows
DLL conflict between PaddlePaddle and PyTorch and keeps each stage independently
testable.

## Project Layout

```text
src/                 Active page OCR, SMHD evaluation, and model packaging code
scripts/             Active SMHD dataset preparation and TrOCR fine-tuning scripts
data/smhd_lines/     Prepared SMHD line-crop fine-tuning dataset
data/sample_images/  Optional sample notes-page image for local OCR smoke tests
models/              TrOCR base checkpoint and model manifests
archive/             Old IAM work, smoke runs, caches, and previous experiments
```

## Current Base Model

The current recognizer starts from `microsoft/trocr-base-handwritten`, saved locally
at `models/best_trocr_base_handwritten`. The next training target is SMHD, using the
prepared line crops in `data/smhd_lines`.

The saved `models/best_model.pkl` file is a model manifest. It records the selected
model, metrics, and local checkpoint directory. The weights remain in the standard
Transformers model folder so they can be loaded reliably without duplicating a very
large state dictionary inside the PKL file.

## Run Sample Notes OCR

```powershell
.\.venv\Scripts\python.exe src\notes_ocr.py data\sample_images\image.png
```

Outputs:

- `outputs/sample_notes/result.txt`
- `outputs/sample_notes/result.json`
- `outputs/sample_notes/detection/detected_regions.png`
- `outputs/sample_notes/detection/line_crops/`

Evaluate the sample page against its visible transcription:

```powershell
.\.venv\Scripts\python.exe src\evaluate_text.py `
  --reference data\sample_images\image.txt `
  --prediction outputs\sample_notes\result.txt `
  --output outputs\sample_notes\accuracy.json
```

## Package The Selected Model

```powershell
.\.venv\Scripts\python.exe src\package_best_model.py
```

## Training Guidance

Do not fine-tune merely to produce a custom checkpoint. Keep the pretrained model
unless a candidate improves held-out character error rate. For domain improvement,
collect manually transcribed line crops from the target handwriting styles, preserve
separate validation/test writers, and select the checkpoint with the lowest CER.

## Prepare SMHD Line Crops

Build a page-held-out SMHD dataset for TrOCR fine-tuning:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_smhd_dataset.py `
  "C:\Users\vabil\Downloads\SMHD-forms\SMHD-forms\English-0160-0243" `
  --output data\smhd_lines `
  --work-output outputs\smhd_line_dataset_detection `
  --mismatch-policy skip-page
```

This writes:

- `data/smhd_lines/train/metadata.csv`
- `data/smhd_lines/validation/metadata.csv`
- `data/smhd_lines/test/metadata.csv`
- `data/smhd_lines/pages.csv`
- `data/smhd_lines/mismatch_review.csv`

The split is by page id, not by individual lines, so one page cannot leak across
train, validation, and test. The default mismatch policy skips pages where the
detector line count differs from the transcription line count; inspect
`mismatch_review.csv` before deciding whether any pages should be manually fixed
or exported with `--mismatch-policy truncate`.

The current prepared dataset contains 918 clean line pairs from 84 SMHD pages:
675 train, 169 validation, and 74 test. Pages with mismatched detector/transcript
line counts were skipped and recorded in `data/smhd_lines/mismatch_review.csv`.

## Fine-Tune TrOCR Base On SMHD

On Windows, the command is:

```powershell
.\.venv\Scripts\python.exe scripts\fine_tune_trocr_smhd.py `
  --dataset data\smhd_lines `
  --model models\best_trocr_base_handwritten `
  --output models\trocr_base_smhd_finetuned `
  --epochs 5 `
  --batch-size 2 `
  --gradient-accumulation-steps 4
```

The script saves the best validation checkpoint to
`models/trocr_base_smhd_finetuned/model`, writes `metrics.json`, and creates a
`trocr_smhd_model.pkl` manifest compatible with the existing OCR loader.

On Ubuntu, create a fresh environment and use the fine-tuning requirements. If
the project came from GitHub, the large local `model.safetensors` file is ignored,
so use the Hugging Face model id and let Transformers download the base model:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-finetune.txt
python scripts/fine_tune_trocr_smhd.py \
  --dataset data/smhd_lines \
  --model microsoft/trocr-base-handwritten \
  --output models/trocr_base_smhd_finetuned \
  --epochs 5 \
  --batch-size 2 \
  --gradient-accumulation-steps 4
```

## Evaluate SMHD Pages

```powershell
.\.venv\Scripts\python.exe src\evaluate_smhd.py `
  "C:\path\to\SMHD-forms\English-0160-0243" `
  --limit 5
```

See `SMHD_EVALUATION.md` for the representative evaluation already performed.
