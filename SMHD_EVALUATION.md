# SMHD English Evaluation

Dataset checked:

`C:\Users\vabil\Downloads\SMHD-forms\SMHD-forms\English-0160-0243`

The folder contains 84 paired full-page `.jpg` images and `.txt` transcriptions.
Five representative pages were evaluated: `0160`, `0161`, `0162`, `0200`, and
`0243`.

## Results

### Exact Transcription Comparison

- Character accuracy: 89.37%
- Word accuracy: 59.18%

### Formatting-Normalized Comparison

Whitespace is collapsed and spaces before punctuation are removed from both the
reference and prediction.

- Character accuracy: 91.22%
- Word accuracy: 78.54%

The normalized comparison is useful because SMHD transcription rules deliberately
place spaces around punctuation, while this project's output cleanup removes those
spaces.

## Page-Level Character Accuracy

| Page | Exact | Normalized |
| --- | ---: | ---: |
| 0160 | 95.56% | 96.77% |
| 0161 | 94.61% | 96.39% |
| 0162 | 81.92% | 84.01% |
| 0200 | 89.80% | 92.14% |
| 0243 | 84.23% | 85.96% |

## Findings

- PaddleOCR detects normal prose rows well.
- Merging same-baseline fragments improved page `0160` from 85.20% to 95.56%.
- PaddleOCR occasionally combines two handwritten rows into one region. TrOCR is a
  single-line recognizer, so these crops cause severe recognition errors.
- Definitions, numbered lists, arrows, strikethrough text, and irregular layouts are
  harder than ordinary prose.
- The imported Microsoft model is reasonably strong on SMHD, but it has not been
  fine-tuned on SMHD handwriting.

## Next Fine-Tuning Step

The SMHD fine-tuning path is now:

1. Split the 84 pages by page id into train, validation, and test.
2. Run PaddleOCR detection on each page and export ordered line crops.
3. Pair crop `N` with transcription line `N` only when the counts align.
4. Fine-tune `microsoft/trocr-base-handwritten` from the local
   `models/best_trocr_base_handwritten` checkpoint.
5. Select by validation CER, then report the untouched test CER.

Commands are documented in `README.md` under "Prepare SMHD Line Crops" and
"Fine-Tune TrOCR Base On SMHD".

## Run More Pages

```powershell
.\.venv\Scripts\python.exe src\evaluate_smhd.py `
  "C:\Users\vabil\Downloads\SMHD-forms\SMHD-forms\English-0160-0243" `
  --output outputs\smhd_full `
  --limit 84
```

On the current CPU-only machine, the full 84-page evaluation will take roughly two
hours.
