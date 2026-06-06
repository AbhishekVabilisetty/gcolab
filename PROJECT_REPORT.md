# Project Report

## Final Pipeline

```text
Notes page
  -> PaddleOCR PP-OCRv5_server_det
  -> perspective-corrected line crops sorted top-to-bottom
  -> microsoft/trocr-base-handwritten
  -> conservative punctuation cleanup
  -> TXT and structured JSON
```

PaddleOCR detection and TrOCR recognition run in separate processes because loading
PaddlePaddle and PyTorch together causes a Windows DLL conflict in this environment.

## Selected Model

- Model: `microsoft/trocr-base-handwritten`
- Local checkpoint: `models/best_trocr_base_handwritten`
- PKL manifest: `models/best_model.pkl`
- Selection metric: lowest held-out character error rate

The PKL file stores model metadata, metrics, and the local checkpoint path. The
1.34 GB model weights remain in the standard Transformers checkpoint folder.

## Accuracy Results

### IAM Held-Out Line Recognition

- Samples: 20
- Character error rate: 6.31%
- Character accuracy: 93.69%
- Word error rate: 16.00%
- Word accuracy: 84.00%

Metrics: `outputs/evaluation/best_model_metrics.json`

### Sample Notes Page End-To-End

- Detected lines: 8
- Character error rate: 7.20%
- Character accuracy: 92.80%
- Word error rate: 27.91%
- Word accuracy: 72.09%

Metrics: `outputs/sample_notes/accuracy.json`

## Rejected Models

- Fine-tuned `trocr-small-handwritten`: 42.00% character accuracy
- Smoke fine-tune: 17.07% character accuracy

Both were archived because they underperformed the pretrained base model.

## Known Limitations

- Scientific notation, numbers, and units are harder than ordinary words.
- End-to-end accuracy depends on the detector producing exactly one crop per line.
- Accuracy on arbitrary user notes requires a larger labeled page-level test set.
- A CPU-only run is functional but slower than GPU inference.
