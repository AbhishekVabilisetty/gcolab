import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from jiwer import cer, wer
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    default_data_collator,
)
from transformers import logging as transformers_logging


transformers_logging.set_verbosity_error()
warnings.filterwarnings("ignore", category=FutureWarning)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune TrOCR base on the prepared SMHD line-crop dataset."
    )
    parser.add_argument("--dataset", default="data/smhd_lines")
    parser.add_argument(
        "--model",
        default="models/best_trocr_base_handwritten",
        help=(
            "Base model id or local model directory. Defaults to the cached "
            "microsoft/trocr-base-handwritten checkpoint."
        ),
    )
    parser.add_argument("--output", default="models/trocr_base_smhd_finetuned")
    parser.add_argument("--epochs", type=float, default=5.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-target-length", type=int, default=128)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--save-manifest", default="trocr_smhd_model.pkl")
    return parser.parse_args()


def read_metadata(path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class LineCropDataset(Dataset):
    def __init__(self, rows, processor, max_target_length):
        self.rows = rows
        self.processor = processor
        self.max_target_length = max_target_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = Image.open(row["image"]).convert("RGB")
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values[0]
        labels = self.processor.tokenizer(
            row["text"],
            padding="max_length",
            max_length=self.max_target_length,
            truncation=True,
        ).input_ids
        labels = [
            label if label != self.processor.tokenizer.pad_token_id else -100
            for label in labels
        ]
        return {"pixel_values": pixel_values, "labels": labels}


def build_training_args(output_dir, args):
    kwargs = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "num_train_epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "predict_with_generate": True,
        "generation_max_length": args.max_target_length,
        "generation_num_beams": args.num_beams,
        "logging_steps": 20,
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "cer",
        "greater_is_better": False,
        "report_to": [],
        "fp16": False,
        "dataloader_pin_memory": False,
    }
    try:
        return Seq2SeqTrainingArguments(eval_strategy="epoch", **kwargs)
    except TypeError:
        return Seq2SeqTrainingArguments(evaluation_strategy="epoch", **kwargs)


def configure_model(model, processor, args):
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    model.config.eos_token_id = processor.tokenizer.sep_token_id
    model.generation_config.max_length = args.max_target_length
    model.generation_config.early_stopping = True
    model.generation_config.no_repeat_ngram_size = 3
    model.generation_config.length_penalty = 2.0
    model.generation_config.num_beams = args.num_beams


def make_metric_fn(processor):
    def compute_metrics(pred):
        predictions = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
        label_ids = np.where(
            pred.label_ids != -100,
            pred.label_ids,
            processor.tokenizer.pad_token_id,
        )
        pred_text = processor.batch_decode(predictions, skip_special_tokens=True)
        label_text = processor.batch_decode(label_ids, skip_special_tokens=True)
        return {"cer": cer(label_text, pred_text), "wer": wer(label_text, pred_text)}

    return compute_metrics


def main():
    args = parse_args()
    dataset_dir = Path(args.dataset)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_rows = read_metadata(dataset_dir / "train" / "metadata.csv")
    validation_rows = read_metadata(dataset_dir / "validation" / "metadata.csv")
    test_rows = read_metadata(dataset_dir / "test" / "metadata.csv")
    if not train_rows:
        raise ValueError(f"No training rows found in {dataset_dir / 'train' / 'metadata.csv'}")
    if not validation_rows:
        raise ValueError(
            f"No validation rows found in {dataset_dir / 'validation' / 'metadata.csv'}"
        )

    print(f"Loading processor/model: {args.model}")
    processor = TrOCRProcessor.from_pretrained(args.model, use_fast=False)
    model = VisionEncoderDecoderModel.from_pretrained(args.model)
    configure_model(model, processor, args)

    train_dataset = LineCropDataset(train_rows, processor, args.max_target_length)
    validation_dataset = LineCropDataset(validation_rows, processor, args.max_target_length)
    test_dataset = (
        LineCropDataset(test_rows, processor, args.max_target_length) if test_rows else None
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=build_training_args(output_dir, args),
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=default_data_collator,
        processing_class=processor,
        compute_metrics=make_metric_fn(processor),
    )

    print(
        "Training started. Keep the page-held-out test split untouched until final model selection."
    )
    train_result = trainer.train()
    validation_metrics = trainer.evaluate()
    test_metrics = trainer.predict(test_dataset).metrics if test_dataset else {}

    model_dir = output_dir / "model"
    processor.save_pretrained(model_dir)
    trainer.model.save_pretrained(model_dir)

    metrics = {
        "train": train_result.metrics,
        "validation": validation_metrics,
        "test": test_metrics,
        "rows": {
            "train": len(train_rows),
            "validation": len(validation_rows),
            "test": len(test_rows),
        },
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    manifest_path = output_dir / args.save_manifest
    torch.save(
        {
            "artifact_type": "trocr_model_manifest",
            "model_name": "trocr-base-handwritten-smhd",
            "base_model": args.model,
            "dataset": str(dataset_dir.as_posix()),
            "model_dir": str(model_dir.as_posix()),
            "metrics": metrics,
        },
        manifest_path,
    )

    print(f"Saved model folder: {model_dir}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved model manifest: {manifest_path}")
    print(f"Validation CER: {validation_metrics.get('eval_cer')}")
    if test_metrics:
        print(f"Test CER: {test_metrics.get('test_cer')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
