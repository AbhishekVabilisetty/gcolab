import argparse
import csv
import json
import re
import time
from pathlib import Path

import torch
from jiwer import cer, wer
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from notes_ocr import load_artifact, recognize_crop, run_detection


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate the notes OCR pipeline on paired SMHD page images and text."
    )
    parser.add_argument("dataset", help="Folder containing paired .jpg and .txt files.")
    parser.add_argument("--artifact", default="models/best_model.pkl")
    parser.add_argument("--output", default="outputs/smhd_english")
    parser.add_argument("--rotation", choices=("0", "90", "180", "270"), default="0")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--num-beams", type=int, default=4)
    return parser.parse_args()


def normalize_for_comparison(text):
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\s+([,.;:!?])", r"\1", text)


def main():
    args = parse_args()
    dataset_dir = Path(args.dataset)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(dataset_dir.glob("*.jpg"))[args.start :]
    if args.limit > 0:
        image_paths = image_paths[: args.limit]

    artifact = load_artifact(args.artifact)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = TrOCRProcessor.from_pretrained(artifact["model_dir"], use_fast=False)
    model = VisionEncoderDecoderModel.from_pretrained(artifact["model_dir"]).to(device).eval()

    rows = []
    all_references = []
    all_predictions = []
    for image_path in image_paths:
        started = time.perf_counter()
        page_dir = output_dir / image_path.stem
        detections = run_detection(image_path, page_dir / "detection", args.rotation)
        lines = []
        for region in detections["regions"]:
            lines.append(recognize_crop(region["crop"], processor, model, device, args))
        prediction = "\n".join(line for line in lines if line)
        reference = image_path.with_suffix(".txt").read_text(encoding="utf-8").strip()
        (page_dir / "prediction.txt").write_text(prediction + "\n", encoding="utf-8")
        page_result = {
            "id": image_path.stem,
            "detected_lines": len(lines),
            "reference_lines": len(reference.splitlines()),
            "cer": cer(reference, prediction),
            "wer": wer(reference, prediction),
            "character_accuracy": max(0.0, 1.0 - cer(reference, prediction)),
            "word_accuracy": max(0.0, 1.0 - wer(reference, prediction)),
            "normalized_character_accuracy": max(
                0.0,
                1.0 - cer(normalize_for_comparison(reference), normalize_for_comparison(prediction)),
            ),
            "normalized_word_accuracy": max(
                0.0,
                1.0 - wer(normalize_for_comparison(reference), normalize_for_comparison(prediction)),
            ),
            "runtime_seconds": time.perf_counter() - started,
        }
        rows.append(page_result)
        all_references.append(reference)
        all_predictions.append(prediction)
        print(json.dumps(page_result))

    aggregate_reference = "\n".join(all_references)
    aggregate_prediction = "\n".join(all_predictions)
    normalized_reference = normalize_for_comparison(aggregate_reference)
    normalized_prediction = normalize_for_comparison(aggregate_prediction)
    summary = {
        "dataset": str(dataset_dir),
        "pages": len(rows),
        "rotation_clockwise": int(args.rotation),
        "cer": cer(aggregate_reference, aggregate_prediction),
        "wer": wer(aggregate_reference, aggregate_prediction),
        "character_accuracy": max(0.0, 1.0 - cer(aggregate_reference, aggregate_prediction)),
        "word_accuracy": max(0.0, 1.0 - wer(aggregate_reference, aggregate_prediction)),
        "normalized_cer": cer(normalized_reference, normalized_prediction),
        "normalized_wer": wer(normalized_reference, normalized_prediction),
        "normalized_character_accuracy": max(
            0.0, 1.0 - cer(normalized_reference, normalized_prediction)
        ),
        "normalized_word_accuracy": max(
            0.0, 1.0 - wer(normalized_reference, normalized_prediction)
        ),
        "mean_detected_lines": sum(row["detected_lines"] for row in rows) / len(rows),
        "mean_reference_lines": sum(row["reference_lines"] for row in rows) / len(rows),
        "pages_detail": rows,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output_dir / "pages.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
