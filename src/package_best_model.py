import argparse
import json
from pathlib import Path

import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


def parse_args():
    parser = argparse.ArgumentParser(description="Save the selected TrOCR model and PKL manifest.")
    parser.add_argument("--model", default="microsoft/trocr-base-handwritten")
    parser.add_argument("--output", default="models/best_trocr_base_handwritten")
    parser.add_argument("--artifact", default="models/best_model.pkl")
    parser.add_argument("--metrics", default="outputs/evaluation/best_model_metrics.json")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    processor = TrOCRProcessor.from_pretrained(args.model, use_fast=False)
    model = VisionEncoderDecoderModel.from_pretrained(args.model)
    processor.save_pretrained(output_dir)
    model.save_pretrained(output_dir)

    metrics_path = Path(args.metrics)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    artifact = {
        "artifact_type": "trocr_model_manifest",
        "model_name": args.model,
        "model_dir": str(output_dir),
        "metrics": metrics,
        "notes": "PKL manifest for the saved best model. Weights are stored in model_dir.",
    }
    artifact_path = Path(args.artifact)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, artifact_path)
    print(f"Saved model: {output_dir}")
    print(f"Saved PKL artifact: {artifact_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
