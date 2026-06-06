import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


def parse_args():
    parser = argparse.ArgumentParser(
        description="Recognize a handwritten notes page using PaddleOCR detection and TrOCR."
    )
    parser.add_argument("input", help="Path to a notes-page image.")
    parser.add_argument("--artifact", default="models/best_model.pkl")
    parser.add_argument("--output", default="outputs/sample_notes")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument(
        "--rotation",
        choices=("0", "90", "180", "270"),
        default="0",
        help="Clockwise page rotation applied before detection.",
    )
    return parser.parse_args()


def load_artifact(path):
    artifact = torch.load(path, map_location="cpu", weights_only=False)
    if artifact.get("artifact_type") != "trocr_model_manifest":
        raise ValueError(f"Unsupported model artifact: {path}")
    return artifact


def run_detection(input_path, output_dir, rotation="0"):
    detector_script = Path(__file__).with_name("detect_text_regions.py")
    command = [
        sys.executable,
        str(detector_script),
        str(input_path),
        "--output",
        str(output_dir),
        "--rotation",
        rotation,
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    if completed.stdout.strip():
        print(completed.stdout.strip().splitlines()[-1])
    return json.loads((output_dir / "detections.json").read_text(encoding="utf-8"))


def recognize_crop(path, processor, model, device, args):
    image = Image.open(path).convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
    with torch.inference_mode():
        generated_ids = model.generate(
            pixel_values,
            max_new_tokens=args.max_new_tokens,
            num_beams=args.num_beams,
            early_stopping=True,
        )
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    text = re.sub(r"\s+([,.;:!?%])", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text


def main():
    args = parse_args()
    started = time.perf_counter()
    input_path = Path(args.input)
    output_dir = Path(args.output)
    detection_dir = output_dir / "detection"
    output_dir.mkdir(parents=True, exist_ok=True)

    artifact = load_artifact(args.artifact)
    model_dir = Path(artifact["model_dir"])
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory from artifact does not exist: {model_dir}")

    detections = run_detection(input_path, detection_dir, args.rotation)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = TrOCRProcessor.from_pretrained(model_dir, use_fast=False)
    model = VisionEncoderDecoderModel.from_pretrained(model_dir).to(device).eval()

    lines = []
    for index, region in enumerate(detections["regions"], start=1):
        text = recognize_crop(region["crop"], processor, model, device, args)
        lines.append(
            {
                "index": index,
                "text": text,
                "detection_score": region["score"],
                "polygon": region["polygon"],
                "crop": region["crop"],
            }
        )
        print(f"{index:03d}: {text}")

    full_text = "\n".join(line["text"] for line in lines if line["text"])
    elapsed = time.perf_counter() - started
    result = {
        "input": str(input_path.as_posix()),
        "artifact": str(Path(args.artifact).as_posix()),
        "model_name": artifact["model_name"],
        "device": str(device),
        "line_count": len(lines),
        "runtime_seconds": elapsed,
        "full_text": full_text,
        "lines": lines,
    }
    (output_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (output_dir / "result.txt").write_text(full_text + "\n", encoding="utf-8")
    print(f"Wrote results to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
