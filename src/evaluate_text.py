import argparse
import json
from pathlib import Path

from jiwer import cer, wer


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate one OCR text result.")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--prediction", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    reference = Path(args.reference).read_text(encoding="utf-8").strip()
    prediction = Path(args.prediction).read_text(encoding="utf-8").strip()
    cer_value = cer(reference, prediction)
    wer_value = wer(reference, prediction)
    metrics = {
        "reference": str(Path(args.reference).as_posix()),
        "prediction": str(Path(args.prediction).as_posix()),
        "cer": cer_value,
        "wer": wer_value,
        "character_accuracy": max(0.0, 1.0 - cer_value),
        "word_accuracy": max(0.0, 1.0 - wer_value),
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
