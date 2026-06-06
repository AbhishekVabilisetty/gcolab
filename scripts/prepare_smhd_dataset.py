import argparse
import csv
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path


SPLITS = ("train", "validation", "test")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Split SMHD pages by page id, detect line crops, and pair each crop "
            "with the matching transcription line."
        )
    )
    parser.add_argument("dataset", help="Folder containing paired SMHD .jpg and .txt files.")
    parser.add_argument("--output", default="data/smhd_lines")
    parser.add_argument("--work-output", default="outputs/smhd_line_dataset_detection")
    parser.add_argument("--rotation", choices=("0", "90", "180", "270"), default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional page limit for quick smoke runs. 0 means all pages.",
    )
    parser.add_argument(
        "--reuse-detections",
        action="store_true",
        help="Reuse existing detections.json files in --work-output when present.",
    )
    parser.add_argument(
        "--mismatch-policy",
        choices=("skip-page", "truncate", "fail"),
        default="skip-page",
        help=(
            "What to do when detected crop count differs from transcription line count. "
            "Default skips the page to avoid noisy labels."
        ),
    )
    return parser.parse_args()


def discover_pages(dataset_dir):
    pages = []
    for image_path in sorted(dataset_dir.glob("*.jpg")):
        text_path = image_path.with_suffix(".txt")
        if text_path.exists():
            pages.append({"page_id": image_path.stem, "image": image_path, "text": text_path})
    if not pages:
        raise FileNotFoundError(f"No paired .jpg/.txt SMHD pages found in {dataset_dir}")
    return pages


def split_counts(total, ratios):
    raw_counts = [total * ratio for ratio in ratios]
    counts = [int(value) for value in raw_counts]
    remainder = total - sum(counts)
    fractions = sorted(
        enumerate(value - int(value) for value in raw_counts),
        key=lambda item: item[1],
        reverse=True,
    )
    for index, _fraction in fractions[:remainder]:
        counts[index] += 1
    return counts


def split_pages(pages, args):
    ratios = [args.train_ratio, args.validation_ratio, args.test_ratio]
    ratio_total = sum(ratios)
    if ratio_total <= 0:
        raise ValueError("At least one split ratio must be positive.")
    ratios = [ratio / ratio_total for ratio in ratios]

    selected = list(pages)
    random.Random(args.seed).shuffle(selected)
    if args.limit > 0:
        selected = selected[: args.limit]

    counts = split_counts(len(selected), ratios)
    result = {}
    offset = 0
    for split, count in zip(SPLITS, counts):
        result[split] = sorted(selected[offset : offset + count], key=lambda item: item["page_id"])
        offset += count
    return result


def transcription_lines(path):
    for encoding in ("utf-8", "utf-8-sig", "cp1252"):
        try:
            text = path.read_text(encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
    return [line.strip() for line in text.splitlines() if line.strip()]


def run_detection(image_path, output_dir, rotation, reuse_detections):
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "detections.json"
    if reuse_detections and manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    detector_script = Path(__file__).resolve().parents[1] / "src" / "detect_text_regions.py"
    command = [
        sys.executable,
        str(detector_script),
        str(image_path),
        "--output",
        str(output_dir),
        "--rotation",
        rotation,
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    if completed.stdout.strip():
        print(completed.stdout.strip().splitlines()[-1])
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def clean_output_dirs(output_dir):
    for split in SPLITS:
        for name in ("images", "ground_truth"):
            path = output_dir / split / name
            if path.exists():
                shutil.rmtree(path)
            path.mkdir(parents=True, exist_ok=True)


def write_metadata(split_dir, rows):
    metadata_path = split_dir / "metadata.csv"
    fieldnames = [
        "id",
        "split",
        "page_id",
        "line_index",
        "image",
        "ground_truth",
        "text",
        "detection_score",
        "source_crop",
        "polygon",
    ]
    with metadata_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return metadata_path


def export_page(split, page, detections, lines, output_dir, mismatch_policy):
    regions = detections["regions"]
    detected_count = len(regions)
    line_count = len(lines)
    mismatch = detected_count != line_count

    if mismatch and mismatch_policy == "fail":
        raise ValueError(
            f"Line mismatch on page {page['page_id']}: "
            f"{detected_count} detections vs {line_count} transcription lines"
        )
    if mismatch and mismatch_policy == "skip-page":
        return [], {
            "page_id": page["page_id"],
            "split": split,
            "detected_lines": detected_count,
            "transcription_lines": line_count,
            "action": "skipped",
        }

    pair_count = min(detected_count, line_count)
    rows = []
    image_dir = output_dir / split / "images"
    truth_dir = output_dir / split / "ground_truth"
    for index in range(pair_count):
        region = regions[index]
        line_number = index + 1
        item_id = f"{page['page_id']}_line_{line_number:03d}"
        image_name = f"{item_id}.png"
        truth_name = f"{item_id}.txt"
        image_path = image_dir / image_name
        truth_path = truth_dir / truth_name
        source_crop = Path(region["crop"])
        shutil.copy2(source_crop, image_path)
        truth_path.write_text(lines[index] + "\n", encoding="utf-8")
        rows.append(
            {
                "id": item_id,
                "split": split,
                "page_id": page["page_id"],
                "line_index": line_number,
                "image": str(image_path.as_posix()),
                "ground_truth": str(truth_path.as_posix()),
                "text": lines[index],
                "detection_score": region.get("score", ""),
                "source_crop": str(source_crop.as_posix()),
                "polygon": json.dumps(region.get("polygon", []), separators=(",", ":")),
            }
        )

    review = None
    if mismatch:
        review = {
            "page_id": page["page_id"],
            "split": split,
            "detected_lines": detected_count,
            "transcription_lines": line_count,
            "action": f"truncated_to_{pair_count}",
        }
    return rows, review


def main():
    args = parse_args()
    dataset_dir = Path(args.dataset)
    output_dir = Path(args.output)
    work_output = Path(args.work_output)
    output_dir.mkdir(parents=True, exist_ok=True)
    work_output.mkdir(parents=True, exist_ok=True)
    clean_output_dirs(output_dir)

    pages = discover_pages(dataset_dir)
    page_splits = split_pages(pages, args)

    all_rows = {split: [] for split in SPLITS}
    page_rows = []
    review_rows = []
    for split in SPLITS:
        for page in page_splits[split]:
            detection_dir = work_output / page["page_id"] / "detection"
            detections = run_detection(page["image"], detection_dir, args.rotation, args.reuse_detections)
            lines = transcription_lines(page["text"])
            rows, review = export_page(
                split,
                page,
                detections,
                lines,
                output_dir,
                args.mismatch_policy,
            )
            all_rows[split].extend(rows)
            if review:
                review_rows.append(review)
            page_rows.append(
                {
                    "page_id": page["page_id"],
                    "split": split,
                    "image": str(page["image"].as_posix()),
                    "transcription": str(page["text"].as_posix()),
                    "detected_lines": len(detections["regions"]),
                    "transcription_lines": len(lines),
                    "exported_lines": len(rows),
                    "detection_manifest": str((detection_dir / "detections.json").as_posix()),
                }
            )
            print(
                json.dumps(
                    {
                        "page_id": page["page_id"],
                        "split": split,
                        "exported_lines": len(rows),
                        "detected_lines": len(detections["regions"]),
                        "transcription_lines": len(lines),
                    }
                )
            )

    split_summaries = []
    for split in SPLITS:
        split_dir = output_dir / split
        metadata_path = write_metadata(split_dir, all_rows[split])
        split_summaries.append(
            {
                "split": split,
                "pages": len(page_splits[split]),
                "lines": len(all_rows[split]),
                "metadata": str(metadata_path.as_posix()),
                "images": str((split_dir / "images").as_posix()),
                "ground_truth": str((split_dir / "ground_truth").as_posix()),
            }
        )

    page_manifest = output_dir / "pages.csv"
    with page_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(page_rows[0].keys()))
        writer.writeheader()
        writer.writerows(page_rows)

    review_path = output_dir / "mismatch_review.csv"
    with review_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["page_id", "split", "detected_lines", "transcription_lines", "action"],
        )
        writer.writeheader()
        writer.writerows(review_rows)

    summary = {
        "source_dataset": str(dataset_dir.as_posix()),
        "output": str(output_dir.as_posix()),
        "work_output": str(work_output.as_posix()),
        "seed": args.seed,
        "rotation_clockwise": int(args.rotation),
        "mismatch_policy": args.mismatch_policy,
        "source_pages_found": len(pages),
        "source_pages_used": sum(len(page_splits[split]) for split in SPLITS),
        "exported_lines": sum(len(all_rows[split]) for split in SPLITS),
        "mismatch_pages": len(review_rows),
        "pages_manifest": str(page_manifest.as_posix()),
        "mismatch_review": str(review_path.as_posix()),
        "splits": split_summaries,
    }
    summary_path = output_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
