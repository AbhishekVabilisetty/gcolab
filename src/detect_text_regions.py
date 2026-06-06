import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from paddleocr import TextDetection


def parse_args():
    parser = argparse.ArgumentParser(
        description="Detect and crop handwritten text lines with PaddleOCR."
    )
    parser.add_argument("input", help="Path to a notes-page image.")
    parser.add_argument("--output", required=True, help="Detection output directory.")
    parser.add_argument("--model", default="PP-OCRv5_server_det")
    parser.add_argument("--box-threshold", type=float, default=0.55)
    parser.add_argument(
        "--rotation",
        choices=("0", "90", "180", "270"),
        default="0",
        help="Clockwise page rotation applied before detection.",
    )
    return parser.parse_args()


def order_points(points):
    points = np.asarray(points, dtype=np.float32)
    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).reshape(-1)
    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(differences)]
    ordered[3] = points[np.argmax(differences)]
    return ordered


def crop_polygon(image, polygon, padding=8):
    points = order_points(polygon)
    top_left, top_right, bottom_right, bottom_left = points
    width = max(
        int(np.linalg.norm(bottom_right - bottom_left)),
        int(np.linalg.norm(top_right - top_left)),
    )
    height = max(
        int(np.linalg.norm(top_right - bottom_right)),
        int(np.linalg.norm(top_left - bottom_left)),
    )
    width = max(width, 1)
    height = max(height, 1)
    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(points, destination)
    crop = cv2.warpPerspective(
        image,
        matrix,
        (width, height),
        borderMode=cv2.BORDER_REPLICATE,
    )
    return cv2.copyMakeBorder(
        crop, padding, padding, padding, padding, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )


def sort_regions(polygons, scores):
    regions = []
    for polygon, score in zip(polygons, scores):
        points = np.asarray(polygon, dtype=np.float32)
        regions.append(
            {
                "polygon": points.astype(int).tolist(),
                "score": float(score),
                "top": float(points[:, 1].min()),
                "left": float(points[:, 0].min()),
            }
        )
    return sorted(regions, key=lambda item: (item["top"], item["left"]))


def region_bounds(region):
    points = np.asarray(region["polygon"], dtype=np.float32)
    return (
        float(points[:, 0].min()),
        float(points[:, 1].min()),
        float(points[:, 0].max()),
        float(points[:, 1].max()),
    )


def merge_same_line_regions(regions, image_width):
    merged = []
    for region in regions:
        x1, y1, x2, y2 = region_bounds(region)
        center_y = (y1 + y2) / 2
        height = y2 - y1
        best_index = None
        best_distance = None
        for index, candidate in enumerate(merged):
            cx1, cy1, cx2, cy2 = region_bounds(candidate)
            candidate_center_y = (cy1 + cy2) / 2
            candidate_height = cy2 - cy1
            horizontal_gap = max(0.0, max(cx1, x1) - min(cx2, x2))
            center_distance = abs(center_y - candidate_center_y)
            if (
                center_distance <= 0.55 * max(height, candidate_height)
                and horizontal_gap <= 0.20 * image_width
            ):
                if best_distance is None or center_distance < best_distance:
                    best_index = index
                    best_distance = center_distance

        if best_index is None:
            region["source_region_count"] = 1
            merged.append(region)
            continue

        candidate = merged[best_index]
        cx1, cy1, cx2, cy2 = region_bounds(candidate)
        left = min(cx1, x1)
        top = min(cy1, y1)
        right = max(cx2, x2)
        bottom = max(cy2, y2)
        source_count = candidate["source_region_count"] + 1
        candidate["polygon"] = [
            [int(left), int(top)],
            [int(right), int(top)],
            [int(right), int(bottom)],
            [int(left), int(bottom)],
        ]
        candidate["score"] = (
            candidate["score"] * candidate["source_region_count"] + region["score"]
        ) / source_count
        candidate["source_region_count"] = source_count
        candidate["top"] = top
        candidate["left"] = left

    return sorted(merged, key=lambda item: (item["top"], item["left"]))


def main():
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output)
    crops_dir = output_dir / "line_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(input_path))
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {input_path}")
    rotations = {
        "0": None,
        "90": cv2.ROTATE_90_CLOCKWISE,
        "180": cv2.ROTATE_180,
        "270": cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    if rotations[args.rotation] is not None:
        image = cv2.rotate(image, rotations[args.rotation])
    normalized_path = output_dir / "normalized_input.png"
    cv2.imwrite(str(normalized_path), image)

    detector = TextDetection(
        model_name=args.model,
        box_thresh=args.box_threshold,
        enable_mkldnn=False,
    )
    prediction = list(detector.predict(str(normalized_path)))[0].json["res"]
    raw_regions = sort_regions(prediction["dt_polys"], prediction["dt_scores"])
    regions = merge_same_line_regions(raw_regions, image.shape[1])

    annotated = image.copy()
    for index, region in enumerate(regions, start=1):
        crop_name = f"line_{index:03d}.png"
        crop = crop_polygon(image, region["polygon"])
        cv2.imwrite(str(crops_dir / crop_name), crop)
        region["crop"] = str((crops_dir / crop_name).as_posix())
        polygon = np.asarray(region["polygon"], dtype=np.int32)
        cv2.polylines(annotated, [polygon], True, (0, 180, 0), 2)
        anchor = tuple(polygon[np.argmin(polygon[:, 1])])
        cv2.putText(
            annotated,
            str(index),
            anchor,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 220),
            2,
            cv2.LINE_AA,
        )

    annotated_path = output_dir / "detected_regions.png"
    cv2.imwrite(str(annotated_path), annotated)
    manifest = {
        "input": str(input_path.as_posix()),
        "normalized_input": str(normalized_path.as_posix()),
        "rotation_clockwise": int(args.rotation),
        "detector": args.model,
        "box_threshold": args.box_threshold,
        "region_count": len(regions),
        "raw_region_count": len(raw_regions),
        "annotated_image": str(annotated_path.as_posix()),
        "regions": regions,
    }
    manifest_path = output_dir / "detections.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"detections": str(manifest_path), "region_count": len(regions)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
