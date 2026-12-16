#!/usr/bin/env python3
"""Evaluate the committed FlagBot corner detector on Open Images validation only.

This is evaluation-only: it does not train, change, or export a model.
It loads only the validation split and lets FiftyOne reuse its cached images.
Open Images boxes are axis-aligned, so corner error is measured against box
corners, not perspective-correct quadrilateral ground truth.
"""
import json
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import tensorflow as tf
import fiftyone as fo
import fiftyone.zoo as foz

SIDE = 160
MODEL_PATH = "app/src/main/assets/flag_detector.tflite"
REPORT_PATH = "flagbot_corner_detector_metrics.json"
DATASET_NAME = "flagbot-open-images-v6-flag-eval-v2"
MAX_IMAGES = 1000
CONFIDENCE_THRESHOLDS = (0.25, 0.38, 0.50, 0.65, 0.80)
IOU_THRESHOLDS = (0.50, 0.75)

def load_validation_records():
    print("Loading only the Open Images V6 validation split (up to 1,000 images).", flush=True)
    print("FiftyOne will reuse cached image files where available; no training split is requested.", flush=True)
    if DATASET_NAME in fo.list_datasets():
        dataset = fo.load_dataset(DATASET_NAME)
    else:
        dataset = foz.load_zoo_dataset(
            "open-images-v6",
            split="validation",
            label_types=["detections", "segmentations"],
            classes=["Flag"],
            max_samples=MAX_IMAGES,
            shuffle=True,
            seed=20261215,
            dataset_name=DATASET_NAME,
        )
    by_image = defaultdict(list)
    label_counts = {}
    for sample in dataset.iter_samples(progress=True):
        for field_name in ("detections", "segmentations"):
            labels = getattr(sample, field_name, None)
            if labels is None:
                continue
            label_counts[field_name] = label_counts.get(field_name, 0) + 1
            for det in getattr(labels, "detections", []):
                if str(getattr(det, "label", "")).strip().lower() != "flag":
                    continue
                box = getattr(det, "bounding_box", None)
                if box is not None and len(box) == 4 and box[2] > 0 and box[3] > 0:
                    by_image[sample.filepath].append(tuple(float(v) for v in box))
    print(f"Loaded annotation fields: {label_counts}", flush=True)
    records = [(path, boxes) for path, boxes in by_image.items() if Path(path).is_file()]
    print(f"Validation images with at least one usable Flag box: {len(records)}", flush=True)
    if not records:
        raise RuntimeError("No cached/loaded validation Flag boxes were found.")
    return records

def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2-ax1) * max(0.0, ay2-ay1)
    area_b = max(0.0, bx2-bx1) * max(0.0, by2-by1)
    return inter / max(area_a + area_b - inter, 1e-9)

def prepare_image(path):
    image = cv2.imread(path)
    if image is None:
        return None, None
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    scale = min(SIDE / w, SIDE / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    # Neutral letterbox fill; the detector's training script used randomized
    # backgrounds, so this is a documented, deterministic evaluation input.
    canvas = np.full((SIDE, SIDE, 3), 127, dtype=np.uint8)
    ox, oy = (SIDE - nw) // 2, (SIDE - nh) // 2
    canvas[oy:oy+nh, ox:ox+nw] = resized
    return canvas.astype(np.float32)[None, ...] / 255.0, (w, h, nw, nh, ox, oy)

def main():
    if not Path(MODEL_PATH).is_file():
        raise FileNotFoundError(f"Committed detector not found: {MODEL_PATH}")
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH, num_threads=2)
    interpreter.allocate_tensors()
    input_info = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]
    records = load_validation_records()

    samples = []
    skipped = 0
    for path, boxes in records:
        batch, transform = prepare_image(path)
        if batch is None:
            skipped += 1
            continue
        interpreter.set_tensor(input_info["index"], batch.astype(input_info["dtype"]))
        interpreter.invoke()
        pred = interpreter.get_tensor(output_info["index"]).reshape(-1)
        if len(pred) != 9:
            raise RuntimeError(f"Expected 9 detector outputs, got {len(pred)}")
        w, h, nw, nh, ox, oy = transform
        # Convert normalized letterboxed coordinates back to normalized
        # coordinates in the original image.
        pts = pred[:8].reshape(4, 2).astype(float)
        pts[:, 0] = (pts[:, 0] * SIDE - ox) / nw
        pts[:, 1] = (pts[:, 1] * SIDE - oy) / nh
        pts = np.clip(pts, 0.0, 1.0)
        px1, py1 = pts.min(axis=0)
        px2, py2 = pts.max(axis=0)
        predicted_box = (float(px1), float(py1), float(px2), float(py2))
        gt_boxes = [(x, y, x+bw, y+bh) for x, y, bw, bh in boxes]
        overlaps = [box_iou(predicted_box, gt) for gt in gt_boxes]
        best_idx = int(np.argmax(overlaps))
        best_iou = float(overlaps[best_idx])
        gx1, gy1, gx2, gy2 = gt_boxes[best_idx]
        gt_corners = np.array([[gx1,gy1],[gx2,gy1],[gx2,gy2],[gx1,gy2]], dtype=float)
        corner_error = float(np.mean(np.linalg.norm(pts - gt_corners, axis=1)))
        samples.append({
            "confidence": float(pred[8]),
            "iou": best_iou,
            "corner_error_normalized": corner_error,
            "corner_error_pixels": corner_error * float(np.hypot(w, h)),
            "gt_count": len(gt_boxes),
        })

    if not samples:
        raise RuntimeError("All validation images failed to load.")
    report = {
        "model": "committed flag_detector.tflite",
        "dataset": "Open Images V6 validation / Flag bounding boxes",
        "evaluation_images": len(samples),
        "skipped_images": skipped,
        "ground_truth_note": "Open Images annotations are axis-aligned boxes, not perspective quadrilaterals. Corner error therefore measures against rectangle corners.",
        "input_note": "Single full-image letterbox evaluation with neutral gray padding; this is model-level evaluation, not a full Android tiled-screen benchmark.",
        "threshold_results": {},
        "mean_best_iou": float(np.mean([s["iou"] for s in samples])),
        "median_best_iou": float(np.median([s["iou"] for s in samples])),
        "mean_corner_error_pixels": float(np.mean([s["corner_error_pixels"] for s in samples])),
        "median_corner_error_pixels": float(np.median([s["corner_error_pixels"] for s in samples])),
        "mean_confidence": float(np.mean([s["confidence"] for s in samples])),
    }
    for conf_t in CONFIDENCE_THRESHOLDS:
        for iou_t in IOU_THRESHOLDS:
            tp = sum(s["confidence"] >= conf_t and s["iou"] >= iou_t for s in samples)
            fp = sum(s["confidence"] >= conf_t and s["iou"] < iou_t for s in samples)
            fn = sum(s["confidence"] < conf_t or s["iou"] < iou_t for s in samples)
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
            report["threshold_results"][f"confidence_{conf_t:.2f}_iou_{iou_t:.2f}"] = {
                "confidence_threshold": conf_t, "iou_threshold": iou_t,
                "true_positives": int(tp), "false_positives": int(fp), "false_negatives": int(fn),
                "precision": precision, "recall": recall, "f1": f1,
            }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\n===== FLAGBOT CORNER DETECTOR EVALUATION =====", flush=True)
    print(f"Images evaluated: {len(samples)} | skipped: {skipped}", flush=True)
    print(f"Mean IoU: {report['mean_best_iou']:.2%} | median IoU: {report['median_best_iou']:.2%}", flush=True)
    print(f"Mean corner error: {report['mean_corner_error_pixels']:.1f}px | median: {report['median_corner_error_pixels']:.1f}px", flush=True)
    for key, m in report["threshold_results"].items():
        print(f"{key}: precision {m['precision']:.2%} | recall {m['recall']:.2%} | F1 {m['f1']:.2%}", flush=True)
    print(f"Saved {REPORT_PATH}", flush=True)

if __name__ == "__main__":
    main()
