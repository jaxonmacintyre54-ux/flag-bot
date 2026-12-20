#!/usr/bin/env python3
"""Train an experimental YOLO flag detector and log image-hit metrics each epoch.

The existing four-corner TFLite detector is deliberately left untouched.
Open Images supplies bounding boxes. Wild photos are positive-only and therefore
wild_accuracy is a positive-image detection hit rate, not precision.
"""
import csv, json, os, random, shutil
from pathlib import Path

import cv2
import numpy as np
import fiftyone as fo
import fiftyone.zoo as foz
from ultralytics import YOLO

SEED = 20261216
random.seed(SEED)
np.random.seed(SEED)
ROOT = Path("detector_yolo_data")
SIDE = 640
CONF = 0.25
IOU = 0.50
EPOCHS = int(os.environ.get("FLAGBOT_YOLO_EPOCHS", "30"))
BATCH = int(os.environ.get("FLAGBOT_YOLO_BATCH", "16"))
DEVICE = os.environ.get("FLAGBOT_YOLO_DEVICE", "")
METRICS_PATH = Path("flagbot_yolo_epoch_metrics.csv")

def prepare_split(split, limit, name):
    print(f"Loading Open Images V6 {split} Flag boxes (limit {limit})...", flush=True)
    if name in fo.list_datasets():
        fo.delete_dataset(name)
    ds = foz.load_zoo_dataset(
        "open-images-v6", split=split,
        label_types=["detections"], classes=["Flag"],
        max_samples=limit, shuffle=True, seed=SEED, dataset_name=name,
    )
    image_dir = ROOT / "images" / split
    label_dir = ROOT / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    # FiftyOne's Open Images zoo loader stores requested labels under its
    # configured label field (commonly "ground_truth"), not necessarily
    # sample.detections. Discover the actual Detections field from each sample.
    label_field = None
    for i, sample in enumerate(ds.iter_samples(progress=True)):
        boxes = []
        if label_field is None:
            for field_name in sample.field_names:
                value = sample[field_name]
                if hasattr(value, "detections"):
                    label_field = field_name
                    print(f"Open Images detection field: {label_field}", flush=True)
                    break
            if label_field is None:
                print(f"No Detections field found. Sample fields: {sample.field_names}", flush=True)
                continue
        label_container = sample[label_field]
        dets = getattr(label_container, "detections", []) or []
        for d in dets:
            if str(getattr(d, "label", "")).strip().lower() != "flag":
                continue
            x, y, w, h = map(float, d.bounding_box)
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(1.0, x + w), min(1.0, y + h)
            if x2 - x1 <= 0.002 or y2 - y1 <= 0.002:
                continue
            boxes.append((x1, y1, x2, y2))
        if not boxes or not Path(sample.filepath).is_file():
            continue
        dest = image_dir / f"{split}_{i:06d}.jpg"
        if not cv2.imwrite(str(dest), cv2.imread(sample.filepath)):
            continue
        with (label_dir / (dest.stem + ".txt")).open("w") as f:
            for x1,y1,x2,y2 in boxes:
                cx,cy = (x1+x2)/2, (y1+y2)/2
                f.write(f"0 {cx:.6f} {cy:.6f} {x2-x1:.6f} {y2-y1:.6f}\n")
        rows.append((str(dest), boxes))
    print(f"{split}: exported {len(rows)} annotated images.", flush=True)
    return rows

def prepare_wild():
    """Load held-out positive flag photos from Kaggle's numeric class folders.

    The class map is read directly from the repository. Importing
    scripts.external_flag_data here fails when this file is executed as a
    script in GitHub Actions (scripts is not an installed package).
    """
    out = ROOT / "wild"
    out.mkdir(parents=True, exist_ok=True)
    try:
        import kagglehub
        dataset_ref = os.environ.get(
            "FLAGBOT_KAGGLE_DATASET", "sjetley/country-flags-in-the-wild"
        )
        root = Path(kagglehub.dataset_download(dataset_ref))
        map_path = Path("data/class_id_map.json")
        if not map_path.is_file():
            raise FileNotFoundError(f"Numeric class map not found: {map_path}")
        class_map = json.loads(map_path.read_text(encoding="utf-8")).get("classes", {})
        valid = {str(k): str(v) for k, v in class_map.items()}
        image_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        candidates = []
        skipped_unmapped = 0
        skipped_test = 0
        for p in root.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in image_exts:
                continue
            try:
                relative_parts = p.relative_to(root).parts
            except ValueError:
                relative_parts = p.parts
            if any(part.lower() in {"test", "testing", "test_images", "testset"} for part in relative_parts[:-1]):
                skipped_test += 1
                continue
            # Use the nearest numeric ancestor, not just the immediate parent,
            # so nested image folders are supported.
            folder_id = next(
                (part for part in reversed(relative_parts[:-1]) if part.isdigit()),
                None,
            )
            if folder_id not in valid:
                skipped_unmapped += 1
                continue
            candidates.append(p)

        random.shuffle(candidates)
        paths = []
        for i, src in enumerate(candidates[:200]):
            dst = out / f"wild_{i:04d}{src.suffix.lower()}"
            image = cv2.imread(str(src))
            if image is not None and cv2.imwrite(str(dst), image):
                paths.append(str(dst))
        print(
            f"Wild dataset: {len(candidates)} mapped positive images found; "
            f"{len(paths)} copied for evaluation; "
            f"{skipped_test} test images excluded; "
            f"{skipped_unmapped} images skipped without a mapped numeric class.",
            flush=True,
        )
        if not paths:
            raise RuntimeError(
                "Kaggle download succeeded but no images matched data/class_id_map.json. "
                "Inspect the dataset folder layout and class IDs."
            )
        return paths
    except Exception as e:
        print(f"Wild photo set unavailable: {type(e).__name__}: {e}", flush=True)
        if os.environ.get("FLAGBOT_REQUIRE_WILD", "1") == "1":
            raise
        return []

def iou_xyxy(a,b):
    x1=max(a[0],b[0]); y1=max(a[1],b[1])
    x2=min(a[2],b[2]); y2=min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    aa=max(0,a[2]-a[0])*max(0,a[3]-a[1])
    bb=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/(aa+bb-inter+1e-9)

def hit_rate(model, rows, limit=None):
    if not rows:
        return float("nan")
    subset = rows if limit is None else rows[:limit]
    hits=0
    for item in subset:
        path, gt_boxes = item if isinstance(item, tuple) else (item, None)
        result = model.predict(path, imgsz=SIDE, conf=CONF, verbose=False)[0]
        preds = result.boxes.xyxy.cpu().numpy().tolist() if result.boxes is not None else []
        if gt_boxes is None:
            good = bool(preds)
        else:
            image = cv2.imread(path)
            h,w=image.shape[:2]
            gt=[(x1*w,y1*h,x2*w,y2*h) for x1,y1,x2,y2 in gt_boxes]
            good=any(iou_xyxy(p,g)>=IOU for p in preds for g in gt)
        hits += int(good)
    return hits / len(subset)

def main():
    if ROOT.exists():
        shutil.rmtree(ROOT)
    train_rows=prepare_split("train", 2500, "flagbot-yolo-openimages-train")
    val_rows=prepare_split("validation", 1000, "flagbot-yolo-openimages-val")
    if len(train_rows)<100 or len(val_rows)<20:
        raise RuntimeError(f"Not enough annotated data: train={len(train_rows)}, val={len(val_rows)}")
    wild_paths=prepare_wild()
    yaml_path=ROOT/"data.yaml"
    yaml_path.write_text(
        f"path: {ROOT.resolve()}\ntrain: images/train\nval: images/validation\nnc: 1\nnames: ['flag']\n",
        encoding="utf-8")
    # Small fixed subsets keep per-epoch custom metrics affordable.
    train_eval=train_rows[:min(80,len(train_rows))]
    val_eval=val_rows
    wild_eval=wild_paths[:80]
    print(
        f"Metric sample sizes: train-hit={len(train_eval)}, "
        f"validation-hit={len(val_eval)}, wild-hit={len(wild_eval)}. "
        "Validation hit rate requires at least one prediction with IoU >= 0.50; "
        "mAP50/mAP50-95 are separate COCO-style metrics.",
        flush=True,
    )
    model=YOLO(os.environ.get("FLAGBOT_YOLO_BASE", "yolo11n.pt"))
    metric_rows=[]
    def epoch_metrics(trainer):
        # Reuse the trained network through an inference wrapper for consistent hit-rate checks.
        probe=YOLO(os.environ.get("FLAGBOT_YOLO_BASE", "yolo11n.pt"))
        probe.model=trainer.model
        probe.task="detect"
        train_acc=hit_rate(probe, train_eval)
        val_acc=hit_rate(probe, val_eval)
        wild_acc=hit_rate(probe, wild_eval) if wild_eval else float("nan")
        m=trainer.metrics or {}
        row={
            "epoch": int(trainer.epoch)+1,
            "accuracy": train_acc,
            "val_accuracy": val_acc,
            "wild_accuracy": wild_acc,
            "precision": float(m.get("metrics/precision(B)", float("nan"))),
            "recall": float(m.get("metrics/recall(B)", float("nan"))),
            "mAP50": float(m.get("metrics/mAP50(B)", float("nan"))),
            "mAP50_95": float(m.get("metrics/mAP50-95(B)", float("nan"))),
        }
        metric_rows.append(row)
        with METRICS_PATH.open("w", newline="") as f:
            writer=csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader(); writer.writerows(metric_rows)
        # Persist JSON after every epoch too, so interrupted runs still leave
        # a downloadable metrics report.
        Path("flagbot_yolo_epoch_metrics.json").write_text(
            json.dumps(metric_rows, indent=2), encoding="utf-8"
        )
        print(
            f"Epoch {row['epoch']}: accuracy={train_acc:.1%} "
            f"val_accuracy={val_acc:.1%} "
            f"wild_accuracy={wild_acc:.1%} "
            f"precision={row['precision']:.3f} recall={row['recall']:.3f} "
            f"mAP50={row['mAP50']:.3f} mAP50-95={row['mAP50_95']:.3f}",
            flush=True)
    model.add_callback("on_fit_epoch_end", epoch_metrics)
    args=dict(data=str(yaml_path), epochs=EPOCHS, imgsz=SIDE, batch=BATCH,
              workers=2, patience=7, project="runs/flagbot", name="yolo11n",
              exist_ok=True, pretrained=True, plots=True, verbose=True)
    if DEVICE:
        args["device"]=DEVICE
    model.train(**args)
    best=Path("runs/flagbot/yolo11n/weights/best.pt")
    if best.exists():
        shutil.copy2(best, "flagbot-yolo11n-best.pt")
        print("Saved experimental weights: flagbot-yolo11n-best.pt", flush=True)
    Path("flagbot_yolo_epoch_metrics.json").write_text(
        json.dumps(metric_rows, indent=2), encoding="utf-8")
    print("Existing Android TFLite detector was not modified.", flush=True)

if __name__=="__main__":
    main()
