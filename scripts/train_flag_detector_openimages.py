#!/usr/bin/env python3
"""Train FlagBot's four-corner detector with Open Images V6 Flag boxes.

Open Images labels these objects as "Flag", not by country. Its images are
therefore used only for localization, never for country classification.
"""
import random
import numpy as np
import cv2
import tensorflow as tf
import fiftyone as fo
import fiftyone.zoo as foz
from fiftyone.utils.openimages import get_classes, get_segmentation_classes
from pathlib import Path

SEED = 20261215
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
SIDE = 160
ASSET = "app/src/main/assets/flag_detector.tflite"
FLAG_FIELDS = ("detections", "segmentations")

def load_open_images(split, limit, dataset_name):
    print(f"Loading Open Images V6 {split}: Flag bounding boxes, up to {limit} images...", flush=True)
    # Remove partial datasets left by earlier attempts so changed label types are reloaded.
    if dataset_name in fo.list_datasets():
        print(f"Deleting stale FiftyOne dataset {dataset_name}", flush=True)
        fo.delete_dataset(dataset_name)
    dataset = foz.load_zoo_dataset(
        "open-images-v6",
        split=split,
        label_types=["detections", "segmentations"],
        classes=["Flag"],
        max_samples=limit,
        shuffle=True,
        seed=SEED,
        dataset_name=dataset_name,
    )
    records = []
    label_counts = {}
    for sample in dataset.iter_samples(progress=True):
        for field_name in FLAG_FIELDS:
            labels = getattr(sample, field_name, None)
            if labels is None:
                continue
            label_counts[field_name] = label_counts.get(field_name, 0) + 1
            for det in getattr(labels, "detections", []):
                if str(getattr(det, "label", "")).strip().lower() != "flag":
                    continue
                box = getattr(det, "bounding_box", None)
                if box is None or len(box) != 4:
                    continue
                box = tuple(float(v) for v in box)
                if box[2] <= 0.01 or box[3] <= 0.01:
                    continue
                image_path = sample.filepath
                if not Path(image_path).is_file() or cv2.imread(image_path) is None:
                    continue
                records.append((image_path, box))
    print(
        f"Open Images {split}: {len(records)} usable flag boxes from {len(dataset)} images; "
        f"loaded label fields: {label_counts}.",
        flush=True,
    )
    if not records:
        print(f"Available sample fields: {list(dataset.get_field_schema().keys())}", flush=True)
        print("No Flag instances were exposed as detection objects; refusing to train.", flush=True)
    return records

def random_background():
    bg = np.random.randint(18, 238, (SIDE, SIDE, 3), dtype=np.uint8)
    for _ in range(random.randint(5, 22)):
        x1, y1 = random.randrange(SIDE), random.randrange(SIDE)
        x2, y2 = min(SIDE, x1 + random.randint(3, 95)), min(SIDE, y1 + random.randint(2, 45))
        cv2.rectangle(bg, (x1, y1), (x2, y2),
                      tuple(random.randint(0, 255) for _ in range(3)), -1)
    return bg

def sample_synthetic():
    bg = random_background()
    target = np.zeros(9, dtype=np.float32)
    if random.random() < 0.32:
        for _ in range(random.randint(1, 5)):
            x1, y1 = random.randrange(SIDE), random.randrange(SIDE)
            x2, y2 = min(SIDE, x1 + random.randint(8, 145)), min(SIDE, y1 + random.randint(4, 100))
            color = tuple(random.randint(0, 255) for _ in range(3))
            if random.random() < 0.5:
                cv2.rectangle(bg, (x1, y1), (x2, y2), color, -1)
            else:
                cv2.circle(bg, (x1, y1), random.randint(3, 35), color, -1)
        if random.random() < 0.65:
            bg = cv2.GaussianBlur(bg, (5, 5), random.uniform(.2, 2.8))
        return bg, target

    # Synthetic positive examples preserve the existing broad flag-shape coverage.
    colors = [tuple(random.randint(0, 255) for _ in range(3)) for _ in range(3)]
    fw, fh = random.randint(35, 132), random.randint(24, 105)
    x, y = random.randint(8, SIDE - fw - 8), random.randint(8, SIDE - fh - 8)
    flag = np.zeros((fh, fw, 3), dtype=np.uint8)
    for i, color in enumerate(colors):
        y0, y1 = i * fh // 3, (i + 1) * fh // 3
        flag[y0:y1] = color
    jitter = random.randint(0, 8)
    dst = np.float32([
        [x + random.randint(-jitter, jitter), y + random.randint(-jitter, jitter)],
        [x + fw + random.randint(-jitter, jitter), y + random.randint(-jitter, jitter)],
        [x + fw + random.randint(-jitter, jitter), y + fh + random.randint(-jitter, jitter)],
        [x + random.randint(-jitter, jitter), y + fh + random.randint(-jitter, jitter)],
    ])
    dst[:, 0] = np.clip(dst[:, 0], 1, SIDE - 2)
    dst[:, 1] = np.clip(dst[:, 1], 1, SIDE - 2)
    matrix = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [fw - 1, 0], [fw - 1, fh - 1], [0, fh - 1]]), dst)
    warped = cv2.warpPerspective(flag, matrix, (SIDE, SIDE))
    mask = cv2.warpPerspective(np.full((fh, fw), 255, np.uint8), matrix, (SIDE, SIDE))
    bg[mask > 0] = warped[mask > 0]
    if random.random() < 0.3:
        bg = cv2.GaussianBlur(bg, (5, 5), random.uniform(.3, 2.5))
    target[:8] = (dst.reshape(-1) / (SIDE - 1)).astype(np.float32)
    target[8] = 1.0
    return bg, target

def sample_real(record):
    path, box = record
    image = cv2.imread(path)
    if image is None:
        return sample_synthetic()
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    scale = min(SIDE / w, SIDE / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = random_background()
    ox, oy = (SIDE - nw) // 2, (SIDE - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized

    x, y, bw, bh = box
    corners = np.float32([
        [ox + x * nw, oy + y * nh],
        [ox + (x + bw) * nw, oy + y * nh],
        [ox + (x + bw) * nw, oy + (y + bh) * nh],
        [ox + x * nw, oy + (y + bh) * nh],
    ])
    corners[:, 0] = np.clip(corners[:, 0], 1, SIDE - 2)
    corners[:, 1] = np.clip(corners[:, 1], 1, SIDE - 2)
    target = np.zeros(9, dtype=np.float32)
    target[:8] = (corners.reshape(-1) / (SIDE - 1)).astype(np.float32)
    target[8] = 1.0

    if random.random() < 0.3:
        canvas = cv2.GaussianBlur(canvas, (5, 5), random.uniform(.2, 2.0))
    if random.random() < 0.35:
        factor = random.uniform(.65, 1.35)
        canvas = np.clip(canvas.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    return canvas, target

class Samples(tf.keras.utils.Sequence):
    def __init__(self, batches, real_records, batch_size=32, **kwargs):
        super().__init__(**kwargs)
        self.batches = batches
        self.real_records = real_records
        self.batch_size = batch_size
    def __len__(self):
        return self.batches
    def __getitem__(self, index):
        pairs = []
        for _ in range(self.batch_size):
            if self.real_records and random.random() < 0.55:
                pairs.append(sample_real(random.choice(self.real_records)))
            else:
                pairs.append(sample_synthetic())
        x = np.stack([p[0] for p in pairs]).astype(np.float32) / 255.0
        y = np.stack([p[1] for p in pairs])
        return x, y

def detector_loss(y_true, y_pred):
    confidence = tf.keras.losses.binary_crossentropy(y_true[:, 8], y_pred[:, 8])
    corner = tf.reduce_mean(tf.square(y_true[:, :8] - y_pred[:, :8]), axis=1)
    return confidence + 4.0 * corner * y_true[:, 8]

boxable_classes = set(get_classes(version="v6"))
segmentation_classes = set(get_segmentation_classes(version="v6"))
print(f"Open Images V6 class check: Flag in boxable={('Flag' in boxable_classes)}, "
      f"Flag in segmentation={('Flag' in segmentation_classes)}", flush=True)
if "Flag" not in boxable_classes and "Flag" not in segmentation_classes:
    raise RuntimeError("Open Images V6 does not expose a class named 'Flag' in its annotation class lists.")

train_records = load_open_images("train", 5000, "flagbot-open-images-v6-flag-train-fresh")
val_records = load_open_images("validation", 1000, "flagbot-open-images-v6-flag-validation-fresh")
if len(train_records) < 500:
    raise RuntimeError(f"Only {len(train_records)} Open Images training flag boxes; refusing weak detector training.")
if len(val_records) < 50:
    raise RuntimeError(f"Only {len(val_records)} Open Images validation flag boxes; refusing unreliable validation.")

inputs = tf.keras.Input((SIDE, SIDE, 3))
x = inputs
for filters, stride in ((16, 2), (24, 2), (32, 2), (48, 2), (64, 2)):
    x = tf.keras.layers.SeparableConv2D(filters, 3, strides=stride, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("swish")(x)
x = tf.keras.layers.Flatten()(x)
x = tf.keras.layers.Dense(160, activation="swish")(x)
x = tf.keras.layers.Dropout(.15)(x)
outputs = tf.keras.layers.Dense(9, activation="sigmoid")(x)
model = tf.keras.Model(inputs, outputs)
model.compile(optimizer=tf.keras.optimizers.Adam(.001), loss=detector_loss)
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=.5, patience=2, min_lr=.00008),
]
print("Training detector with real Open Images flag boxes plus synthetic hard negatives...", flush=True)
model.fit(
    Samples(160, train_records),
    validation_data=Samples(32, val_records),
    epochs=24,
    callbacks=callbacks,
    verbose=2,
)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
blob = converter.convert()
Path(ASSET).parent.mkdir(parents=True, exist_ok=True)
Path(ASSET).write_bytes(blob)
print(f"Saved Open Images-trained detector: {len(blob)} bytes.", flush=True)
