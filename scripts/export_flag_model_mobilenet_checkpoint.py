#!/usr/bin/env python3
"""Export the best saved MobileNetV2 fine-tuning checkpoint without retraining."""
import json
import os
import tensorflow as tf

CHECKPOINT = "/tmp/flagbot_mobilenet_finetune_best.keras"
LABELS = "app/src/main/assets/flag_labels.json"
OUT_MODEL = "app/src/main/assets/mobilenet_flag_model.tflite"
OUT_LABELS = "app/src/main/assets/mobilenet_flag_labels.json"

if not os.path.isfile(CHECKPOINT):
    raise SystemExit(f"Missing recovered checkpoint: {CHECKPOINT}")
if not os.path.isfile(LABELS):
    raise SystemExit(f"Missing label file: {LABELS}")

with open(LABELS, "r", encoding="utf-8") as f:
    labels = json.load(f)

print("Loading saved fine-tuned MobileNetV2 checkpoint...", flush=True)
model = tf.keras.models.load_model(CHECKPOINT, safe_mode=False)
output_count = int(model.output_shape[-1])
if output_count != len(labels):
    raise SystemExit(
        f"Checkpoint has {output_count} outputs but labels contain {len(labels)} entries."
    )

print(f"Loaded checkpoint with {output_count} output classes.", flush=True)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite = converter.convert()

os.makedirs(os.path.dirname(OUT_MODEL), exist_ok=True)
with open(OUT_MODEL, "wb") as f:
    f.write(tflite)
with open(OUT_LABELS, "w", encoding="utf-8") as f:
    json.dump(labels, f, ensure_ascii=False, separators=(",", ":"))

print(f"Exported recovered MobileNetV2 TFLite model: {len(tflite)} bytes.", flush=True)
