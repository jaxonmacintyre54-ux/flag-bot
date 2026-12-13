#!/usr/bin/env python3
"""Train a robust screen-flag classifier with realistic placement, blur and occlusion."""
import io, json, os, random, urllib.request
import numpy as np
import pycountry
import tensorflow as tf
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

random.seed(20261213)
np.random.seed(20261213)
tf.random.set_seed(20261213)
W, H = 96, 64
ASSETS = "app/src/main/assets"
os.makedirs(ASSETS, exist_ok=True)

# Download the source flags. Preserve their real aspect ratios rather than
# stretching every country's flag into the same shape.
sources, names = [], []
for country in pycountry.countries:
    code = country.alpha_2.lower()
    url = f"https://flagcdn.com/w320/{code}.png"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "FlagBot-AI-training/2.0"})
        with urllib.request.urlopen(req, timeout=30) as response:
            raw = response.read()
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        im.thumbnail((W, H), Image.Resampling.LANCZOS)
        sources.append(im.copy())
        names.append({"code": country.alpha_2.upper(), "name": country.name})
    except Exception as exc:
        print(f"Skipping {code}: {exc}", flush=True)
if len(sources) < 180:
    raise SystemExit(f"Only downloaded {len(sources)} flags; refusing incomplete training.")

def make_background():
    base = Image.new("RGB", (W, H), tuple(random.randint(25, 225) for _ in range(3)))
    d = ImageDraw.Draw(base)
    # Screen-like panels, gradients, text bars and colorful blocks.
    for _ in range(random.randint(5, 18)):
        x0, y0 = random.randrange(W), random.randrange(H)
        x1 = min(W, x0 + random.randint(4, 70))
        y1 = min(H, y0 + random.randint(3, 35))
        color = tuple(random.randint(0, 255) for _ in range(3))
        shape = random.choice(("rect", "ellipse", "line"))
        if shape == "rect":
            d.rectangle((x0, y0, x1, y1), fill=color)
        elif shape == "ellipse":
            d.ellipse((x0, y0, x1, y1), fill=color)
        else:
            d.line((x0, y0, x1, y1), fill=color, width=random.randint(1, 5))
    return base

def augment_flag(source):
    canvas = make_background() if random.random() < 0.42 else Image.new(
        "RGB", (W, H), tuple(random.randint(45, 210) for _ in range(3)))
    flag = source.copy()
    # Random size and placement: train on complete flags and flags occupying
    # only part of the detector's candidate window.
    scale = random.uniform(0.48, 1.08)
    max_w = max(12, int(W * scale))
    max_h = max(10, int(H * scale))
    flag.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
    if random.random() < 0.30:
        flag = flag.rotate(random.uniform(-24, 24), resample=Image.Resampling.BICUBIC,
                           expand=True, fillcolor=(100, 100, 100))
    x = random.randint(-max(0, flag.width // 5), max(0, W - flag.width + flag.width // 5))
    y = random.randint(-max(0, flag.height // 5), max(0, H - flag.height + flag.height // 5))
    canvas.paste(flag, (x, y))
    if random.random() < 0.22:
        d = ImageDraw.Draw(canvas)
        for _ in range(random.randint(1, 3)):
            x0, y0 = random.randrange(W), random.randrange(H)
            d.rectangle((x0, y0, min(W, x0 + random.randint(3, 18)),
                         min(H, y0 + random.randint(3, 14))),
                        fill=tuple(random.randint(0, 255) for _ in range(3)))
    if random.random() < 0.65:
        canvas = ImageEnhance.Brightness(canvas).enhance(random.uniform(0.55, 1.45))
    if random.random() < 0.70:
        canvas = ImageEnhance.Contrast(canvas).enhance(random.uniform(0.45, 1.45))
    if random.random() < 0.55:
        canvas = ImageEnhance.Color(canvas).enhance(random.uniform(0.35, 1.55))
    if random.random() < 0.90:
        canvas = canvas.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 5.0)))
    if random.random() < 0.60:
        tiny_w = random.randint(7, 40)
        tiny_h = max(5, int(tiny_w * H / W))
        canvas = canvas.resize((tiny_w, tiny_h), Image.Resampling.BILINEAR)
        canvas = canvas.resize((W, H), Image.Resampling.BILINEAR)
    if random.random() < 0.35:
        canvas = ImageEnhance.Contrast(canvas).enhance(random.uniform(0.3, 0.8))
    return np.asarray(canvas, dtype=np.uint8)

def make_negative():
    im = make_background()
    d = ImageDraw.Draw(im)
    # Deliberately include stripe-like UI and color panels as hard negatives.
    if random.random() < 0.75:
        y = 0
        while y < H:
            h = random.randint(5, 20)
            d.rectangle((0, y, W, min(H, y + h)),
                        fill=tuple(random.randint(0, 255) for _ in range(3)))
            y += h
    if random.random() < 0.5:
        im = im.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 2.2)))
    if random.random() < 0.35:
        tw = random.randint(8, 36)
        im = im.resize((tw, max(5, int(tw * H / W))), Image.Resampling.BILINEAR)
        im = im.resize((W, H), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.uint8)

# Larger, balanced dataset with much broader visual variation.
x, y = [], []
PER_COUNTRY = 100
for idx, flag in enumerate(sources):
    for _ in range(PER_COUNTRY):
        x.append(augment_flag(flag))
        y.append(idx)
    if (idx + 1) % 25 == 0:
        print(f"Prepared {idx + 1}/{len(sources)} country classes", flush=True)

negative_index = len(names)
names.append({"code": "ZZZ", "name": "No flag / other"})
for _ in range(6000):
    x.append(make_negative())
    y.append(negative_index)

x = np.asarray(x, dtype=np.uint8)
y = np.asarray(y, dtype=np.int32)
order = np.random.permutation(len(x))
x, y = x[order], y[order]
print(f"Dataset ready: {len(x)} samples, {len(names)} classes, input {W}x{H}.", flush=True)

# A deeper separable-convolution network gives the classifier more capacity
# while remaining small enough for on-device TensorFlow Lite inference.
inputs = tf.keras.Input(shape=(H, W, 3), dtype=tf.uint8)
z = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)
for filters, stride in ((32, 1), (48, 2), (72, 2), (112, 2), (144, 2)):
    z = tf.keras.layers.SeparableConv2D(filters, 3, strides=stride,
        padding="same", use_bias=False)(z)
    z = tf.keras.layers.BatchNormalization()(z)
    z = tf.keras.layers.Activation("swish")(z)
# Preserve both whole-flag features and the rough location of each
# visual pattern. The 2x3 spatial grid helps distinguish, for example,
# stripes above an emblem from the same colors in a different arrangement.
global_features = tf.keras.layers.GlobalAveragePooling2D()(z)
spatial_features = tf.keras.layers.AveragePooling2D(pool_size=(2, 2), strides=(2, 2), padding="valid")(z)
spatial_features = tf.keras.layers.Flatten()(spatial_features)
z = tf.keras.layers.Concatenate()([global_features, spatial_features])
z = tf.keras.layers.Dropout(0.35)(z)
z = tf.keras.layers.Dense(192, activation="swish")(z)
z = tf.keras.layers.Dropout(0.25)(z)
outputs = tf.keras.layers.Dense(len(names), activation="softmax")(z)
model = tf.keras.Model(inputs, outputs)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0007),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])

callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=7,
        restore_best_weights=True, mode="max"),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
        patience=3, min_lr=0.00003, verbose=1),
    tf.keras.callbacks.ModelCheckpoint("/tmp/flagbot_best.keras",
        monitor="val_accuracy", save_best_only=True, mode="max")
]
history = model.fit(x, y, batch_size=128, epochs=60, validation_split=0.15,
                    shuffle=True, callbacks=callbacks, verbose=2)
best_val = max(history.history.get("val_accuracy", [0.0]))
print(f"Best validation accuracy: {best_val:.4f}", flush=True)

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite = converter.convert()
with open(os.path.join(ASSETS, "flag_model.tflite"), "wb") as f:
    f.write(tflite)
with open(os.path.join(ASSETS, "flag_labels.json"), "w", encoding="utf-8") as f:
    json.dump(names, f, ensure_ascii=False, separators=(",", ":"))
print(f"Saved {len(names)} labels and {len(tflite)} byte TensorFlow Lite model.", flush=True)
