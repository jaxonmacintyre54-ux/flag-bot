#!/usr/bin/env python3
"""Train a compact flag classifier from official flags plus synthetic camera variations."""
import io, json, os, random, urllib.request
import numpy as np
import pycountry
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
import tensorflow as tf

random.seed(17)
np.random.seed(17)
tf.random.set_seed(17)
W, H = 96, 64
ASSETS = "app/src/main/assets"
os.makedirs(ASSETS, exist_ok=True)

images, names = [], []
for country in pycountry.countries:
    code = country.alpha_2.lower()
    url = f"https://flagcdn.com/w320/{code}.png"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "FlagBot-AI-training/1.0"})
        with urllib.request.urlopen(req, timeout=20) as response:
            raw = response.read()
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        im = im.resize((W, H), Image.Resampling.LANCZOS)
        images.append(im)
        names.append({"code": country.alpha_2.upper(), "name": country.name})
    except Exception as exc:
        print(f"Skipping {code}: {exc}")
if len(images) < 180:
    raise SystemExit(f"Only downloaded {len(images)} flags; refusing incomplete training.")

def augment(source):
    im = source.copy()
    im = im.rotate(random.uniform(-14, 14), resample=Image.Resampling.BILINEAR,
                   fillcolor=(110, 110, 110))
    if random.random() < 0.75:
        im = ImageEnhance.Brightness(im).enhance(random.uniform(0.65, 1.35))
    if random.random() < 0.75:
        im = ImageEnhance.Contrast(im).enhance(random.uniform(0.70, 1.30))
    if random.random() < 0.50:
        im = ImageEnhance.Color(im).enhance(random.uniform(0.75, 1.25))
    # Simulate the very first low-detail frames: strong blur, low contrast,
    # and tiny-resolution previews enlarged back to the model input size.
    if random.random() < 0.90:
        im = im.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 5.5)))
    if random.random() < 0.55:
        tiny_w = random.randint(8, 28)
        tiny_h = max(6, int(tiny_w * H / W))
        im = im.resize((tiny_w, tiny_h), Image.Resampling.BILINEAR)
        im = im.resize((W, H), Image.Resampling.BILINEAR)
    if random.random() < 0.35:
        im = ImageEnhance.Contrast(im).enhance(random.uniform(0.35, 0.75))
    if random.random() < 0.45:
        a, b, c = random.uniform(0.88, 1.12), random.uniform(-0.10, 0.10), random.uniform(-5, 5)
        d, e, f = random.uniform(-0.06, 0.06), random.uniform(0.90, 1.10), random.uniform(-3, 3)
        im = im.transform((W, H), Image.Transform.AFFINE, (a, b, c, d, e, f),
                          resample=Image.Resampling.BILINEAR, fillcolor=(110, 110, 110))
    return np.asarray(im, dtype=np.float32) / 255.0

x, y = [], []
for idx, im in enumerate(images):
    for _ in range(40):
        x.append(augment(im))
        y.append(idx)
# Add a dedicated non-flag class so ordinary TikTok screens do not have
# to be forced into one of the country labels.
negative_index = len(names)
names.append({"code": "ZZZ", "name": "No flag / other"})
for _ in range(900):
    bg = tuple(random.randint(15, 235) for _ in range(3))
    im = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(im)
    # Random gradients, cards, text-like bars, circles and irregular blocks
    # provide synthetic examples of screen content that is not a flag.
    for _shape in range(random.randint(4, 15)):
        x0, y0 = random.randrange(W), random.randrange(H)
        x1 = min(W, x0 + random.randint(3, 55))
        y1 = min(H, y0 + random.randint(2, 28))
        color = tuple(random.randint(0, 255) for _ in range(3))
        kind = random.choice(["rect", "ellipse", "line"])
        if kind == "rect":
            draw.rectangle((x0, y0, x1, y1), fill=color)
        elif kind == "ellipse":
            draw.ellipse((x0, y0, x1, y1), fill=color)
        else:
            draw.line((x0, y0, x1, y1), fill=color, width=random.randint(1, 5))
    if random.random() < 0.35:
        im = im.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.8)))
    x.append(np.asarray(im, dtype=np.float32) / 255.0)
    y.append(negative_index)

x = np.asarray(x, dtype=np.float32)
y = np.asarray(y, dtype=np.int32)
order = np.random.permutation(len(x))
x, y = x[order], y[order]
print(f"Training {len(names) - 1} country classes plus one no-flag class from {len(x)} images.")

inputs = tf.keras.Input(shape=(H, W, 3))
z = tf.keras.layers.Conv2D(24, 5, strides=2, padding="same", activation="relu")(inputs)
z = tf.keras.layers.BatchNormalization()(z)
z = tf.keras.layers.SeparableConv2D(40, 3, strides=2, padding="same", activation="relu")(z)
z = tf.keras.layers.BatchNormalization()(z)
z = tf.keras.layers.SeparableConv2D(64, 3, strides=2, padding="same", activation="relu")(z)
z = tf.keras.layers.BatchNormalization()(z)
z = tf.keras.layers.SeparableConv2D(96, 3, strides=2, padding="same", activation="relu")(z)
z = tf.keras.layers.GlobalAveragePooling2D()(z)
z = tf.keras.layers.Dropout(0.25)(z)
z = tf.keras.layers.Dense(128, activation="relu")(z)
outputs = tf.keras.layers.Dense(len(names), activation="softmax")(z)
model = tf.keras.Model(inputs, outputs)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(x, y, batch_size=128, epochs=14, shuffle=True,
          callbacks=[tf.keras.callbacks.EarlyStopping(monitor="loss", patience=3,
                                                       restore_best_weights=True)], verbose=2)

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite = converter.convert()
with open(os.path.join(ASSETS, "flag_model.tflite"), "wb") as f:
    f.write(tflite)
with open(os.path.join(ASSETS, "flag_labels.json"), "w", encoding="utf-8") as f:
    json.dump(names, f, ensure_ascii=False, separators=(",", ":"))
print(f"Saved {len(names)} labels and {len(tflite)} byte TensorFlow Lite model.")
