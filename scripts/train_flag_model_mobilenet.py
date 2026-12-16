#!/usr/bin/env python3
"""Train an experimental MobileNetV2 FlagBot classifier without replacing the champion model."""
import io, json, os, random, time, urllib.error, urllib.parse, urllib.request
import numpy as np
import pycountry
import tensorflow as tf
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from external_flag_data import load_external_flag_sources

SEED = 20261213
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
W, H = 96, 64  # Keep in sync with ScreenCaptureService preprocessing.
ASSETS = "app/src/main/assets"
os.makedirs(ASSETS, exist_ok=True)
USER_AGENT = "FlagBot-AI-training/3.0 (educational classifier)"
MAX_COMMONS_IMAGES = 1
COMMONS_RATE_LIMITED = False

def download_bytes(url, timeout=25):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read()

def load_rgb(raw):
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    im.thumbnail((W, H), Image.Resampling.LANCZOS)
    if im.width < 8 or im.height < 6:
        raise ValueError("image too small")
    return im.copy()

def commons_flag_images(country):
    """Fetch one extra Commons image, stopping further requests after HTTP 429."""
    global COMMONS_RATE_LIMITED
    if COMMONS_RATE_LIMITED:
        return []
    params = urllib.parse.urlencode({
        "action": "query", "generator": "search",
        "gsrsearch": f'filetype:bitmap "flag of {country.name}"',
        "gsrnamespace": 6, "gsrlimit": 8,
        "prop": "imageinfo", "iiprop": "url", "iiurlwidth": 320,
        "format": "json"
    })
    api = "https://commons.wikimedia.org/w/api.php?" + params
    try:
        data = json.loads(download_bytes(api, timeout=20))
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            COMMONS_RATE_LIMITED = True
            print("Commons rate limit reached (HTTP 429). Disabling further Commons requests; continuing with FlagCDN images for all remaining countries.", flush=True)
        else:
            print(f"Commons search unavailable for {country.alpha_2}: HTTP {exc.code}", flush=True)
        return []
    except Exception as exc:
        print(f"Commons search unavailable for {country.alpha_2}: {exc}", flush=True)
        return []
    pages = list((data.get("query", {}).get("pages") or {}).values())
    results, seen = [], set()
    for page in pages:
        title = page.get("title", "")
        info = (page.get("imageinfo") or [{}])[0]
        url = info.get("thumburl") or info.get("url")
        if not url or "flag" not in title.lower() or url in seen:
            continue
        seen.add(url)
        try:
            results.append(load_rgb(download_bytes(url)))
            print(f"  Commons image: {title}", flush=True)
        except Exception as exc:
            print(f"  Skipping Commons image {title}: {exc}", flush=True)
        if len(results) >= MAX_COMMONS_IMAGES:
            break
    return results

# Start with clean canonical flag artwork. The GitHub country-flags
# repository is a fallback if FlagCDN is unavailable.
class_sources, names = [], []
for country in pycountry.countries:
    code = country.alpha_2.lower()
    originals = []
    for url in (
        f"https://flagcdn.com/w320/{code}.png",
        f"https://raw.githubusercontent.com/hampusborgos/country-flags/main/png250px/{code}.png",
    ):
        try:
            originals.append(load_rgb(download_bytes(url)))
            break
        except Exception as exc:
            print(f"Canonical source unavailable for {code} at {url}: {exc}", flush=True)
    originals.extend(commons_flag_images(country))
    if not originals:
        print(f"Skipping {code}: no usable canonical source", flush=True)
        continue
    class_sources.append(originals)
    names.append({"code": country.alpha_2.upper(), "name": country.name})
    if len(names) % 25 == 0:
        print(f"Prepared sources for {len(names)} country classes", flush=True)

canonical_counts = [len(items) for items in class_sources]
external_added = load_external_flag_sources(names, class_sources)
print(f"Total original sources after external datasets: {sum(len(x) for x in class_sources)} "
      f"(including {external_added} external photos/crops).", flush=True)

if len(class_sources) < 180:
    raise SystemExit(f"Only prepared {len(class_sources)} country classes; refusing incomplete training.")

def make_background():
    base = Image.new("RGB", (W, H), tuple(random.randint(25, 225) for _ in range(3)))
    d = ImageDraw.Draw(base)
    for _ in range(random.randint(5, 18)):
        x0, y0 = random.randrange(W), random.randrange(H)
        x1, y1 = min(W, x0 + random.randint(4, 70)), min(H, y0 + random.randint(3, 35))
        color = tuple(random.randint(0, 255) for _ in range(3))
        shape = random.choice(("rect", "ellipse", "line"))
        if shape == "rect": d.rectangle((x0, y0, x1, y1), fill=color)
        elif shape == "ellipse": d.ellipse((x0, y0, x1, y1), fill=color)
        else: d.line((x0, y0, x1, y1), fill=color, width=random.randint(1, 5))
    return base

def augment_flag(source, strong=False):
    canvas = make_background() if random.random() < 0.35 else Image.new(
        "RGB", (W, H), tuple(random.randint(45, 210) for _ in range(3)))
    flag = source.copy()
    scale = random.uniform(0.48, 1.08)
    flag.thumbnail((max(12, int(W * scale)), max(10, int(H * scale))), Image.Resampling.LANCZOS)
    if random.random() < 0.35:
        flag = flag.rotate(random.uniform(-24, 24), resample=Image.Resampling.BICUBIC,
                           expand=True, fillcolor=(100, 100, 100))
    x = random.randint(-max(0, flag.width // 5), max(0, W - flag.width + flag.width // 5))
    y = random.randint(-max(0, flag.height // 5), max(0, H - flag.height + flag.height // 5))
    canvas.paste(flag, (x, y))
    # Simulate folds, glare bands, and partial obstruction.
    if random.random() < 0.28:
        d = ImageDraw.Draw(canvas, "RGBA")
        for _ in range(random.randint(1, 4)):
            yy = random.randrange(H)
            shade = random.choice((0, 255))
            d.line((0, yy, W, min(H, yy + random.randint(-5, 5))),
                   fill=(shade, shade, shade, random.randint(12, 55)),
                   width=random.randint(2, 8))
    if random.random() < 0.20:
        d = ImageDraw.Draw(canvas)
        for _ in range(random.randint(1, 2)):
            x0, y0 = random.randrange(W), random.randrange(H)
            d.rectangle((x0, y0, min(W, x0 + random.randint(3, 16)),
                         min(H, y0 + random.randint(3, 12))),
                        fill=tuple(random.randint(0, 255) for _ in range(3)))
    if random.random() < 0.65:
        canvas = ImageEnhance.Brightness(canvas).enhance(random.uniform(0.55, 1.45))
    if random.random() < 0.70:
        canvas = ImageEnhance.Contrast(canvas).enhance(random.uniform(0.45, 1.45))
    if random.random() < 0.55:
        canvas = ImageEnhance.Color(canvas).enhance(random.uniform(0.35, 1.55))
    if random.random() < 0.88:
        canvas = canvas.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 3.5 if strong else 5.0)))
    if random.random() < 0.55:
        tiny_w = random.randint(9, 48)
        tiny_h = max(5, int(tiny_w * H / W))
        canvas = canvas.resize((tiny_w, tiny_h), Image.Resampling.BILINEAR)
        canvas = canvas.resize((W, H), Image.Resampling.BILINEAR)
    return np.asarray(canvas, dtype=np.uint8)

def make_negative():
    im = make_background()
    d = ImageDraw.Draw(im)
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

# Keep three genuinely separate evaluation groups:
# baseline validation uses held-out canonical artwork; wild validation and
# wild test use disjoint real-world images. No external test folders are loaded.
x_train, y_train, x_val, y_val = [], [], [], []
x_wild_val, y_wild_val, x_wild_test, y_wild_test = [], [], [], []
wild_train_count = wild_val_count = wild_test_count = 0

for idx, originals in enumerate(class_sources):
    canonical = originals[:canonical_counts[idx]]
    wild = originals[canonical_counts[idx]:]
    random.shuffle(canonical)
    canonical = canonical[:40]
    if len(canonical) >= 2:
        n_val = max(1, int(round(len(canonical) * 0.20)))
        canonical_val, canonical_train = canonical[:n_val], canonical[n_val:]
    else:
        canonical_val, canonical_train = [], canonical

    for source in canonical_train:
        for _ in range(2):
            x_train.append(augment_flag(source))
            y_train.append(idx)
    for source in canonical_val:
        x_val.append(augment_flag(source, strong=True))
        y_val.append(idx)
    if not canonical_val and canonical:
        # Flag class with one canonical source: score is not independent.
        x_val.append(augment_flag(canonical[0], strong=True))
        y_val.append(idx)

    random.shuffle(wild)
    wild = wild[:80]
    if len(wild) >= 3:
        n_test = max(1, int(round(len(wild) * 0.20)))
        n_val = max(1, int(round(len(wild) * 0.20)))
        wild_test = wild[:n_test]
        wild_val = wild[n_test:n_test + n_val]
        wild_train = wild[n_test + n_val:]
    elif len(wild) == 2:
        wild_train, wild_val, wild_test = [], wild[:1], wild[1:]
    elif len(wild) == 1:
        # Do not reuse a single wild photo across training and evaluation.
        wild_train, wild_val, wild_test = [], [], wild
    else:
        wild_train, wild_val, wild_test = [], [], []

    for source in wild_train:
        x_train.append(augment_flag(source, strong=True))
        y_train.append(idx)
        wild_train_count += 1
    for source in wild_val:
        x_wild_val.append(np.asarray(source.resize((W, H), Image.Resampling.LANCZOS), dtype=np.uint8))
        y_wild_val.append(idx)
        wild_val_count += 1
    for source in wild_test:
        x_wild_test.append(np.asarray(source.resize((W, H), Image.Resampling.LANCZOS), dtype=np.uint8))
        y_wild_test.append(idx)
        wild_test_count += 1

    if (idx + 1) % 25 == 0:
        print(f"Prepared separated splits for {idx + 1}/{len(class_sources)} classes", flush=True)

negative_index = len(names)
names.append({"code": "ZZZ", "name": "No flag / other"})
for _ in range(2500):
    x_train.append(make_negative())
    y_train.append(negative_index)
for _ in range(500):
    x_val.append(make_negative())
    y_val.append(negative_index)

x_train = np.asarray(x_train, dtype=np.uint8)
y_train = np.asarray(y_train, dtype=np.int32)
x_val = np.asarray(x_val, dtype=np.uint8)
y_val = np.asarray(y_val, dtype=np.int32)
x_wild_val = np.asarray(x_wild_val, dtype=np.uint8)
y_wild_val = np.asarray(y_wild_val, dtype=np.int32)
x_wild_test = np.asarray(x_wild_test, dtype=np.uint8)
y_wild_test = np.asarray(y_wild_test, dtype=np.int32)
train_order = np.random.permutation(len(x_train))
val_order = np.random.permutation(len(x_val))
x_train, y_train = x_train[train_order], y_train[train_order]
x_val, y_val = x_val[val_order], y_val[val_order]
print(f"Baseline: {len(x_val)} validation images (regular flag artwork + no-flag).", flush=True)
print(f"Wild: {wild_train_count} train, {wild_val_count} validation, {wild_test_count} held-out test photos.", flush=True)
if len(x_wild_val) == 0 or len(x_wild_test) == 0:
    raise SystemExit("Not enough independent real-world photos for separate wild validation and test sets; refusing to report misleading scores.")
print(f"Training dataset: {len(x_train)} images, {len(names)} classes, {W}x{H}.", flush=True)

class PerClassConfusion(tf.keras.metrics.Metric):
    """Accumulate validation confusion counts during the existing model pass."""
    def __init__(self, num_classes, class_names, name="per_class_confusion", **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.class_names = class_names
        self.matrix = self.add_weight(
            name="matrix", shape=(num_classes, num_classes),
            initializer="zeros", dtype=tf.int64)

    def reset_state(self):
        # Keras 2.15 may reset metric variables with a scalar zero, which
        # cannot be assigned to this matrix on all TensorFlow builds.
        self.matrix.assign(tf.zeros_like(self.matrix))

    def update_state(self, y_true, y_pred, sample_weight=None):
        truth = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        predicted = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
        counts = tf.math.confusion_matrix(
            truth, predicted, num_classes=self.num_classes, dtype=tf.int64)
        self.matrix.assign_add(counts)

    def result(self):
        # Scalar metric required by Keras; detailed rows are printed by callback.
        total = tf.reduce_sum(self.matrix)
        correct = tf.linalg.trace(self.matrix)
        return tf.math.divide_no_nan(tf.cast(correct, tf.float32),
                                     tf.cast(total, tf.float32))


class WildValidationReport(tf.keras.callbacks.Callback):
    """Evaluate wild validation and report per-flag recall from that same pass."""
    def __init__(self, images, labels, tracker, class_names):
        super().__init__()
        self.images, self.labels = images, labels
        self.tracker, self.class_names = tracker, class_names

    def on_epoch_end(self, epoch, logs=None):
        results = self.model.evaluate(
            self.images, self.labels, batch_size=64, verbose=0)
        loss, accuracy = results[0], results[1]
        print(f"Wild validation — loss: {loss:.4f} — accuracy: {accuracy:.4%}", flush=True)
        matrix = self.tracker.matrix.numpy()
        support, correct = matrix.sum(axis=1), matrix.diagonal()
        rows = [(i, 100.0 * correct[i] / support[i], int(support[i]))
                for i in range(len(self.class_names))
                if support[i] > 0 and self.class_names[i] != "No flag / other"]
        rows.sort(key=lambda row: (-row[1], self.class_names[row[0]]))
        def line(row):
            i, score, count = row
            return f"  {self.class_names[i]}: {score:.1f}% ({int(correct[i])}/{count})"
        print("Wild-photo TOP 10 flags:", flush=True)
        for row in rows[:10]:
            print(line(row), flush=True)
        print("Wild-photo BOTTOM 10 flags:", flush=True)
        for row in sorted(rows, key=lambda row: (row[1], self.class_names[row[0]]))[:10]:
            print(line(row), flush=True)
        low = [row for row in rows if row[1] < 50.0]
        print(f"Wild-photo flags below 50%: {len(low)}", flush=True)
        for row in sorted(low, key=lambda row: (row[1], self.class_names[row[0]])):
            print(line(row), flush=True)


class PerClassReport(tf.keras.callbacks.Callback):
    """Print best/worst class recall from the same validation predictions."""
    def __init__(self, tracker, class_names):
        super().__init__()
        self.tracker = tracker
        self.class_names = class_names

    def on_epoch_end(self, epoch, logs=None):
        matrix = self.tracker.matrix.numpy()
        support = matrix.sum(axis=1)
        correct = matrix.diagonal()
        rows = [(i, 100.0 * correct[i] / support[i], int(support[i]))
                for i in range(len(self.class_names))
                if support[i] > 0 and self.class_names[i] != "No flag / other"]
        if not rows:
            print("Per-flag report: no validation examples available.", flush=True)
            return
        rows.sort(key=lambda row: (-row[1], self.class_names[row[0]]))
        def line(row):
            idx, score, count = row
            return f"  {self.class_names[idx]}: {score:.1f}% ({int(correct[idx])}/{count})"
        print("Per-flag validation recall — TOP 10:", flush=True)
        for row in rows[:10]:
            print(line(row), flush=True)
        print("Per-flag validation recall — BOTTOM 10:", flush=True)
        for row in sorted(rows, key=lambda row: (row[1], self.class_names[row[0]]))[:10]:
            print(line(row), flush=True)
        low = [row for row in rows if row[1] < 50.0]
        print(f"Flags below 50% validation recall: {len(low)}", flush=True)
        for row in sorted(low, key=lambda row: (row[1], self.class_names[row[0]])):
            print(line(row), flush=True)


inputs = tf.keras.Input(shape=(H, W, 3), dtype=tf.uint8)
resized = tf.keras.layers.Lambda(
    lambda x: tf.image.resize_with_pad(tf.cast(x, tf.float32), 160, 160),
    name="resize_with_pad_160")(inputs)
preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(resized)
base = tf.keras.applications.MobileNetV2(
    input_shape=(160, 160, 3), include_top=False, weights="imagenet")
base.trainable = False
features = base(preprocessed, training=False)
z = tf.keras.layers.GlobalAveragePooling2D()(features)
z = tf.keras.layers.Dropout(0.35)(z)
z = tf.keras.layers.Dense(256, activation="relu")(z)
z = tf.keras.layers.Dropout(0.25)(z)
outputs = tf.keras.layers.Dense(len(names), activation="softmax")(z)
model = tf.keras.Model(inputs, outputs)
head_class_report = PerClassConfusion(len(names), [item["name"] for item in names])
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy", head_class_report])
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5,
        restore_best_weights=True, mode="max"),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
        patience=2, min_lr=0.00002, verbose=1),
    tf.keras.callbacks.ModelCheckpoint("/tmp/flagbot_mobilenet_head_best.keras",
        monitor="val_accuracy", save_best_only=True, mode="max"),
    PerClassReport(head_class_report, [item["name"] for item in names]),
    WildValidationReport(x_wild_val, y_wild_val, head_class_report, [item["name"] for item in names])
]
print("Stage 1/2: training MobileNetV2 classification head.", flush=True)
model.fit(x_train, y_train, batch_size=64, epochs=12,
          validation_data=(x_val, y_val), shuffle=True,
          callbacks=callbacks, verbose=2)

print("Stage 2/2: fine-tuning the last 30 MobileNetV2 layers.", flush=True)
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
for layer in base.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False
fine_class_report = PerClassConfusion(len(names), [item["name"] for item in names])
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy", fine_class_report])
fine_callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5,
        restore_best_weights=True, mode="max"),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
        patience=2, min_lr=0.000001, verbose=1),
    tf.keras.callbacks.ModelCheckpoint("/tmp/flagbot_mobilenet_finetune_best.keras",
        monitor="val_accuracy", save_best_only=True, mode="max"),
    PerClassReport(fine_class_report, [item["name"] for item in names]),
    WildValidationReport(x_wild_val, y_wild_val, fine_class_report, [item["name"] for item in names])
]
history = model.fit(x_train, y_train, batch_size=64, epochs=25,
                    validation_data=(x_val, y_val), shuffle=True,
                    callbacks=fine_callbacks, verbose=2)
# Load checkpoints without their serialized custom metric state. Recompile
# with ordinary accuracy for clean checkpoint comparison and final testing.
head_model = tf.keras.models.load_model(
    "/tmp/flagbot_mobilenet_head_best.keras", safe_mode=False, compile=False)
head_model.compile(optimizer=tf.keras.optimizers.Adam(),
                   loss="sparse_categorical_crossentropy", metrics=["accuracy"])
head_results = head_model.evaluate(x_val, y_val, verbose=0)
head_loss, head_accuracy = head_results[0], head_results[1]
fine_model = tf.keras.models.load_model(
    "/tmp/flagbot_mobilenet_finetune_best.keras", safe_mode=False, compile=False)
fine_model.compile(optimizer=tf.keras.optimizers.Adam(),
                   loss="sparse_categorical_crossentropy", metrics=["accuracy"])
fine_results = fine_model.evaluate(x_val, y_val, verbose=0)
fine_loss, fine_accuracy = fine_results[0], fine_results[1]
if head_accuracy >= fine_accuracy:
    best_model, best_val = head_model, head_accuracy
    print("Keeping the stronger frozen-backbone checkpoint.", flush=True)
else:
    best_model, best_val = fine_model, fine_accuracy
    print("Keeping the stronger fine-tuned checkpoint.", flush=True)
print(f"MobileNetV2 best validation accuracy: {best_val:.4f}", flush=True)

converter = tf.lite.TFLiteConverter.from_keras_model(best_model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite = converter.convert()
with open(os.path.join(ASSETS, "mobilenet_flag_model.tflite"), "wb") as f:
    f.write(tflite)
with open(os.path.join(ASSETS, "mobilenet_flag_labels.json"), "w", encoding="utf-8") as f:
    json.dump(names, f, ensure_ascii=False, separators=(",", ":"))
print(f"Saved experimental MobileNetV2 model ({len(tflite)} bytes) and {len(names)} labels.", flush=True)

# Final, consistent metrics for all three independent evaluation splits.
# Macro scores weight each represented class equally; weighted scores account
# for class support. The final "No flag / other" class is reported separately.
def calculate_metrics(model_to_score, images, labels, split_name):
    probabilities = model_to_score.predict(images, batch_size=64, verbose=0)
    predicted = np.argmax(probabilities, axis=1)
    truth = np.asarray(labels, dtype=np.int64)
    class_count = len(names)
    matrix = np.zeros((class_count, class_count), dtype=np.int64)
    np.add.at(matrix, (truth, predicted), 1)
    support = matrix.sum(axis=1)
    predicted_count = matrix.sum(axis=0)
    true_positive = np.diag(matrix)
    precision = np.divide(true_positive, predicted_count,
                          out=np.zeros(class_count, dtype=float),
                          where=predicted_count > 0)
    recall = np.divide(true_positive, support,
                       out=np.zeros(class_count, dtype=float),
                       where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(class_count, dtype=float),
                   where=(precision + recall) > 0)
    represented = support > 0
    flag_classes = represented.copy()
    flag_classes[negative_index] = False
    def averages(mask):
        if not np.any(mask):
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
        weights = support[mask].astype(float)
        return {
            "precision": float(np.mean(precision[mask])),
            "recall": float(np.mean(recall[mask])),
            "f1": float(np.mean(f1[mask])),
            "weighted_precision": float(np.average(precision[mask], weights=weights)),
            "weighted_recall": float(np.average(recall[mask], weights=weights)),
            "weighted_f1": float(np.average(f1[mask], weights=weights))
        }
    total = int(matrix.sum())
    correct = int(true_positive.sum())
    per_class = []
    for i, label_info in enumerate(names):
        tp = int(true_positive[i])
        fp = int(predicted_count[i] - tp)
        fn = int(support[i] - tp)
        tn = total - tp - fp - fn
        per_class.append({
            "name": label_info["name"], "code": label_info["code"],
            "support": int(support[i]), "predicted": int(predicted_count[i]),
            "precision": float(precision[i]), "recall": float(recall[i]),
            "f1": float(f1[i]),
            "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
            "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0
        })
    report = {
        "split": split_name, "samples": total, "correct": correct,
        "accuracy": float(correct / total) if total else 0.0,
        "flag_classes_macro": averages(flag_classes),
        "all_classes_macro": averages(represented),
        "no_flag_other": per_class[negative_index],
        "per_class": per_class,
        "confusion_matrix": matrix.tolist()
    }
    print(f"\\n===== {split_name.upper()} METRICS ({total} images) =====", flush=True)
    print(f"Accuracy: {report['accuracy']:.2%}", flush=True)
    for scope in ("flag_classes_macro", "all_classes_macro"):
        m = report[scope]
        print(f"{scope}: precision {m['precision']:.2%} | recall {m['recall']:.2%} | "
              f"F1 {m['f1']:.2%} | weighted F1 {m['weighted_f1']:.2%}", flush=True)
    nf = report["no_flag_other"]
    print(f"No-flag class: precision {nf['precision']:.2%} | recall {nf['recall']:.2%} | "
          f"F1 {nf['f1']:.2%} | specificity {nf['specificity']:.2%}", flush=True)
    print("Lowest-recall flag classes:", flush=True)
    for row in sorted(per_class[:negative_index], key=lambda x: (x["recall"], x["name"]))[:10]:
        print(f"  {row['name']}: P {row['precision']:.1%} | R {row['recall']:.1%} | "
              f"F1 {row['f1']:.1%} | n={row['support']}", flush=True)
    return report

metrics_report = {
    "model": "MobileNetV2",
    "input_size": f"{W}x{H}",
    "classes": len(names),
    "validation": calculate_metrics(best_model, x_val, y_val, "Canonical validation"),
    "wild_validation": calculate_metrics(best_model, x_wild_val, y_wild_val, "Wild validation"),
    "wild_test": calculate_metrics(best_model, x_wild_test, y_wild_test, "Held-out wild test")
}
with open("flagbot_mobilenet_metrics.json", "w", encoding="utf-8") as report_file:
    json.dump(metrics_report, report_file, ensure_ascii=False, indent=2)
print("\\nSaved detailed metrics to flagbot_mobilenet_metrics.json", flush=True)
