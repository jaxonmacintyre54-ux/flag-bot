#!/usr/bin/env python3
"""Load licensed, pre-downloaded flag photo datasets into FlagBot classifier sources.

KaggleHub dataset: sjetley/country-flags-in-the-wild
Optional FlagDetSeg COCO export: set FLAGDETSEG_DIR to its extracted directory.
Only training/validation material is used; folders marked test are excluded.
"""
import csv
import hashlib
import json
import os
from pathlib import Path

from PIL import Image
import pycountry

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_EXTERNAL_PER_CLASS = 80

def load_numeric_class_map():
    """Load the reviewed folder-number to ISO-2 map for the Kaggle dataset."""
    map_path = Path(__file__).resolve().parent.parent / "data" / "class_id_map.json"
    try:
        data = json.loads(map_path.read_text(encoding="utf-8"))
        return {str(folder): code for folder, code in data.get("classes", {}).items()}
    except Exception as exc:
        print(f"Numeric Kaggle class map unavailable: {exc}", flush=True)
        return {}

ALIASES = {
    "usa": "US", "united states of america": "US",
    "uk": "GB", "united kingdom": "GB", "great britain": "GB",
    "south korea": "KR", "republic of korea": "KR",
    "north korea": "KP", "democratic people's republic of korea": "KP",
    "russia": "RU", "russian federation": "RU",
    "iran": "IR", "iran islamic republic of": "IR",
    "syria": "SY", "syrian arab republic": "SY",
    "bolivia": "BO", "venezuela": "VE", "tanzania": "TZ",
    "moldova": "MD", "vietnam": "VN", "laos": "LA",
    "brunei": "BN", "ivory coast": "CI", "cote d ivoire": "CI",
    "cape verde": "CV", "czechia": "CZ", "turkey": "TR",
    "eswatini": "SZ", "micronesia": "FM", "palestine": "PS",
}

def country_code(label):
    value = str(label or "").strip().lower().replace("_", " ").replace("-", " ")
    value = " ".join(value.split())
    if not value:
        return None
    if value in ALIASES:
        return ALIASES[value]
    try:
        return pycountry.countries.lookup(value).alpha_2.upper()
    except LookupError:
        return None

def load_external_flag_sources(names, class_sources):
    """Append real photo crops to class_sources; returns number of added images."""
    by_code = {item["code"].upper(): i for i, item in enumerate(names)}
    added = [0] * len(class_sources)
    hashes = [set() for _ in class_sources]

    def add_image(path, code, crop=None):
        code = country_code(code)
        idx = by_code.get(code)
        if idx is None or added[idx] >= MAX_EXTERNAL_PER_CLASS:
            return
        try:
            with Image.open(path) as opened:
                im = opened.convert("RGB")
                if crop is not None:
                    x, y, w, h = crop
                    left, top = max(0, int(x)), max(0, int(y))
                    right = min(im.width, int(x + w))
                    bottom = min(im.height, int(y + h))
                    if right <= left or bottom <= top:
                        return
                    im = im.crop((left, top, right, bottom))
                if im.width < 12 or im.height < 8:
                    return
                im.thumbnail((320, 240), Image.Resampling.LANCZOS)
                digest = hashlib.sha1(im.tobytes()).hexdigest()
                if digest in hashes[idx]:
                    return
                hashes[idx].add(digest)
                class_sources[idx].append(im.copy())
                added[idx] += 1
        except Exception:
            return

    def scan_coco(root):
        count = 0
        for annotation_file in Path(root).rglob("*.json"):
            try:
                data = json.loads(annotation_file.read_text(encoding="utf-8"))
                if not all(k in data for k in ("images", "annotations", "categories")):
                    continue
                categories = {c["id"]: country_code(c.get("name")) for c in data["categories"]}
                images = {i["id"]: i.get("file_name") for i in data["images"]}
                for ann in data["annotations"]:
                    code = categories.get(ann.get("category_id"))
                    filename = images.get(ann.get("image_id"))
                    bbox = ann.get("bbox")
                    if not code or not filename or not bbox or len(bbox) != 4:
                        continue
                    candidates = [Path(root) / filename, annotation_file.parent / filename]
                    image_path = next((p for p in candidates if p.is_file()), None)
                    if image_path:
                        before = sum(added)
                        add_image(image_path, code, bbox)
                        count += sum(added) - before
            except Exception as exc:
                print(f"Skipping annotation file {annotation_file.name}: {exc}", flush=True)
        return count

    def scan_folders(root, numeric_class_map=None):
        count = 0
        root = Path(root)
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
                continue
            parents = list(path.parents)
            if any(p.name.lower() in {"test", "testing", "test_images", "testset"} for p in parents):
                continue
            folder_id = path.parent.name
            code = country_code((numeric_class_map or {}).get(folder_id)) if folder_id.isdigit() else None
            if not code:
                candidates = [folder_id, path.parent.parent.name if len(parents) > 1 else "", path.stem]
                code = next((country_code(v) for v in candidates if country_code(v)), None)
            if code:
                before = sum(added)
                add_image(path, code)
                count += sum(added) - before
        return count

    def scan_csv(root):
        count = 0
        for csv_path in Path(root).rglob("*.csv"):
            try:
                with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                    reader = csv.DictReader(f)
                    if not reader.fieldnames:
                        continue
                    keys = {k.lower().strip(): k for k in reader.fieldnames}
                    image_key = next((keys[k] for k in ("image", "image_path", "filename", "file", "path", "file_name") if k in keys), None)
                    label_key = next((keys[k] for k in ("country", "country_name", "label", "class", "name", "country_code") if k in keys), None)
                    if not image_key or not label_key:
                        continue
                    for row in reader:
                        filename = Path(row.get(image_key, ""))
                        candidates = [Path(root) / filename, csv_path.parent / filename]
                        image_path = next((p for p in candidates if p.is_file()), None)
                        if image_path and not any(p.name.lower() in {"test", "testing", "test_images", "testset"} for p in image_path.parents):
                            before = sum(added)
                            add_image(image_path, row.get(label_key))
                            count += sum(added) - before
            except Exception as exc:
                print(f"Skipping CSV {csv_path.name}: {exc}", flush=True)
        return count

    roots = []
    kaggle_ref = os.environ.get("FLAGBOT_KAGGLE_DATASET", "sjetley/country-flags-in-the-wild")
    try:
        import kagglehub
        kaggle_path = kagglehub.dataset_download(kaggle_ref)
        roots.append(("Kaggle", Path(kaggle_path)))
        print(f"Kaggle dataset downloaded to {kaggle_path}", flush=True)
    except Exception as exc:
        print(f"Kaggle dataset unavailable (continuing with existing sources): {exc}", flush=True)

    flagdetseg_dir = os.environ.get("FLAGDETSEG_DIR")
    if flagdetseg_dir and Path(flagdetseg_dir).is_dir():
        roots.append(("FlagDetSeg", Path(flagdetseg_dir)))

    total = 0
    numeric_class_map = load_numeric_class_map()
    if numeric_class_map:
        print(f"Kaggle numeric folder map loaded: {len(numeric_class_map)} labeled folders; "
              f"{224 - len(numeric_class_map)} intentionally unmapped.", flush=True)
    for source_name, root in roots:
        before = sum(added)
        coco_count = scan_coco(root)
        csv_count = scan_csv(root)
        folder_count = scan_folders(
            root, numeric_class_map if source_name == "Kaggle" else None
        )
        source_added = sum(added) - before
        total += source_added
        print(f"{source_name}: added {source_added} country-labeled photo crops/images "
              f"(COCO {coco_count}, CSV {csv_count}, folders {folder_count}).", flush=True)

    per_class = [(names[i]["code"], added[i]) for i in range(len(added)) if added[i]]
    print(f"External real-world images added: {total}; classes covered: {len(per_class)}/{len(names)}.", flush=True)
    print("External dataset test folders were excluded from training.", flush=True)
    if total == 0 and os.environ.get("FLAGBOT_REQUIRE_EXTERNAL") == "1":
        raise RuntimeError("No labeled external flag images were imported. Check Kaggle access and dataset folder/label layout.")
    return total
