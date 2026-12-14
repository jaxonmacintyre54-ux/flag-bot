#!/usr/bin/env python3
"""Inspect the Kaggle flag dataset's label layout without training a model."""
import csv
import json
import os
import re
import urllib.request
from collections import Counter
from pathlib import Path

import pycountry

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALIASES = {
    "usa": "US", "united states of america": "US",
    "uk": "GB", "united kingdom": "GB", "great britain": "GB",
    "south korea": "KR", "republic of korea": "KR",
    "north korea": "KP", "russia": "RU", "russian federation": "RU",
    "iran": "IR", "syria": "SY", "bolivia": "BO", "venezuela": "VE",
    "tanzania": "TZ", "moldova": "MD", "vietnam": "VN", "laos": "LA",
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

def main():
    # Check the upstream author's download index and Kaggle metadata for a class map.
    urls = [
        ("OXFORD_INDEX", "https://www.robots.ox.ac.uk/data/tvg/sjetley/"),
        ("KAGGLE_METADATA", "https://www.kaggle.com/api/v1/datasets/view/sjetley/country-flags-in-the-wild"),
    ]
    for label, url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "FlagBotDatasetInspector/1.0"})
            with urllib.request.urlopen(req, timeout=20) as response:
                raw = response.read(300000).decode("utf-8", errors="replace")
                print(f"UPSTREAM_{label}_STATUS: {response.status}; content_type={response.headers.get('Content-Type')}", flush=True)
                if label == "OXFORD_INDEX":
                    links = re.findall(r'href=["\\']([^"\\']+)["\\']', raw, flags=re.I)
                    print(f"UPSTREAM_OXFORD_LINKS: {links[:100]}", flush=True)
                    for line in raw.splitlines():
                        if any(word in line.lower() for word in ("class", "label", "country", "flag", "readme")):
                            print("UPSTREAM_OXFORD_TEXT: " + line.strip()[:500], flush=True)
                else:
                    print("UPSTREAM_KAGGLE_METADATA: " + raw[:12000], flush=True)
        except Exception as e:
            print(f"UPSTREAM_{label}_ERROR: {type(e).__name__}: {e}", flush=True)

    import kagglehub
    ref = os.environ.get("FLAGBOT_KAGGLE_DATASET", "sjetley/country-flags-in-the-wild")
    root = Path(kagglehub.dataset_download(ref))
    print(f"DATASET_ROOT: {root}", flush=True)
    image_count = 0
    images_by_parent = Counter()
    image_samples = {}
    metadata_files = []
    unmatched_dirs = Counter()
    recognized_dirs = Counter()
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() in IMAGE_EXTS:
            image_count += 1
            rel_parent = str(p.parent.relative_to(root))
            images_by_parent[rel_parent] += 1
            image_samples.setdefault(rel_parent, []).append(p.name) if len(image_samples.get(rel_parent, [])) < 3 else None
            for d in (p.parent, p.parent.parent):
                if d != root and d.name.lower() not in {"train", "training", "test", "testing", "images", "image"}:
                    code = country_code(d.name)
                    if code:
                        recognized_dirs[f"{d.name} -> {code}"] += 1
                    else:
                        unmatched_dirs[d.name] += 1
        elif p.suffix.lower() in {".txt", ".tsv", ".mat", ".pkl", ".pickle", ".yaml", ".yml", ".xml"}:
            metadata_files.append(p)
        elif p.suffix.lower() == ".csv":
            try:
                with p.open("r", encoding="utf-8-sig", newline="") as f:
                    reader = csv.DictReader(f)
                    fields = reader.fieldnames or []
                    print(f"CSV: {p.relative_to(root)} | columns={fields}", flush=True)
                    for row_num, row in enumerate(reader):
                        if row_num >= 5:
                            break
                        print(f"  sample_row_{row_num+1}: {row}", flush=True)
            except Exception as e:
                print(f"CSV_READ_ERROR: {p}: {e}", flush=True)
        elif p.suffix.lower() == ".json":
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    keys = list(data.keys())
                    if any(k in data for k in ("images", "annotations", "categories")):
                        cats = [(c.get("name"), country_code(c.get("name"))) for c in data.get("categories", []) if isinstance(c, dict)]
                        print(f"JSON_ANNOTATIONS: {p.relative_to(root)} | keys={keys} | categories={cats[:80]}", flush=True)
                    else:
                        print(f"JSON_METADATA: {p.relative_to(root)} | keys={keys}", flush=True)
            except Exception as e:
                print(f"JSON_READ_ERROR: {p}: {e}", flush=True)

    print("\\nMETADATA / NON-IMAGE FILES:", flush=True)
    for p in metadata_files:
        print(f"  {p.relative_to(root)} ({p.stat().st_size} bytes)", flush=True)
        if p.suffix.lower() in {".txt", ".tsv", ".yaml", ".yml", ".xml"} and p.stat().st_size < 200000:
            try:
                print("  CONTENT_PREVIEW: " + p.read_text(encoding="utf-8", errors="replace")[:4000].replace("\\n", " | "), flush=True)
            except Exception as e:
                print(f"  READ_ERROR: {e}", flush=True)
    print("\\nSAMPLE IMAGE FILENAMES BY NUMERIC CLASS FOLDER:", flush=True)
    for folder, names in list(image_samples.items())[:30]:
        print(f"  {folder}: {names}", flush=True)
    print(f"TOTAL_IMAGES: {image_count}", flush=True)
    print("\nRECOGNIZED COUNTRY-NAMED FOLDERS (folder -> ISO code; file counts):", flush=True)
    for label, count in recognized_dirs.most_common():
        print(f"  {label}: {count}", flush=True)
    print("\nMOST COMMON UNRECOGNIZED FOLDER NAMES (these may be split/technical folders, not country labels):", flush=True)
    for label, count in unmatched_dirs.most_common(100):
        print(f"  {label}: {count}", flush=True)
    print("\nIMAGE COUNTS BY PARENT DIRECTORY (first 150):", flush=True)
    for folder, count in images_by_parent.most_common(150):
        print(f"  {folder}: {count}", flush=True)

if __name__ == "__main__":
    main()
