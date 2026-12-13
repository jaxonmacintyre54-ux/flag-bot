#!/usr/bin/env python3
"""Build compact RGB flag signatures from FlagCDN country flag PNGs."""
import json
import os
import urllib.request
from io import BytesIO
from PIL import Image
import pycountry

OUT = "app/src/main/assets/flag_templates.json"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
templates = []
for country in pycountry.countries:
    code = country.alpha_2.lower()
    url = f"https://flagcdn.com/w320/{code}.png"
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "FlagBot-build/1.0"})
        with urllib.request.urlopen(request, timeout=15) as response:
            image = Image.open(BytesIO(response.read())).convert("RGB")
        image = image.resize((24, 16), Image.Resampling.BILINEAR)
        pixels = [channel for pixel in image.getdata() for channel in pixel]
        templates.append({"code": code.upper(), "name": country.name, "pixels": pixels})
    except Exception as error:
        print(f"Skipping {code}: {error}")
if len(templates) < 150:
    raise SystemExit(f"Only generated {len(templates)} templates; refusing incomplete build.")
with open(OUT, "w", encoding="utf-8") as output:
    json.dump(templates, output, separators=(",", ":"))
print(f"Generated {len(templates)} templates ({os.path.getsize(OUT)} bytes).")
