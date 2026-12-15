#!/usr/bin/env python3
"""Build a visual, editable class-ID mapper for numbered flag-image folders."""
import base64
import html
import io
import json
import os
from pathlib import Path

import kagglehub
import pycountry
from PIL import Image, ImageOps

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SAMPLES_PER_CLASS = 4
THUMB_SIZE = (230, 150)

def country_options():
    rows = []
    for c in sorted(pycountry.countries, key=lambda x: x.name.lower()):
        rows.append({"code": c.alpha_2, "name": c.name})
    aliases = {"US": "United States", "GB": "United Kingdom", "KR": "South Korea", "KP": "North Korea", "CZ": "Czechia", "TR": "Türkiye", "CI": "Côte d’Ivoire", "PS": "Palestine"}
    for row in rows:
        if row["code"] in aliases:
            row["name"] = aliases[row["code"]]
    return rows

def thumb(path):
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail(THUMB_SIZE, Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", THUMB_SIZE, "white")
            canvas.paste(im, ((THUMB_SIZE[0]-im.width)//2, (THUMB_SIZE[1]-im.height)//2))
            buf = io.BytesIO()
            canvas.save(buf, format="JPEG", quality=72, optimize=True)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None

def main():
    ref = os.environ.get("FLAGBOT_KAGGLE_DATASET", "sjetley/country-flags-in-the-wild")
    root = Path(kagglehub.dataset_download(ref))
    print("Dataset:", ref, flush=True)
    print("Root:", root, flush=True)
    groups = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in EXTS and p.parent.name.isdigit():
            groups.setdefault(p.parent.name, []).append(p)
    cards = []
    for class_id in sorted(groups, key=lambda x: int(x)):
        files = sorted(groups[class_id], key=lambda p: p.name)
        picks = files[:SAMPLES_PER_CLASS]
        images = []
        for p in picks:
            data = thumb(p)
            if data:
                images.append({"src": data, "name": p.name})
        cards.append({"id": class_id, "count": len(files), "images": images})
    map_path = Path(__file__).resolve().parent.parent / "data" / "class_id_map.json"
    try:
        saved_map = json.loads(map_path.read_text(encoding="utf-8"))
        initial_mapping = saved_map.get("classes", {}) if saved_map.get("dataset") == ref else {}
    except Exception as exc:
        print(f"Saved class map unavailable: {exc}", flush=True)
        initial_mapping = {}
    payload = json.dumps({
        "dataset": ref, "classes": cards, "countries": country_options(),
        "mapping": initial_mapping
    }, separators=(",", ":"))
    page = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Flag dataset class mapper</title><style>
*{box-sizing:border-box}body{font:15px system-ui;margin:0;background:#f3f5f8;color:#172033}
header{position:sticky;top:0;background:#fff;padding:14px 18px;box-shadow:0 2px 10px #0001;z-index:2}
h1{font-size:21px;margin:0 0 5px}.muted{color:#5c6678;font-size:13px}
.actions{display:flex;gap:9px;flex-wrap:wrap;margin-top:10px}button{border:0;border-radius:9px;padding:10px 13px;background:#225bd6;color:white;font-weight:650}
input{padding:9px;border:1px solid #cbd2dc;border-radius:8px;max-width:100%}
main{padding:14px;display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:12px}
.card{background:white;border:1px solid #dce1e8;border-radius:12px;padding:12px;min-width:0}
.top{display:flex;justify-content:space-between;align-items:center;gap:8px}.id{font-size:19px;font-weight:800}.count{font-size:12px;color:#647084}
.photos{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin:10px 0}.photos img{width:100%;height:110px;object-fit:contain;background:#eef1f5;border-radius:6px}
select{width:100%;padding:10px;border:1px solid #bdc7d5;border-radius:8px;background:white;font-size:14px}
.status{font-size:12px;color:#687386;margin-top:5px}.mapped{border-color:#70b98a}
</style></head><body><header><h1>Flag dataset class mapper</h1><div class="muted" id="summary"></div>
<div class="actions"><input id="filter" placeholder="Filter folder number or country"><button id="export">Export class_id_map.json</button><button id="save">Save progress JSON</button></div>
<div class="muted">Choose the country shown in the example photos for each numbered folder. Leave uncertain folders unmapped. This does not change the dataset.</div></header><main id="cards"></main>
<script>
const DATA = __DATA__;
const savedKey = "flagbot-class-map-" + DATA.dataset;
let mapping = DATA.mapping || {};
try { mapping = JSON.parse(localStorage.getItem(savedKey) || "{}"); } catch(e) {}
const countries = DATA.countries;
const cards = document.getElementById("cards");
const summary = document.getElementById("summary");
function updateSummary(){
 const done=Object.keys(mapping).filter(k=>mapping[k]).length;
 summary.textContent = DATA.dataset + " • " + DATA.classes.length + " numbered folders • " + done + " mapped";
}
function render(){
 const q=document.getElementById("filter").value.toLowerCase().trim();
 cards.innerHTML="";
 DATA.classes.filter(c => c.id.includes(q) || (mapping[c.id]||"").toLowerCase().includes(q) || countries.find(x=>x.code===mapping[c.id])?.name.toLowerCase().includes(q)).forEach(c=>{
  const card=document.createElement("section"); card.className="card"+(mapping[c.id]?" mapped":"");
  const top=document.createElement("div"); top.className="top";
  top.innerHTML='<span class="id">Folder #'+c.id+'</span><span class="count">'+c.count.toLocaleString()+' images</span>'; card.appendChild(top);
  const photos=document.createElement("div"); photos.className="photos";
  c.images.forEach(im=>{const wrap=document.createElement("div");const img=document.createElement("img");img.src=im.src;img.alt="Example "+im.name;const cap=document.createElement("div");cap.className="status";cap.textContent=im.name;wrap.append(img,cap);photos.appendChild(wrap)});
  card.appendChild(photos);
  const sel=document.createElement("select"); const blank=document.createElement("option");blank.value="";blank.textContent="— Select country —";sel.appendChild(blank);
  countries.forEach(country=>{const o=document.createElement("option");o.value=country.code;o.textContent=country.name+" ("+country.code+")";sel.appendChild(o)});
  sel.value=mapping[c.id]||"";sel.addEventListener("change",()=>{if(sel.value)mapping[c.id]=sel.value;else delete mapping[c.id];localStorage.setItem(savedKey,JSON.stringify(mapping));updateSummary();card.classList.toggle("mapped",!!sel.value)});
  card.appendChild(sel); const status=document.createElement("div");status.className="status";status.textContent=mapping[c.id]?"Mapped to "+(countries.find(x=>x.code===mapping[c.id])?.name||mapping[c.id]):"Not mapped yet";card.appendChild(status);
  cards.appendChild(card);
 });
 updateSummary();
}
function download(name,obj){const blob=new Blob([JSON.stringify(obj,null,2)],{type:"application/json"});const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download=name;a.click();URL.revokeObjectURL(a.href)}
document.getElementById("filter").addEventListener("input",render);
document.getElementById("export").addEventListener("click",()=>download("class_id_map.json",{dataset:DATA.dataset,classes:mapping}));
document.getElementById("save").addEventListener("click",()=>download("class_id_map_progress.json",mapping));
render();
</script></body></html>""".replace("__DATA__", payload)
    out = Path("flag_dataset_mapper.html")
    out.write_text(page, encoding="utf-8")
    mapped = sum(1 for c in cards if c["images"])
    print(f"CLASS_FOLDERS: {len(cards)}; folders with preview images: {mapped}", flush=True)
    print(f"HTML_REPORT: {out.resolve()} ({out.stat().st_size} bytes)", flush=True)

if __name__ == "__main__":
    main()
