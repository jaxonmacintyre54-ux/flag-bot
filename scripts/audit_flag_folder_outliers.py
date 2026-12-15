#!/usr/bin/env python3
"""Find visually unusual images inside each numbered Kaggle flag folder.

This is a review aid, not an automatic relabeler. It compares perceptual hashes
against each folder's nearest neighbours and writes only high-scoring candidates.
"""
import base64, io, json, os, statistics
from pathlib import Path
from PIL import Image, ImageOps
import imagehash
import kagglehub

EXTS={".jpg",".jpeg",".png",".webp",".bmp"}
THUMB=(220,150)
MAX_PER_FOLDER=8

def load_hash(path):
    try:
        with Image.open(path) as im:
            im=ImageOps.exif_transpose(im).convert("RGB")
            if im.width<12 or im.height<8: return None
            return imagehash.phash(im,hash_size=8)
    except Exception:
        return None

def thumb(path):
    try:
        with Image.open(path) as im:
            im=ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail(THUMB,Image.Resampling.LANCZOS)
            canvas=Image.new("RGB",THUMB,"white")
            canvas.paste(im,((THUMB[0]-im.width)//2,(THUMB[1]-im.height)//2))
            b=io.BytesIO(); canvas.save(b,"JPEG",quality=68)
            return "data:image/jpeg;base64,"+base64.b64encode(b.getvalue()).decode()
    except Exception: return ""

def main():
    ref=os.environ.get("FLAGBOT_KAGGLE_DATASET","sjetley/country-flags-in-the-wild")
    root=Path(kagglehub.dataset_download(ref))
    folders={}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in EXTS and p.parent.name.isdigit():
            if any(x.name.lower() in {"test","testing","test_images","testset","verified_flags_test"} for x in p.parents):
                continue
            folders.setdefault(p.parent.name,[]).append(p)
    report=[]; total=0; examined=0
    for folder,paths in sorted(folders.items(),key=lambda x:int(x[0])):
        rows=[]
        for p in paths:
            h=load_hash(p)
            if h is not None: rows.append((p,h))
        examined+=len(rows)
        if len(rows)<6: continue
        hashes=[h for _,h in rows]
        distances=[]
        for i,h in enumerate(hashes):
            ds=sorted((h-h2)/64 for j,h2 in enumerate(hashes) if i!=j)
            # Median of the closest five neighbours; robust to one duplicate.
            distances.append(statistics.median(ds[:min(5,len(ds))]))
        med=statistics.median(distances)
        deviations=[abs(x-med) for x in distances]
        mad=statistics.median(deviations) or 0.01
        ranked=sorted(range(len(rows)),key=lambda i:distances[i],reverse=True)
        candidates=[]
        for i in ranked:
            score=distances[i]
            if score<=max(med+3.5*mad,0.16): break
            p,_=rows[i]
            candidates.append({"file":p.name,"score":round(score,3),"image":thumb(p)})
            if len(candidates)>=MAX_PER_FOLDER: break
        if candidates:
            report.append({"folder":folder,"images_in_folder":len(paths),"checked":len(rows),
                           "baseline":round(med,3),"candidates":candidates})
            total+=len(candidates)
        if int(folder)%25==0:
            print(f"Scanned through folder {folder}; images checked: {examined}",flush=True)
    payload=json.dumps({"dataset":ref,"folders_scanned":len(folders),
                        "images_checked":examined,"candidate_count":total,
                        "outliers":report},separators=(",",":"))
    page="""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FlagBot outlier audit</title>
<style>body{font:15px system-ui;margin:0;background:#f3f5f8;color:#182235}header{position:sticky;top:0;background:white;padding:14px;box-shadow:0 2px 8px #0002;z-index:2}main{padding:12px}.folder{background:white;border:1px solid #dce2ea;border-radius:10px;padding:12px;margin:10px 0}.items{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:10px}.item{border:1px solid #e1e5eb;border-radius:8px;padding:8px;min-width:0}.item img{width:100%;height:150px;object-fit:contain;background:#eef1f5}.muted{color:#687386;font-size:13px}</style></head><body><header><b>FlagBot — unusual-image audit</b><div id="summary" class="muted"></div><div class="muted">These are candidates only. Unusual angle, folds, lighting, or background can cause a false alarm. Do not relabel unless the flag design itself is clearly different.</div></header><main id="out"></main><script>const D=__DATA__;document.getElementById('summary').textContent=D.folders_scanned+' folders scanned • '+D.images_checked.toLocaleString()+' images checked • '+D.candidate_count+' candidates';const root=document.getElementById('out');if(!D.outliers.length)root.textContent='No strong within-folder outliers found.';for(const f of D.outliers){const sec=document.createElement('section');sec.className='folder';const h=document.createElement('h3');h.textContent='Folder #'+f.folder+' — '+f.candidates.length+' candidates ('+f.images_in_folder+' images)';sec.append(h);const grid=document.createElement('div');grid.className='items';for(const c of f.candidates){const item=document.createElement('div');item.className='item';const img=document.createElement('img');img.src=c.image;const name=document.createElement('div');name.textContent=c.file;const score=document.createElement('div');score.className='muted';score.textContent='Outlier score: '+c.score;item.append(img,name,score);grid.append(item)}sec.append(grid);root.append(sec)}</script></main></body></html>""".replace("__DATA__",payload)
    Path("flag_folder_outlier_audit.html").write_text(page,encoding="utf-8")
    print(f"FOLDERS_SCANNED: {len(folders)}; IMAGES_CHECKED: {examined}; OUTLIER_CANDIDATES: {total}",flush=True)
if __name__=="__main__": main()
