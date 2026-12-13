#!/usr/bin/env python3
"""Train a lightweight whole-screen flag quadrilateral detector."""
import io, random, urllib.request
import cv2
import numpy as np
import pycountry
import tensorflow as tf
from PIL import Image

SEED = 20261213
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
SIDE = 160
ASSET = "app/src/main/assets/flag_detector.tflite"

def download_flags():
    flags=[]
    for country in pycountry.countries:
        code=country.alpha_2.lower()
        try:
            req=urllib.request.Request(f"https://flagcdn.com/w320/{code}.png",
                headers={"User-Agent":"FlagBot-detector-training/1.0"})
            raw=urllib.request.urlopen(req,timeout=20).read()
            arr=np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
            if arr.shape[0] > 8 and arr.shape[1] > 8: flags.append(arr)
        except Exception as e:
            print(f"skip {code}: {e}",flush=True)
    if len(flags)<180: raise RuntimeError(f"Only {len(flags)} flag images downloaded")
    print(f"Downloaded {len(flags)} flags",flush=True)
    return flags

FLAGS=download_flags()

def sample():
    # Simulated phone screen with panels, text-like bars and colored UI blocks.
    bg=np.random.randint(18,238,(SIDE,SIDE,3),dtype=np.uint8)
    for _ in range(random.randint(5,22)):
        x1=random.randrange(SIDE); y1=random.randrange(SIDE)
        x2=min(SIDE,x1+random.randint(3,95)); y2=min(SIDE,y1+random.randint(2,45))
        color=tuple(random.randint(0,255) for _ in range(3))
        cv2.rectangle(bg,(x1,y1),(x2,y2),color,-1)
    target=np.zeros(9,dtype=np.float32)
    # Hard negatives include stripe-like UI, icons and panels that are not flags.
    if random.random()<0.32:
        for _ in range(random.randint(1,5)):
            x1=random.randrange(SIDE); y1=random.randrange(SIDE)
            x2=min(SIDE,x1+random.randint(8,145)); y2=min(SIDE,y1+random.randint(4,100))
            color=tuple(random.randint(0,255) for _ in range(3))
            if random.random()<0.5:
                cv2.rectangle(bg,(x1,y1),(x2,y2),color,-1)
            else:
                cv2.circle(bg,(x1,y1),random.randint(3,35),color,-1)
        if random.random()<0.65: bg=cv2.GaussianBlur(bg,(5,5),random.uniform(.2,2.8))
        return bg,target

    flag=random.choice(FLAGS)
    h,w=flag.shape[:2]
    fw=random.randint(35,132); fh=max(22,int(fw*h/w))
    if fh>125: fh=125; fw=max(35,int(fh*w/h))
    src=cv2.resize(flag,(fw,fh),interpolation=cv2.INTER_AREA)
    # Random perspective quadrilateral; all four labels are exact destination corners.
    cx=random.randint(fw//2+2,SIDE-fw//2-2)
    cy=random.randint(fh//2+2,SIDE-fh//2-2)
    jitter=max(2,int(min(fw,fh)*random.uniform(0,.16)))
    dst=np.float32([
        [cx-fw/2+random.randint(-jitter,jitter),cy-fh/2+random.randint(-jitter,jitter)],
        [cx+fw/2+random.randint(-jitter,jitter),cy-fh/2+random.randint(-jitter,jitter)],
        [cx+fw/2+random.randint(-jitter,jitter),cy+fh/2+random.randint(-jitter,jitter)],
        [cx-fw/2+random.randint(-jitter,jitter),cy+fh/2+random.randint(-jitter,jitter)]])
    dst[:,0]=np.clip(dst[:,0],1,SIDE-2); dst[:,1]=np.clip(dst[:,1],1,SIDE-2)
    src_pts=np.float32([[0,0],[fw-1,0],[fw-1,fh-1],[0,fh-1]])
    matrix=cv2.getPerspectiveTransform(src_pts,dst)
    warped=cv2.warpPerspective(src,matrix,(SIDE,SIDE))
    mask=cv2.warpPerspective(np.full((fh,fw),255,dtype=np.uint8),matrix,(SIDE,SIDE))
    bg[mask>0]=warped[mask>0]
    # Simulate compression, motion blur, uneven lighting and mild folds.
    if random.random()<.30: bg=cv2.GaussianBlur(bg,(5,5),random.uniform(.3,2.5))
    if random.random()<.22:
        k=random.choice((3,5,7))
        bg=cv2.blur(bg,(k,1) if random.random()<.5 else (1,k))
    if random.random()<.28:
        shade=np.linspace(random.uniform(.65,.95),random.uniform(1.05,1.35),SIDE,dtype=np.float32)
        if random.random()<.5: shade=shade[:,None]
        else: shade=shade[None,:]
        bg=np.clip(bg.astype(np.float32)*shade[...,None],0,255).astype(np.uint8)
    if random.random()<.55:
        bg=np.clip(bg.astype(np.float32)*random.uniform(.55,1.4)+random.uniform(-20,20),0,255).astype(np.uint8)
    target[:8]=(dst.reshape(-1)/(SIDE-1)).astype(np.float32)
    target[8]=1.0
    return bg,target

class Samples(tf.keras.utils.Sequence):
    def __init__(self,batches,batch_size=32,**kw):
        super().__init__(**kw); self.batches=batches; self.batch_size=batch_size
    def __len__(self): return self.batches
    def __getitem__(self,index):
        pairs=[sample() for _ in range(self.batch_size)]
        x=np.stack([p[0] for p in pairs]).astype(np.float32)/255.0
        y=np.stack([p[1] for p in pairs])
        return x,y

def detector_loss(y_true,y_pred):
    confidence=tf.keras.losses.binary_crossentropy(y_true[:,8],y_pred[:,8])
    corner=tf.reduce_mean(tf.square(y_true[:,:8]-y_pred[:,:8]),axis=1)
    return confidence+4.0*corner*y_true[:,8]

inputs=tf.keras.Input((SIDE,SIDE,3))
x=inputs
for filters,stride in ((16,2),(24,2),(32,2),(48,2),(64,2)):
    x=tf.keras.layers.SeparableConv2D(filters,3,strides=stride,padding="same",use_bias=False)(x)
    x=tf.keras.layers.BatchNormalization()(x)
    x=tf.keras.layers.Activation("swish")(x)
# Keep the 5x5 spatial feature map: corner coordinates depend on where
# edges and flag structure occur, so global average pooling loses vital location.
x=tf.keras.layers.Flatten()(x)
x=tf.keras.layers.Dense(160,activation="swish")(x)
x=tf.keras.layers.Dropout(.15)(x)
outputs=tf.keras.layers.Dense(9,activation="sigmoid")(x)
model=tf.keras.Model(inputs,outputs)
model.compile(optimizer=tf.keras.optimizers.Adam(0.001),loss=detector_loss,
              metrics=[tf.keras.metrics.BinaryAccuracy(name="binary_accuracy")])
callbacks=[
 tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=4,restore_best_weights=True),
 tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss",factor=.5,patience=2,min_lr=.00008)
]
print("Training spatial four-corner detector with hard negatives and screen distortions...",flush=True)
model.fit(Samples(120),validation_data=Samples(24),epochs=24,callbacks=callbacks,verbose=2)
converter=tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations=[tf.lite.Optimize.DEFAULT]
blob=converter.convert()
open(ASSET,"wb").write(blob)
print(f"Saved detector: {len(blob)} bytes; output is TL,TR,BR,BL coordinates + confidence.",flush=True)
