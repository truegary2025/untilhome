"""Offline evaluation of Photo Coach auto-enhance vs the trained model.

Same algorithm as site/index.html enhancePhoto(): center square crop ->
gray-world white balance (partial) -> gamma exposure toward mean luminance
0.45 -> mild contrast/saturation -> unsharp mask. Scores before/after with
the exact browser pipeline: MobileNetV2 ONNX embedding + linear head JSON.
"""
import json, glob, os
import numpy as np
from PIL import Image, ImageFilter
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.join(HERE, "..", "..", "site")
so = ort.SessionOptions(); so.intra_op_num_threads = 4
sess = ort.InferenceSession(os.path.join(SITE, "model/mobilenetv2-embed.onnx"),
                            so, providers=["CPUExecutionProvider"])
head = json.load(open(os.path.join(SITE, "model/photo-coach-head.json")))
W = np.array(head["weights"], dtype=np.float64); BIAS = head["bias"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def score(im):
    im = im.convert("RGB").resize((256, 256))
    im = im.crop((16, 16, 240, 240))
    a = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
    emb = sess.run(None, {"data": a.transpose(2, 0, 1)[None]})[0].reshape(-1)
    return float(np.clip(emb @ W + BIAS, 1, 100))

def enhance(im, crop=True, wb=0.0, gamma="auto", contrast=1.1, sat=1.0, sharp=0.0, zoom=0.75):
    """Final tuned algorithm (240-photo Pawpularity sample, mean +2.67):
    center crop to 75% of short side (face larger) + contrast 1.1 +
    gamma lift only when dark. White balance / saturation / sharpening
    were measured to LOWER the model score and are cut (defaults off)."""
    im = im.convert("RGB")
    if crop:
        w, h = im.size; s = int(min(w, h) * zoom)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
    if gamma == "auto":
        gamma = float(np.asarray(im.convert("L"), dtype=np.float64).mean()) < 95
    a = np.asarray(im, dtype=np.float64) / 255.0
    if wb:
        means = a.reshape(-1, 3).mean(0); gray = means.mean()
        gains = np.clip(gray / np.maximum(means, 1e-6), 0.8, 1.25)
        gains = 1 + (gains - 1) * wb
        a = np.clip(a * gains, 0, 1)
    if gamma:
        lum = (a @ [0.299, 0.587, 0.114]).mean()
        g = np.clip(np.log(0.45) / np.log(max(lum, 0.02)), 0.65, 1.4)
        g = 1 + (g - 1) * 0.8
        a = np.clip(a ** g, 0, 1)
    if contrast != 1:
        a = np.clip((a - a.mean()) * contrast + a.mean(), 0, 1)
    if sat != 1:
        lum = (a @ [0.299, 0.587, 0.114])[..., None]
        a = np.clip(lum + (a - lum) * sat, 0, 1)
    out = Image.fromarray((a * 255).astype(np.uint8))
    if sharp:
        blur = np.asarray(out.filter(ImageFilter.GaussianBlur(2)), dtype=np.float64)
        arr = np.asarray(out, dtype=np.float64)
        out = Image.fromarray(np.clip(arr + sharp * (arr - blur), 0, 255).astype(np.uint8))
    return out

VARIANTS = {
    "full": {},
    "no_crop": {"crop": False},
    "crop_only": {"wb": 0, "gamma": False, "contrast": 1, "sat": 1, "sharp": 0, "zoom": 1.0},
    "no_wb": {"wb": 0},
    "no_gamma": {"gamma": False},
    "no_sharp": {"sharp": 0},
    "strong": {"wb": 0.8, "contrast": 1.15, "sat": 1.25, "sharp": 1.0},
    "mild": {"wb": 0.3, "contrast": 1.04, "sat": 1.06, "sharp": 0.3},
}

if __name__ == "__main__":
    pets = {p["id"]: p["name"] for p in json.load(open(os.path.join(SITE, "pets.json")))}
    files = sorted(glob.glob(os.path.join(SITE, "img/*.jpg")))
    rows = []
    for f in files:
        im = Image.open(f)
        lum = np.asarray(im.convert("L"), dtype=np.float64).mean()
        base = score(im)
        row = {"id": os.path.basename(f)[:-4], "name": pets.get(os.path.basename(f)[:-4], "?"),
               "lum": round(lum), "before": round(base, 1)}
        for name, kw in VARIANTS.items():
            row[name] = round(score(enhance(im, **kw)), 1)
        rows.append(row)
        print(row)
    print("\nvariant mean delta vs before:")
    for name in VARIANTS:
        d = [r[name] - r["before"] for r in rows]
        print(f"{name:10s} mean {np.mean(d):+.2f}  median {np.median(d):+.2f}  improved {sum(x>0 for x in d)}/{len(d)}")
    json.dump(rows, open(os.path.join(HERE, "enhance_eval.json"), "w"), indent=1)
