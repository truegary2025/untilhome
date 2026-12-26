"""Pack 2nd/3rd photos (resized 224x224, matching remote prep) into a tar
for embedding extraction on dusty. First-photo embeddings already exist
(embeddings.npz, 14,652 pets); this adds 11,577 + 9,059 = 20,636 images."""
import zipfile, tarfile, io, re, time
from PIL import Image

t0 = time.time()
z = zipfile.ZipFile("../data/petfinder-adoption-prediction.zip")
names = [n for n in z.namelist()
         if re.match(r"train_images/.+-[23]\.jpg$", n)]
print(len(names), "images", flush=True)
with tarfile.open("photo_pack/photos23.tar", "w") as tar:
    for i, n in enumerate(names):
        im = Image.open(io.BytesIO(z.read(n))).convert("RGB").resize((224, 224), Image.BILINEAR)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=88)
        data = buf.getvalue()
        info = tarfile.TarInfo(n.split("/")[-1])
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
        if i % 5000 == 0:
            print(i, round(time.time() - t0), "s", flush=True)
print("done", round(time.time() - t0), "s")
