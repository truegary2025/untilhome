import os, glob, numpy as np
from PIL import Image
import onnxruntime as ort
so = ort.SessionOptions(); so.intra_op_num_threads = 4
sess = ort.InferenceSession("mobilenetv2-embed.onnx", so, providers=["CPUExecutionProvider"])
files = sorted(glob.glob("photos/*.jpg"))
mean = np.array([0.485,0.456,0.406],dtype=np.float32); std=np.array([0.229,0.224,0.225],dtype=np.float32)
def prep(path):
    im = Image.open(path).convert("RGB").resize((256,256))
    left=(256-224)//2; im=im.crop((left,left,left+224,left+224))
    a=np.asarray(im,dtype=np.float32)/255.0
    a=(a-mean)/std
    return a.transpose(2,0,1)
X=[]; ids=[]
B=64
for i in range(0,len(files),B):
    batch=np.stack([prep(f) for f in files[i:i+B]])
    y=sess.run(None,{"data":batch})[0].reshape(len(batch),-1)
    X.append(y); ids += [os.path.basename(f)[:-4] for f in files[i:i+B]]
    if i//B % 20 == 0: print(i, flush=True)
X=np.vstack(X).astype(np.float32)
np.savez_compressed("paw_embed_mobilenet.npz", ids=np.array(ids), X=X)
print("done", X.shape)
