import pandas as pd, numpy as np, json, os
from sklearn.decomposition import IncrementalPCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
df=pd.read_csv("../../data/pawpularity/train.csv"); y=df.Pawpularity.values.astype(np.float64)
e=np.load("paw_embed_mobilenet.npz"); idx={p:i for i,p in enumerate(e["ids"].astype(str))}
order=np.array([idx[p] for p in df.Id]); X=e["X"][order].astype(np.float32); del e
print(X.shape, X.dtype, flush=True)
pca=IncrementalPCA(128)
for i in range(0,len(X),2000): pca.partial_fit(X[i:i+2000]); print("pca",i,flush=True)
Z=np.vstack([pca.transform(X[i:i+2000]) for i in range(0,len(X),2000)])
sc=StandardScaler().fit(Z); r=Ridge(alpha=10).fit(sc.transform(Z),y)
w=pca.components_.T @ (r.coef_/sc.scale_)
bias=float(r.intercept_ - (sc.mean_/sc.scale_)@r.coef_ - pca.mean_@w)
pred=X.astype(np.float64)@w+bias
print("in-sample rmse",float(np.sqrt(((y-pred)**2).mean())),"bias",bias)
os.makedirs("../../site/model",exist_ok=True)
json.dump({"weights":[round(float(v),6) for v in w],"bias":round(bias,4),"cv_rmse":18.939,
 "train_n":int(len(y)),"backbone":"MobileNetV2 ImageNet, PCA128+Ridge head"},
 open("../../site/model/photo-coach-head.json","w"))
print("head KB",os.path.getsize("../../site/model/photo-coach-head.json")//1024)
