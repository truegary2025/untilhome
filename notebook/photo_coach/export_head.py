import pandas as pd, numpy as np, json, os
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
df=pd.read_csv("../../data/pawpularity/train.csv"); y=df.Pawpularity.values.astype(float)
e=np.load("paw_embed_mobilenet.npz"); idx={p:i for i,p in enumerate(e["ids"].astype(str))}
X=np.stack([e["X"][idx[p]] for p in df.Id])
pca=PCA(128,random_state=42,svd_solver="randomized").fit(X); Z=pca.transform(X)
sc=StandardScaler().fit(Z); r=Ridge(alpha=10).fit(sc.transform(Z),y)
# fold: score = (( (x-pca_mean)@comp.T - sc_mean)/sc_scale)@coef + intercept
w = pca.components_.T @ (r.coef_/sc.scale_)
bias = float(r.intercept_ - (sc.mean_/sc.scale_)@r.coef_ - pca.mean_@w)
pred = X@w + bias
print("in-sample rmse", float(np.sqrt(((y-pred)**2).mean())), "bias", bias)
os.makedirs("../../site/model",exist_ok=True)
json.dump({"weights":[round(float(v),6) for v in w],"bias":round(bias,4),
 "cv_rmse":18.939,"train_n":int(len(y)),"backbone":"MobileNetV2 ImageNet, PCA128+Ridge head"},
 open("../../site/model/photo-coach-head.json","w"))
print("head json KB", os.path.getsize("../../site/model/photo-coach-head.json")//1024)
