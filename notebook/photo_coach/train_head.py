import pandas as pd, numpy as np, json, sys, warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error

df = pd.read_csv("../../data/pawpularity/train.csv")
marks = [c for c in df.columns if c not in ("Id","Pawpularity")]
y = df.Pawpularity.values.astype(float)
print("mean-guess RMSE", round(float(np.sqrt(((y-y.mean())**2).mean())),3))

def load(path):
    e=np.load(path); ids=list(e["ids"].astype(str)); X=e["X"]
    idx={p:i for i,p in enumerate(ids)}
    return np.stack([X[idx[p]] for p in df.Id])

def cv(X, make, name, pca_n=None):
    kf=KFold(5,shuffle=True,random_state=42); oof=np.zeros(len(y))
    for tr,te in kf.split(X):
        Atr,Ate=X[tr],X[te]
        if pca_n:
            p=PCA(pca_n,random_state=42).fit(Atr); Atr,Ate=p.transform(Atr),p.transform(Ate)
        sc=StandardScaler().fit(Atr)
        m=make(); m.fit(sc.transform(Atr),y[tr]); oof[te]=m.predict(sc.transform(Ate))
    rmse=float(np.sqrt(mean_squared_error(y,oof)))
    print(name, round(rmse,3), flush=True)
    return rmse,oof

results={}
for label,path in [("mobilenet","paw_embed_mobilenet.npz"),("resnet","paw_embed_resnet.npz")]:
    try: X=load(path)
    except Exception as e: print(label,"skip",e); continue
    print(label,X.shape)
    results[label+"_ridge"]=cv(X,lambda:Ridge(alpha=10),"ridge a10")[0]
    results[label+"_ridge100"]=cv(X,lambda:Ridge(alpha=100),"ridge a100")[0]
    results[label+"_pca128_ridge"]=cv(X,lambda:Ridge(alpha=10),"pca128+ridge",128)[0]
    results[label+"_pca128_hgb"]=cv(X,lambda:HistGradientBoostingRegressor(max_iter=400,learning_rate=0.05,random_state=42),"pca128+hgb",128)[0]
    results[label+"_pca64_mlp"]=cv(X,lambda:MLPRegressor(hidden_layer_sizes=(128,),alpha=1.0,max_iter=300,random_state=42),"pca64+mlp",64)[0]
    Xm=np.hstack([X,df[marks].values.astype(float)*5])
    results[label+"+marks_ridge"]=cv(Xm,lambda:Ridge(alpha=10),"embed+marks ridge")[0]
results["marks_only"]=cv(df[marks].values.astype(float),lambda:HistGradientBoostingRegressor(max_iter=400,learning_rate=0.05,random_state=42),"marks hgb")[0]
json.dump(results,open("head_cv.json","w"),indent=1)
print(json.dumps(results,indent=1))
