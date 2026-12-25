"""v3b: photo-embedding head (PCA + logistic regression) blended with v2 OOF.
Photo head trained 5-fold (same folds), PCA fitted in-fold. Blend weight
scanned on OOF and reported for all weights (selection optimism noted).
"""
import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

df = pd.read_csv("../data/adoption/train/train.csv")
y = (df["AdoptionSpeed"] >= 3).astype(int).values
emb = np.load("embeddings.npz", allow_pickle=False)
Xemb = emb["X"]; ids = emb["pet_ids"].astype(str)
id2row = {pid: i for i, pid in enumerate(ids)}
E = np.zeros((len(df), Xemb.shape[1]), dtype=np.float32)
has = np.zeros(len(df), dtype=np.float32)
for i, pid in enumerate(df["PetID"].astype(str)):
    j = id2row.get(pid)
    if j is not None:
        E[i] = Xemb[j]; has[i] = 1.0
print("coverage", has.mean(), flush=True)

oof_photo = np.full(len(df), np.nan)
skf = StratifiedKFold(5, shuffle=True, random_state=42)
for fold, (tr, te) in enumerate(skf.split(E, y)):
    tr_h = tr[has[tr] > 0]
    pca = PCA(n_components=64, random_state=42).fit(E[tr_h])
    Ptr = pca.transform(E[tr]); Pte = pca.transform(E[te])
    Ptr[has[tr] == 0] = 0; Pte[has[te] == 0] = 0
    Atr = np.hstack([Ptr, has[tr][:, None]]); Ate = np.hstack([Pte, has[te][:, None]])
    sc = StandardScaler().fit(Atr)
    lr = LogisticRegression(C=0.1, max_iter=2000).fit(sc.transform(Atr), y[tr])
    oof_photo[te] = lr.predict_proba(sc.transform(Ate))[:, 1]
    print(f"fold {fold} photo-head auc {roc_auc_score(y[te], oof_photo[te]):.4f}", flush=True)

oof_v2 = np.load("oof_v2.npy")
def rep(name, p):
    top = p >= np.quantile(p, 0.8)
    r = {"auc": round(roc_auc_score(y, p), 4), "ap": round(average_precision_score(y, p), 4),
         "top20_precision": round(float(y[top].mean()), 4)}
    print(name, r); return r

out = {"photo_head_only": rep("photo only", oof_photo), "v2": rep("v2", oof_v2), "blends": {}}
for w in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]:
    out["blends"][str(w)] = rep(f"v2+{w}*photo", (1 - w) * oof_v2 + w * oof_photo)
json.dump(out, open("metrics_v3b.json", "w"), indent=1)
np.save("oof_photo.npy", oof_photo)
