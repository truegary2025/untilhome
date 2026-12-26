"""Item 7: multi-photo embedding evaluation with stop-loss.

Protocol identical to train_v3b.py (single first photo): 5-fold StratifiedKFold
seed 42, PCA-64 fitted in-fold on pets with photos, has-photo indicator,
StandardScaler + LogisticRegression(C=0.1), blend with oof_v2 at w=0.2 primary.
Difference: pet embedding = mean of first up-to-3 photo embeddings
(embeddings.npz + embeddings23.npz from dusty ResNet50 extraction).

Stop-loss (pre-registered): adopt only if blend AUC gain vs single-photo
(0.7293) >= 0.003; otherwise report not worth it.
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

# accumulate per-pet embedding sum / count over photos 1..3
sums, counts = {}, {}
for path in ["embeddings.npz", "embeddings23.npz"]:
    emb = np.load(path, allow_pickle=False)
    X, ids = emb["X"], emb["pet_ids"].astype(str)
    for row, pid in zip(X, ids):
        pet = pid.rsplit("-", 1)[0] if path.endswith("23.npz") else pid
        if pet in sums:
            sums[pet] += row; counts[pet] += 1
        else:
            sums[pet] = row.astype(np.float64); counts[pet] = 1
    print(path, X.shape, flush=True)

E = np.zeros((len(df), 2048), dtype=np.float32)
has = np.zeros(len(df), dtype=np.float32)
nphoto = np.zeros(len(df), dtype=int)
for i, pid in enumerate(df["PetID"].astype(str)):
    if pid in sums:
        E[i] = (sums[pid] / counts[pid]).astype(np.float32)
        has[i] = 1.0; nphoto[i] = counts[pid]
print("coverage", has.mean(), "photo-count dist",
      {int(k): int((nphoto == k).sum()) for k in range(4)}, flush=True)

def photo_head_oof(E, has):
    oof = np.full(len(df), np.nan)
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    for fold, (tr, te) in enumerate(skf.split(E, y)):
        tr_h = tr[has[tr] > 0]
        pca = PCA(n_components=64, random_state=42).fit(E[tr_h])
        Ptr, Pte = pca.transform(E[tr]), pca.transform(E[te])
        Ptr[has[tr] == 0] = 0; Pte[has[te] == 0] = 0
        Atr = np.hstack([Ptr, has[tr][:, None]])
        Ate = np.hstack([Pte, has[te][:, None]])
        sc = StandardScaler().fit(Atr)
        lr = LogisticRegression(C=0.1, max_iter=2000).fit(sc.transform(Atr), y[tr])
        oof[te] = lr.predict_proba(sc.transform(Ate))[:, 1]
        print(f"fold {fold} photo-head auc {roc_auc_score(y[te], oof[te]):.4f}", flush=True)
    return oof

oof_photo = photo_head_oof(E, has)
oof_v2 = np.load("oof_v2.npy")

def rep(name, p):
    top = p >= np.quantile(p, 0.8)
    r = {"auc": round(roc_auc_score(y, p), 4),
         "ap": round(average_precision_score(y, p), 4),
         "top20_precision": round(float(y[top].mean()), 4)}
    print(name, r); return r

single = {"photo_head_only_auc": 0.6515, "blend_w0.2_auc": 0.7293,
          "blend_w0.2_ap": 0.7201, "blend_w0.2_top20": 0.7873}
out = {"protocol": "mean of first <=3 photo embeddings; else identical to train_v3b",
       "n_photos_total": int(nphoto.sum()),
       "photo_count_dist": {int(k): int((nphoto == k).sum()) for k in range(4)},
       "single_photo_reference": single,
       "photo_head_only": rep("multi photo only", oof_photo),
       "v2": rep("v2", oof_v2), "blends": {}}
for w in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]:
    out["blends"][str(w)] = rep(f"v2+{w}*photo", (1 - w) * oof_v2 + w * oof_photo)

gain = round(out["blends"]["0.2"]["auc"] - single["blend_w0.2_auc"], 4)
out["blend_w0.2_auc_gain_vs_single"] = gain
out["stop_loss_threshold"] = 0.003
out["adopt"] = bool(gain >= 0.003)
print("gain@w0.2", gain, "adopt", out["adopt"])
json.dump(out, open("multiphoto_eval.json", "w"), indent=1)
np.save("oof_photo_multi.npy", oof_photo)
