import pandas as pd, numpy as np
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import cohen_kappa_score, mean_squared_error

# --- Adoption speed (0=fastest ... 4=not adopted) ---
df = pd.read_csv("../data/adoption/train/train.csv")
print("adoption shape", df.shape)
print(df["AdoptionSpeed"].value_counts(normalize=True).sort_index().round(3).to_dict())
df["desc_len"] = df["Description"].fillna("").str.len()
df["desc_words"] = df["Description"].fillna("").str.split().str.len()
df["name_len"] = df["Name"].fillna("").str.len()
df["has_name"] = df["Name"].notna().astype(int)
feats = ["Type","Age","Breed1","Breed2","Gender","Color1","Color2","Color3","MaturitySize",
         "FurLength","Vaccinated","Dewormed","Sterilized","Health","Quantity","Fee","State",
         "VideoAmt","PhotoAmt","desc_len","desc_words","name_len","has_name"]
X, y = df[feats].values, df["AdoptionSpeed"].values
skf = StratifiedKFold(5, shuffle=True, random_state=42)
qwks, base = [], []
for tr, te in skf.split(X, y):
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=42)
    m.fit(X[tr], y[tr]); pred = m.predict(X[te])
    qwks.append(cohen_kappa_score(y[te], pred, weights="quadratic"))
    base.append(cohen_kappa_score(y[te], np.full_like(y[te], 2), weights="quadratic"))
print(f"Adoption QWK 5-fold: {np.mean(qwks):.3f} +- {np.std(qwks):.3f}  (always-2 baseline {np.mean(base):.3f})")
# high-risk triage quality: precision/recall for speed>=3 (slow/not adopted)
from sklearn.model_selection import cross_val_predict
proba = cross_val_predict(HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=42),
                          X, y, cv=skf, method="predict_proba")
risk = proba[:,3] + proba[:,4]
top20 = risk >= np.quantile(risk, 0.8)
print(f"Slow-adoption rate overall {(y>=3).mean():.1%}; in model top-20% risk group {(y[top20]>=3).mean():.1%}")

# --- Pawpularity (photo flags only, no image pixels yet) ---
p = pd.read_csv("../data/pawpularity/train.csv")
print("\npawpularity shape", p.shape, "score mean/std", round(p.Pawpularity.mean(),1), round(p.Pawpularity.std(),1))
flags = [c for c in p.columns if c not in ("Id","Pawpularity")]
Xp, yp = p[flags].values, p["Pawpularity"].values
kf = KFold(5, shuffle=True, random_state=42); rmses = []
for tr, te in kf.split(Xp):
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=42)
    m.fit(Xp[tr], yp[tr]); rmses.append(mean_squared_error(yp[te], m.predict(Xp[te]))**0.5)
print(f"Pawpularity RMSE flags-only 5-fold: {np.mean(rmses):.2f} (predict-mean baseline {yp.std():.2f})")
print(p.groupby(flags[0])["Pawpularity"].mean().round(1).to_dict(), flags)
for f in flags:
    print(f, round(p.groupby(f)["Pawpularity"].mean().diff().iloc[-1],1))
