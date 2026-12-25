"""UntilHome lag-risk model v2: GBM ensemble + TF-IDF text head.
Target: lag = AdoptionSpeed>=3 (waits 31+ days / not adopted). 5-fold CV, seed 42.
All encoders fitted inside folds. Reports AUC/AP/logloss + top-20% precision lift.
"""
import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from sklearn.ensemble import HistGradientBoostingClassifier
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier

df = pd.read_csv("../data/adoption/train/train.csv")
df["desc_len"] = df["Description"].fillna("").str.len()
df["desc_words"] = df["Description"].fillna("").str.split().str.len()
df["name_len"] = df["Name"].fillna("").str.len()
df["has_name"] = df["Name"].notna().astype(int)
df["age_log"] = np.log1p(df["Age"])
df["fee_log"] = np.log1p(df["Fee"])
df["pure_breed"] = (df["Breed2"] == 0).astype(int)
df["color_count"] = (df[["Color1","Color2","Color3"]] > 0).sum(axis=1)
df["health_issues"] = (df["Health"] > 1).astype(int)
df["care_done"] = ((df["Vaccinated"]==1).astype(int) + (df["Dewormed"]==1).astype(int)
                   + (df["Sterilized"]==1).astype(int))
feats = ["Type","Age","age_log","Breed1","Breed2","pure_breed","Gender","Color1","Color2","Color3",
         "color_count","MaturitySize","FurLength","Vaccinated","Dewormed","Sterilized","care_done",
         "Health","health_issues","Quantity","Fee","fee_log","State","VideoAmt","PhotoAmt",
         "desc_len","desc_words","name_len","has_name"]
y = (df["AdoptionSpeed"] >= 3).astype(int).values
text = df["Description"].fillna("").values
X = df[feats].copy()

def make_models(seed):
    return [
        lgb.LGBMClassifier(n_estimators=600, learning_rate=0.04, num_leaves=63,
                           subsample=0.85, colsample_bytree=0.8, random_state=seed, verbose=-1),
        xgb.XGBClassifier(n_estimators=600, learning_rate=0.04, max_depth=6, subsample=0.85,
                          colsample_bytree=0.8, random_state=seed, eval_metric="logloss",
                          tree_method="hist"),
        CatBoostClassifier(iterations=600, learning_rate=0.04, depth=6, random_seed=seed, verbose=0),
        HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=seed),
    ]

skf = StratifiedKFold(5, shuffle=True, random_state=42)
oof = np.zeros(len(df)); oof_tab = np.zeros(len(df))
for fold, (tr, te) in enumerate(skf.split(X, y)):
    # smoothed target encoding for Breed1/State, fitted on train fold only
    Xtr, Xte = X.iloc[tr].copy(), X.iloc[te].copy()
    for col in ["Breed1", "State"]:
        stats = pd.DataFrame({"c": df[col].values[tr], "y": y[tr]}).groupby("c")["y"].agg(["mean","count"])
        smooth = (stats["mean"]*stats["count"] + y[tr].mean()*20) / (stats["count"]+20)
        Xtr[col+"_te"] = df[col].values[tr].astype(object)
        Xtr[col+"_te"] = pd.Series(df[col].values[tr]).map(smooth).fillna(y[tr].mean()).values
        Xte[col+"_te"] = pd.Series(df[col].values[te]).map(smooth).fillna(y[tr].mean()).values
    preds = []
    for seed in [42, 7, 2026]:
        for m in make_models(seed):
            m.fit(Xtr.values, y[tr])
            preds.append(m.predict_proba(Xte.values)[:,1])
    tab = np.mean(preds, axis=0)
    vec = TfidfVectorizer(max_features=4000, ngram_range=(1,2), sublinear_tf=True, min_df=3)
    lr = LogisticRegression(C=1.0, max_iter=1000)
    lr.fit(vec.fit_transform(text[tr]), y[tr])
    txt = lr.predict_proba(vec.transform(text[te]))[:,1]
    oof_tab[te] = tab
    oof[te] = 0.85*tab + 0.15*txt
    print(f"fold {fold} auc tab {roc_auc_score(y[te],tab):.4f} blend {roc_auc_score(y[te],oof[te]):.4f}")

def report(name, p):
    top20 = p >= np.quantile(p, 0.8)
    r = {"auc": round(roc_auc_score(y,p),4), "ap": round(average_precision_score(y,p),4),
         "logloss": round(log_loss(y,p),4),
         "top20_precision": round(float(y[top20].mean()),4), "base_rate": round(float(y.mean()),4)}
    print(name, r); return r

out = {"tabular_ensemble": report("tabular", oof_tab), "blend_text": report("blend", oof)}
json.dump(out, open("metrics_v2.json","w"), indent=1)
np.save("oof_v2.npy", oof)
