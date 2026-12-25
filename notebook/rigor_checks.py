"""UntilHome rigor checks (local only, not published):
1) GroupKFold by RescuerID for the v2 tabular+text model (same features,
   hyper-parameters, seeds and 0.85/0.15 blend as train_v2.py), compared with
   the random StratifiedKFold OOF in metrics_v2.json / oof_v2.npy.
2) Calibration by predicted-risk decile (grouped OOF, plus random OOF).
3) Fairness slices: precision-when-flagged (global top-20% threshold) vs each
   slice's own base rate, by species / age group / photo count.
Outputs: rigor_results.json, oof_grouped.npy, charts in ../docs/assets/.
"""
import json, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, brier_score_loss
from sklearn.ensemble import HistGradientBoostingClassifier
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "..", "docs", "assets")
os.makedirs(ASSETS, exist_ok=True)

df = pd.read_csv(os.path.join(HERE, "..", "data", "adoption", "train", "train.csv"))
df["desc_len"] = df["Description"].fillna("").str.len()
df["desc_words"] = df["Description"].fillna("").str.split().str.len()
df["name_len"] = df["Name"].fillna("").str.len()
df["has_name"] = df["Name"].notna().astype(int)
df["age_log"] = np.log1p(df["Age"])
df["fee_log"] = np.log1p(df["Fee"])
df["pure_breed"] = (df["Breed2"] == 0).astype(int)
df["color_count"] = (df[["Color1", "Color2", "Color3"]] > 0).sum(axis=1)
df["health_issues"] = (df["Health"] > 1).astype(int)
df["care_done"] = ((df["Vaccinated"] == 1).astype(int) + (df["Dewormed"] == 1).astype(int)
                   + (df["Sterilized"] == 1).astype(int))
feats = ["Type", "Age", "age_log", "Breed1", "Breed2", "pure_breed", "Gender", "Color1", "Color2", "Color3",
         "color_count", "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "care_done",
         "Health", "health_issues", "Quantity", "Fee", "fee_log", "State", "VideoAmt", "PhotoAmt",
         "desc_len", "desc_words", "name_len", "has_name"]
y = (df["AdoptionSpeed"] >= 3).astype(int).values
text = df["Description"].fillna("").values
groups = df["RescuerID"].values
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


def metrics(p):
    top20 = p >= np.quantile(p, 0.8)
    return {"auc": round(float(roc_auc_score(y, p)), 4),
            "ap": round(float(average_precision_score(y, p)), 4),
            "logloss": round(float(log_loss(y, p)), 4),
            "brier": round(float(brier_score_loss(y, p)), 4),
            "top20_precision": round(float(y[top20].mean()), 4),
            "top20_lift": round(float(y[top20].mean() / y.mean()), 3),
            "base_rate": round(float(y.mean()), 4)}


# ---- 1) GroupKFold by RescuerID ----
gkf = GroupKFold(5)
oof_g = np.zeros(len(df)); oof_g_tab = np.zeros(len(df)); fold_rows = []
for fold, (tr, te) in enumerate(gkf.split(X, y, groups)):
    assert not set(groups[tr]) & set(groups[te]), "rescuer leakage across folds"
    Xtr, Xte = X.iloc[tr].copy(), X.iloc[te].copy()
    for col in ["Breed1", "State"]:
        stats = pd.DataFrame({"c": df[col].values[tr], "y": y[tr]}).groupby("c")["y"].agg(["mean", "count"])
        smooth = (stats["mean"] * stats["count"] + y[tr].mean() * 20) / (stats["count"] + 20)
        Xtr[col + "_te"] = pd.Series(df[col].values[tr]).map(smooth).fillna(y[tr].mean()).values
        Xte[col + "_te"] = pd.Series(df[col].values[te]).map(smooth).fillna(y[tr].mean()).values
    preds = []
    for seed in [42, 7, 2026]:
        for m in make_models(seed):
            m.fit(Xtr.values, y[tr])
            preds.append(m.predict_proba(Xte.values)[:, 1])
    tab = np.mean(preds, axis=0)
    vec = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), sublinear_tf=True, min_df=3)
    lr = LogisticRegression(C=1.0, max_iter=1000)
    lr.fit(vec.fit_transform(text[tr]), y[tr])
    txt = lr.predict_proba(vec.transform(text[te]))[:, 1]
    oof_g_tab[te] = tab
    oof_g[te] = 0.85 * tab + 0.15 * txt
    fold_rows.append({"fold": fold, "n_test": int(len(te)),
                      "n_rescuers_test": int(len(set(groups[te]))),
                      "test_base_rate": round(float(y[te].mean()), 4),
                      "auc_tabular": round(float(roc_auc_score(y[te], tab)), 4),
                      "auc_blend": round(float(roc_auc_score(y[te], oof_g[te])), 4)})
    print(fold_rows[-1], flush=True)

np.save(os.path.join(HERE, "oof_grouped.npy"), oof_g)
oof_r = np.load(os.path.join(HERE, "oof_v2.npy"))  # random-fold blend OOF from train_v2.py

grouped = {"tabular": metrics(oof_g_tab), "blend_text": metrics(oof_g)}
random_ref = {"blend_text": metrics(oof_r)}
print("grouped", grouped)
print("random ", random_ref)

# ---- 2) Calibration by decile ----
def calibration(p):
    dec = pd.qcut(p, 10, labels=False, duplicates="drop")
    rows = []
    for d in sorted(set(dec)):
        m = dec == d
        rows.append({"decile": int(d) + 1, "n": int(m.sum()),
                     "mean_predicted": round(float(p[m].mean()), 4),
                     "observed_rate": round(float(y[m].mean()), 4)})
    ece = float(np.average([abs(r["mean_predicted"] - r["observed_rate"]) for r in rows],
                           weights=[r["n"] for r in rows]))
    mono = all(rows[i]["observed_rate"] <= rows[i + 1]["observed_rate"] + 1e-9
               for i in range(len(rows) - 1))
    return {"deciles": rows, "ece": round(ece, 4), "monotonic": bool(mono)}

cal_g, cal_r = calibration(oof_g), calibration(oof_r)
print("calibration grouped ECE", cal_g["ece"], "monotonic", cal_g["monotonic"])
print("calibration random  ECE", cal_r["ece"], "monotonic", cal_r["monotonic"])

# ---- 3) Fairness slices (global top-20% flag, grouped OOF) ----
thr = np.quantile(oof_g, 0.8)
flag = oof_g >= thr
df["age_group"] = pd.cut(df["Age"], [-1, 2, 6, 12, 36, 10_000],
                         labels=["0-2mo", "3-6mo", "7-12mo", "13-36mo", "37mo+"])
df["photo_group"] = pd.cut(df["PhotoAmt"], [-1, 0, 2, 4, 10_000],
                           labels=["0 photos", "1-2 photos", "3-4 photos", "5+ photos"])
df["species"] = df["Type"].map({1: "dog", 2: "cat"})

def slices(col):
    rows = []
    for name, idx in df.groupby(col, observed=True).groups.items():
        m = df.index.get_indexer(idx)
        f = flag[m]
        rows.append({"slice": str(name), "n": int(len(m)),
                     "base_rate": round(float(y[m].mean()), 4),
                     "flagged_n": int(f.sum()),
                     "flag_rate": round(float(f.mean()), 4),
                     "precision_when_flagged": round(float(y[m][f].mean()), 4) if f.sum() else None,
                     "lift_vs_slice_base": round(float(y[m][f].mean() / y[m].mean()), 3) if f.sum() else None,
                     "auc_within_slice": round(float(roc_auc_score(y[m], oof_g[m])), 4)
                     if len(set(y[m])) == 2 else None})
    return rows

fair = {"species": slices("species"), "age_group": slices("age_group"),
        "photo_group": slices("photo_group")}
for k, rows in fair.items():
    for r in rows:
        print(k, r)

results = {
    "protocol": "v2 tabular+text (0.85/0.15), same features/hyper-params/seeds as train_v2.py; "
                "GroupKFold(5) by RescuerID vs StratifiedKFold(5, seed42) random OOF",
    "n": int(len(df)), "n_rescuers": int(df["RescuerID"].nunique()),
    "grouped_folds": fold_rows,
    "grouped": grouped, "random_reference": random_ref,
    "delta_blend_grouped_minus_random": {
        k: round(grouped["blend_text"][k] - random_ref["blend_text"][k], 4)
        for k in ["auc", "ap", "top20_precision", "logloss", "brier"]},
    "calibration_grouped": cal_g, "calibration_random": cal_r,
    "fairness_grouped_oof": {"flag_threshold_top20": round(float(thr), 4), **fair},
}
with open(os.path.join(HERE, "rigor_results.json"), "w") as f:
    json.dump(results, f, indent=1)

# ---- Charts ----
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#888"})
COBALT, SAND, GREY = "#062b8a", "#c9a86a", "#777777"

fig, ax = plt.subplots(figsize=(6.2, 5.2))
ax.plot([0, 1], [0, 1], "--", color=GREY, lw=1, label="perfect")
for cal, c, lab in [(cal_r, SAND, "random folds"), (cal_g, COBALT, "grouped by rescuer")]:
    ax.plot([r["mean_predicted"] for r in cal["deciles"]],
            [r["observed_rate"] for r in cal["deciles"]], "o-", color=c, label=lab)
ax.set_xlabel("mean predicted wait-risk (decile)"); ax.set_ylabel("observed lag rate")
ax.set_title("Calibration by predicted-risk decile"); ax.legend(frameon=False)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); fig.tight_layout()
fig.savefig(os.path.join(ASSETS, "calibration_deciles.png"), dpi=200); plt.close(fig)

labels, base, prec = [], [], []
for group in ["species", "age_group", "photo_group"]:
    for r in fair[group]:
        labels.append(r["slice"]); base.append(r["base_rate"]); prec.append(r["precision_when_flagged"])
x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(9.5, 4.6))
ax.bar(x - 0.2, base, 0.4, color=SAND, label="slice base rate")
ax.bar(x + 0.2, prec, 0.4, color=COBALT, label="precision when flagged (top 20%)")
ax.set_xticks(x, labels, rotation=30, ha="right"); ax.set_ylim(0, 1)
ax.set_ylabel("lag rate"); ax.set_title("Fairness slices — grouped OOF")
ax.legend(frameon=False); fig.tight_layout()
fig.savefig(os.path.join(ASSETS, "fairness_slices.png"), dpi=200); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.2), sharey=True)
for ax, key, title in zip(axes, ["auc", "top20_precision"], ["AUC", "top-20% precision"]):
    vals = [random_ref["blend_text"][key], grouped["blend_text"][key]]
    ax.bar(["random\nfolds", "grouped by\nrescuer"], vals, color=[SAND, COBALT], width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=10)
    ax.set_title(title); ax.set_ylim(0, 1)
fig.suptitle("Random vs rescuer-grouped CV (tabular+text blend)")
fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "grouped_vs_random.png"), dpi=200)
plt.close(fig)
print("done -> rigor_results.json, oof_grouped.npy, docs/assets/*.png")
