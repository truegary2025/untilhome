import pandas as pd, numpy as np, json, zipfile, os
from sklearn.ensemble import HistGradientBoostingClassifier

df = pd.read_csv("../data/adoption/train/train.csv")
breeds = pd.read_csv("../data/adoption/BreedLabels.csv")
bmap = dict(zip(breeds.BreedID, breeds.BreedName))
df["desc_len"] = df["Description"].fillna("").str.len()
df["desc_words"] = df["Description"].fillna("").str.split().str.len()
df["name_len"] = df["Name"].fillna("").str.len()
df["has_name"] = df["Name"].notna().astype(int)
feats = ["Type","Age","Breed1","Breed2","Gender","Color1","Color2","Color3","MaturitySize",
         "FurLength","Vaccinated","Dewormed","Sterilized","Health","Quantity","Fee","State",
         "VideoAmt","PhotoAmt","desc_len","desc_words","name_len","has_name"]
m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=42)
m.fit(df[feats].values, df["AdoptionSpeed"].values)
proba = m.predict_proba(df[feats].values)
df["risk"] = proba[:,3] + proba[:,4]

cand = df[(df.PhotoAmt>=2) & df.Name.notna() & (df.Name!="No Name Yet") &
          (df.desc_words.between(15,90)) & (df.Quantity==1)].copy()
cand = cand.sort_values("risk", ascending=False)
picked = pd.concat([cand[cand.Type==1].head(30).sample(6, random_state=7),
                    cand[cand.Type==2].head(30).sample(6, random_state=7)])
picked = picked.sort_values("risk", ascending=False)

os.makedirs("../site/img", exist_ok=True)
zf = zipfile.ZipFile("../data/petfinder-adoption-prediction.zip")
names = set(zf.namelist())
pets = []
for _, r in picked.iterrows():
    fn = f"train_images/{r.PetID}-1.jpg"
    if fn not in names: continue
    out = f"img/{r.PetID}.jpg"
    with open(f"../site/{out}","wb") as f: f.write(zf.read(fn))
    pets.append({
        "id": r.PetID, "name": str(r.Name).strip(),
        "species": "Dog" if r.Type==1 else "Cat",
        "breed": bmap.get(r.Breed1, "Mixed"),
        "age_mo": int(r.Age), "gender": "Male" if r.Gender==1 else "Female" if r.Gender==2 else "Mixed",
        "risk": round(float(r.risk),3), "photo": out,
        "desc": str(r.Description).strip()[:280],
        "fee_rm": int(r.Fee), "photos": int(r.PhotoAmt),
        "vaccinated": int(r.Vaccinated)==1, "sterilized": int(r.Sterilized)==1,
    })
json.dump(pets, open("../site/pets.json","w"), indent=1)
print(len(pets), "pets")
for p in pets: print(p["name"], p["species"], p["breed"], p["age_mo"],"mo risk",p["risk"])
