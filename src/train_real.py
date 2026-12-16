"""PawFund — training su DATI REALI PetFinder (adoption + pawpularity).

Fonti (competizioni ufficiali Kaggle, mirror tabulari pubblici):
  - petfinder-adoption-prediction : train.csv 14.993 profili (datuman/petfinder-adoption-tabular-only-tables)
  - petfinder-pawpularity-score   : 9.912 record foto con 12 flag di composizione (danielkorth/pawpularity-dataset)

Modelli:
  A) Funding-Difficulty  : "quanto e' facile finanziare un animale" ~ adozione rapida (AdoptionSpeed<=2)
                           baseline: prior + logreg; modello: HistGradientBoosting, CV stratificata 5-fold.
  B) Hero-Photo Scorer   : flag composizione -> Pawpularity; baseline: media; modello: HistGB regressor.

Output: artifacts_real/{funding_model.joblib, photo_model.joblib, metrics_real.json, report_real.txt}
"""
import json, os
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.metrics import roc_auc_score, brier_score_loss, r2_score
from sklearn.inspection import permutation_importance
import joblib
import custom_ops  # noqa: F401 (registra FreqEncoder per il pickle)
from custom_ops import FreqEncoder

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT  = os.path.join(HERE, "..", "artifacts_real")
os.makedirs(OUT, exist_ok=True)
SEED = 42

# ------------------------------------------------------------------ dati
def load():
    tr = pd.read_csv(os.path.join(DATA, "adoption", "train.csv"))
    paw = pd.read_csv(os.path.join(DATA, "paw", "pawpularity_train_manipulated.csv"))
    return tr, paw

def build_funding_df(tr):
    d = pd.DataFrame(index=tr.index)
    d["type"]       = tr["Type"].astype(int)                     # 1=gatto 2=cane
    d["age_months"] = tr["Age"].clip(0, 255).astype(int)
    d["maturity"]   = tr["MaturitySize"].fillna(0).astype(int)
    d["fur"]        = tr["FurLength"].fillna(0).astype(int)
    d["gender"]     = tr["Gender"].fillna(0).astype(int)
    d["health"]     = tr["Health"].fillna(1).astype(int)
    d["quantity"]   = tr["Quantity"].clip(1, 20).fillna(1).astype(int)
    d["vaccinated"] = tr["Vaccinated"].fillna(1).astype(int)     # categorico 1/2/3
    d["dewormed"]   = tr["Dewormed"].fillna(1).astype(int)
    d["sterilized"] = tr["Sterilized"].fillna(1).astype(int)
    d["fee"]        = np.log1p(tr["Fee"].fillna(0))
    d["state"]      = tr["State"].fillna(0).astype(int)
    d["video_amt"]  = tr["VideoAmt"].fillna(0).astype(int)
    d["photo_amt"]  = tr["PhotoAmt"].clip(0, 20).fillna(0).astype(int)
    desc = tr["Description"].fillna("").astype(str)
    d["desc_len"]   = desc.str.len().clip(0, 2000)
    d["desc_words"] = desc.str.split().str.len().fillna(0).clip(0, 400)
    d["desc_exc"]   = desc.str.count("!").clip(0, 20)
    d["breed_f"]    = tr["Breed1"].astype(str)
    d["color_f"]    = tr["Color1"].astype(str)
    d["y_fast"]     = (tr["AdoptionSpeed"] <= 2).astype(int)      # campagna "facile"
    return d

CAT_COLS   = ["type", "gender", "health", "vaccinated", "dewormed", "sterilized", "maturity", "fur", "state"]
NUM_COLS   = ["age_months", "quantity", "fee", "video_amt", "photo_amt",
              "desc_len", "desc_words", "desc_exc"]
FREQ_COLS  = ["breed_f", "color_f"]

# ------------------------------------------------------------------ modelli funding
def run_funding(d):
    X_num, X_cat, X_freq = d[NUM_COLS], d[CAT_COLS].astype("category"), d[FREQ_COLS]
    y = d["y_fast"].values

    pre_num = ColumnTransformer([("num", StandardScaler(), NUM_COLS)], remainder="drop")
    pre_cat = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS)], remainder="drop")
    # logreg baseline su sole feature numeriche standardizzate (baseline onesto e debole-di-proprio)
    base_lr = Pipeline([("pre", pre_num), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    p_lr = cross_val_predict(base_lr, d[NUM_COLS], y, cv=cv, method="predict_proba")[:, 1]

    # modello finale: pipeline completa (num+cat onehot + freq encoding fit-in-fold)
    from sklearn.pipeline import FeatureUnion
    feats = FeatureUnion([
        ("num", pre_num),
        ("cat", pre_cat),
        ("freq", ColumnTransformer([("f", FreqEncoder(), FREQ_COLS)], remainder="drop")),
    ])
    mdl = Pipeline([("feats", feats),
                    ("clf", HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06,
                                                           max_iter=400, random_state=SEED))])
    p_gbm = cross_val_predict(mdl, d.drop(columns=["y_fast"]), y, cv=cv, method="predict_proba")[:, 1]

    def met(p):
        return dict(auc=round(float(roc_auc_score(y, p)), 4),
                    brier=round(float(brier_score_loss(y, p)), 4))
    res = dict(n=int(len(d)), base_rate_fast=round(float(y.mean()), 3),
               baseline_majority_auc=0.5, baseline_logreg=met(p_lr), model_gbm_cv=met(p_gbm))

    # error analysis out-of-fold per gruppo
    ea = {}
    for col in ["type", "health"]:
        g = d[col]
        ea[col] = {str(k): round(float(roc_auc_score(y[g == k], p_gbm[g == k])), 3)
                   for k in sorted(g.unique()) if len(np.unique(y[g == k])) == 2}
    res["error_analysis_auc_by_group"] = ea

    mdl.fit(d.drop(columns=["y_fast"]), y)
    # permutation importance (sul fit, con n_subsamples ridotto per velocita')
    pi = permutation_importance(mdl, d.drop(columns=["y_fast"]).sample(3000, random_state=SEED),
                                y[d.sample(3000, random_state=SEED).index],
                                n_repeats=5, random_state=SEED, scoring="roc_auc")
    imp = sorted(zip(d.columns[:0].tolist() or [], []))  # placeholder
    names = [c for c in d.drop(columns=["y_fast"]).columns]
    top = sorted(zip(names, pi.importances_mean), key=lambda t: -t[1])[:10]
    res["top_features_perm_importance"] = [[n, round(float(v), 4)] for n, v in top]
    return mdl, p_gbm, res

# ------------------------------------------------------------------ modelli foto
FLAG_COLS = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
             "Group", "Collage", "Human", "Occlusion", "Info", "Blur"]

def run_photo(paw):
    X = paw[FLAG_COLS].astype(int)
    y = paw["Pawpularity"].astype(float).values
    kf = KFold(5, shuffle=True, random_state=SEED)
    mdl = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.06, max_iter=300, random_state=SEED)
    p = cross_val_predict(mdl, X, y, cv=kf)
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    res = dict(n=int(len(paw)), baseline_mean_rmse=round(float(y.std()), 4),
               model_cv_rmse=round(rmse, 4),
               skill_vs_mean_pct=round(100 * (1 - rmse / y.std()), 2),
               r2_cv=round(float(r2_score(y, p)), 4))
    mdl.fit(X, y)
    return mdl, res

def main():
    tr, paw = load()
    d = build_funding_df(tr)
    fund_m, _, fund_res = run_funding(d)
    photo_m, photo_res = run_photo(paw)
    joblib.dump({"model": fund_m, "cols_num": NUM_COLS, "cols_cat": CAT_COLS, "cols_freq": FREQ_COLS},
                os.path.join(OUT, "funding_model.joblib"))
    joblib.dump({"model": photo_m, "cols": FLAG_COLS}, os.path.join(OUT, "photo_model.joblib"))
    metrics = dict(mode="real", funding=fund_res, photo=photo_res)
    json.dump(metrics, open(os.path.join(OUT, "metrics_real.json"), "w"), indent=2)
    with open(os.path.join(OUT, "report_real.txt"), "w", encoding="utf-8") as f:
        f.write("PAWFUND — report REALE\n" + json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
