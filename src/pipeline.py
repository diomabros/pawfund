"""PawFund ML pipeline — PetFinder.my AI Fur Good hackathon.

Esegue in due modalita':
  --mode synthetic : dati simulati per sviluppo locale (NESSUNA pretesa di performance reale)
  --mode real      : dataset ufficiali PetFinder (percorso via --data-dir; su Kaggle sono montati)

Output in ./artifacts: metrics.json, funding_model.joblib, photo_model.joblib, report.txt
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, brier_score_loss, classification_report
from sklearn.inspection import permutation_importance
import joblib

RNG = np.random.default_rng(42)

# ---------------------------------------------------------------- synthetic
def make_synthetic(n=6000):
    """Dati SIMULATIl per collaudare la pipeline. Non usare per claim reali."""
    species = RNG.choice(["dog", "cat"], n, p=[0.55, 0.45])
    age = RNG.integers(0, 15, n)                      # anni
    color_ok = RNG.random(n) < 0.6                    # colore "popolare"
    health = RNG.integers(0, 3, n)                    # 0=healthy 1=minor 2=major
    vaccinated = RNG.random(n) < (0.8 - 0.15 * (health == 2))
    dewormed = RNG.random(n) < 0.75
    sterilized = RNG.random(n) < 0.65
    fee = RNG.gamma(2, 8, n) + 5 * sterilized
    size = RNG.integers(1, 4, n)
    # logistic "vera" latente -> adozione rapida (proxy attrattiva donatori)
    z = (-0.9 - 0.12 * age + 0.7 * color_ok + 0.5 * (health == 0)
         + 0.6 * vaccinated + 0.3 * dewormed + 0.8 * sterilized
         + 0.4 * (size == 2) - 0.01 * fee + RNG.normal(0, 0.7, n))
    fast = (z > np.median(z)).astype(int)             # "campagna facile" vs "difficile"
    df = pd.DataFrame(dict(species=species, age_years=age, color_ok=color_ok.astype(int),
                           health=health, vaccinated=vaccinated.astype(int),
                           dewormed=dewormed.astype(int), sterilized=sterilized.astype(int),
                           fee=fee.round(2), size=size, fast_campaign=fast))
    # foto: 12 flag binari + score popolarita' latente
    nf = n * 2
    flags = {f"flag_{i}": (RNG.random(nf) < np.linspace(0.7, 0.3, i % 6 + 1)[0]).astype(int) for i in range(12)}
    fmat = pd.DataFrame(flags)
    latent = sum(fmat[f"flag_{i}"] * RNG.normal(0.5, 0.1) for i in range(12)) + RNG.normal(0, 0.8, nf)
    fmat["pawpularity"] = np.clip(latent / latent.std(), -3, 4).round(3)
    return df, fmat

# ---------------------------------------------------------------- real data
def load_real(data_dir):
    ad = pd.read_csv(os.path.join(data_dir, "train.csv"))            # Adoption Prediction
    ph = pd.read_csv(os.path.join(data_dir, "photos.csv"))           # Pawpularity Score
    df = pd.DataFrame({
        "species": np.where(ad.get("Species", ad.get("Type", pd.Series(["dog"]*len(ad)))) == 1, "cat", "dog")
                   if "Species" in ad or "Type" in ad else "dog",
        "age_years": pd.to_numeric(ad.get("Age", ad.get("Age_Days")), errors="coerce").fillna(3),
        "vaccinated": pd.to_numeric(ad.get("Vaccinated"), errors="coerce").fillna(0).astype(int),
        "dewormed":   pd.to_numeric(ad.get("Dewormed"),  errors="coerce").fillna(0).astype(int),
        "sterilized": pd.to_numeric(ad.get("Sterilized"),errors="coerce").fillna(0).astype(int),
        "health":     pd.to_numeric(ad.get("Health"),    errors="coerce").fillna(1).clip(0, 2),
        "fee":        pd.to_numeric(ad.get("AdoptionFee"), errors="coerce").fillna(0),
        "fast_campaign": (pd.to_numeric(ad.get("AdoptionSpeed"), errors="coerce") <= 2).astype(int),
    })
    flag_cols = [c for c in ph.columns if c.lower().startswith(("focus", "eyes", "face", "near",
                 "action", "accessory", "group", "blur")) or c in ("Info",)]
    fmat = pd.DataFrame({f"flag_{i}": ph[c].fillna(0).astype(int) for i, c in enumerate(ph.columns[:12])}) \
               if len(ph.columns) >= 12 else ph.select_dtypes("number").head(12).reset_index(drop=True)
    fmat["pawpularity"] = pd.to_numeric(ph.get("Pawpularity", ph.iloc[:, -1]), errors="coerce").fillna(0)
    df["species"] = df["species"].astype(str)
    return df, fmat

# ---------------------------------------------------------------- training
def train_funding(df):
    d = df.copy()
    if "species" in d.columns:
        d["species_cat"] = d["species"].astype("category").cat.codes
    elif "species_cat" not in d.columns:
        d["species_cat"] = 0
    feats = ["species_cat", "age_years", "color_ok", "health", "vaccinated",
             "dewormed", "sterilized", "fee", "size"]
    for c in ("color_ok", "size"):
        if c not in d.columns:
            d[c] = 1
    X = d[feats].copy()
    y = df["fast_campaign"].astype(int)
    base_rate = y.mean()
    # baseline 1:.majority;baseline 2.logistic-equiv -> usiamo prior come_proba costante
    mdl = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08,
                                         max_iter=300, random_state=42)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    proba = cross_val_predict(mdl, X, y, cv=cv, method="predict_proba")[:, 1]
    auc = roc_auc_score(y, proba)
    brier = brier_score_loss(y, proba)
    auc_prior = roc_auc_score(y, np.full(len(y), base_rate))  # baseline degenere = 0.5 per AUC
    mdl.fit(X, y)
    # error analysis per gruppo (sul target di test sarebbe meglio holdout; qui CV out-of-fold)
    ea = {}
    for col in ["species", "health"] if "species" in df else ["health"]:
        g = df[col]
        ea[col] = {str(k): round(float(roc_auc_score(y[g == k], proba[g == k])) , 3)
                   for k in sorted(g.unique()) if y[g == k].nunique() == 2}
    return mdl, dict(auc_cv=round(float(auc), 4), brier_cv=round(float(brier), 4),
                     baseline_auc_note="prior-only AUC = 0.5 per definizione",
                     base_rate=round(float(base_rate), 3), error_analysis_by_group=ea,
                     n=len(df)), feats

def train_photo(fmat):
    feat_cols = [c for c in fmat.columns if c != "pawpularity"]
    X, y = fmat[feat_cols], fmat["pawpularity"]
    mdl = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.08, max_iter=300, random_state=42)
    from sklearn.model_selection import KFold, cross_val_predict
    proba = cross_val_predict(mdl, X, y, cv=KFold(5, shuffle=True, random_state=42))
    rmse = float(np.sqrt(np.mean((y - proba) ** 2)))
    sd = float(y.std())
    mdl.fit(X, y)
    return mdl, dict(cv_rmse=round(rmse, 4), target_sd=round(sd, 4),
                     skill_vs_mean=round(1 - rmse / sd, 4))

def cost_estimate(n_users_1000):
    # modello classico CPU: ~2 ms/inferenza; nessuna API LLM a pagamento; hosting free-tier
    return dict(hosting_eur_month="0-5 (static/free tier)",
                inference_eur_month=round(0.5 * n_users_1000, 2),
                llm_api_eur_month=0.0,
                note="inferenza locale CPU (~2ms/request), caching risultati; nessun API a pagamento")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "artifacts"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.mode == "synthetic":
        print("[!] MODALITA' SINTETICA — metriche NON riportabili nel writeup")
        df, fmat = make_synthetic()
    else:
        df, fmat = load_real(args.data_dir)

    fund_m, fund_met, _feats = train_funding(df)
    photo_m, photo_met = train_photo(fmat)
    joblib.dump(fund_m, os.path.join(args.out, "funding_model.joblib"))
    joblib.dump(photo_m, os.path.join(args.out, "photo_model.joblib"))

    metrics = dict(mode=args.mode, funding=fund_met, photo=photo_met,
                   costs=cost_estimate(1))
    json.dump(metrics, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)

    with open(os.path.join(args.out, "report.txt"), "w", encoding="utf-8") as f:
        f.write("PAWFUND — report pipeline (%s)\n" % args.mode)
        f.write(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print("OK -> artifacts in", os.path.abspath(args.out))

if __name__ == "__main__":
    main()
