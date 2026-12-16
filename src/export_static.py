"""Esporta il GBM funding + i layer di preprocessing in JSON per inferenza JS lato client."""
import sys, os, json
sys.path.insert(0, os.path.join(os.getcwd(), "ml"))
import joblib, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
b = joblib.load(os.path.join(HERE, "artifacts_real", "funding_model.joblib"))
pipe = b["model"]
union = pipe.named_steps["feats"]
gbm = pipe.named_steps["clf"]

def get_ct(t):  # ColumnTransformer -> estimator interno
    return t.transformers_[0][1]

num_ct, cat_ct, freq_ct = [get_ct(t) for _, t in union.transformer_list]
scaler = num_ct   # StandardScaler (già unwrapato da get_ct)
ohe = cat_ct      # OneHotEncoder
fe = freq_ct      # FreqEncoder

model = {
  "num_cols": list(scaler.feature_names_in_) if hasattr(scaler, "feature_names_in_") else b["cols_num"],
  "mean": [float(x) for x in scaler.mean_],
  "std":  [float(np.sqrt(v)) for v in scaler.var_],
  "cat_cols": list(b["cols_cat"]),
  "cat_values": [[float(c) for c in cats] for cats in ohe.categories_],
  "freq_cols": list(fe.maps_.keys()),
  "freq_maps": {k: {str(kk): float(v) for kk, v in m.items()} for k, m in fe.maps_.items()},
  "baseline": float(np.ravel(gbm._baseline_prediction)[0]),
  "trees": [],
}
for tps in gbm._predictors:
    tp = tps[0]
    nodes = tp.nodes
    flat = []
    for n in nodes:
        if n["is_leaf"]:
            flat.append([-1, 0.0, -1, -1, float(n["value"])])
        else:
            flat.append([int(n["feature_idx"]), float(n["num_threshold"]),
                         int(n["left"]), int(n["right"]), 0.0])
    model["trees"].append(flat)

out = os.path.join(HERE, "static", "model.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(model, open(out, "w"), separators=(",", ":"))
print("model.json:", round(os.path.getsize(out)/1e6, 2), "MB | alberi:", len(model["trees"]),
      "| num:", model["num_cols"], "| cat:", model["cat_cols"])

# validazione: ricostruisco la feature vector in stile JS e confronto col modello sklearn
import pandas as pd
from train_real import build_funding_df, load
tr, _ = load(); d = build_funding_df(tr).sample(300, random_state=1)
Xg = np.asarray(union.transform(d.drop(columns=["y_fast"])), dtype=np.float64)
p_sk = gbm.predict_proba(Xg)[:, 1]

def js_like_features(row):
    v = []
    for i, c in enumerate(model["num_cols"]):
        x = float(row[c]); v.append((x - model["mean"][i]) / (model["std"][i] or 1.0))
    for ci, c in enumerate(model["cat_cols"]):
        val = float(row[c])
        for cat in model["cat_values"][ci]:
            v.append(1.0 if val == cat else 0.0)
    for c in model["freq_cols"]:
        v.append(model["freq_maps"][c].get(str(row[c]), 0.0))
    return np.array(v)

def js_predict(X):
    raw = np.full(len(X), model["baseline"])
    for flat in model["trees"]:
        for i in range(len(X)):
            idx = 0
            while flat[idx][0] >= 0:
                f, thr, L, R, _ = flat[idx]
                idx = L if X[i, f] <= thr else R
            raw[i] += flat[idx][4]
    return 1.0 / (1.0 + np.exp(-raw))

p_js = js_predict(np.array([js_like_features(r) for _, r in d.iterrows()]))
print("max diff JS-like vs sklearn:", float(np.max(np.abs(p_js - p_sk))))
