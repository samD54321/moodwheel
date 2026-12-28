"""Final model: frozen MERT-v2 layer averages -> scaled ridge, trained on all of DEAM (corrected labels). Layer picked by 5-fold CV on DEAM only.
train_final.py [feature_name] -> models/<name>_ridge.npz (plain arrays, no pickle). Predict: (x[layer]-mean)/scale @ coef + intercept"""
import sys
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
name = sys.argv[1] if len(sys.argv) > 1 else "mert2fs"; A = np.logspace(0, 6, 13)
Y = pd.read_csv("data/labels.csv", index_col="song_id")[["valence","arousal"]].sort_index(); y = Y.values
z = np.load(f"data/features/{name}.npz"); E = z["emb"][pd.Series(range(len(z["ids"])), index=z["ids"]).loc[Y.index].values]
def fit(X, y): s = StandardScaler().fit(X); return s, RidgeCV(A, alpha_per_target=True).fit(s.transform(X), y)
def cv(l):
    out = []
    for tr, te in KFold(5, shuffle=True, random_state=0).split(y):
        s, r = fit(E[tr, l], y[tr]); out.append(r2_score(y[te], r.predict(s.transform(E[te, l])), multioutput="raw_values"))
    return np.mean(out, 0)
S = np.array([cv(l) for l in range(E.shape[1])]); best = S.argmax(0); d = {"layer": best}
for t, n in enumerate(["valence", "arousal"]):
    s, r = fit(E[:, best[t]], y[:, [t]]); d |= {f"{n}_mean": s.mean_, f"{n}_scale": s.scale_, f"{n}_coef": r.coef_.ravel(), f"{n}_intercept": np.ravel(r.intercept_)}
    p = (E[:, best[t]]-d[f"{n}_mean"])/d[f"{n}_scale"] @ d[f"{n}_coef"] + d[f"{n}_intercept"]
    assert np.allclose(p, r.predict(s.transform(E[:, best[t]])).ravel(), atol=1e-3)
    print(n, "layer", best[t], "CV R2", S[best[t], t].round(3), "alpha", np.ravel(r.alpha_))
np.savez(f"models/{name}_ridge.npz", **d)
