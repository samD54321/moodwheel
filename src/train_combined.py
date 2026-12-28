"""App model: MERT-v2 + ridge trained on all of DEAM and PMEmo (shared 1-9 scale) -> models/mert2fs_both_ridge.npz.
Also refreshes the scores in app/library.json, each from a model that did not train on that song. PMEmo's data licence is unclear: ask before releasing this one."""
import json
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score
from check_weighting import Y, y, E, L
R = next(Path("data/raw/pmemo").rglob("static_annotations.csv")); A = pd.read_csv(R).set_index("musicId")[["Valence(mean)","Arousal(mean)"]]
z = np.load("data/features/pmemo_mert2fs.npz"); EP = z["emb"][pd.Series(range(len(z["ids"])), index=z["ids"]).loc[A.index].values]; P = 1+8*A.values
def fit(tr, t, pt=slice(None)):
    X, q = np.r_[E[tr, L[t]], EP[pt, L[t]]], np.r_[y[tr, t], P[pt, t]]; s = StandardScaler().fit(X); return s, Ridge(1000).fit(s.transform(X), q)
O = np.zeros_like(y)
for tr, te in KFold(5, shuffle=True, random_state=0).split(y):
    for t in range(2): s, r = fit(tr, t); O[te, t] = r.predict(s.transform(E[te, L[t]]))
print("DEAM held-out R2", r2_score(y, O, multioutput="raw_values").round(3)); d = {"layer": np.array(L)}
for t, n in enumerate(("valence","arousal")):
    s, r = fit(np.arange(len(y)), t); d |= {f"{n}_mean": s.mean_, f"{n}_scale": s.scale_, f"{n}_coef": r.coef_.ravel(), f"{n}_intercept": np.ravel(r.intercept_)}
    assert np.allclose((EP[:, L[t]]-d[f"{n}_mean"])/d[f"{n}_scale"] @ d[f"{n}_coef"]+d[f"{n}_intercept"], r.predict(s.transform(EP[:, L[t]])), atol=1e-3)
np.savez("models/mert2fs_both_ridge.npz", **d)
q = dict(zip(Y.index.astype(str), O)); S = json.load(open("app/library.json"))
S = [s for s in S if not s["id"].startswith("p")]
for s in S: s["v"], s["a"] = (round(float(x), 2) for x in q[s["id"]])
# PMEmo songs, artists kept together across folds; the 27 songs without ratings use the final model, which never saw them
M = pd.read_csv("data/raw/pmemo/PMEmo2019/metadata.csv").set_index("musicId"); G = pd.factorize(M.artist.loc[A.index].astype(str).str.lower().str.strip())[0]; OP = np.zeros_like(P)
for tr, te in GroupKFold(5, shuffle=True, random_state=0).split(P, groups=G):
    for t in range(2): s, r = fit(np.arange(len(y)), t, tr); OP[te, t] = r.predict(s.transform(EP[te, L[t]]))
print("PMEmo held-out R2", r2_score(P, OP, multioutput="raw_values").round(3)); own = dict(zip(A.index, zip(OP, P)))
for k, i in enumerate(z["ids"]):
    m = M.loc[i]; p, h = own.get(i, (None, None))
    if p is None: p = [float((z["emb"][k, L[t]]-d[f"{n}_mean"])/d[f"{n}_scale"] @ d[f"{n}_coef"]+d[f"{n}_intercept"][0]) for t, n in enumerate(("valence","arousal"))]
    S.append(dict(id=f"p{i}", title=str(m.title), artist=str(m.artist), genre="Pop", sec=round(float(m.duration)), v=round(float(p[0]), 2), a=round(float(p[1]), 2), **({} if h is None else dict(hv=round(float(h[0]), 2), ha=round(float(h[1]), 2)))))
json.dump(S, open("app/library.json", "w"), ensure_ascii=False); print(len(S), "songs refreshed")
