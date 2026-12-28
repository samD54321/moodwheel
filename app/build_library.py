"""Make app/library.json: every DEAM song with the model's prediction, always from a model that did not train on that song (5 folds).
build_library.py [songs_info.csv]   the csv (emoMusic's) adds titles for the older songs"""
import json, sys
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
Y = pd.read_csv("data/labels.csv", index_col="song_id")[["valence","arousal"]].sort_index(); y = Y.values
z = np.load("data/features/mert2fs.npz"); E = z["emb"][pd.Series(range(len(z["ids"])), index=z["ids"]).loc[Y.index].values]
L = np.load("models/mert2fs_ridge.npz")["layer"]; P = np.zeros_like(y)
for tr, te in KFold(5, shuffle=True, random_state=0).split(y):
    for t in range(2): P[te, t] = make_pipeline(StandardScaler(), Ridge(1000)).fit(E[tr, L[t]], y[tr, t]).predict(E[te, L[t]])
print("R2", r2_score(y, P, multioutput="raw_values").round(3))
T = pd.read_csv("data/tags.csv", index_col="song_id").fillna("")
info = {}
if len(sys.argv) > 1:
    I = pd.read_csv(sys.argv[1]); I.columns = I.columns.str.strip(); I = I.set_index("song_id")
    ac = next(c for c in I if c.lower() == "artist"); tc = next(c for c in I if "title" in c.lower()); gc = next((c for c in I if "genre" in c.lower()), None)
    info = {i: tuple(str(r[c]).strip() if c else "" for c in (tc, ac, gc)) for i, r in I.iterrows()}
S = []
for i, p, h in zip(Y.index, P, y):
    t = info.get(i) or tuple(T.loc[i, ["title","artist","genre"]]); t = [x if x != "nan" else "" for x in t]
    S.append(dict(id=str(i), title=t[0], artist=t[1], genre=t[2], sec=round(float(T.loc[i,"duration"])), v=round(float(p[0]),2), a=round(float(p[1]),2), hv=round(float(h[0]),2), ha=round(float(h[1]),2)))
json.dump(S, open("app/library.json", "w"), ensure_ascii=False); print(len(S), "songs, titled", sum(bool(s["title"]) for s in S))
for nm, Q in (("model", P), ("people", y)):
    d = Q-5; ang = np.degrees(np.arctan2(d[:,1], d[:,0])) % 360; r = np.hypot(*d.T)
    print(nm, dict(zip("happy excited tense uneasy sad weary calm content".split(), np.bincount((ang//45).astype(int), minlength=8).tolist())), "radius pct 5/50/95/100", np.percentile(r, [5,50,95,100]).round(2), "mean", Q.mean(0).round(2), "corr", np.corrcoef(Q.T)[0,1].round(2))
