"""Would a few corrections from one listener help? For each DEAM listener with 60+ songs: learn from N of their ratings, test on the rest of their songs.
The general model never trained on any song used here (5-fold predictions). Errors are against that one listener's own ratings."""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from check_weighting import Y, y, E, L
R = pd.read_csv(next(Path("data/raw/deam/DEAM_Annotations").rglob("static_annotations_songs_1_2000.csv"))); R.columns = ["w","s","v","a"]; lo = R.s <= 1000; R.loc[lo, ["v","a"]] = R.loc[lo, ["a","v"]].values; R = R[R.s.isin(Y.index)]
P = np.zeros_like(y); X = StandardScaler().fit_transform(E[:, 23])/32
for tr, te in KFold(5, shuffle=True, random_state=0).split(y):
    for t in range(2): s = StandardScaler().fit(E[tr, L[t]]); P[te, t] = Ridge(1000).fit(s.transform(E[tr, L[t]]), y[tr, t]).predict(s.transform(E[te, L[t]]))
G = [(w, Y.index.get_indexer(g.s), g[["v","a"]].values.astype(float)) for w, g in R.groupby("w") if len(g) >= 60]; print("listeners", len(G), "songs each, median", int(np.median([len(g[1]) for g in G]))); rng = np.random.default_rng(0)
for t, n in enumerate(("valence","arousal")):
    base = np.mean([np.abs(P[i, t]-r[:, t]).mean() for _, i, r in G]); crowd = np.mean([np.abs(y[i, t]-r[:, t]).mean() for _, i, r in G]); print(f"{n}: general model off by {base:.2f}; the crowd's own average off by {crowd:.2f} (includes this listener)")
    for N in (3, 5, 10, 20, 40):
        D = {k: [] for k in ("shift","shift+stretch","songs like it")}
        for _, i, r in G:
            q = {k: [] for k in D}
            for _ in range(20):
                o = rng.permutation(len(i)); a, b = o[:N], o[N:]; p, z = P[i, t], r[:, t]; e = z-p; f0 = np.abs(e[b]).mean(); off = e[a].sum()/(N+3); q["shift"].append(f0-np.abs(e[b]-off).mean())
                c = p[a]-5; A = np.c_[np.ones(N), c]; B = np.linalg.solve(A.T@A+np.diag([3, 10]), A.T@e[a]); q["shift+stretch"].append(f0-np.abs(e[b]-B[0]-B[1]*(p[b]-5)).mean())
                K = X[i[a]]@X[i[a]].T+1; q["songs like it"].append(f0-np.abs(e[b]-(X[i[b]]@X[i[a]].T+1)@np.linalg.solve(K+3*np.eye(N), e[a])).mean())
            for k in D: D[k].append(np.mean(q[k]))
        print(f"  after {N:2d} ratings, error drops by: "+", ".join(f"{k} {np.mean(v):+.3f} (helps {np.mean(np.array(v)>0):.0%} of listeners)" for k, v in D.items()))
