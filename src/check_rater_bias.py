"""Do cleaner labels help? Fit rating = song + listener habit (offset, ridge-shrunk), from TRAINING songs' ratings only, then train on the song part. Judged on the raw averages of held-out songs."""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from check_weighting import Y, y, E, L, neg
f = next(Path("data/raw/deam/DEAM_Annotations").rglob("static_annotations_songs_1_2000.csv")); R = pd.read_csv(f); R.columns = ["w","s","valence","arousal"]
lo = R.s <= 1000; R.loc[lo, ["valence","arousal"]] = R.loc[lo, ["arousal","valence"]].values; R = R[R.s.isin(Y.index)]
c = R.groupby("s")[["valence","arousal"]].mean(); print("matches labels", np.abs(c-Y.loc[c.index]).mean().round(3).tolist(), "| raters", R.w.nunique(), "songs per rater median", R.groupby("w").size().median())
def clean(R, n, scale=False, lam=5):   # alternate: song effect, listener offset (and optional spread)
    v = R[n].values.astype(float); s, si = np.unique(R.s, return_inverse=True); w, wi = np.unique(R.w, return_inverse=True); b = np.zeros(len(w)); g = np.ones(len(w)); mu = v.mean(); kn = np.bincount(si); kw = np.bincount(wi)
    for _ in range(30):
        q = mu+np.bincount(si, (v-mu-b[wi])/g[wi])/kn; b = np.bincount(wi, v-mu-g[wi]*(q[si]-mu))/(kw+lam)
        if scale: d = q[si]-mu; g = np.clip((np.bincount(wi, d*(v-mu-b[wi]))+20)/(np.bincount(wi, d*d)+20), .5, 2)
    return pd.Series(q, s), b
for t, n in enumerate(("valence","arousal")):
    P = {k: np.zeros(len(y)) for k in ("raw","offset","offset+spread")}
    for tr, te in KFold(5, shuffle=True, random_state=0).split(y):
        Rt = R[R.s.isin(Y.index[tr])]; s = StandardScaler().fit(E[tr, L[t]]); X, Z = s.transform(E[tr, L[t]]), s.transform(E[te, L[t]])
        for k in P:
            q = y[tr, t].copy()
            if k != "raw": z = clean(Rt, n, "spread" in k)[0].reindex(Y.index[tr]).values; q = np.where(np.isfinite(z), z, q)
            P[k][te] = Ridge(1000).fit(X, q).predict(Z)
    rng = np.random.default_rng(0); B = rng.integers(0, len(y), (2000, len(y)))
    for k, p in P.items():
        g = ((P["raw"]-y[:,t])**2-(p-y[:,t])**2)[B].mean(1); full = clean(R, n)[0]; i = Y.index.get_indexer(full.index)
        print(f"{n} {k:14s} R2 on raw averages {r2_score(y[:,t], p):.4f}, on cleaned {r2_score(full.values, p[i]):.4f}, gain CI {np.percentile(g,[2.5,97.5]).round(4)}" + (f", angry {(p-y[:,0])[neg].mean():+.2f} happy side {(p[neg]>5).mean():.0%}" if t == 0 else ""))
