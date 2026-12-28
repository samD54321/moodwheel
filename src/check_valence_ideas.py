"""Why is valence weaker than arousal? check_valence_ideas.py curve|harmony|shape|ceiling   (DEAM, 5 folds, same splits as everywhere)"""
import sys
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from check_weighting import Y, y, E, L, neg
KF = list(KFold(5, shuffle=True, random_state=0).split(y)); what = sys.argv[1]; rng = np.random.default_rng(0)
def oof(X, t, mk=lambda: Ridge(1000)):
    P = np.zeros(len(y))
    for tr, te in KF: s = StandardScaler().fit(X[tr]); P[te] = mk().fit(s.transform(X[tr]), y[tr, t]).predict(s.transform(X[te]))
    return P
def rep(n, p, t=0): print(f"{n:34s} R2 {r2_score(y[:,t], p):.3f}" + (f" | angry error {(p-y[:,0])[neg].mean():+.2f}, happy side {(p[neg]>5).mean():.0%}" if t == 0 else ""), flush=True)
if what == "curve":
    for t, n in enumerate(("valence","arousal")):
        for f in (.1, .2, .4, .7, 1):
            r = []
            for seed in range(3):
                P = np.zeros(len(y))
                for tr, te in KF: k = np.random.default_rng(seed).permutation(tr)[:int(f*len(tr))]; s = StandardScaler().fit(E[k, L[t]]); P[te] = Ridge(1000*f).fit(s.transform(E[k, L[t]]), y[k, t]).predict(s.transform(E[te, L[t]]))
                r.append(r2_score(y[:,t], P))
            print(f"{n} trained on {int(f*1441):4d} songs: R2 {np.mean(r):.3f}", flush=True)
if what == "harmony":
    D = pd.read_pickle("data/features/librosa.pkl"); D = D if isinstance(D, pd.DataFrame) else pd.DataFrame(D); D = D.loc[Y.index] if set(Y.index) <= set(D.index) else D; H = np.nan_to_num(D.select_dtypes("number").values.astype(float)); print("librosa features", H.shape, list(D.columns)[:6])
    b = oof(E[:, 23], 0); rep("MERT-v2", b); rep("librosa only", oof(H, 0)); k = np.sqrt(E.shape[2]/H.shape[1])
    for w in (.3, 1):   # weight the small block so ridge does not ignore it
        P = np.zeros(len(y))
        for tr, te in KF: a, h = StandardScaler().fit(E[tr, 23]), StandardScaler().fit(H[tr]); f = lambda i: np.c_[a.transform(E[i, 23]), h.transform(H[i])*k*w]; P[te] = Ridge(1000).fit(f(tr), y[tr, 0]).predict(f(te))
        rep(f"MERT-v2 + librosa x{w}", P)
if what == "shape":
    from sklearn.svm import SVR
    b = oof(E[:, 23], 0); rep("linear", b)
    for C in (1, 3): v = oof(E[:, 23], 0, lambda: SVR(C=C, epsilon=.2, gamma=1/1024/4)); rep(f"curved (SVR C={C})", v); rep("  averaged with linear", (b+v)/2)
if what == "ceiling":
    from pathlib import Path
    for f in sorted(Path("data/raw/deam/DEAM_Annotations").rglob("per each*/../*/song_level/static_annotations_songs_*.csv")) or sorted(p for p in Path("data/raw/deam/DEAM_Annotations").rglob("static_annotations_songs_*.csv")):
        d = pd.read_csv(f); d.columns = d.columns.str.strip(); print(f.name, d.shape, list(d.columns)[:12]); print(d.head(3).to_string())
