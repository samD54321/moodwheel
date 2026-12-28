"""Do lyrics add anything to the sound? 5 folds with artists kept together; the lyric model learns what the sound model gets wrong, using inner folds only."""
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import r2_score
from check_weighting import y as D, E as ED, L
A = pd.read_csv("data/raw/pmemo/PMEmo2019/annotations/static_annotations.csv").set_index("musicId")[["Valence(mean)","Arousal(mean)"]]; md = pd.read_csv("data/raw/pmemo/PMEmo2019/metadata.csv").set_index("musicId")
z, x = np.load("data/features/pmemo_mert2fs.npz"), np.load("data/features/pmemo_lyrics.npz"); ids = np.array([i for i in A.index if i in set(x["ids"])]); at = lambda a, i: pd.Series(range(len(a)), index=a).loc[i].values
P = 1+8*A.loc[ids].values; EP = z["emb"][at(z["ids"], ids)]; TX = {k: x[k][at(x["ids"], ids)] for k in ("full","chorus")}; G = pd.factorize(md.artist.loc[ids].astype(str).str.lower().str.strip())[0]
def audio(tr, te, t): return make_pipeline(StandardScaler(), Ridge(1000)).fit(np.r_[ED[:, L[t]], EP[tr, L[t]]], np.r_[D[:, t], P[tr, t]]).predict(EP[te, L[t]])
ly = lambda: make_pipeline(StandardScaler(), RidgeCV(np.logspace(2, 6, 13)))
def run(seed):
    n = len(ids); O = {k: np.zeros_like(P) for k in ("sound", "lyrics only, full", "lyrics only, chorus", "sound + full lyrics", "sound + chorus lyrics", "sound + shuffled lyrics")}; sh = np.random.default_rng(seed).permutation(n); Z = {"sound + full lyrics": TX["full"], "sound + chorus lyrics": TX["chorus"], "sound + shuffled lyrics": TX["full"][sh]}
    for tr, te in GroupKFold(5, shuffle=True, random_state=seed).split(P, groups=G):
        for t in range(2):
            a = audio(tr, te, t); inner = np.zeros(len(tr)); O["sound"][te, t] = a
            for u, v in GroupKFold(5, shuffle=True, random_state=1).split(tr, groups=G[tr]): inner[v] = audio(tr[u], tr[v], t)
            for k in ("full","chorus"): O[f"lyrics only, {k}"][te, t] = ly().fit(TX[k][tr], P[tr, t]).predict(TX[k][te])
            for k, X in Z.items(): O[k][te, t] = a+ly().fit(X[tr], P[tr, t]-inner).predict(X[te])
    return O
R = [run(s) for s in range(3)]; rng = np.random.default_rng(0); print(len(ids), "songs"); ev = (P[:,1]>=6)&(P[:,0]<=5); print("energetic with valence<=5:", ev.sum())
for k in R[0]:
    r = np.array([r2_score(P, o[k], multioutput="raw_values") for o in R]); g = np.mean([(o["sound"]-P)**2-(o[k]-P)**2 for o in R], 0)/P.var(0); b = np.array([g[rng.integers(0, len(g), len(g))].mean(0) for _ in range(3000)]); ci = np.percentile(b, [2.5,97.5], axis=0).round(3)
    print(f"{k:24s} R2 V {r[:,0].mean():.3f} A {r[:,1].mean():.3f} | gain V {g[:,0].mean():+.3f} {ci[:,0]} A {g[:,1].mean():+.3f} {ci[:,1]} | energetic-negative V error {np.mean([(o[k]-P)[ev,0].mean() for o in R]):+.2f}", flush=True)
