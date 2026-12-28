"""Does training on PMEmo help on music from elsewhere? Judged on MERGE (mood-tag scores; neither model here trained on it, songs by PMEmo artists removed) and on held-out DEAM, clips and full songs."""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from check_weighting import Y, y, E, L
A = pd.read_csv(next(Path("data/raw/pmemo").rglob("static_annotations.csv"))).set_index("musicId"); zp = np.load("data/features/pmemo_mert2fs.npz"); EP = zp["emb"][pd.Series(range(len(zp["ids"])), index=zp["ids"]).loc[A.index].values]; P = 1+8*A[["Valence(mean)","Arousal(mean)"]].values
z = np.load("data/features/merge_mert2fs.npz"); R = Path("data/raw/merge/MERGE_Audio_Complete"); V = pd.read_csv(R/"merge_audio_complete_av_values.csv").set_index("Song").loc[z["ids"]]; Md = pd.read_csv(R/"merge_audio_complete_metadata.csv").set_index("Song").loc[z["ids"]]
nz = lambda s: s.astype(str).str.lower().str.replace(r"[^a-z0-9]", "", regex=True).values; k = ~np.isin(nz(Md.Artist), nz(pd.read_csv("data/raw/pmemo/PMEmo2019/metadata.csv").artist)); EM = z["emb"][k]; q = V[["Valence","Arousal"]].values[k]; em = z["emb"]; loud = V.Arousal.values >= .5; vm = 1+8*V.Valence.values
def fit(X, t, w=None): s = StandardScaler().fit(X); r = Ridge(1000).fit(s.transform(X), t, sample_weight=w); return lambda Q: r.predict(s.transform(Q))
rng = np.random.default_rng(0); B = rng.integers(0, len(q), (2000, len(q))); c = lambda a, b: np.corrcoef(a, b)[0,1]
print("MERGE songs", len(q))
for t, n in enumerate(("valence","arousal")):
    a = fit(E[:, L[t]], y[:, t])(EM[:, L[t]]); b = fit(np.r_[E[:, L[t]], EP[:, L[t]]], np.r_[y[:, t], P[:, t]])(EM[:, L[t]]); d = [c(b[i], q[i, t])-c(a[i], q[i, t]) for i in B]; print(f"  {n}: correlation without PMEmo {c(a, q[:,t]):.3f}, with {c(b, q[:,t]):.3f}, gain 95% {np.percentile(d,[2.5,97.5]).round(3)}")
f = np.load("data/features/ctx_360.npz"); row = {str(i): j for j, i in enumerate(f["ids"])}; full = Y.index.values > 2000; X = E.copy(); X[full] = np.stack([f["emb"][row[str(i)]] for i in Y.index[full]]); O = {}
for nm, pm in (("DEAM+MERGE", 0), ("DEAM+MERGE+PMEmo", 1)):
    o = np.zeros_like(y)
    for tr, te in KFold(5, shuffle=True, random_state=0).split(y):
        J = lambda l, t: (np.r_[E[tr, l], EP[:, l]], np.r_[y[tr, t], P[:, t]]) if pm else (E[tr, l], y[tr, t])
        Xv, tv = J(23, 0); v0 = fit(Xv, tv)(X[te, 23]); ar = fit(*J(6, 1))(X[te, 6]); lv = fit(np.r_[Xv, em[loud, 23]], np.r_[tv, vm[loud]], np.r_[np.ones(len(tv)), np.full(loud.sum(), .3)])(X[te, 23]); o[te, 0] = v0+np.clip((ar-4.5)/1.5, 0, 1)*(lv-v0); o[te, 1] = ar
    O[nm] = o; m = (y[:,1] >= 6)&(y[:,0] <= 4.5); print(f"{nm:17s} DEAM R2 {r2_score(y,o,multioutput='raw_values').round(3)} | full songs {r2_score(y[full],o[full],multioutput='raw_values').round(3)} | angry error {np.abs(o-y)[m,0].mean():.2f}, heard as happy {(o[m,0]>5).mean():.0%}")
a, b = O.values(); g = ((a-y)**2-(b-y)**2); i = rng.integers(0, full.sum(), (3000, full.sum())); print("full songs, squared-error gain from PMEmo 95%: V", np.percentile(g[full][i].mean(1)[:,0],[2.5,97.5]).round(3), "A", np.percentile(g[full][i].mean(1)[:,1],[2.5,97.5]).round(3))
