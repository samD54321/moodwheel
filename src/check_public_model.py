"""Scores for the published model (DEAM + MERGE's energetic songs, faded in by predicted arousal). DEAM held out in 5 folds; PMEmo never trained on, and MERGE songs by its artists removed."""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from check_weighting import Y, y, E
z = np.load("data/features/merge_mert2fs.npz"); R = Path("data/raw/merge/MERGE_Audio_Complete"); V = pd.read_csv(R/"merge_audio_complete_av_values.csv").set_index("Song").loc[z["ids"]]; k = V.Arousal.values >= .5; XM, vm = z["emb"][k, 23], 1+8*V.Valence.values[k]
A = pd.read_csv(next(Path("data/raw/pmemo").rglob("static_annotations.csv"))).set_index("musicId"); zp = np.load("data/features/pmemo_mert2fs.npz"); EP = zp["emb"][pd.Series(range(len(zp["ids"])), index=zp["ids"]).loc[A.index].values]; P = 1+8*A[["Valence(mean)","Arousal(mean)"]].values
nz = lambda s: s.astype(str).str.lower().str.replace(r"[^a-z0-9]", "", regex=True).values; other = ~np.isin(nz(pd.read_csv(R/"merge_audio_complete_metadata.csv").set_index("Song").loc[z["ids"]].Artist), nz(pd.read_csv("data/raw/pmemo/PMEmo2019/metadata.csv").artist))[k]
def fit(X, t, w=None): s = StandardScaler().fit(X); r = Ridge(1000).fit(s.transform(X), t, sample_weight=w); return lambda Q: r.predict(s.transform(Q))
def score(tr, Q, m): b = fit(E[tr, 23], y[tr, 0])(Q[:, 23]); a = fit(E[tr, 6], y[tr, 1])(Q[:, 6]); l = fit(np.r_[E[tr, 23], XM[m]], np.r_[y[tr, 0], vm[m]], np.r_[np.ones(len(tr)), np.full(m.sum(), .3)])(Q[:, 23]); return b, b+np.clip((a-4.5)/1.5, 0, 1)*(l-b), a
O = np.zeros((len(y), 3))
for tr, te in KFold(5, shuffle=True, random_state=0).split(y): O[te] = np.stack(score(tr, E[te], np.ones(len(vm), bool)), 1)
for n, o, h in (("DEAM", O, y), ("PMEmo", np.stack(score(np.arange(len(y)), EP, other), 1), P)):
    m = (h[:,1] >= 6)&(h[:,0] <= 4.5); print(f"{n}: valence R2 {r2_score(h[:,0],o[:,0]):.3f} -> {r2_score(h[:,0],o[:,1]):.3f}, correlation {np.corrcoef(h[:,0],o[:,0])[0,1]:.3f} -> {np.corrcoef(h[:,0],o[:,1])[0,1]:.3f}, arousal R2 {r2_score(h[:,1],o[:,2]):.3f} | {m.sum()} angry: error {np.abs(o[m,0]-h[m,0]).mean():.2f} -> {np.abs(o[m,1]-h[m,0]).mean():.2f}, heard as happy {(o[m,0]>5).mean():.0%} -> {(o[m,1]>5).mean():.0%}")
f = Path("data/features/ctx_360.npz")   # DEAM's 58 full songs, heard whole
if f.exists():
    q = np.load(f); row = {str(i): n for n, i in enumerate(q["ids"])}; full = Y.index.values > 2000; W = np.zeros((len(y), 3)); X6 = E.copy(); X6[full] = np.stack([q["emb"][row[str(i)]] for i in Y.index[full]])
    for tr, te in KFold(5, shuffle=True, random_state=0).split(y): W[te] = np.stack(score(tr, X6[te], np.ones(len(vm), bool)), 1)
    print(f"full songs: valence R2 {r2_score(y[full,0],W[full,0]):.3f} -> {r2_score(y[full,0],W[full,1]):.3f}, arousal {r2_score(y[full,1],W[full,2]):.3f}")
