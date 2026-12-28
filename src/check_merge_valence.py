"""MERGE for valence only (it hurts arousal). Weighting vs a separate MERGE model stacked on top, with and without PMEmo in training. Every DEAM and PMEmo score is held out."""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold, GroupKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import r2_score
from check_weighting import y, E, sec, neg, pos, truth
v = y[:, 0]; X = E[:, 23]; z = np.load("data/features/merge_mert2fs.npz"); R = Path("data/raw/merge/MERGE_Audio_Complete"); V = pd.read_csv(R/"merge_audio_complete_av_values.csv").set_index("Song"); XM = z["emb"][:, 23]; vm = 1+8*V.Valence.loc[z["ids"]].values
A = pd.read_csv(next(Path("data/raw/pmemo").rglob("static_annotations.csv"))).set_index("musicId"); zp = np.load("data/features/pmemo_mert2fs.npz"); XP = zp["emb"][pd.Series(range(len(zp["ids"])), index=zp["ids"]).loc[A.index].values][:, 23]; vp = 1+8*A["Valence(mean)"].values
Mp = pd.read_csv("data/raw/pmemo/PMEmo2019/metadata.csv").set_index("musicId").loc[A.index]; Md = pd.read_csv(R/"merge_audio_complete_metadata.csv").set_index("Song").loc[z["ids"]]; nz = lambda s: s.astype(str).str.lower().str.replace(r"[^a-z0-9]", "", regex=True).values
gp = pd.factorize(nz(Mp.artist))[0]; same = np.isin(nz(Md.Artist), nz(Mp.artist)); print("MERGE songs by PMEmo artists, never used when testing PMEmo:", same.sum())
def model(Xs, ys, ws): X_, y_ = np.concatenate(Xs), np.concatenate(ys); w = np.concatenate([np.full(len(q), k) for q, k in zip(ys, ws)]); s = StandardScaler().fit(X_); r = Ridge(1000).fit(s.transform(X_), y_, sample_weight=w); return lambda Q: r.predict(s.transform(Q))
def predict(tr, ptr, keep, kind, w, Q):
    Xs, ys, ws = [X[tr]], [v[tr]], [1]
    if ptr is not None: Xs.append(XP[ptr]); ys.append(vp[ptr]); ws.append(1)
    if kind == "weight" and w: Xs.append(XM[keep]); ys.append(vm[keep]); ws.append(w)
    f = model(Xs, ys, ws)
    if kind != "stack": return f(Q)
    g = model([XM[keep]], [vm[keep]], [1]); Xa, ya = np.concatenate(Xs), np.concatenate(ys); inner = cross_val_predict(make_pipeline(StandardScaler(), Ridge(1000)), Xa, ya, cv=KFold(5, shuffle=True, random_state=1)); lr = LinearRegression().fit(np.c_[inner, g(Xa)], ya); return lr.predict(np.c_[f(Q), g(Q)])
O_a = np.zeros(len(y))
for tr, te in KFold(5, shuffle=True, random_state=0).split(y): s = StandardScaler().fit(E[tr, 6]); O_a[te] = Ridge(1000).fit(s.transform(E[tr, 6]), y[tr, 1]).predict(s.transform(E[te, 6]))
rng = np.random.default_rng(0); B = rng.integers(0, len(v), (2000, len(v))); Bn = rng.integers(0, neg.sum(), (2000, neg.sum())); every = np.ones(len(vm), bool)
for pm in (False, True):
    base = None
    for kind, w in (("weight",0),("weight",.03),("weight",.1),("weight",.2),("weight",.3),("stack",0)):
        o = np.zeros(len(v)); p = np.zeros(len(vp))
        for tr, te in KFold(5, shuffle=True, random_state=0).split(y): o[te] = predict(tr, np.arange(len(vp)) if pm else None, every, kind, w, X[te])
        for ptr, pte in GroupKFold(5, shuffle=True, random_state=0).split(vp, groups=gp): p[pte] = predict(np.arange(len(v)), ptr if pm else None, ~same, kind, w, XP[pte])
        base = o if base is None else base; d = ((base-v)**2-(o-v)**2)[B].mean(1); e = (np.abs(base-v)-np.abs(o-v))[neg][Bn].mean(1); m = sec(np.c_[o, O_a])
        print(f"{'DEAM+PMEmo' if pm else 'DEAM      '} {kind} {w:4}: DEAM {r2_score(v,o):.3f} (gain CI {np.percentile(d,[2.5,97.5]).round(3)}) PMEmo {r2_score(vp,p):.3f} corr {np.corrcoef(vp,p)[0,1]:.3f} | angry {(o-v)[neg].mean():+.2f} happy side {(o[neg]>5).mean():.0%} error {np.abs(o-v)[neg].mean():.2f} drop CI {np.percentile(e,[2.5,97.5]).round(2)} | upbeat {(o-v)[pos].mean():+.2f}, called unhappy {(o[pos]<5).mean():.0%} | Tense {(m[truth==2]==2).mean():.0%} mood hit {(m==truth).mean():.1%}", flush=True)
