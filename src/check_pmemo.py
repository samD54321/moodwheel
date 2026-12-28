"""Outside test on PMEmo. Fixed before looking at results: the saved DEAM model as is; PMEmo's 0-1 ratings mapped to 1-9 by 1+8x.
Then: does training on both sets help either one? Artists are kept together in PMEmo folds."""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from check_weighting import y as D, E as ED, L, sec, neg, truth
R = next(Path("data/raw/pmemo").rglob("static_annotations.csv")).parent.parent
A = pd.read_csv(R/"annotations/static_annotations.csv"); A.columns = A.columns.str.strip(); print(list(A.columns), len(A)); A = A.set_index("musicId")
v, a = (next(c for c in A if k in c.lower()) for k in ("valence", "arousal")); raw = A[[v, a]]; print(raw.describe().loc[["min","mean","std","max"]].round(3).to_string())
z = np.load("data/features/pmemo_mert2fs.npz"); pos = pd.Series(range(len(z["ids"])), index=z["ids"]); ids = [i for i in raw.index if i in pos.index]; print("songs with audio and labels", len(ids))
P, EP = 1+8*raw.loc[ids].values, z["emb"][pos.loc[ids].values]; md = pd.read_csv(R/"metadata.csv"); md.columns = md.columns.str.strip(); md = md.set_index("musicId").loc[ids]; G = pd.factorize(md[next(c for c in md if "artist" in c.lower())].astype(str).str.lower().str.strip())[0]
r2 = lambda t, p: r2_score(t, p, multioutput="raw_values"); cor = lambda t, p: np.array([np.corrcoef(t[:,k], p[:,k])[0,1] for k in range(2)]); rng = np.random.default_rng(0)
def show(n, t, p):
    b = [cor(t[i], p[i]) for i in (rng.integers(0, len(t), len(t)) for _ in range(1000))]; lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
    print(f"{n:44s} R2 {r2(t,p).round(3)} corr V {cor(t,p)[0]:.3f} [{lo[0]:.2f}-{hi[0]:.2f}] A {cor(t,p)[1]:.3f} [{lo[1]:.2f}-{hi[1]:.2f}] corr^2 {(cor(t,p)**2).round(3)} mean error {(p-t).mean(0).round(2)}", flush=True)
r = np.load("models/mert2fs_ridge.npz"); saved = np.column_stack([(EP[:, r["layer"][t]]-r[f"{n}_mean"])/r[f"{n}_scale"] @ r[f"{n}_coef"] + r[f"{n}_intercept"] for t, n in enumerate(("valence","arousal"))])
show("saved DEAM model, untouched, on PMEmo", P, saved)
fit = lambda X, Y, w=None: make_pipeline(StandardScaler(), Ridge(1000)).fit(X, Y, ridge__sample_weight=w)
pf = list(GroupKFold(5, shuffle=True, random_state=0).split(P, groups=G)); df = list(KFold(5, shuffle=True, random_state=0).split(D))
own, both, dboth, donly = np.zeros_like(P), np.zeros_like(P), np.zeros_like(D), np.zeros_like(D)
# "both": each set's ratings are centred and scaled on its own training part, so different rating habits don't clash
for (ptr, pte), (dtr, dte) in zip(pf, df):
    mp, sp, m, s = P[ptr].mean(0), P[ptr].std(0), D[dtr].mean(0), D[dtr].std(0)
    for t in range(2):
        X = lambda e, i: e[i, L[t]]
        own[pte, t] = fit(X(EP, ptr), P[ptr, t]).predict(X(EP, pte)); donly[dte, t] = fit(X(ED, dtr), D[dtr, t]).predict(X(ED, dte))
        q = fit(np.r_[X(ED, dtr), X(EP, ptr)], np.r_[(D[dtr, t]-m[t])/s[t], (P[ptr, t]-mp[t])/sp[t]]); both[pte, t] = q.predict(X(EP, pte))*sp[t]+mp[t]; dboth[dte, t] = q.predict(X(ED, dte))*s[t]+m[t]
show("trained on PMEmo only, on PMEmo", P, own); show("trained on both, on PMEmo", P, both); show("trained on DEAM only, on DEAM", D, donly); show("trained on both, on DEAM", D, dboth)
for n, p in (("DEAM only", donly), ("both", dboth)): m = sec(p); print(f"{n}: DEAM angry songs V error {(p-D)[neg,0].mean():+.2f}, on happy side {(p[neg,0]>5).mean():.0%}, Tense found {(m[truth==2]==2).mean():.0%}")
N = "Happy Excited Tense Uneasy Sad Melancholy Calm Content Mixed".split(); print("PMEmo people:", dict(zip(N, np.bincount(sec(P), minlength=9).tolist()))); print("PMEmo model: ", dict(zip(N, np.bincount(sec(saved), minlength=9).tolist())))
