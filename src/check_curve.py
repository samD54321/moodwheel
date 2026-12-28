"""Second-by-second mood vs people's second-by-second ratings, inside songs the model never trained on. The first 15 s are skipped (not rated).
'flat' would be 0. Smoothing is a centred moving average."""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from check_weighting import Y, y, E, L
R = Path("data/raw/deam/DEAM_Annotations"); ids = Y.index.values; H = {}
for t, n in enumerate(("valence","arousal")):
    for f in R.rglob(f"dynamic*/{n}.csv"):
        if "per each" in str(f): continue
        d = pd.read_csv(f, index_col=0); s = np.array([int(c.split("_")[1][:-2])/1000 for c in d.columns])
        for i, r in zip(d.index, d.values): H[i, t] = (s, r)
def smooth(x, k): c = np.r_[0, np.cumsum(np.nan_to_num(x))]; a = np.maximum(0, np.arange(len(x))-k//2); b = np.minimum(len(x), np.arange(len(x))+k//2+1); return (c[b]-c[a])/(b-a)
fold = np.zeros(len(y), int); M = {}
for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(y)):
    fold[te] = k
    for t in range(2): s = StandardScaler().fit(E[tr, L[t]]); M[k, t] = (s.mean_, s.scale_, Ridge(1000).fit(s.transform(E[tr, L[t]]), y[tr, t]))
rng = np.random.default_rng(0)
for part in ("full","clips"):
    p = Path(f"data/features/seconds_{part}.npz")
    if not p.exists(): continue
    Z = np.load(p); print(part, len(Z.files), "songs")
    for t, n in enumerate(("valence","arousal")):
        for k in (1, 5, 11, 21, 45):
            rs = []; sd = []
            for i in map(int, Z.files):
                if (i, t) not in H: continue
                mu, sc, m = M[fold[np.flatnonzero(ids == i)[0]], t]; q = smooth(m.predict((Z[str(i)][:, t].astype(np.float64)-mu)/sc), k)
                s, r = H[i, t]; h = np.array([r[(s >= j) & (s < j+1)].mean() if ((s >= j) & (s < j+1)).any() else np.nan for j in range(len(q))]); ok = np.isfinite(h) & (np.arange(len(q)) >= 15)
                if ok.sum() < 20 or h[ok].std() < 1e-6: continue
                rs.append(np.corrcoef(q[ok], h[ok])[0,1]); sd.append((q[ok].std(), h[ok].std()*4))
            rs = np.array(rs); b = [np.median(rs[rng.integers(0, len(rs), len(rs))]) for _ in range(1000)]
            print(f"  {n} smooth {k:2d}s: {len(rs)} songs, median correlation {np.median(rs):.2f} ({np.percentile(b,2.5):.2f} to {np.percentile(b,97.5):.2f}), positive {(rs>0).mean():.0%}, movement model {np.mean(sd,0)[0]:.2f} people {np.mean(sd,0)[1]:.2f}")
