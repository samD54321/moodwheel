"""Design of "Feels wrong? Move it": how strongly should a few corrections move every other song? Same listeners as check_personal.py.
People don't correct random songs, they correct ones that look wrong, so both cases are simulated. Prior = how many corrections' worth of doubt."""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from check_weighting import Y, y, E, L
R = pd.read_csv(next(Path("data/raw/deam/DEAM_Annotations").rglob("static_annotations_songs_1_2000.csv"))); R.columns = ["w","s","v","a"]; lo = R.s <= 1000; R.loc[lo, ["v","a"]] = R.loc[lo, ["a","v"]].values; R = R[R.s.isin(Y.index)]
P = np.zeros_like(y)
for tr, te in KFold(5, shuffle=True, random_state=0).split(y):
    for t in range(2): s = StandardScaler().fit(E[tr, L[t]]); P[te, t] = Ridge(1000).fit(s.transform(E[tr, L[t]]), y[tr, t]).predict(s.transform(E[te, L[t]]))
G = [(Y.index.get_indexer(g.s), g[["v","a"]].values.astype(float)) for w, g in R.groupby("w") if len(g) >= 60]
for pick in ("random", "looks wrong"):
    for N in (3, 10, 20):
        for p0, p1 in ((3,10), (8,25), (20,60), (40,120)):
            out = []
            for t in range(2):
                rng = np.random.default_rng(0); g = []
                for i, r in G:
                    q = []
                    for _ in range(20):
                        e = r[:, t]-P[i, t]; w = np.hypot(*(r-P[i]).T)**2+1e-6; w = np.ones(len(i)) if pick == "random" else w
                        a = rng.choice(len(i), N, replace=False, p=w/w.sum()); b = np.setdiff1d(np.arange(len(i)), a); c = P[i, t]-5; A = np.c_[np.ones(N), c[a]]
                        B = np.linalg.solve(A.T@A+np.diag([p0, p1]), A.T@e[a]); q.append(np.abs(e[b]).mean()-np.abs(e[b]-B[0]-B[1]*c[b]).mean())
                    g.append(np.mean(q))
                out.append(f"{'VA'[t]} {np.mean(g):+.3f}, helps {np.mean(np.array(g)>0):.0%}, worst tenth {np.percentile(g,10):+.2f}")
            print(f"{pick:11s} N={N:2d} doubt {p0:2d}/{p1:3d}: "+" | ".join(out), flush=True)
