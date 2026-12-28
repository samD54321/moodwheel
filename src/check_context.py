"""58 full DEAM songs: MERT-v2 hearing 45 s windows vs 2 min vs 6 min at once. Every song scored by a model that did not train on it (trained on 45 s clips)."""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from check_weighting import Y, y, E, L
ids = Y.index.values; F = ids > 2000; w = np.load("data/features/mert2fs_windows.npz")
X = {"45 s": np.stack([w["emb"][w["ids"] == i].mean(0) for i in ids[F]])}
for s, n in ((120,"2 min"),(360,"6 min")):
    p = Path(f"data/features/ctx_{s}.npz")
    if p.exists(): z = np.load(p); k = [str(q) for q in z["ids"]]; X[n] = np.stack([z["emb"][k.index(str(i))] for i in ids[F]])
O = {n: np.zeros((F.sum(), 2)) for n in X}; pos = np.cumsum(F)-1
for tr, te in KFold(5, shuffle=True, random_state=0).split(y):
    te = te[F[te]]
    for t in range(2):
        m = make_pipeline(StandardScaler(), Ridge(1000)).fit(E[tr, L[t]], y[tr, t])
        for n in X: O[n][pos[te], t] = m.predict(X[n][pos[te], L[t]])
if len(O) == 3: O["45 s + 6 min"] = (O["45 s"]+O["6 min"])/2
T = y[F]; rng = np.random.default_rng(0); B = rng.integers(0, len(T), (4000, len(T)))
for n, P in O.items():
    g = ((O["45 s"]-T)**2-(P-T)**2)[B].mean(1)
    print(f"{n:13s} R2 {r2_score(T, P, multioutput='raw_values').round(3)} corr {[round(np.corrcoef(P[:,t],T[:,t])[0,1],2) for t in (0,1)]} bias {(P-T).mean(0).round(2)} | squared-error gain over 45 s, 95% CI V {np.percentile(g[:,0],[2.5,97.5]).round(3)} A {np.percentile(g[:,1],[2.5,97.5]).round(3)}")
