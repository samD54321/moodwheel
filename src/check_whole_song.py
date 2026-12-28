"""58 full-length DEAM songs: middle 45 s vs average over the whole song. Every song scored by a model that did not train on it."""
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from check_weighting import Y, y, E, L
w = np.load("data/features/mert2fs_windows.npz"); ids = Y.index.values; W = pd.DataFrame(dict(id=w["ids"], start=w["start"])); mid = np.full_like(y, np.nan); W["v"] = W["a"] = np.nan
for tr, te in KFold(5, shuffle=True, random_state=0).split(y):
    k = W.id.isin(ids[te]).values
    for t, c in enumerate("va"):
        m = make_pipeline(StandardScaler(), Ridge(1000)).fit(E[tr, L[t]], y[tr, t]); mid[te, t] = m.predict(E[te, L[t]])
        if k.any(): W.loc[k, c] = m.predict(w["emb"][k, L[t]])
W.to_csv("data/whole_song_windows.csv", index=False)
g = W.groupby("id")[["v","a"]]; i = np.flatnonzero(ids > 2000); T, Mi, Av = y[i], mid[i], g.mean().loc[ids[i]].values
print("windows per song", W.groupby("id").size().describe()[["min","50%","max"]].tolist(), "| spread within a song (sd) V/A", g.std().mean().round(2).tolist())
rng = np.random.default_rng(0)
for t, n in enumerate(("valence","arousal")):
    d = []
    for _ in range(4000):
        b = rng.integers(0, len(i), len(i)); d.append(((Mi[b,t]-T[b,t])**2).mean()-((Av[b,t]-T[b,t])**2).mean())
    print(n, "middle R2", round(r2_score(T[:,t], Mi[:,t]),3), "MAE", np.abs(Mi[:,t]-T[:,t]).mean().round(3), "| whole R2", round(r2_score(T[:,t], Av[:,t]),3), "MAE", np.abs(Av[:,t]-T[:,t]).mean().round(3), "| MSE gain 95% CI", np.percentile(d,[2.5,97.5]).round(3))
