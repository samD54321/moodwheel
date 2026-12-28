"""DEAM's 58 full-length songs, whole-song average: DEAM-only vs DEAM+PMEmo training. Test songs are never in training."""
from check_pmemo import *
from check_weighting import Y
print("---- full songs")
w = np.load("data/features/mert2fs_windows.npz"); ids = Y.index.values; i = np.flatnonzero(ids > 2000); W = {"DEAM only": np.zeros((len(w["ids"]), 2)), "both": np.zeros((len(w["ids"]), 2))}
for dtr, dte in df:
    k = np.isin(w["ids"], ids[dte])
    if k.any():
        for t in range(2):
            W["DEAM only"][k, t] = fit(ED[dtr, L[t]], D[dtr, t]).predict(w["emb"][k, L[t]]); W["both"][k, t] = fit(np.r_[ED[dtr, L[t]], EP[:, L[t]]], np.r_[D[dtr, t], P[:, t]]).predict(w["emb"][k, L[t]])
T = D[i]; S = {n: np.array([q[w["ids"] == j].mean(0) for j in ids[i]]) for n, q in W.items()}
for n, p in S.items(): show(n+", full songs", T, p); print("   MAE", np.abs(p-T).mean(0).round(3))
e = (S["DEAM only"]-T)**2-(S["both"]-T)**2; b = np.array([e[rng.integers(0, len(e), len(e))].mean(0) for _ in range(4000)]); print("MSE gain from both, 95% CI  V", np.percentile(b[:,0], [2.5,97.5]).round(3), "A", np.percentile(b[:,1], [2.5,97.5]).round(3))
