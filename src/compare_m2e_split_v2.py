"""Frozen encoders on Music2Emo's DEAM split, original and corrected labels. Layer and ridge strength are chosen on train/validation only."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
R = Path(sys.argv[1])/"dataset/deam/meta/split"; ids = lambda p: np.array([int(x) for x in (R/f"{p}.txt").read_text().split()])
tr, va, te = map(ids, ("train","validation","test")); C = pd.read_csv("data/labels.csv", index_col="song_id"); m = C.swapped.astype(bool)
O = C.copy(); O.loc[m, ["valence","arousal"]] = C.loc[m, ["arousal","valence"]].values
r2 = lambda t, p: r2_score(t, p, multioutput="raw_values"); B = np.random.default_rng(0).integers(0, len(te), (2000, len(te)))
F = {}
for n in sys.argv[2:]:
    z = np.load(f"data/features/{n}.npz"); F[n] = (z["emb"], {s: i for i, s in enumerate(z["ids"])})
for name, L in (("ORIGINAL labels", O), ("CORRECTED labels", C)):
    y = lambda s: L.loc[s, ["valence","arousal"]].values.astype(float); P = {}
    print(f"\n{name} (train {len(tr)}, validation {len(va)}, test {len(te)}; {int(m.loc[te].sum())} test songs affected)")
    for n, (E, q) in F.items():
        X = lambda s, l: E[[q[i] for i in s], l]
        M = [make_pipeline(StandardScaler(), RidgeCV(np.logspace(0,6,13), alpha_per_target=True)).fit(X(tr,l), y(tr)) for l in range(E.shape[1])]
        best = np.array([r2(y(va), k.predict(X(va,l))) for l, k in enumerate(M)]).argmax(0)
        P[n] = np.column_stack([M[best[t]].predict(X(te,best[t]))[:,t] for t in range(2)])
    if len(P) > 1: P["average"] = np.mean(list(P.values()), 0)
    T = y(te)
    for n, p in P.items():
        s = r2(T, p); b = np.array([r2(T[k], p[k]) for k in B]); lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
        print(f"  {n:9s} valence {s[0]:.3f} [{lo[0]:.2f}-{hi[0]:.2f}]  arousal {s[1]:.3f} [{lo[1]:.2f}-{hi[1]:.2f}]")
print("\nMusic2Emo published, original labels: valence 0.518 arousal 0.623")
