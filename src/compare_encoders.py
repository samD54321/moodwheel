"""compare_encoders.py name [name...]: frozen encoders on corrected labels, same 5 folds, layer picked inside each training fold."""
import sys
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
Y = pd.read_csv("data/labels.csv", index_col="song_id")[["valence","arousal"]].sort_index(); y = Y.values
r2 = lambda t, p: r2_score(t, p, multioutput="raw_values")
fp = lambda X, tr, te: make_pipeline(StandardScaler(), RidgeCV(np.logspace(0,6,13), alpha_per_target=True)).fit(X[tr], y[tr]).predict(X[te])
folds = list(KFold(5, shuffle=True, random_state=0).split(y)); P = {}
for n in sys.argv[1:]:
    z = np.load(f"data/features/{n}.npz"); E = z["emb"][pd.Series(range(len(z["ids"])), index=z["ids"]).loc[Y.index].values]; P[n] = []
    for tr, te in folds:
        inner = list(KFold(3, shuffle=True, random_state=1).split(tr))
        best = np.array([np.mean([r2(y[tr[b]], fp(E[:,l], tr[a], tr[b])) for a, b in inner], 0) for l in range(E.shape[1])]).argmax(0)
        P[n].append(np.column_stack([fp(E[:,best[t]], tr, te)[:,t] for t in range(2)]))
if len(P) > 1: P["average of all"] = [np.mean(x, 0) for x in zip(*P.values())]
for n, o in P.items():
    s = np.array([r2(y[te], p) for (_, te), p in zip(folds, o)])
    print(f"{n:16s} valence {s[:,0].mean():.3f}+-{s[:,0].std():.3f} {s[:,0].round(3)} | arousal {s[:,1].mean():.3f}+-{s[:,1].std():.3f} {s[:,1].round(3)}", flush=True)
