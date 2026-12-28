"""95M vs 330M vs both, same 5 folds. Layers are chosen inside each training fold."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
Y = pd.read_csv("data/labels.csv", index_col="song_id")[["valence","arousal"]].sort_index(); y = Y.values   # swap corrected
def load(n):
    z = np.load(f"data/features/{n}.npz"); return z["emb"][pd.Series(range(len(z["ids"])), index=z["ids"]).loc[Y.index].values]
r2 = lambda t, p: r2_score(t, p, multioutput="raw_values")
fp = lambda X, tr, te: make_pipeline(StandardScaler(), RidgeCV(np.logspace(0,6,13), alpha_per_target=True)).fit(X[tr], y[tr]).predict(X[te])
folds = list(KFold(5, shuffle=True, random_state=0).split(y)); P = {}
L = pd.read_pickle("data/features/librosa.pkl").set_index("song_id").loc[Y.index].values; P["librosa"] = [fp(L, tr, te) for tr, te in folds]
for n in ("mert95","mert330"):
    E = load(n); out = []
    for tr, te in folds:
        inner = list(KFold(3, shuffle=True, random_state=1).split(tr))
        sc = np.array([np.mean([r2(y[tr[b]], fp(E[:,l], tr[a], tr[b])) for a, b in inner], 0) for l in range(E.shape[1])]); best = sc.argmax(0)
        out.append(np.column_stack([fp(E[:,best[t]], tr, te)[:,t] for t in range(2)])); print(n, "layers", best, flush=True)
    P[n] = out
P["average of both"] = [(a+b)/2 for a, b in zip(P["mert95"], P["mert330"])]
for n, o in P.items():
    s = np.array([r2(y[te], p) for (_, te), p in zip(folds, o)])
    print(f"{n:16s} valence {s[:,0].mean():.3f}+-{s[:,0].std():.3f} per fold {s[:,0].round(3)} | arousal {s[:,1].mean():.3f}+-{s[:,1].std():.3f} per fold {s[:,1].round(3)}")
