"""Same 5 folds for every model. Layer choice is made inside each training fold, so test songs never influence it."""
import sys
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error
fs = (Path(sys.argv[1])/"DEAM_Annotations/annotations/annotations averaged per song/song_level").glob("*.csv")
Y = pd.concat([pd.read_csv(f).rename(columns=str.strip) for f in sorted(fs)]).set_index("song_id")[["valence_mean","arousal_mean"]].sort_index()
L = pd.read_pickle("data/features/librosa.pkl").set_index("song_id").loc[Y.index].values
z = np.load("data/features/mert95.npz"); E = z["emb"][pd.Series(range(len(z["ids"])), index=z["ids"]).loc[Y.index].values]
y = Y.values; folds = list(KFold(5, shuffle=True, random_state=0).split(y))
mk = lambda: make_pipeline(StandardScaler(), RidgeCV(np.logspace(-1,6,15), alpha_per_target=True))
def fp(X, tr, te): return mk().fit(X[tr], y[tr]).predict(X[te])
def report(name, preds):
    r = np.array([np.r_[r2_score(y[te], p, multioutput="raw_values"), mean_absolute_error(y[te], p, multioutput="raw_values")] for (_, te), p in zip(folds, preds)])
    m, s = r.mean(0), r.std(0)
    print(f"{name:26s} R2 val {m[0]:.3f}±{s[0]:.3f} aro {m[1]:.3f}±{s[1]:.3f} | MAE val {m[2]:.2f} aro {m[3]:.2f}", flush=True)
report("librosa", [fp(L, *f) for f in folds])
for l in range(13): report(f"MERT layer {l}", [fp(E[:, l], *f) for f in folds])
def nested(tr, te):
    inner = list(KFold(4, shuffle=True, random_state=1).split(tr)); sc = np.zeros((13, 2))
    for l in range(13):
        for a, b in inner: sc[l] += r2_score(y[tr[b]], fp(E[:, l], tr[a], tr[b]), multioutput="raw_values")
    best = sc.argmax(0); print("  chosen layers (val, aro):", best)
    return np.column_stack([fp(E[:, best[t]], tr, te)[:, t] for t in range(2)])
report("MERT best layer (nested)", [nested(*f) for f in folds])
report("MERT mean of layers", [fp(E.mean(1), *f) for f in folds])
A = E.reshape(len(E), -1); report("MERT all layers", [fp(A, *f) for f in folds])
report("MERT all + librosa", [fp(np.hstack([A, L]), *f) for f in folds])
