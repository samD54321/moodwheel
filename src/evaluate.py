"""Cross-validated comparison: evaluate.py <raw_dir> name=features.pkl ..."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error
def labels(root):
    fs = (Path(root)/"DEAM_Annotations/annotations/annotations averaged per song/song_level").glob("*.csv")
    d = pd.concat([pd.read_csv(f).rename(columns=str.strip) for f in sorted(fs)])
    return d.set_index("song_id")[["valence_mean","arousal_mean"]].sort_index()
Y = labels(sys.argv[1]); folds = list(KFold(5, shuffle=True, random_state=0).split(Y))
def run(name, X, mk):
    r = []
    for tr, te in folds:
        p = mk().fit(X[tr], Y.values[tr]).predict(X[te])
        r.append(np.r_[r2_score(Y.values[te], p, multioutput="raw_values"), mean_absolute_error(Y.values[te], p, multioutput="raw_values")])
    m, s = np.mean(r, 0), np.std(r, 0)
    print(f"{name:16s} R2 valence {m[0]:.3f}±{s[0]:.3f} arousal {m[1]:.3f}±{s[1]:.3f} | MAE valence {m[2]:.2f} arousal {m[3]:.2f}")
run("guess average", np.zeros((len(Y),1)), DummyRegressor)
for a in sys.argv[2:]:
    n, f = a.split("=",1); X = pd.read_pickle(f).set_index("song_id").loc[Y.index]
    run(n+" + ridge", X.values, lambda: make_pipeline(StandardScaler(), RidgeCV(np.logspace(-1,5,19), alpha_per_target=True)))
