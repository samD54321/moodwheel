"""Score our MERT+ridge on Music2Emo's published DEAM split. Usage: compare_m2e_split.py <Music2Emotion repo>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
R = Path(sys.argv[1])/"dataset"
ids = lambda d, p: np.array([int(x) for x in (R/d/"meta/split"/f"{p}.txt").read_text().split()])
fs = Path("data/raw/deam/DEAM_Annotations/annotations/annotations averaged per song/song_level").glob("*.csv")
Y = pd.concat([pd.read_csv(f).rename(columns=str.strip) for f in fs]).set_index("song_id")[["valence_mean","arousal_mean"]]
theirs = pd.read_csv(R/"deam/meta/static_annotations.csv", index_col=0).rename(columns=str.strip)[Y.columns]
print("labels identical to theirs:", np.allclose(theirs.loc[Y.index], Y))
em = pd.read_csv(R/"emomusic/meta/static_annotations.csv").rename(columns=str.strip); print("emoMusic columns", list(em.columns), len(em))
em = em.set_index("song_id"); c = [next(k for k in em if n in k and "mean" in k) for n in ("valence","arousal")]
J = Y.join(em[c].set_axis(["ev","ea"], axis=1), how="inner")
print("shared ids", len(J), "label corr V/A", round(J.valence_mean.corr(J.ev),3), round(J.arousal_mean.corr(J.ea),3), "exactly equal", int((np.isclose(J.valence_mean,J.ev,atol=.051)&np.isclose(J.arousal_mean,J.ea,atol=.051)).sum()))
tr, va, te = (ids("deam", p) for p in ("train","validation","test")); print("sizes", len(tr), len(va), len(te), "overlaps", len(set(tr)&set(te)), len(set(va)&set(te)))
em_tr = set(ids("emomusic","train")); print("DEAM test ids in emoMusic train:", len(set(te)&em_tr), "| emoMusic test ids in DEAM train:", len(set(ids("emomusic","test"))&set(tr)))
z = np.load("data/features/mert95.npz"); pos = {s: i for i, s in enumerate(z["ids"])}; E = z["emb"]
X = lambda s, l: E[[pos[i] for i in s], l]; y = lambda s: Y.loc[s].values
fit = lambda l, s: make_pipeline(StandardScaler(), RidgeCV(np.logspace(-1,6,15), alpha_per_target=True)).fit(X(s,l), y(s))
v = np.array([r2_score(y(va), fit(l,tr).predict(X(va,l)), multioutput="raw_values") for l in range(13)]); best = v.argmax(0); print("layers picked on validation (V,A):", best)
p = np.column_stack([fit(best[t],tr).predict(X(te,best[t]))[:,t] for t in range(2)]); T = y(te)
r = r2_score(T, p, multioutput="raw_values"); rng = np.random.default_rng(0)
b = np.array([r2_score(T[k], p[k], multioutput="raw_values") for k in rng.integers(0,len(te),(2000,len(te)))]); lo, hi = np.percentile(b,[2.5,97.5],axis=0)
print(f"OURS (train only) valence {r[0]:.3f} [{lo[0]:.3f},{hi[0]:.3f}]  arousal {r[1]:.3f} [{lo[1]:.3f},{hi[1]:.3f}]")
print("Music2Emo paper: DEAM only 0.513/0.603 | +Jamendo 0.514/0.605 | all four 0.518/0.623")
