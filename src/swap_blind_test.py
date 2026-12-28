"""Train on ids 1001-2000 only (labels not in question), predict the 744 disputed songs, compare with both columns as shipped."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
f = next(Path("data/raw/deam/DEAM_Annotations/annotations/annotations averaged per song/song_level").glob("*1_2000.csv"))
Y = pd.read_csv(f).rename(columns=str.strip).set_index("song_id")[["valence_mean","arousal_mean"]]
z = np.load("data/features/mert330.npz"); pos = {s: i for i, s in enumerate(z["ids"])}; X = lambda s: z["emb"][[pos[i] for i in s]][:, 8]
tr, te = Y.index[Y.index>1000], Y.index[Y.index<=1000]
P = make_pipeline(StandardScaler(), RidgeCV(np.logspace(1,6,11), alpha_per_target=True)).fit(X(tr), Y.loc[tr].values).predict(X(te)); T = Y.loc[te].values
c = lambda a, b: np.corrcoef(a, b)[0,1]; print("trained on", len(tr), "tested on", len(te))
for i, n in enumerate(("valence","arousal")): print(f"predicted {n}: r with file's valence column {c(P[:,i],T[:,0]):.2f}, with file's arousal column {c(P[:,i],T[:,1]):.2f}")
own = ((P-T)**2).sum(1); cr = ((P-T[:,::-1])**2).sum(1); gap = np.abs(T[:,0]-T[:,1])>=1.5
print(f"songs where the two columns differ by 1.5+: {gap.sum()}; closer when swapped: {(cr<own)[gap].mean():.0%}")
