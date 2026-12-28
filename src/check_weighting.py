"""Give songs from rare parts of the emotion circle more weight: weight = 1/density^power (density of the TRAINING ratings only). Same 5 folds."""
import numpy as np, pandas as pd
from scipy.stats import gaussian_kde
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
Y = pd.read_csv("data/labels.csv", index_col="song_id")[["valence","arousal"]].sort_index(); y = Y.values
z = np.load("data/features/mert2fs.npz"); E = z["emb"][pd.Series(range(len(z["ids"])), index=z["ids"]).loc[Y.index].values]; L = (23, 6)
def weights(t, power, cap=8): w = gaussian_kde(t.T)(t.T)**-power; w = np.minimum(w/np.median(w), cap); return w/w.mean()
def oof(power, alpha):
    P = np.zeros_like(y)
    for tr, te in KFold(5, shuffle=True, random_state=0).split(y):
        w = weights(y[tr], power)
        for t in range(2):
            s = StandardScaler().fit(E[tr, L[t]]); P[te, t] = Ridge(alpha).fit(s.transform(E[tr, L[t]]), y[tr, t], sample_weight=w).predict(s.transform(E[te, L[t]]))
    return P
sec = lambda Q: np.where(np.hypot(*(Q-5).T) < .5, 8, (np.degrees(np.arctan2(Q[:,1]-5, Q[:,0]-5)) % 360)//45).astype(int)
neg = (y[:,1] >= 6) & (y[:,0] <= 4.5); pos = (y[:,1] >= 6) & (y[:,0] >= 5.5); truth = sec(y)
if __name__ == "__main__":
    for power in (0, .25, .5, .75, 1):
        for alpha in (1000,) if power == 0 else (300, 1000, 3000):
            P = oof(power, alpha); r = r2_score(y, P, multioutput="raw_values"); m = sec(P); rec = [(m[truth == k] == k).mean() for k in range(8)]
            print(f"power {power:4} alpha {alpha:5} R2 {r[0]:.3f}/{r[1]:.3f} | angry V error {(P-y)[neg,0].mean():+.2f}, on happy side {(P[neg,0]>5).mean():.0%} | upbeat V error {(P-y)[pos,0].mean():+.2f} | Tense found {rec[2]:.0%} (called Excited {(m[truth==2]==1).mean():.0%}), Uneasy {rec[3]:.0%} | mean of 8 moods {np.mean(rec):.3f}", flush=True)
