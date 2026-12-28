"""Undo the pull to the middle: stretch predictions so their spread matches people's ratings. Stretch is measured inside each training fold only.
part=1 full match, 0.5 half way."""
import numpy as np
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error
from check_weighting import y, E, L, sec, neg, pos, truth
B, S, C = np.zeros_like(y), np.zeros_like(y), np.zeros_like(y); ks = []
for tr, te in KFold(5, shuffle=True, random_state=0).split(y):
    for t in range(2):
        m = make_pipeline(StandardScaler(), Ridge(1000)); q = cross_val_predict(m, E[tr, L[t]], y[tr, t], cv=KFold(5, shuffle=True, random_state=1))
        B[te, t] = m.fit(E[tr, L[t]], y[tr, t]).predict(E[te, L[t]]); S[te, t] = y[tr, t].std()/q.std(); C[te, t] = q.mean(); ks.append(S[te[0], t])
print("stretch V", np.round(ks[::2], 3), "A", np.round(ks[1::2], 3))
for name, part in (("none", (0,0)), ("half", (.5,.5)), ("full", (1,1)), ("valence only", (1,0))):
    P = C + (B-C)*(1+(S-1)*np.array(part)); r = r2_score(y, P, multioutput="raw_values"); m = sec(P); rec = [(m[truth==k]==k).mean() for k in range(8)]
    print(f"{name:13s} R2 {r[0]:.3f}/{r[1]:.3f} MAE {mean_absolute_error(y,P):.3f} | angry V error {(P-y)[neg,0].mean():+.2f}, happy side {(P[neg,0]>5).mean():.0%} | upbeat {(P-y)[pos,0].mean():+.2f} | Tense {rec[2]:.0%}, called Excited {(m[truth==2]==1).mean():.0%} | mean of 8 moods {np.mean(rec):.3f} | exact mood overall {(m==truth).mean():.1%}")
