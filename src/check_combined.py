"""Follow-up to check_pmemo.py: combined training on the shared 1-9 scale (no per-dataset scaling), optionally with a per-dataset offset."""
from check_pmemo import *
print("---- shared scale")
for name, off in (("both, shared scale", 0), ("both, shared scale + dataset offset", 1)):
    bp, bd = np.zeros_like(P), np.zeros_like(D)
    for (ptr, pte), (dtr, dte) in zip(pf, df):
        for t in range(2):
            Xtr = np.r_[ED[dtr, L[t]], EP[ptr, L[t]]]; s = StandardScaler().fit(Xtr); c = 30.  # large value = offset almost unpenalised
            f = lambda e, k: np.c_[s.transform(e), np.full(len(e), c*k*off)]
            m = Ridge(1000).fit(np.r_[f(ED[dtr, L[t]], 0), f(EP[ptr, L[t]], 1)], np.r_[D[dtr, t], P[ptr, t]])
            bp[pte, t] = m.predict(f(EP[pte, L[t]], 1)); bd[dte, t] = m.predict(f(ED[dte, L[t]], 0))
    show(name+", on PMEmo", P, bp); show(name+", on DEAM", D, bd); m = sec(bd); mp = sec(bp); tp = sec(P); nP = (P[:,1]>=6)&(P[:,0]<=4.5)
    print(f"   DEAM angry V error {(bd-D)[neg,0].mean():+.2f}, happy side {(bd[neg,0]>5).mean():.0%}, Tense found {(m[truth==2]==2).mean():.0%} | PMEmo angry n={nP.sum()} V error {(bp-P)[nP,0].mean():+.2f} (saved model {(saved-P)[nP,0].mean():+.2f}), happy side {(bp[nP,0]>5).mean():.0%} (saved {(saved[nP,0]>5).mean():.0%}), Tense {(mp[tp==2]==2).mean():.0%} (saved {(sec(saved)[tp==2]==2).mean():.0%})")
