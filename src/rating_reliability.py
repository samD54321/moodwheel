"""How much of the variation in song ratings is real? Estimates the best R2 any model could reach against these averages."""
from pathlib import Path
import numpy as np, pandas as pd
D = Path("data/raw/deam/DEAM_Annotations/annotations/annotations per each rater/song_level")
fs = sorted(D.glob("*.csv")); d = []
for f in fs:
    x = pd.read_csv(f); x.columns = x.columns.str.strip().str.lower(); print(f.name, x.shape, list(x.columns)); print(x.head(2).to_string()); d.append(x)
low = [c for x in d for c in x.columns]
def col(x, n): return next(c for c in x if c == n or (c.startswith(n) and "max" not in c and "min" not in c))
R = pd.concat([pd.DataFrame({"song": x[col(x,"song")], "rater": x[next(c for c in x if "worker" in c or "rater" in c or "annotator" in c)], "valence": x[col(x,"valence")], "arousal": x[col(x,"arousal")], "file": i}) for i, x in enumerate(d)], ignore_index=True)
print("ratings", len(R), "songs", R.song.nunique(), "raters", R.rater.nunique(), "nulls", R.isna().sum().sum())
rng = np.random.default_rng(0)
for name, S in (("all", R), ("songs 1-2000", R[R.file==0]), ("2000+", R[R.file==1])):
    print(name, "raters/song", S.groupby("song").size().describe()[["min","50%","max"]].tolist())
    for t in ("valence","arousal"):
        g = S.groupby("song")[t]; k = g.size(); err = (g.var()/k).mean(); tot = g.mean().var(); rel = 1-err/tot
        sh = []
        for _ in range(30):
            q = S.assign(u=rng.random(len(S))).sort_values(["song","u"]); h = q.groupby("song").cumcount()%2
            sh.append(q[h==0].groupby("song")[t].mean().corr(q[h==1].groupby("song")[t].mean()))
        r = np.mean(sh); print(f"  {t}: noise sd of average {err**.5:.2f} | reliability = ceiling R2 {rel:.2f} | split-half r {r:.2f} -> corrected {2*r/(1+r):.2f}")
