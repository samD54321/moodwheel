"""MERGE fixed angry songs but made quiet sad ones slightly worse. Use only its energetic songs, or fade its effect in with predicted arousal? DEAM + PMEmo + MERGE, all held out."""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from check_weighting import y, E
v, ar = y.T; X = E[:, 23]; z = np.load("data/features/merge_mert2fs.npz"); V = pd.read_csv("data/raw/merge/MERGE_Audio_Complete/merge_audio_complete_av_values.csv").set_index("Song").loc[z["ids"]]; XM = z["emb"][:, 23]; vm = 1+8*V.Valence.values; loud = V.Arousal.values >= .5
A = pd.read_csv(next(Path("data/raw/pmemo").rglob("static_annotations.csv"))).set_index("musicId"); zp = np.load("data/features/pmemo_mert2fs.npz"); XP = zp["emb"][pd.Series(range(len(zp["ids"])), index=zp["ids"]).loc[A.index].values][:, 23]; vp = 1+8*A["Valence(mean)"].values
def fit(tr, k, w): X_ = np.r_[X[tr], XP, XM[k]]; s = StandardScaler().fit(X_); r = Ridge(1000).fit(s.transform(X_), np.r_[v[tr], vp, vm[k]], sample_weight=np.r_[np.ones(len(tr)+len(vp)), np.full(k.sum(), w)]); return lambda Q: r.predict(s.transform(Q))
F = list(KFold(5, shuffle=True, random_state=0).split(y)); no = np.zeros(len(vm), bool); al = ~no; pa = np.zeros(len(v))
for tr, te in F: s = StandardScaler().fit(E[tr, 6]); pa[te] = Ridge(1000).fit(s.transform(E[tr, 6]), ar[tr]).predict(s.transform(E[te, 6]))
def oof(k, w): o = np.zeros(len(v)); [o.__setitem__(te, fit(tr, k, w)(X[te])) for tr, te in F]; return o
b = oof(no, 1); C = {"without MERGE": b}
for w in (.1, .3): C[f"all x{w}"] = oof(al, w); C[f"energetic only x{w}"] = oof(loud, w)
g = np.clip((pa-4.5)/1.5, 0, 1)
for k in ("all x0.1","all x0.3","energetic only x0.3"): C[k+", faded in"] = b+g*(C[k]-b)
rng = np.random.default_rng(0); G = {"angry": (ar >= 6)&(v <= 4.5), "loud happy": (ar >= 6)&(v >= 5.5), "quiet sad": (ar <= 4)&(v <= 4), "quiet pleasant": (ar <= 4)&(v >= 5), "ALL": v > 0}
for n, o in C.items():
    out = f"{n:28s} R2 {r2_score(v,o):.3f} happy side {(o[G['angry']]>5).mean():.0%}"
    for k, m in G.items(): d = (np.abs(b-v)-np.abs(o-v))[m]; c = np.percentile(d[rng.integers(0, len(d), (2000, len(d)))].mean(1), [2.5, 97.5]); out += f" | {k} {np.abs(o-v)[m].mean():.3f}{'+' if c[0] > 0 else '-' if c[1] < 0 else ' '}"
    print(out)
print("+ clearly better, - clearly worse than without MERGE")
