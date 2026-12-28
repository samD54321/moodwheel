"""Are static valence/arousal swapped for part of DEAM? Three independent checks. Usage: check_label_swap.py <Music2Emotion repo>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
A = Path("data/raw/deam/DEAM_Annotations/annotations"); S = A/"annotations averaged per song"
rd = lambda f: pd.read_csv(f).rename(columns=lambda c: c.strip().lower())
Y = pd.concat([rd(f) for f in sorted((S/"song_level").glob("*.csv"))]).set_index("song_id")[["valence_mean","arousal_mean"]].set_axis(["v","a"],axis=1).sort_index()
R = pd.concat([rd(f).rename(columns={"songid":"song_id","valence_average":"valence","arousal_average":"arousal"})[["song_id","valence","arousal"]] for f in sorted((A/"annotations per each rater/song_level").glob("*.csv"))]).groupby("song_id").mean()
print("per-rater files give the same averages as the song file: V", round(np.abs(R.valence-Y.v).max(),3), "A", round(np.abs(R.arousal-Y.a).max(),3))
dyn = {t: rd(next((S).glob(f"dynamic*/{t}.csv"))).set_index("song_id").mean(axis=1) for t in ("valence","arousal")}
L = pd.read_pickle("data/features/librosa.pkl").set_index("song_id")
em = rd(Path(sys.argv[1])/"dataset/emomusic/meta/static_annotations.csv").set_index("song_id")
D = Y.assign(dv=dyn["valence"], da=dyn["arousal"], loud=L["rms_db0_mean"], onset=L["onset0_mean"], ev=em.valence_mean, ea=em.arousal_mean)
grp = np.where(D.index.isin(em.index), "emoMusic 744", np.where(D.index<=2000, "other <=2000", "2001+"))
for n, g in D.groupby(grp):
    c = lambda x, y: round(g[x].corr(g[y]), 2)
    print(f"\n{n}: {len(g)} songs, ids {g.index.min()}-{g.index.max()}")
    print(f"  static V vs dynamic V {c('v','dv')} / dynamic A {c('v','da')}   | static A vs dynamic A {c('a','da')} / dynamic V {c('a','dv')}")
    print(f"  loudness vs static V {c('v','loud')} / static A {c('a','loud')} | onset strength vs V {c('v','onset')} / A {c('a','onset')}  || loudness vs dynamic V {c('dv','loud')} / dynamic A {c('da','loud')}")
    if n.startswith("emo"):
        ok = lambda p, q: int((np.isclose(g.v,g[p],atol=.051)&np.isclose(g.a,g[q],atol=.051)).sum()); print("  equal to emoMusic labels as is:", ok("ev","ea"), "| with V and A exchanged:", ok("ea","ev"))
