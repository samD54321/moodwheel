"""data/labels.csv: song-level labels with the DEAM valence/arousal swap corrected. Raw files are left untouched.
A song block counts as swapped if its static valence follows the per-second AROUSAL ratings more closely, and vice versa."""
from pathlib import Path
import pandas as pd
S = Path("data/raw/deam/DEAM_Annotations/annotations/annotations averaged per song"); rd = lambda f: pd.read_csv(f).rename(columns=lambda c: c.strip().lower())
Y = pd.concat([rd(f) for f in sorted((S/"song_level").glob("*.csv"))]).set_index("song_id")[["valence_mean","arousal_mean"]].sort_index().set_axis(["valence","arousal"], axis=1)
dv, da = (rd(next(S.glob(f"dynamic*/{t}.csv"))).set_index("song_id").mean(axis=1) for t in ("valence","arousal"))
Y["swapped"] = False
for name, m in (("ids 1-1000", Y.index<=1000), ("ids 1001-2000", (Y.index>1000)&(Y.index<=2000)), ("ids 2001+", Y.index>2000)):
    g = Y[m]; own = g.valence.corr(dv)+g.arousal.corr(da); cross = g.valence.corr(da)+g.arousal.corr(dv); print(name, len(g), f"own {own/2:.2f} crossed {cross/2:.2f}", "-> SWAP" if cross>own else "ok")
    if cross > own: Y.loc[m, ["valence","arousal"]] = g[["arousal","valence"]].values; Y.loc[m, "swapped"] = True
print("V/A correlation after fix", round(Y.valence.corr(Y.arousal), 2)); Y.to_csv("data/labels.csv")
