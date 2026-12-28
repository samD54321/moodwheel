"""Are listeners themselves split on angry songs? Spread of individual valence ratings by region."""
import numpy as np, pandas as pd
from pathlib import Path
from check_weighting import Y, y, neg, pos
R = pd.read_csv(next(Path("data/raw/deam/DEAM_Annotations").rglob("static_annotations_songs_1_2000.csv"))); R.columns = ["w","s","v","a"]; lo = R.s <= 1000; R.loc[lo, ["v","a"]] = R.loc[lo, ["a","v"]].values
sd = R.groupby("s").v.std().reindex(Y.index); print("sd of individual valence ratings: angry", sd[neg].mean().round(2), "upbeat", sd[pos].mean().round(2), "all", sd.mean().round(2)); g = R[R.s.isin(Y.index[neg])]; print("share of listeners calling angry songs positive (>5)", (g.v>5).mean().round(2), "angry songs", neg.sum(), "of energetic", (y[:,1]>=6).sum())
T = pd.read_csv("data/tags.csv", index_col="song_id").reindex(Y.index).genre.fillna("?").str.lower(); print(T[neg].value_counts().head(8).to_dict())
