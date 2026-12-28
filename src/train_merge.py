"""Teaches the model angry songs with MERGE's energetic half. A second valence score is trained on DEAM (+ PMEmo) + those songs at 0.3 weight each, and faded in
with the song's predicted arousal: none below 4.5, all of it above 6. Quiet songs and arousal are untouched, because MERGE made both worse (check_merge*.py).
models/mert2fs_merge_ridge.npz = DEAM + MERGE. If mert2fs_both_ridge.npz exists, also mert2fs_all_ridge.npz with PMEmo, and refreshes app/library.json with held-out scores."""
import json
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from check_weighting import Y, y, E, neg
W, FADE = .3, (4.5, 6); v = y[:, 0]; X = E[:, 23]; z = np.load("data/features/merge_mert2fs.npz"); R = Path("data/raw/merge/MERGE_Audio_Complete"); V = pd.read_csv(R/"merge_audio_complete_av_values.csv").set_index("Song").loc[z["ids"]]; loud = V.Arousal.values >= .5; XM = z["emb"][loud, 23]; vm = 1+8*V.Valence.values[loud]
def fit(*parts): X_, y_ = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]); w = np.concatenate([np.full(len(p[1]), p[2]) for p in parts]); s = StandardScaler().fit(X_); return s, Ridge(1000).fit(s.transform(X_), y_, sample_weight=w)
use = lambda m, Q: m[1].predict(m[0].transform(Q)); fade = lambda a: np.clip((a-FADE[0])/(FADE[1]-FADE[0]), 0, 1)
def save(old, new, m):
    d = dict(np.load(f"models/{old}_ridge.npz")); assert d["layer"][0] == 23; d |= dict(loud_mean=m[0].mean_, loud_scale=m[0].scale_, loud_coef=m[1].coef_.ravel(), loud_intercept=np.ravel(m[1].intercept_), loud_fade=np.array(FADE)); np.savez(f"models/{new}_ridge.npz", **d); print("saved", new)
print("energetic MERGE songs", loud.sum()); save("mert2fs", "mert2fs_merge", fit((X, v, 1), (XM, vm, W)))
if Path("models/mert2fs_both_ridge.npz").exists():
    A = pd.read_csv(next(Path("data/raw/pmemo").rglob("static_annotations.csv"))).set_index("musicId"); zp = np.load("data/features/pmemo_mert2fs.npz"); row = pd.Series(range(len(zp["ids"])), index=zp["ids"]); EP = zp["emb"][:, 23]; XP = EP[row.loc[A.index].values]; vp = 1+8*A["Valence(mean)"].values
    nz = lambda s: s.astype(str).str.lower().str.replace(r"[^a-z0-9]", "", regex=True).values; art = pd.read_csv("data/raw/pmemo/PMEmo2019/metadata.csv").set_index("musicId").artist; g = pd.factorize(nz(art.loc[A.index]))[0]; other = ~np.isin(nz(pd.read_csv(R/"merge_audio_complete_metadata.csv").set_index("Song").loc[z["ids"]].Artist), nz(art))[loud]
    save("mert2fs_both", "mert2fs_all", fit((X, v, 1), (XP, vp, 1), (XM, vm, W))); O = np.zeros(len(v)); OP = np.zeros(len(vp)); M = (XM[other], vm[other], W)
    for tr, te in KFold(5, shuffle=True, random_state=0).split(y): O[te] = use(fit((X[tr], v[tr], 1), (XP, vp, 1), (XM, vm, W)), X[te])
    for tr, te in GroupKFold(5, shuffle=True, random_state=0).split(vp, groups=g): OP[te] = use(fit((X, v, 1), (XP[tr], vp[tr], 1), M), XP[te])
    new = dict(zip(Y.index.astype(str), O)) | {f"p{i}": q for i, q in zip(A.index, OP)}; rest = [i for i in zp["ids"] if i not in A.index]; new |= {f"p{i}": q for i, q in zip(rest, use(fit((X, v, 1), (XP, vp, 1), M), EP[row.loc[rest].values]))}
    S = json.load(open("app/library.json")); assert not any("v1" in s for s in S), "already done: run train_combined.py first to start again"
    for s in S: s["v1"] = s["v"]; s["v"] = round(float(s["v"]+fade(s["a"])*(new[s["id"]]-s["v"])), 2)
    for n, k in (("DEAM", False), ("PMEmo", True)):
        q = np.array([[s["v1"], s["v"], s["hv"], s["ha"]] for s in S if "hv" in s and (s["id"][0] == "p") == k]); m = (q[:,3] >= 6)&(q[:,2] <= 4.5); print(n, "held-out valence R2", round(r2_score(q[:,2], q[:,0]), 3), "->", round(r2_score(q[:,2], q[:,1]), 3), f"| {m.sum()} angry songs: error {np.abs(q[m,0]-q[m,2]).mean():.2f} -> {np.abs(q[m,1]-q[m,2]).mean():.2f}, heard as happy {(q[m,0]>5).mean():.0%} -> {(q[m,1]>5).mean():.0%}")
    json.dump(S, open("app/library.json", "w"), ensure_ascii=False); print(len(S), "library songs refreshed")
