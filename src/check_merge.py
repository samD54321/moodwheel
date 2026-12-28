"""Does MERGE (3,554 clips picked to cover all four quadrants; scores from mood tags) fix the angry-song weakness?
Always judged on people's ratings: DEAM songs held out (5 folds), PMEmo never trained on. Also: how well does the DEAM-only model sort MERGE's quadrants?"""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from check_weighting import Y, y, E, L, sec, neg, pos, truth
z = np.load("data/features/merge_mert2fs.npz"); R = Path("data/raw/merge/MERGE_Audio_Complete"); V = pd.read_csv(R/"merge_audio_complete_av_values.csv").set_index("Song"); Md = pd.read_csv(R/"merge_audio_complete_metadata.csv").set_index("Song")
ids = [i for i in z["ids"] if i in V.index and np.isfinite(V.loc[i, ["Valence","Arousal"]].values.astype(float)).all()]; k = pd.Series(range(len(z["ids"])), index=z["ids"]); EM = z["emb"][k.loc[ids].values]; q = 1+8*V.loc[ids, ["Valence","Arousal"]].values.astype(float); quad = Md.loc[ids, "Quadrant"].astype(str).values
print("MERGE usable", len(ids), "| scores mean", q.mean(0).round(2), "sd", q.std(0).round(2), "| DEAM mean", y.mean(0).round(2), "sd", y.std(0).round(2))
A = pd.read_csv(next(Path("data/raw/pmemo").rglob("static_annotations.csv"))).set_index("musicId")[["Valence(mean)","Arousal(mean)"]]; zp = np.load("data/features/pmemo_mert2fs.npz"); EP = zp["emb"][pd.Series(range(len(zp["ids"])), index=zp["ids"]).loc[A.index].values]; P = 1+8*A.values
norm = lambda a, t: (a.astype(str)+"|"+t.astype(str)).str.lower().str.replace(r"\(.*?\)|[^a-z0-9|]", "", regex=True)
M = pd.read_csv("data/raw/pmemo/PMEmo2019/metadata.csv").set_index("musicId").loc[A.index]; both = np.isin(norm(M.artist, M.title).values, norm(Md.Artist, Md.Title).values); print("PMEmo songs also in MERGE (left out of the PMEmo test):", both.sum())
def fit(X, t, w): s = StandardScaler().fit(X[:, :]); return s, Ridge(1000).fit(s.transform(X), t, sample_weight=w)
def run(w, align):
    O = np.zeros_like(y); OP = np.zeros_like(P); F = list(KFold(5, shuffle=True, random_state=0).split(y))
    for tr, te in F:
        for t in range(2):
            s, r = fit(E[tr, L[t]], y[tr, t], None)
            if w:
                lab = q[:, t]
                if align: b = r.predict(s.transform(EM[:, L[t]])); g = np.polyfit(lab, b, 1); g[0] = max(g[0], 1e-3)/max(np.corrcoef(lab, b)[0,1], .2); lab = b.mean()+g[0]*(lab-lab.mean()); lab = np.clip(lab, 1, 9)   # put MERGE's scores on DEAM's scale, using training folds only
                s, r = fit(np.r_[E[tr, L[t]], EM[:, L[t]]], np.r_[y[tr, t], lab], np.r_[np.ones(len(tr)), np.full(len(lab), w)])
            O[te, t] = r.predict(s.transform(E[te, L[t]])); OP[:, t] += r.predict(s.transform(EP[:, L[t]]))/5
    return O, OP
base = None; rng = np.random.default_rng(0); B = rng.integers(0, len(y), (2000, len(y))); Bn = rng.integers(0, neg.sum(), (2000, neg.sum()))
for name, w, al in (("DEAM only",0,0),("+MERGE raw x0.1",.1,0),("+MERGE raw x0.3",.3,0),("+MERGE aligned x0.1",.1,1),("+MERGE aligned x0.3",.3,1),("+MERGE aligned x1",1,1)):
    O, OP = run(w, al); base = O if base is None else base; r = r2_score(y, O, multioutput="raw_values"); p = r2_score(P[~both], OP[~both], multioutput="raw_values"); pc = [np.corrcoef(P[~both, t], OP[~both, t])[0,1] for t in (0,1)]
    m = sec(O); ga = ((base-y)**2-(O-y)**2)[B].mean(1); en = np.abs(base-y)[neg, 0]-np.abs(O-y)[neg, 0]; hi = y[:,1] >= 6
    print(f"{name:20s} DEAM {r.round(3)} gain CI V {np.percentile(ga[:,0],[2.5,97.5]).round(3)} A {np.percentile(ga[:,1],[2.5,97.5]).round(3)} | PMEmo {p.round(3)} corr {np.round(pc,3)} | angry V {(O-y)[neg,0].mean():+.2f}, happy side {(O[neg,0]>5).mean():.0%}, error drop CI {np.percentile(en[Bn].mean(1),[2.5,97.5]).round(2)} | upbeat {(O-y)[pos,0].mean():+.2f} | energetic V R2 {r2_score(y[hi,0],O[hi,0]):.3f} | Tense {(m[truth==2]==2).mean():.0%} | mood hit {(m==truth).mean():.1%}", flush=True)
s = [fit(E[:, L[t]], y[:, t], None) for t in (0,1)]; G = np.stack([s[t][1].predict(s[t][0].transform(EM[:, L[t]])) for t in (0,1)], 1); c = np.median(G, 0)
print("DEAM-only model on MERGE: correlation", [round(np.corrcoef(G[:,t], q[:,t])[0,1], 3) for t in (0,1)])
for nm, mid in (("centre 5,5", np.array([5,5])), ("its own middle", c)):
    pq = np.where(G[:,1] >= mid[1], np.where(G[:,0] >= mid[0], "Q1","Q2"), np.where(G[:,0] >= mid[0], "Q4","Q3")); print(nm, "quadrant right", f"{(pq==quad).mean():.1%}", {k: f"{(pq[quad==k]==k).mean():.0%}" for k in ("Q1","Q2","Q3","Q4")})
