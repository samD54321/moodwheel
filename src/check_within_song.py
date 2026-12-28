"""Do the ups and downs the app shows inside a song match people's second-by-second ratings? DEAM's 58 full songs, songs never trained on.
Ratings are -1..1 every 0.5 s; compared as average per 45 s window. Shuffled = same windows matched to a random other window of the same song."""
import numpy as np, pandas as pd
from pathlib import Path
W = pd.read_csv("data/whole_song_windows.csv"); rng = np.random.default_rng(0); R = Path("data/raw/deam/DEAM_Annotations")
for c, n in (("v","valence"),("a","arousal")):
    H = {}
    for f in sorted(R.rglob(f"dynamic*/{n}.csv")):
        d = pd.read_csv(f, index_col=0); d.columns = [int(x.split("_")[1][:-2])/1000 for x in d.columns]
        for i in d.index:
            if i > 2000: H[i] = d.loc[i].dropna()
    rows = []
    for i, g in W.groupby("id"):
        if i not in H or len(g) < 5: continue
        h = np.array([H[i][(H[i].index >= max(s, 15)) & (H[i].index < s+45)].mean() for s in g.start]); ok = np.isfinite(h)
        if ok.sum() < 5 or h[ok].std() < 1e-6: continue
        p, h = g[c].values[ok], h[ok]; z = (h-h.mean())/2*8   # to the 1-9 scale
        j = np.abs(p-p.mean()).argmax(); rows.append((np.corrcoef(p, h)[0,1], np.mean([np.corrcoef(rng.permutation(p), h)[0,1] for _ in range(50)]), (np.sign(p[j]-p.mean()) == np.sign(z[j])), z.std(), p.std()))
    q = np.array(rows, float); b = [np.median(q[rng.integers(0, len(q), len(q)), 0]) for _ in range(2000)]
    print(f"{n}: {len(q)} songs | median correlation inside a song {np.median(q[:,0]):.2f} (95% CI {np.percentile(b,2.5):.2f} to {np.percentile(b,97.5):.2f}), shuffled {q[:,1].mean():.2f} | positive in {(q[:,0]>0).mean():.0%} | strongest moment goes the right way {q[:,2].mean():.0%} | movement (sd) people {q[:,3].mean():.2f}, model {q[:,4].mean():.2f}")
