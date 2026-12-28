import sys, json, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score
norm = lambda s: "".join(ch for ch in str(s).lower() if ch.isalnum())
I = pd.read_csv(Path(sys.argv[1])/"dataset/emomusic/meta/songs_info.csv"); I.columns = I.columns.str.strip(); print(I.shape, list(I.columns)); print(I.head(2).to_string())
def tags(p):
    j = json.loads(subprocess.run(["ffprobe","-v","error","-show_entries","format_tags=artist,title","-of","json",str(p)],capture_output=True,text=True).stdout or "{}")
    t = {k.lower(): v for k, v in j.get("format",{}).get("tags",{}).items()}; return int(p.stem), t.get("artist"), t.get("title")
with ThreadPoolExecutor(6) as ex: T = pd.DataFrame(ex.map(tags, Path("data/raw/deam/DEAM_audio/MEMD_audio").glob("*.mp3")), columns=["song_id","artist","title"]).set_index("song_id")
print("MP3s with artist tag", T.artist.notna().sum(), "title tag", T.title.notna().sum())
ac = next(c for c in I if c.lower()=="artist"); tc = next(c for c in I if "title" in c.lower()); J = I.set_index("song_id")[[ac,tc]].set_axis(["a","t"],axis=1).join(T, how="inner")
K = J.dropna(subset=["title"]); print("comparable by title", len(K), "same title", int((K.t.map(norm)==K.title.map(norm)).sum()), "| same artist", int((J.a.map(norm)==J.artist.map(norm)).sum()))
# artist effect: random vs artist-grouped folds on songs with a known artist
g = I.set_index("song_id")[ac].map(norm).to_dict(); g.update({k: norm(v) for k, v in T.artist.dropna().items() if norm(v)})
fs = Path("data/raw/deam/DEAM_Annotations/annotations/annotations averaged per song/song_level").glob("*.csv")
Y = pd.concat([pd.read_csv(f).rename(columns=str.strip) for f in fs]).set_index("song_id")[["valence_mean","arousal_mean"]]; Y = Y[Y.index.isin(g)]
G = pd.factorize(Y.index.map(g))[0]; n = pd.Series(G).value_counts(); print("songs with artist", len(Y), "artists", len(n), "songs by repeated artists", int(n[n>1].sum()), "largest", n.head(3).tolist())
z = np.load("data/features/mert95.npz"); E = z["emb"][pd.Series(range(len(z["ids"])), index=z["ids"]).loc[Y.index].values]; y = Y.values
for name, mk in (("random", lambda s: KFold(5,shuffle=True,random_state=s).split(y)), ("artist-grouped", lambda s: GroupKFold(5,shuffle=True,random_state=s).split(y,groups=G))):
    r = []
    for s in range(3):
        p = np.zeros_like(y)
        for tr, te in mk(s):
            for t, l in ((0,7),(1,8)): p[te,t] = make_pipeline(StandardScaler(),RidgeCV(np.logspace(0,6,13))).fit(E[tr,l],y[tr,t]).predict(E[te,l])
        r.append(r2_score(y,p,multioutput="raw_values"))
    print(f"{name:15s} R2 V/A", np.mean(r,0).round(3), "seed spread", np.std(r,0).round(3))
