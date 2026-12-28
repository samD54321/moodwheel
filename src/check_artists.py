"""Does it help the model to have heard the artist before? Published layers, random folds vs folds that keep each artist on one side, on DEAM songs with a known artist.
check_artists.py <songs_info.csv>: emoMusic's song list, in Music2Emotion's dataset/emomusic/meta/"""
import sys
import numpy as np, pandas as pd, io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from check_weighting import Y,y,E
from sklearn.model_selection import KFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
I=pd.read_csv(sys.argv[1]); I.columns=I.columns.str.strip(); c=next(c for c in I if c.lower()=="artist")
norm=lambda s:"".join(ch for ch in str(s).lower() if ch.isalnum())
g=I.set_index("song_id")[c].map(norm).to_dict(); T=pd.read_csv("data/tags.csv").set_index("song_id").artist.dropna(); g.update({k:norm(v) for k,v in T.items() if norm(v)})
k=np.array([i in g for i in Y.index]); e,t=E[k],y[k]; G=pd.factorize(np.array([g[i] for i in Y.index[k]]))[0]; vc=pd.Series(G).value_counts()
print("songs",k.sum(),"artists",len(vc),"by repeated artists",int(vc[vc>1].sum()))
for nm in ("random","grouped"):
    r=[]
    for s in range(3):
        p=np.zeros_like(t); sp=KFold(5,shuffle=True,random_state=s).split(t) if nm=="random" else GroupKFold(5,shuffle=True,random_state=s).split(t,groups=G)
        for tr,te in sp:
            for j,l in ((0,23),(1,6)): S=StandardScaler().fit(e[tr,l]); p[te,j]=Ridge(1000).fit(S.transform(e[tr,l]),t[tr,j]).predict(S.transform(e[te,l]))
        r.append(r2_score(t,p,multioutput="raw_values"))
    print(nm,np.mean(r,0).round(3))
