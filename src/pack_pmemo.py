"""data/pmemo_for_colab.zip: PMEmo clips with ratings, plus round 0's exact song split and the frozen model's scores to beat."""
import json, zipfile
import numpy as np
from check_pmemo import *
dtr, dte = df[0]; ptr, pte = pf[0]; dids = Y_ids = pd.read_csv("data/labels.csv").song_id.sort_values().values; pids = np.array(ids)
from sklearn.model_selection import train_test_split, GroupShuffleSplit
def frozen(a, b): return [np.column_stack([m[t].predict(e[:, L[t]]) for t in range(2)]) for m in [[fit(np.r_[ED[a, L[t]], EP[b, L[t]]], np.r_[D[a, t], P[b, t]]) for t in range(2)]] for e in (ED[dte], EP[pte])]
da, dv = train_test_split(dtr, test_size=.1, random_state=0); a, b = next(GroupShuffleSplit(1, test_size=.1, random_state=0).split(ptr, groups=G[ptr])); pa, pv = ptr[a], ptr[b]
assert not set(G[pte]) & set(G[ptr]) and not set(G[pv]) & set(G[pa])
B = {}
for n, (i, j) in {"all training songs": (dtr, ptr), "without validation songs": (da, pa)}.items(): q = frozen(i, j); B[n] = dict(deam=r2(D[dte], q[0]).round(4).tolist(), pmemo=r2(P[pte], q[1]).round(4).tolist()); print(n, B[n])
S = dict(deam={k: dids[i].tolist() for k, i in (("train", da), ("val", dv), ("test", dte))}, pmemo={k: pids[i].tolist() for k, i in (("train", pa), ("val", pv), ("test", pte))}, layers=[int(x) for x in L], frozen=B); print({d: {k: len(v) for k, v in S[d].items()} for d in ("deam","pmemo")})
T = pd.concat([pd.DataFrame(dict(set="deam", id=dids, valence=D[:,0], arousal=D[:,1])), pd.DataFrame(dict(set="pmemo", id=pids, valence=P[:,0], arousal=P[:,1]))])
with zipfile.ZipFile("data/pmemo_for_colab.zip", "w", zipfile.ZIP_STORED) as z:
    z.writestr("split.json", json.dumps(S)); z.writestr("labels.csv", T.to_csv(index=False))
    for i in pids: z.write(R/f"chorus/{i}.mp3", f"chorus/{i}.mp3")
