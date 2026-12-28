"""How should "find similar songs" measure sound? A good way ranks an artist's other songs first. Settings are picked on half of the artists and scored on the other half.
Also reports the mood distance of what it finds, and how often it leaves the dataset the song came from."""
import json, zlib
import numpy as np
S = {s["id"]: s for s in json.load(open("app/library.json"))}; z = np.load("data/features/mert2fs.npz"); p = np.load("data/features/pmemo_mert2fs.npz")
ids = np.array([str(i) for i in z["ids"]]+[f"p{i}" for i in p["ids"]]); X = np.concatenate([z["emb"], p["emb"]]).astype(np.float32); k = np.array([i in S for i in ids]); ids, X = ids[k], X[k]
nz = lambda s: "".join(c for c in s.lower() if c.isalnum()); art = np.array([nz(S[i]["artist"]) for i in ids]); gen = np.array([nz(S[i]["genre"]) for i in ids]); pop = np.array([i[0] == "p" for i in ids])
mood = np.array([[S[i]["v"], S[i]["a"]] for i in ids]); D = np.linalg.norm(mood[:, None]-mood[None], axis=2); n = {a: (art == a).sum() for a in set(art)}; rep = np.array([a != "" and n[a] > 1 for a in art]); half = np.array([zlib.crc32(a.encode())%2 == 0 for a in art]); g = (gen != "")&~pop
def cos(l, own=False):   # own: centre each dataset on its own average
    A = X[:, l].copy()
    for m in ((pop, ~pop) if own else (pop|True,)): A[m] = (A[m]-A[m].mean(0))/A[m].std(0)
    A /= np.linalg.norm(A, axis=1, keepdims=True); return A@A.T
def rate(C, name):
    C = C.copy(); np.fill_diagonal(C, -99); T = np.argpartition(-C, 10, 1)[:, :10]; T = np.take_along_axis(T, np.argsort(-np.take_along_axis(C, T, 1), 1), 1); s = art[T] == art[:, None]; f = lambda m: f"{s[m, 0].mean():.1%} / {s[m].any(1).mean():.1%}"
    print(f"{name:34s} same artist first / in top 10: picking half {f(rep&half)}, other half {f(rep&~half)} | genre {(gen[T] == gen[:, None])[g].mean():.1%} | mood distance {np.take_along_axis(D, T, 1).mean():.2f} | same dataset {(pop[T] == pop[:, None]).mean():.0%}", flush=True)
if __name__ == "__main__":
    print(rep.sum(), "songs by artists with several"); rate(np.random.default_rng(0).normal(size=D.shape), "random"); rate(-D, "mood only")
    for own in (False, True):
        c = {l: cos(l, own) for l in (5, 8, 20)}; t = " own centre" if own else ""
        for L in ((5,), (8,), (20,), (5, 8), (8, 20), (5, 20), (5, 8, 20)): rate(sum(c[l] for l in L)/len(L), f"layers {L}{t}")
        for w in (.05, .1, .2, .4): rate((c[5]+c[8]+c[20])/3-w*D, f"layers (5, 8, 20){t} - {w} x mood")
