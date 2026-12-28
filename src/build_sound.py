"""Saves how DEAM and PMEmo songs sound, so the app can find similar ones. Writes data/library_sound.npz (stays local) and models/sound_scale.npz,
each layer's average and spread over those songs, which puts any new song on the same footing."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "app"); from server import EARS
F = [(p, k) for p, k in ((Path("data/features/mert2fs.npz"), ""), (Path("data/features/pmemo_mert2fs.npz"), "p")) if p.exists()]; ids, X = [], []
for f, k in F: z = np.load(f); ids += [f"{k}{i}" for i in z["ids"]]; X.append(z["emb"][:, EARS].astype(np.float64))
X = np.concatenate(X); m, s = X.mean(0), X.std(0); V = (X-m)/s; V /= np.linalg.norm(V, axis=2, keepdims=True); V = (V/len(EARS)**.5).reshape(len(V), -1).astype(np.float16)
np.savez("models/sound_scale.npz", mean=m.astype(np.float32), scale=s.astype(np.float32)); np.savez("data/library_sound.npz", ids=np.array(ids), sound=V); print(V.shape, "unit length", np.linalg.norm(V.astype(np.float32), axis=1).round(3)[:3])
