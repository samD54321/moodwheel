"""MERT-v2 embeddings for 45 s windows (every 30 s) over DEAM's 58 full-length songs -> data/features/mert2fs_windows.npz"""
import sys, time
from pathlib import Path
import numpy as np, soundfile as sf, soxr, torch
import mert2_features as F
def windows(y, hop=30):   # 45 s windows covering the song; the last one ends at the song's end
    n, h = F.SR*F.CLIP, F.SR*hop
    if len(y) <= n: return [(0, y)]
    st = list(range(0, len(y)-n, h)) + [len(y)-n]; return [(s/F.SR, y[s:s+n]) for s in st]
if __name__ == "__main__":
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    m = F.AutoModel.from_pretrained(F.REPO, revision=F.REV, trust_remote_code=True).eval().to(dev); ids, st, em = [], [], []; t = time.time()
    fs = sorted((p for p in Path("data/raw/deam/DEAM_audio/MEMD_audio").glob("*.mp3") if int(p.stem) > 2000), key=lambda p: int(p.stem)); print(len(fs), "songs", flush=True)
    for k, p in enumerate(fs):
        y, sr = sf.read(p, dtype="float32", always_2d=True)
        for s, w in windows(soxr.resample(y.mean(1), sr, F.SR).astype(np.float32)): ids.append(int(p.stem)); st.append(s); em.append(F.embed(m, w, dev))
        if k % 10 == 0: print(k, len(em), f"{time.time()-t:.0f}s", flush=True)
    E = np.stack(em); print(E.shape, np.isfinite(E).all()); np.savez("data/features/mert2fs_windows.npz", ids=ids, start=st, emb=E)
