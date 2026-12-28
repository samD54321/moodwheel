"""MERT-v2 features for the MERGE audio set (3,554 clips of 30 s, CC BY-NC 4.0, zenodo.org/records/13939205) -> data/features/merge_mert2fs.npz. Resumable: saves every 400."""
import sys, time
from pathlib import Path
import numpy as np, torch
import mert2_features as F
fs = sorted(Path("data/raw/merge").rglob("*.mp3")); out = Path("data/features/merge_mert2fs.npz"); done = dict(zip(*(np.load(out)[k] for k in ("ids","emb")))) if out.exists() else {}
dev = "mps" if torch.backends.mps.is_available() else "cpu"; m = F.AutoModel.from_pretrained(F.REPO, revision=F.REV, trust_remote_code=True).eval().to(dev); t = time.time(); bad = []; n = 0
save = lambda: np.savez(out, ids=np.array(list(done)), emb=np.stack(list(done.values())))
for k, p in enumerate(fs):
    if p.stem in done: continue
    try: e = F.embed(m, F.load_audio(p), dev); assert np.isfinite(e).all(); done[p.stem] = e
    except Exception as x: bad.append((p.stem, repr(x)[:80])); continue
    n += 1
    if n % 400 == 0: save(); print(k+1, "of", len(fs), f"{time.time()-t:.0f}s", flush=True)
save(); print("saved", len(done), "unreadable", len(bad), bad[:5], f"{time.time()-t:.0f}s")
