"""How much music should MERT-v2 hear at once? Embeds each song in back-to-back pieces of a given length, averaged over the song.
context_features.py <seconds> <out.npz> <audio files or folders...> [--full: only DEAM's full songs] [--middle: one piece from the middle]"""
import sys, time, subprocess
from pathlib import Path
import numpy as np, torch
import mert2_features as F
args = [a for a in sys.argv[1:] if a[:2] != "--"]; sec, out = float(args[0]), args[1]; full, middle = "--full" in sys.argv, "--middle" in sys.argv
fs = [q for p in map(Path, args[2:]) for q in (sorted(p.glob("*.mp3")) if p.is_dir() else [p])]
if full: fs = [p for p in fs if not p.stem.isdigit() or int(p.stem) > 2000]
def load(p): return np.frombuffer(subprocess.run(["ffmpeg","-v","error","-i",str(p),"-vn","-ac","1","-ar",str(F.SR),"-f","f32le","-"], capture_output=True, check=True).stdout, np.float32).copy()
dev = "mps" if torch.backends.mps.is_available() else "cpu"; m = F.AutoModel.from_pretrained(F.REPO, revision=F.REV, trust_remote_code=True).eval().to(dev); ids, em, t = [], [], time.time(); n = int(sec*F.SR)
for k, p in enumerate(fs):
    y = load(p)
    if middle or len(y) <= n: a = max(0, (len(y)-n)//2); parts = [y[a:a+n]]
    else: c = int(np.ceil(len(y)/n)); parts = [y[int(s):int(s)+n] for s in np.linspace(0, len(y)-n, c)]
    with torch.autocast(dev, dtype=torch.float16, enabled=dev == "mps" and sec > 45): e = np.mean([F.embed(m, x, dev) for x in parts], 0)
    assert np.isfinite(e).all(), p; ids.append(p.stem); em.append(e)
    if sec > 45: torch.mps.empty_cache()
    if k % (10 if sec > 45 else 200) == 0: print(k, p.stem, f"{len(y)/F.SR:.0f}s x{len(parts)} {time.time()-t:.0f}s", flush=True)
np.savez(out, ids=ids, emb=np.stack(em)); print("saved", len(ids), f"{time.time()-t:.0f}s")
