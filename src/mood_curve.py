"""Mood through a song. The app's score is a linear model on a time average, so it splits exactly into one score per moment.
mood_curve.py <out.npz> <ids file or 'full' or 'clips:N'>: embeds DEAM songs and saves the two layers used, averaged per second."""
import sys, time, subprocess
from pathlib import Path
import numpy as np
@__import__("torch").inference_mode()
def seconds(m, x, dev, layers=(23, 6)):   # [seconds, 2, 1024]: the two layers averaged over each second (25 frames)
    import torch
    with torch.autocast(dev, dtype=torch.float16, enabled=dev == "mps"): h = m(torch.from_numpy(x)[None].to(dev), output_hidden_states=True).hidden_states
    z = torch.stack([h[l][0].float() for l in layers], 1); n = max(1, len(z)//25); return z[:n*25].reshape(n, -1, 2, z.shape[-1]).mean(1).cpu().numpy() if len(z) >= 25 else z.mean(0, keepdim=True).cpu().numpy()
if __name__ == "__main__":
    import torch, mert2_features as F
    A = Path("data/raw/deam/DEAM_audio/MEMD_audio"); ids = sorted(int(p.stem) for p in A.glob("*.mp3")); w = sys.argv[2]
    ids = [i for i in ids if i > 2000] if w == "full" else list(np.random.default_rng(0).choice([i for i in ids if i <= 2000], int(w.split(":")[1]), replace=False))
    dev = "mps" if torch.backends.mps.is_available() else "cpu"; m = F.AutoModel.from_pretrained(F.REPO, revision=F.REV, trust_remote_code=True).eval().to(dev); D = {}; t = time.time()
    for k, i in enumerate(ids):
        y = np.frombuffer(subprocess.run(["ffmpeg","-v","error","-i",str(A/f"{i}.mp3"),"-ac","1","-ar","24000","-f","f32le","-"], capture_output=True, check=True).stdout, np.float32).copy(); n = 360*24000   # the most MERT-v2 is built to hear at once
        D[str(i)] = np.concatenate([seconds(m, x, dev) for x in np.array_split(y, -(-len(y)//n))]).astype(np.float16)
        if dev == "mps": torch.mps.empty_cache()
        if k % 20 == 0: print(k, i, D[str(i)].shape, f"{time.time()-t:.0f}s", flush=True)
    np.savez(sys.argv[1], **D); print("saved", len(D), f"{time.time()-t:.0f}s")
