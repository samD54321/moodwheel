"""Second-by-second energy and valence for the DEAM and PMEmo songs in the app, so they move like the songs you add. Writes data/library_curves.json; run again to carry on where it stopped.
library_curves.py [full | clips]   just the 58 full-length songs, or everything else (a Colab T4 crashes on the long ones)"""
import json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "app"); import server as S; sys.path.insert(0, "src"); import mert2_features as M, mood_curve as C
OUT = Path("data/library_curves.json"); D = json.loads(OUT.read_text()) if OUT.exists() else {}; r = np.load(S.MODEL); L = [s for s in S.library() if s["id"] not in D and (len(sys.argv) < 2 or (s["id"].isdigit() and int(s["id"]) > 2000) == (sys.argv[1] == "full"))]
def load(s): f = S.POP/f"{s['id'][1:]}.mp3" if s["id"][0] == "p" else S.AUDIO/f"{s['id']}.mp3"; return s, np.frombuffer(subprocess.run(["ffmpeg","-v","error","-i",str(f),"-ac","1","-ar",str(M.SR),"-f","f32le","-"], capture_output=True, check=True).stdout, np.float32).copy()
def save(): t = OUT.with_suffix(".tmp"); t.write_text(json.dumps(D)); t.replace(OUT)
dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"; m, info = M.AutoModel.from_pretrained(M.REPO, revision=M.REV, trust_remote_code=True, output_loading_info=True); assert not info["missing_keys"] and not info["mismatched_keys"], info
m = m.eval().to(dev); t = time.time()
with ThreadPoolExecutor(3) as ex:
    for k in range(0, len(L), 24):
        for s, y in ex.map(load, L[k:k+24]):
            e = np.concatenate([C.seconds(m, x, dev, r["layer"]) for x in np.array_split(y, -(-len(y)//(360*M.SR)))]).astype(np.float64)
            c = np.stack([(e[:, i]-r[f"{n}_mean"])/r[f"{n}_scale"] @ r[f"{n}_coef"] for i, n in enumerate(("valence","arousal"))], 1); c += [s["v"], s["a"]]-c.mean(0)   # the shape comes from here; the average stays the song's held-out score
            assert np.isfinite(c).all(); D[s["id"]] = c.T.round(2).tolist()
        if dev == "mps": torch.mps.empty_cache()
        save(); print(len(D), f"{time.time()-t:.0f}s, {(time.time()-t)/min(k+24, len(L)):.2f}s a song", flush=True)
