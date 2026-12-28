"""Frozen MuQ embeddings, same middle 45 s: mean over time per layer. Run with: uv run --with muq==0.1.0 python -I src/muq_features.py <audio_dir> <out.npz> [--test]"""
import sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, soundfile as sf, soxr, torch
from muq import MuQ
SR, CLIP = 24000, 45
def load_audio(p):
    i = sf.info(p); n = int(CLIP*i.samplerate); y, sr = sf.read(p, start=max(0, (i.frames-n)//2), frames=n, dtype="float32", always_2d=True)
    return soxr.resample(y.mean(1), sr, SR).astype(np.float32)[:SR*CLIP]
@torch.inference_mode()
def embed(m, x, dev): return torch.stack([l.float().mean((0, 1)) for l in m(torch.from_numpy(x)[None].to(dev), output_hidden_states=True).hidden_states]).cpu().numpy()
files = sorted(Path(sys.argv[1]).glob("*.mp3"), key=lambda p: int(p.stem)); test = "--test" in sys.argv; dev = "mps"
m = MuQ.from_pretrained("OpenMuQ/MuQ-large-msd-iter", revision="0562a57814", strict=True).eval().to(dev); print("loaded, params M", round(sum(p.numel() for p in m.parameters())/1e6), flush=True)
if test: files = files[:8]
out, t = [], time.time()
with ThreadPoolExecutor(3) as ex:
    for k in range(0, len(files), 24):
        for x in ex.map(load_audio, files[k:k+24]): out.append(embed(m, x, dev))
E = np.stack(out); print(E.shape, "finite", np.isfinite(E).all(), f"{(time.time()-t)/len(files):.2f}s/song")
if test:
    for q in m.modules():   # cached position table lives on the GPU; rebuild it for the CPU check
        if hasattr(q, "cached_rotary_positional_embedding"): q.cached_rotary_positional_embedding = None
if test: a = embed(m.to("cpu"), load_audio(files[0]), "cpu"); print("CPU/GPU max diff", np.abs(a-E[0]).max(), "typical", np.abs(a).mean())
else: np.savez(sys.argv[2], ids=[int(f.stem) for f in files], emb=E)
