"""Frozen MERT-v2-FullSong embeddings: mean over time for each of 24 layers, whole 45 s clip at once. mert2_features.py <audio_dir> <out.npz> [--test]"""
import sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, soundfile as sf, soxr, torch
from transformers import AutoModel
REPO, REV = "m-a-p/MERT-v2-FullSong", "2c4d36a053fa7c7c3f94a681c829b33f1994eb2e"  # code at this revision was reviewed
SR, CLIP = 24000, 45
def load_audio(p):   # same middle 45 s as the other models; MERT-v2 expects raw level, no normalisation
    i = sf.info(p); n = int(CLIP*i.samplerate); y, sr = sf.read(p, start=max(0, (i.frames-n)//2), frames=n, dtype="float32", always_2d=True)
    return soxr.resample(y.mean(1), sr, SR).astype(np.float32)[:SR*CLIP]
@torch.inference_mode()
def embed(m, x, dev):
    h = m(torch.from_numpy(x)[None].to(dev), output_hidden_states=True).hidden_states
    return torch.stack([l.float().mean((0, 1)) for l in h]).cpu().numpy()
if __name__ == "__main__":
    files = sorted(Path(sys.argv[1]).glob("*.mp3"), key=lambda p: int(p.stem)); test = "--test" in sys.argv; dev = "mps" if torch.backends.mps.is_available() else "cpu"
    m, info = AutoModel.from_pretrained(REPO, revision=REV, trust_remote_code=True, output_loading_info=True); m = m.eval().to(dev)
    assert not info["missing_keys"] and not info["mismatched_keys"], info
    print("params M", round(sum(p.numel() for p in m.parameters())/1e6), "mel_std ok", bool((m.feature_extractor.mel_std != 1).any()), flush=True)
    if test: files = files[:8]
    out, t = [], time.time()
    with ThreadPoolExecutor(3) as ex:
        for k in range(0, len(files), 24):
            for x in ex.map(load_audio, files[k:k+24]): out.append(embed(m, x, dev))
            if k % 240 == 0: print(len(out), f"{time.time()-t:.0f}s", flush=True)
    E = np.stack(out); print(E.shape, "finite", np.isfinite(E).all(), f"{(time.time()-t)/len(files):.2f}s/song")
    if test: a = embed(m.to("cpu"), load_audio(files[0]), "cpu"); print("CPU/GPU max diff", np.abs(a-E[0]).max(), "typical", np.abs(a).mean())
    else: np.savez(sys.argv[2], ids=[int(f.stem) for f in files], emb=E)
