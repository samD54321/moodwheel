"""Frozen MERT embeddings per song: mean over time for each of 13 layers. mert_features.py <audio_dir> <out.npz> [--330m] [--test]"""
import sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, soundfile as sf, librosa, torch
from transformers import AutoModel
# (repo, revision whose code was reviewed, normalise input per its preprocessor_config.json)
MODELS = {"95m": ("m-a-p/MERT-v1-95M", "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5", True),
          "330m": ("m-a-p/MERT-v1-330M", "5240c2708a5acaee1007f43fb9735c7dcd0b78c9", False)}
REPO, REV, NORM = MODELS["330m" if "--330m" in sys.argv else "95m"]
SR, WIN, CLIP = 24000, 5, 45
def load_model(device):
    m, info = AutoModel.from_pretrained(REPO, revision=REV, trust_remote_code=True, output_loading_info=True)
    bad = {k: v for k, v in info.items() if v and k in ("missing_keys", "mismatched_keys")}
    if bad: print("LOADING INFO", bad)
    return m.eval().to(device), info
def load_audio(path):
    """Middle 45 s, mono 24 kHz, cut into 5 s windows, normalised only if the model expects it."""
    i = sf.info(path); n = int(CLIP*i.samplerate); s = max(0, (i.frames-n)//2)
    y, sr = sf.read(path, start=s, frames=n, dtype="float32", always_2d=True)
    y = librosa.resample(y.mean(1), orig_sr=sr, target_sr=SR, res_type="soxr_hq")
    w = SR*WIN
    if len(y) < w: y = np.pad(y, (0, w-len(y)))
    x = y[:len(y)//w*w].reshape(-1, w)
    if not NORM: return x
    return (x - x.mean(1, keepdims=True)) / np.sqrt(x.var(1, keepdims=True) + 1e-7)
@torch.inference_mode()
def embed(model, x, device):
    h = model(torch.from_numpy(x).to(device), output_hidden_states=True).hidden_states
    return torch.stack([l.mean((0, 1)) for l in h]).float().cpu().numpy()
if __name__ == "__main__":
    files = sorted(Path(sys.argv[1]).glob("*.mp3"), key=lambda p: int(p.stem)); test = "--test" in sys.argv
    dev = "mps" if torch.backends.mps.is_available() else "cpu"; model, info = load_model(dev)
    if test:
        print({k: (list(v)[:6] if v else v) for k, v in info.items()})
        files = files[:12]
    out, t = [], time.time()
    with ThreadPoolExecutor(4) as ex:
        for k in range(0, len(files), 32):
            for x in ex.map(load_audio, files[k:k+32]): out.append(embed(model, x, dev))
            if k % 320 == 0: print(len(out), f"{time.time()-t:.0f}s", flush=True)
    E = np.stack(out); print(E.shape, "finite", np.isfinite(E).all(), f"{(time.time()-t)/len(files):.2f}s/song")
    if test:
        c = model.to("cpu"); d = max(np.abs(embed(c, load_audio(f), "cpu")-E[i]).max() for i, f in enumerate(files[:2]))
        print("max CPU/GPU diff", d, "typical magnitude", np.abs(E).mean())
    else: np.savez(sys.argv[2], ids=[int(f.stem) for f in files], emb=E)
