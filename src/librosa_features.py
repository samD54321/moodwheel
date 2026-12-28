"""Hand-crafted features per song (middle 45 s) -> data/features/librosa.parquet-like pickle."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"): os.environ[k] = "1"
import sys, time, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, librosa, soundfile as sf
warnings.filterwarnings("ignore")
SR, CLIP = 22050, 45
def feats(path):
    info = sf.info(path); n = int(CLIP*info.samplerate); start = max(0, (info.frames-n)//2)
    y, sr = sf.read(path, start=start, frames=n, dtype="float32", always_2d=True)
    y = librosa.resample(y.mean(1), orig_sr=sr, target_sr=SR, res_type="soxr_mq")
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)); Pw = S**2
    mel = librosa.power_to_db(librosa.feature.melspectrogram(S=Pw, sr=SR))
    onset = librosa.onset.onset_strength(S=mel, sr=SR)
    chroma = librosa.feature.chroma_stft(S=Pw, sr=SR)
    f = {"mfcc": librosa.feature.mfcc(S=mel, n_mfcc=20), "chroma": chroma,
         "contrast": librosa.feature.spectral_contrast(S=S, sr=SR), "tonnetz": librosa.feature.tonnetz(chroma=chroma, sr=SR),
         "centroid": librosa.feature.spectral_centroid(S=S, sr=SR), "bandwidth": librosa.feature.spectral_bandwidth(S=S, sr=SR),
         "rolloff": librosa.feature.spectral_rolloff(S=S, sr=SR), "flatness": np.log(librosa.feature.spectral_flatness(S=S)+1e-10),
         "rms_db": librosa.amplitude_to_db(librosa.feature.rms(S=S)), "zcr": librosa.feature.zero_crossing_rate(y), "onset": onset[None]}
    out = {"song_id": int(Path(path).stem), "tempo": float(np.ravel(librosa.feature.tempo(onset_envelope=onset, sr=SR))[0])}
    for k, v in f.items():
        for i, row in enumerate(v): out[f"{k}{i}_mean"] = float(row.mean()); out[f"{k}{i}_std"] = float(row.std())
    return out
if __name__ == "__main__":
    t = time.time(); files = sorted(map(str, Path(sys.argv[1]).glob("*.mp3")))
    with ProcessPoolExecutor(6) as ex: d = pd.DataFrame(list(ex.map(feats, files, chunksize=16)))
    d.sort_values("song_id").to_pickle(sys.argv[2]); print(d.shape, "nulls", d.isna().sum().sum(), f"{time.time()-t:.0f}s")
