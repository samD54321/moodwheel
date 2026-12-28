"""Writes notebooks/finetune_mert.ipynb. Edit the cells here, then re-run."""
import json
from pathlib import Path
MD, PY = "markdown", "code"
cells = [
(MD, """# Fine-tune MERT on DEAM (valence + arousal)
1. **Runtime > Change runtime type** and choose a GPU.
2. **Runtime > Run all**, and allow access to Google Drive.

Each finished fold is saved to Drive. If Colab disconnects, choose Run all again and it carries on from the next fold."""),
(PY, """import os, sys
SMOKE = bool(os.environ.get("SMOKE"))   # tiny local test, leave alone
IN_COLAB = "google.colab" in sys.modules or os.path.exists("/content")
if IN_COLAB:
    get_ipython().run_line_magic("pip", "install -q transformers==4.57.6 soxr soundfile")"""),
(PY, """# ---- settings ----
MODEL = os.environ.get("MERT_SIZE", "330m")   # "95m" or "330m"
UNFREEZE_TOP = 6       # how many of the top transformer layers to train
EPOCHS, PATIENCE = 12, 4
SONGS_PER_BATCH, WINDOWS = 8, 2   # random 5 s windows per song at each step
LR_MERT, LR_HEAD = 2e-5, 1e-3
FOLDS = [0, 1, 2, 3, 4]   # rounds already saved in Drive are reused, not repeated
SEED = 0

import glob, json, math, random, time, zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, soundfile as sf, soxr, torch
from torch import nn
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import r2_score
if IN_COLAB:
    from google.colab import drive
    if not os.path.isdir("/content/drive/MyDrive"): drive.mount("/content/drive")
    hits = [p for p in glob.glob("/content/drive/MyDrive/*/dataset.zip") if Path(p).parent.name.lower().startswith("music emotion")]
    assert hits, "dataset.zip not found in a My Drive folder starting with 'music emotion'. Has the upload finished?"
    ZIP, WORK = Path(hits[0]), Path("/content/work"); OUT = ZIP.parent / "results"
else:
    ZIP, WORK, OUT = (Path(os.environ[k]) for k in ("DEAM_ZIP", "WORK", "OUT"))
WORK.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
assert DEV == "cuda" or SMOKE, "No GPU. Use Runtime > Change runtime type."
if SMOKE: EPOCHS, FOLDS, SONGS_PER_BATCH = 1, [0], 4
print(ZIP, "| GPU:", torch.cuda.get_device_name() if DEV == "cuda" else "none")"""),
(PY, """# ---- labels, and audio decoded once to mono 24 kHz (middle 45 s) ----
SR, WIN, CLIP = 24000, 24000*5, 24000*45
z = zipfile.ZipFile(ZIP); names = z.namelist()
lab = []
for n in names:
    if "averaged per song/song_level" in n and n.endswith(".csv"):
        with z.open(n) as f: lab.append(pd.read_csv(f).rename(columns=str.strip))
Y = pd.concat(lab).set_index("song_id")[["valence_mean", "arousal_mean"]].sort_index()
assert len(Y) == 1802, len(Y)
# Fix: in this copy of DEAM, valence and arousal are swapped for the 744 songs with ids up to 1000.
# The per-second ratings show it, so check before and after correcting.
def dyn(t):
    with z.open(next(n for n in names if "averaged per song/dynamic" in n and n.endswith(f"/{t}.csv"))) as f:
        return pd.read_csv(f).rename(columns=str.strip).set_index("song_id").mean(axis=1)
dv, da = dyn("valence"), dyn("arousal"); bad = Y.index <= 1000
agree = lambda m: (Y[m].valence_mean.corr(dv) + Y[m].arousal_mean.corr(da))/2
before = agree(bad); Y.loc[bad, ["valence_mean", "arousal_mean"]] = Y.loc[bad, ["arousal_mean", "valence_mean"]].values
print(f"label fix on {bad.sum()} songs: agreement with per-second ratings {before:.2f} -> {agree(bad):.2f} (other songs {agree(~bad):.2f})")
assert agree(bad) > 0.9 and agree(~bad) > 0.9
if SMOKE: Y = Y.iloc[::45]
ids, y = Y.index.to_numpy(), Y.to_numpy(np.float32)
mp3 = {int(Path(n).stem): n for n in names if n.endswith(".mp3")}
paths = [z.extract(mp3[i], WORK) for i in ids]
cache, done = WORK/"audio.i16", WORK/"audio_len.npy"
if not (done.exists() and len(np.load(done)) == len(ids)):
    A = np.memmap(cache, np.int16, "w+", shape=(len(ids), CLIP))
    def decode(k):
        info = sf.info(paths[k]); n = 45*info.samplerate
        w, sr = sf.read(paths[k], start=max(0, (info.frames-n)//2), frames=n, dtype="float32", always_2d=True)
        w = soxr.resample(w.mean(1), sr, SR)[:CLIP]
        A[k, :len(w)] = (np.clip(w, -1, 1)*32767).astype(np.int16); return len(w)
    t = time.time()
    with ThreadPoolExecutor(4) as ex: lens = np.array(list(ex.map(decode, range(len(ids)))))
    A.flush(); np.save(done, lens); print(f"decoded in {time.time()-t:.0f}s")
A, LEN = np.memmap(cache, np.int16, "r", shape=(len(ids), CLIP)), np.load(done)
print(len(ids), "songs, shortest", round(LEN.min()/SR, 1), "s")"""),
(PY, """# ---- model ----
from transformers import AutoModel
# Revisions are pinned because MERT ships its own model code.
REPO, REV, NORM = {"95m": ("m-a-p/MERT-v1-95M", "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5", True),
                   "330m": ("m-a-p/MERT-v1-330M", "5240c2708a5acaee1007f43fb9735c7dcd0b78c9", False)}[MODEL]
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.mert, info = AutoModel.from_pretrained(REPO, revision=REV, trust_remote_code=True, output_loading_info=True)
        assert not info["missing_keys"] and not info["mismatched_keys"], info
        n, d = self.mert.config.num_hidden_layers, self.mert.config.hidden_size
        for p in self.mert.parameters(): p.requires_grad = False
        self.mert.feature_extractor._freeze_parameters()
        for l in self.mert.encoder.layers[n-UNFREEZE_TOP:]:
            for p in l.parameters(): p.requires_grad = True
        self.mix = nn.Parameter(torch.zeros(n+1))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.3), nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, 2))
    def forward(self, x):                       # x: songs, windows, samples
        b, w, s = x.shape; x = x.reshape(b*w, s)
        if NORM: x = (x - x.mean(1, keepdim=True)) / (x.var(1, keepdim=True, unbiased=False) + 1e-7).sqrt()
        hs = self.mert(x, output_hidden_states=True).hidden_states
        h = sum(a*l.mean(1).float() for a, l in zip(self.mix.softmax(0), hs))
        return self.head(h.reshape(b, w, -1).mean(1))
def windows(k, starts): return np.stack([A[k, s:s+WIN] for s in starts]).astype(np.float32)/32767
BF16 = DEV == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)   # A100 and L4 yes, T4 no
def amp(): return torch.autocast("cuda", dtype=torch.bfloat16 if BF16 else torch.float16, enabled=DEV == "cuda")
@torch.no_grad()
def predict(net, idx):
    net.eval(); out = []
    for k in idx:
        x = torch.from_numpy(windows(k, range(0, LEN[k]-WIN+1, WIN)))[None].to(DEV)
        with amp(): out.append(net(x).float().cpu().numpy()[0])
    return np.array(out)
r2 = lambda t, p: r2_score(t, p, multioutput="raw_values")"""),
(PY, """# ---- train one fold: early stopping uses a validation slice of the training songs, never the test songs ----
def drop(path):   # empty the file first so the deleted copy takes no space in Drive's bin
    if path.exists(): open(path, "wb").close(); path.unlink()
def run_fold(f, tr_all, te, ck):
    torch.manual_seed(SEED+f); np.random.seed(SEED+f); random.seed(SEED+f)
    tr, va = train_test_split(tr_all, test_size=0.1, random_state=SEED)
    mu, sd = y[tr].mean(0), y[tr].std(0); T = torch.from_numpy((y-mu)/sd)
    net = Net().to(DEV)
    body = [p for p in net.mert.parameters() if p.requires_grad]
    groups = [{"params": body, "lr": LR_MERT}, {"params": [net.mix, *net.head.parameters()], "lr": LR_HEAD}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = EPOCHS*math.ceil(len(tr)/SONGS_PER_BATCH); warm = max(1, steps//10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s+1)/warm, 0.5*(1+math.cos(math.pi*min(1, s/steps)))))
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda" and not BF16)
    best, state, wait, first = -9, None, 0, 0
    names = {n for n, q in net.named_parameters() if q.requires_grad}     # frozen weights never change, so they are not saved
    part = lambda: {n: q.detach().cpu().clone() for n, q in net.named_parameters() if n in names}
    if ck.exists() and ck.stat().st_size:
        try:
            c = torch.load(ck, map_location="cpu", weights_only=True)
            net.load_state_dict(c["now"], strict=False); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); scaler.load_state_dict(c["scaler"])
            best, state, wait, first = c["best"], c["state"], c["wait"], c["ep"]+1; print(f"fold {f}: resuming after pass {first}")
        except Exception as e: raise RuntimeError(f"Checkpoint {ck} could not be read. Delete it to restart this fold.") from e
    for ep in range(first, EPOCHS):
        if wait >= PATIENCE: break
        np.random.seed(1000*(SEED+f)+ep); torch.manual_seed(1000*(SEED+f)+ep)
        net.train(); t = time.time(); tot = 0; order = np.random.permutation(tr)
        for i in range(0, len(order), SONGS_PER_BATCH):
            b = order[i:i+SONGS_PER_BATCH]
            x = torch.from_numpy(np.stack([windows(k, np.random.randint(0, LEN[k]-WIN+1, WINDOWS)) for k in b])).to(DEV)
            with amp(): p = net(x)
            loss = nn.functional.mse_loss(p.float(), T[b].to(DEV))
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_([q for g in opt.param_groups for q in g["params"]], 1.0)
            scaler.step(opt); scaler.update(); sched.step(); tot += loss.item()*len(b)
        v = r2(y[va], predict(net, va)*sd+mu); s = v.mean()
        print(f"fold {f} epoch {ep+1}: train loss {tot/len(tr):.3f} | validation R2 valence {v[0]:.3f} arousal {v[1]:.3f} | {time.time()-t:.0f}s", flush=True)
        if s > best: best, wait, state = s, 0, part()
        else:
            wait += 1
        torch.save({"now": part(), "state": state, "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(), "best": float(best), "wait": wait, "ep": ep}, ck)
    left = net.load_state_dict(state, strict=False); assert not left.unexpected_keys; return predict(net, te)*sd+mu"""),
(PY, """# ---- run, using the same 5 folds as the local experiments ----
tag = f"{MODEL}_top{UNFREEZE_TOP}_lr{LR_MERT:g}_ep{EPOCHS}_seed{SEED}_fixedlabels" + ("_smoke" if SMOKE else ""); scores = []
for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(ids)):
    if f not in FOLDS: continue
    path = OUT/f"{tag}_fold{f}.csv"
    if not path.exists():
        ck = OUT/f"{tag}_fold{f}.ckpt"; p = run_fold(f, tr, te, ck)
        pd.DataFrame({"song_id": ids[te], "valence": p[:, 0], "arousal": p[:, 1]}).to_csv(path, index=False)
        drop(ck); torch.cuda.empty_cache()
    d = pd.read_csv(path).set_index("song_id"); scores.append(r2(Y.loc[d.index], d))
    print(f"== fold {f} TEST R2 valence {scores[-1][0]:.3f} arousal {scores[-1][1]:.3f}")
S = np.array(scores)
print(f"\\nFINE-TUNED {MODEL}: valence {S[:,0].mean():.3f} +- {S[:,0].std():.3f} | arousal {S[:,1].mean():.3f} +- {S[:,1].std():.3f}")
BASE = np.array([[.585,.608,.620,.598,.623], [.809,.827,.821,.804,.782]])[:, FOLDS]   # frozen MERT-330M + ridge, same folds, corrected labels
print(f"TO BEAT on these folds, frozen 330m + ridge: valence {BASE[0].mean():.3f} | arousal {BASE[1].mean():.3f}")
print("Predictions saved in", OUT)"""),
(PY, """# ---- all done: save to Drive, then shut the GPU down so it stops using units ----
if IN_COLAB:
    (OUT/f"{tag}_summary.txt").write_text("\\n".join(f"fold {f}: valence {a:.3f} arousal {b:.3f}" for f, (a, b) in zip(FOLDS, S)))
    drive.flush_and_unmount(); print("Saved. Shutting the GPU down."); time.sleep(5)
    from google.colab import runtime
    runtime.unassign()"""),
]
nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": [{"id": f"c{i}", "cell_type": k, "metadata": {}, "source": s.splitlines(True), **({"outputs": [], "execution_count": None} if k == PY else {})} for i, (k, s) in enumerate(cells)]}
for k, s in cells:
    if k == PY: compile(s, "cell", "exec")
Path("notebooks/finetune_mert_v2_fixed_labels.ipynb").write_text(json.dumps(nb, indent=1)); print("wrote", len(cells), "cells")
