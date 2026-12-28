"""Writes notebooks/finetune_mert2.ipynb (MERT-v2 + LoRA, starting exactly at the frozen model). Edit here, then re-run."""
import json
from pathlib import Path
MD, PY = "markdown", "code"
cells = [
(MD, """# Fine-tune MERT-v2 gently (LoRA) on DEAM + PMEmo, round 0
Starts exactly at the frozen model + ridge. Pass 0 is that starting point, so training only counts if it beats it on validation songs.
Needs `dataset.zip` and `pmemo_for_colab.zip` in the Drive folder "music emotion project"."""),
(PY, """import os, sys
SMOKE = bool(os.environ.get("SMOKE")); IN_COLAB = os.path.exists("/content")
if IN_COLAB:
    import subprocess; subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6", "soxr", "soundfile"], check=True)
import glob, json, math, random, time, zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, soundfile as sf, soxr, torch
from torch import nn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
RANK, EPOCHS, PATIENCE, BATCH, MICRO, LR_LORA, LR_HEAD, SEED = 8, 10, 3, 8, 4, 1e-4, 2e-5, 0
if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 20e9: MICRO = 2
if SMOKE: MICRO, BATCH = 1, 2
DEEP = os.environ.get("LORA_ON", "qv")     # which parts get LoRA: qv = attention query+value
if IN_COLAB:
    HOME = next(Path(p).parent for p in glob.glob("/content/drive/MyDrive/*/dataset.zip") if Path(p).parent.name.lower().startswith("music emotion"))
    ZD, ZP, WORK, OUT = HOME/"dataset.zip", HOME/"pmemo_for_colab.zip", Path("/content/work"), HOME/"results"
else: ZD, ZP, WORK, OUT = (Path(os.environ[k]) for k in ("DEAM_ZIP", "PMEMO_ZIP", "WORK", "OUT"))
WORK.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else ("mps" if SMOKE and torch.backends.mps.is_available() else "cpu"); assert DEV == "cuda" or SMOKE, "No GPU"
TAG = f"mert2_lora{RANK}{DEEP}_seed{SEED}_round0" + ("_smoke" if SMOKE else "")
def say(*a):
    s = time.strftime("%H:%M:%S ")+" ".join(map(str, a)); print(s, flush=True)
    with open(OUT/f"{TAG}_log.txt", "a") as f: f.write(s+"\\n")
say("GPU:", torch.cuda.get_device_name() if DEV == "cuda" else DEV)"""),
(PY, """# ---- songs, ratings (already corrected, 1-9 scale) and the fixed split ----
SR, CLIP = 24000, 24000*45
zp, zd = zipfile.ZipFile(ZP), zipfile.ZipFile(ZD); SPLIT = json.loads(zp.read("split.json")); L = SPLIT["layers"]
T = pd.read_csv(zp.open("labels.csv")).set_index(["set", "id"]); mp3 = {int(Path(n).stem): n for n in zd.namelist() if n.endswith(".mp3")}
part = {k: [(d, i) for d in ("deam", "pmemo") for i in (SPLIT[d][k][:4] if SMOKE else SPLIT[d][k])] for k in ("train", "val", "test")}
keys = sum(part.values(), []); at = {k: i for i, k in enumerate(keys)}; assert len(at) == len(keys); y = T.loc[keys].values.astype(np.float32)
IX = {k: np.array([at[s] for s in v]) for k, v in part.items()}
paths = [zd.extract(mp3[i], WORK/"deam") if d == "deam" else zp.extract(f"chorus/{i}.mp3", WORK/"pmemo") for d, i in keys]
def load(p):   # middle 45 s, same as everywhere else in the project
    q = sf.info(p); n = 45*q.samplerate; w, sr = sf.read(p, start=max(0, (q.frames-n)//2), frames=n, dtype="float32", always_2d=True)
    return (np.clip(soxr.resample(w.mean(1), sr, SR)[:CLIP], -1, 1)*32767).round().astype(np.int16)   # 16-bit to halve memory
wav = lambda x: torch.from_numpy(x.astype(np.float32)/32767)
t = time.time()
M = np.memmap(WORK/f"audio{'_smoke' if SMOKE else ''}.i16", np.int16, "w+", shape=(len(paths), CLIP))   # on disk: too big for a T4 machine's memory
def put(k): w = load(paths[k]); M[k, :len(w)] = w; return len(w)
with ThreadPoolExecutor(2) as ex: LEN = list(ex.map(put, range(len(paths))))
M.flush(); A = [M[k, :n] for k, n in enumerate(LEN)]
say(len(A), "songs decoded in", round(time.time()-t), "s |", {k: len(v) for k, v in IX.items()})"""),
(PY, """# ---- frozen MERT-v2 features, and the ridge model fine-tuning starts from ----
from transformers import AutoModel
mert, info = AutoModel.from_pretrained("m-a-p/MERT-v2-FullSong", revision="2c4d36a053fa7c7c3f94a681c829b33f1994eb2e", trust_remote_code=True, output_loading_info=True)   # this revision's code was reviewed
assert not info["missing_keys"] and not info["mismatched_keys"], info
mert = mert.to(DEV).eval(); BF16 = DEV == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16 if BF16 else torch.float16, enabled=DEV == "cuda")
def feats(x):   # x: songs, samples -> average over time of layer L[0] (valence) and L[1] (arousal)
    h = mert(x, output_hidden_states=True).hidden_states; return torch.stack([h[l].float().mean(1) for l in L], 1)
@torch.no_grad()
def allfeats(idx): 
    out = []
    for i in idx:
        with amp(): out.append(feats(wav(A[i])[None].to(DEV))[0].float().cpu().numpy())
    return np.stack(out)
r2 = lambda t, p: r2_score(t, p, multioutput="raw_values")
def report(p, idx):   # valence and arousal R2 for each dataset
    d = np.array([keys[i][0] == "deam" for i in idx]); return np.r_[r2(y[idx][d], p[d]), r2(y[idx][~d], p[~d])]
fmt = lambda r: f"DEAM {r[0]:.3f}/{r[1]:.3f} PMEmo {r[2]:.3f}/{r[3]:.3f} mean {r.mean():.4f}"
t = time.time(); F = {k: allfeats(v) for k, v in IX.items()}; say("frozen features in", round(time.time()-t), "s")
SC = [StandardScaler().fit(F["train"][:, t]) for t in range(2)]; RG = [Ridge(1000).fit(SC[t].transform(F["train"][:, t]), y[IX["train"], t]) for t in range(2)]
FZ = {k: np.column_stack([RG[t].predict(SC[t].transform(F[k][:, t])) for t in range(2)]) for k in F}
say("frozen, validation:", fmt(report(FZ["val"], IX["val"])));  say("frozen on this GPU, test:", fmt(report(FZ["test"], IX["test"])), "| measured on the Mac:", SPLIT["frozen"]["without validation songs"])
if not SMOKE: assert np.abs(report(FZ["test"], IX["test"])-np.r_[SPLIT["frozen"]["without validation songs"]["deam"], SPLIT["frozen"]["without validation songs"]["pmemo"]]).max() < .01, "Frozen scores differ from the Mac: stop and check\""""),
(PY, """# ---- LoRA: small trainable add-ons that start at zero effect; the head starts at the ridge solution ----
class LoRA(nn.Module):
    def __init__(self, base, r):
        super().__init__(); self.base = base; self.a = nn.Parameter(torch.randn(r, base.in_features, device=DEV)/math.sqrt(base.in_features)); self.b = nn.Parameter(torch.zeros(base.out_features, r, device=DEV)); self.drop = nn.Dropout(.1)
    def forward(self, x): return self.base(x)+2*(self.drop(x)@self.a.T@self.b.T)
torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
for p in mert.parameters(): p.requires_grad = False
for b in mert.layers:
    b.attn.query_proj = LoRA(b.attn.query_proj, RANK); b.attn.value_proj = LoRA(b.attn.value_proj, RANK)
    if DEEP == "qvf": b.ffn1.w_2 = LoRA(b.ffn1.w_2, RANK); b.ffn2.w_2 = LoRA(b.ffn2.w_2, RANK)
class Head(nn.Module):
    def __init__(self):
        super().__init__(); f = lambda x: torch.tensor(np.stack(x), dtype=torch.float32, device=DEV)
        self.register_buffer("m", f([s.mean_ for s in SC])); self.register_buffer("s", f([s.scale_ for s in SC])); self.w = nn.Parameter(f([g.coef_ for g in RG])); self.c = nn.Parameter(f([np.float32(g.intercept_) for g in RG]))
    def forward(self, h): return (((h-self.m)/self.s)*self.w).sum(-1)+self.c
head = Head(); lora = [p for p in mert.parameters() if p.requires_grad]; say("trainable parameters:", sum(p.numel() for p in [*lora, *head.parameters()]))
@torch.no_grad()
def predict(idx):
    mert.eval(); return np.concatenate([head(torch.from_numpy(allfeats([i])).to(DEV)).cpu().numpy() for i in idx])
p0 = predict(IX["val"]); say("start equals frozen model: max difference", np.abs(p0-FZ["val"]).max().round(4)); assert np.abs(p0-FZ["val"]).max() < .02"""),
(PY, """# ---- train; validation songs decide when to stop, test songs are scored once at the end ----
opt = torch.optim.AdamW([{"params": lora, "lr": LR_LORA, "weight_decay": .01}, {"params": head.parameters(), "lr": LR_HEAD, "weight_decay": 0.}])
EP = 1 if SMOKE else EPOCHS; tr = IX["train"]; steps = EP*math.ceil(len(tr)/BATCH); warm = max(1, steps//10)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s+1)/warm, .5*(1+math.cos(math.pi*min(1, s/steps))))); scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda" and not BF16)
grab = lambda: {n: p.detach().cpu().clone() for m, pre in ((mert, "mert."), (head, "head.")) for n, p in ((pre+n, p) for n, p in m.named_parameters() if p.requires_grad)}
sd = torch.tensor(y[tr].std(0), device=DEV); best, state, wait, bestep = report(p0, IX["val"]).mean(), grab(), 0, 0; hist = []
for ep in range(EP):
    t = time.time(); mert.train(); tot = 0; order = np.random.permutation(tr)
    for i in range(0, len(order), BATCH):
        b = order[i:i+BATCH]; opt.zero_grad(set_to_none=True)
        for j in range(0, len(b), MICRO):   # random 25-45 s crops, one length per small group
            q = b[j:j+MICRO]; n = min(int(np.random.uniform(*((5, 6) if SMOKE else (25, 45)))*SR), min(len(A[k]) for k in q)); x = np.stack([A[k][(s := np.random.randint(0, len(A[k])-n+1)):s+n] for k in q])
            with amp(): h = feats(wav(x).to(DEV))
            loss = (((head(h)-torch.from_numpy(y[q]).to(DEV))/sd)**2).mean()*len(q)/len(b); scaler.scale(loss).backward(); tot += loss.item()*len(b)
        scaler.unscale_(opt); nn.utils.clip_grad_norm_([*lora, *head.parameters()], 1.); scaler.step(opt); scaler.update(); sched.step()
    r = report(predict(IX["val"]), IX["val"]); hist.append(r.tolist()); better = r.mean() > best
    say(f"pass {ep+1}: train loss {tot/len(tr):.3f} | validation {fmt(r)} | {time.time()-t:.0f}s", "<- best so far" if better else "")
    if better: best, state, wait, bestep = r.mean(), grab(), 0, ep+1; torch.save(state, OUT/f"{TAG}_weights.pt")
    else:
        wait += 1
        if wait >= PATIENCE: break
own = {**{"mert."+n: p for n, p in mert.named_parameters()}, **{"head."+n: p for n, p in head.named_parameters()}}
with torch.no_grad():
    for n, v in state.items(): own[n].copy_(v.to(DEV))
P = predict(IX["test"]); te = IX["test"]; d = np.array([keys[i][0] == "deam" for i in te]); rng = np.random.default_rng(0)
say("kept pass", bestep); say("FINE-TUNED test:", fmt(report(P, te))); say("FROZEN test:    ", fmt(report(FZ["test"], te))); say("average of the two:", fmt(report((P+FZ["test"])/2, te)))
g = ((FZ["test"]-y[te])**2-(P-y[te])**2)
for name, m in (("DEAM", d), ("PMEmo", ~d)):
    q = g[m]/y[te][m].var(0); c = np.percentile([q[rng.integers(0, len(q), len(q))].mean(0) for _ in range(3000)], [2.5, 97.5], axis=0).round(3); say(f"{name} R2 gain: valence {q[:,0].mean():+.3f} {c[:,0].tolist()} arousal {q[:,1].mean():+.3f} {c[:,1].tolist()}")
pd.DataFrame(dict(set=[keys[i][0] for i in te], id=[keys[i][1] for i in te], v=P[:,0], a=P[:,1], frozen_v=FZ["test"][:,0], frozen_a=FZ["test"][:,1], true_v=y[te][:,0], true_a=y[te][:,1])).to_csv(OUT/f"{TAG}_test.csv", index=False); say("DONE")"""),
]
for k, s in cells:
    if k == PY: compile(s, "cell", "exec")
nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "cells": [{"id": f"c{i}", "cell_type": k, "metadata": {}, "source": s.splitlines(True), **({"outputs": [], "execution_count": None} if k == PY else {})} for i, (k, s) in enumerate(cells)]}
Path("notebooks/finetune_mert2.ipynb").write_text(json.dumps(nb, indent=1)); Path("notebooks/finetune_mert2.py").write_text("\n\n".join(s for k, s in cells if k == PY)); print("ok")
