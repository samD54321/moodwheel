"""Local music-by-emotion app, only reachable from this computer.  uv run python app/server.py  ->  http://localhost:8765"""
import functools, hashlib, json, os, re, subprocess, sys, tempfile, threading, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote
import numpy as np
APP = Path(__file__).resolve().parent; ROOT = APP.parent; PORT = int(os.environ.get("PORT", 8765))
AUDIO = ROOT/"data/raw/deam/DEAM_audio/MEMD_audio"; POP = ROOT/"data/raw/pmemo/PMEmo2019/chorus"; MINE = ROOT/"data/my_songs"; INDEX = MINE/"index.json"
TYPES = {".mp3":"audio/mpeg", ".m4a":"audio/mp4", ".wav":"audio/wav", ".flac":"audio/flac", ".ogg":"audio/ogg"}
MAX = 200*1024*1024; lock = threading.Lock(); model = None
MODEL = next((p for p in [ROOT/f"models/mert2fs{k}_ridge.npz" for k in ("_all", "_both", "_merge", "")] if p.exists()), None)   # the one trained on most data that you have
def library():   # only songs whose audio is on this computer; the app also works with none
    f = APP/"library.json"; have = {p.stem for p in AUDIO.glob("*.mp3")} | {"p"+p.stem for p in POP.glob("*.mp3")}
    return [s for s in json.loads(f.read_text()) if s["id"] in have] if f.exists() else []
@functools.lru_cache(1)
def _curves(when): return json.loads((ROOT/"data/library_curves.json").read_text())
def curves(): f = ROOT/"data/library_curves.json"; return _curves(f.stat().st_mtime) if f.exists() else {}   # made by src/library_curves.py, read once
MOVED = MINE/"moved.json"; moved = lambda: json.loads(MOVED.read_text()) if MOVED.exists() else {}   # songs you placed yourself: id -> [valence, arousal]
mine = lambda: json.loads(INDEX.read_text()) if INDEX.exists() else []
def save(path, data):   # write a copy, then swap it in, so a crash halfway leaves the old file whole
    path = path.resolve(); t = path.with_name(path.name+".tmp")
    with open(t, "w", encoding="utf-8") as f: json.dump(data, f, ensure_ascii=False); f.flush(); os.fsync(f.fileno())
    os.replace(t, path)
SOUND = MINE/"sound"; SCALE = ROOT/"models/sound_scale.npz"; EARS = (5, 8, 20)   # MERT-v2 layers that place an artist's songs closest together (src/check_similar.py)

def similar(sid, n=40):
    """Ids of the songs that sound most like this one, with a light pull towards the same mood. None if its sound was never saved."""
    f = ROOT/"data/library_sound.npz"; L = library(); M = mine(); ids, V = [], []
    if f.exists(): z = np.load(f); have = {s["id"] for s in L}; k = [i for i, x in enumerate(z["ids"]) if x in have]; ids += z["ids"][k].tolist(); V.append(z["sound"][k])
    own = [s["id"] for s in M if (SOUND/f"{s['id']}.npy").exists()]
    if own: ids += own; V.append(np.stack([np.load(SOUND/f"{i}.npy") for i in own]))
    if sid not in ids: return None
    V = np.concatenate(V).astype(np.float32); at = {s["id"]: (s["v"], s["a"]) for s in L+M} | {k: tuple(v) for k, v in moved().items()}; P = np.array([at[i] for i in ids]); q = ids.index(sid)
    score = V@V[q] - .05*np.linalg.norm(P-P[q], axis=1); key = {x["id"]: (x["title"].lower(), x["artist"].lower()) if x["title"] else x["id"] for x in L+M}; seen, out = {key[sid]}, []
    for i in np.argsort(-score):   # a library can hold the same song twice
        if key[ids[i]] not in seen: seen.add(key[ids[i]]); out.append(ids[i])
        if len(out) == n: break
    return out

def predict(path):
    """(valence, arousal, curve, sound). MERT-v2 hears up to 6 minutes at once. The ridge is linear, so scoring each second and averaging gives the song's score."""
    global model
    sys.path.insert(0, str(ROOT/"src"))
    import torch, mert2_features as M, mood_curve as C
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if model is None:
        m, info = M.AutoModel.from_pretrained(M.REPO, revision=M.REV, trust_remote_code=True, output_loading_info=True)
        assert not info["missing_keys"] and not info["mismatched_keys"], info
        model = m.eval().to(dev)
    r = np.load(MODEL); y, sr = M.sf.read(path, dtype="float32", always_2d=True); y = M.soxr.resample(y.mean(1), sr, M.SR).astype(np.float32)
    e = np.concatenate([C.seconds(model, x, dev, (*r["layer"], *EARS)) for x in np.array_split(y, -(-len(y)//(360*M.SR)))]).astype(np.float64)
    if dev == "mps": torch.mps.empty_cache()
    c = np.stack([(e[:, t]-r[f"{k}_mean"])/r[f"{k}_scale"] @ r[f"{k}_coef"] + r[f"{k}_intercept"][0] for t, k in enumerate(("valence","arousal"))], 1)
    if "loud_coef" in r:   # energetic songs lean on a second valence score that has learnt from angry music
        lo, hi = r["loud_fade"]; g = np.clip((c[:, 1].mean()-lo)/(hi-lo), 0, 1); c[:, 0] += g*((e[:, 0]-r["loud_mean"])/r["loud_scale"] @ r["loud_coef"] + r["loud_intercept"][0] - c[:, 0])
    k = np.load(SCALE); u = (e[:, 2:].mean(0)-k["mean"])/k["scale"]; u /= np.linalg.norm(u, axis=1, keepdims=True); u = (u/3**.5).ravel().astype(np.float16)   # unit length, so a dot product is the average cosine
    assert np.isfinite(c).all() and np.isfinite(u).all(); return *c.mean(0).tolist(), c.round(2), u

def add(data, filename):
    ext = Path(filename).suffix.lower()
    if ext not in TYPES: raise ValueError("Use an mp3, m4a, wav, flac or ogg file.")
    h = hashlib.sha256(data).hexdigest(); old = next((s for s in mine() if s.get("hash") == h), None)
    if old: return dict(old, again=True)
    MINE.mkdir(parents=True, exist_ok=True); sid = "my-"+uuid.uuid4().hex[:10]; f = MINE/(sid+ext); f.write_bytes(data)
    try:
        q = subprocess.run(["ffprobe","-v","error","-show_entries","format=duration:format_tags","-of","json",str(f)], capture_output=True, text=True)
        fmt = json.loads(q.stdout or "{}").get("format", {}); sec = float(fmt.get("duration", 0)); tags = {k.lower(): v for k, v in fmt.get("tags", {}).items()}
        if sec < 5: raise ValueError("That file has no readable audio, or is shorter than 5 seconds.")
        with tempfile.TemporaryDirectory() as d:
            w = Path(d)/"a.wav"
            if subprocess.run(["ffmpeg","-v","error","-i",str(f),"-vn",str(w)], capture_output=True).returncode: raise ValueError("Couldn't read the audio in that file.")
            with lock: v, a, c, u = predict(w)
        s = dict(id=sid, title=tags.get("title") or Path(filename).stem, artist=tags.get("artist",""), genre=tags.get("genre",""), sec=round(sec), v=round(v,2), a=round(a,2), mine=True, file=f.name, hash=h, curve=c.T.tolist())
        SOUND.mkdir(exist_ok=True); np.save(SOUND/f"{sid}.npy", u)
        with lock: L = mine(); L.append(s); save(INDEX, L)
        return s
    except Exception: f.unlink(missing_ok=True); raise

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def out(self, code, body=b"", ctype="application/json", **h):
        if not isinstance(body, bytes): body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        for k, v in h.items(): self.send_header(k.replace("_","-"), v)
        self.end_headers(); self.wfile.write(body)
    def local(self):   # refuse other websites reaching in through the browser
        if self.headers.get("Host") in (f"localhost:{PORT}", f"127.0.0.1:{PORT}"): return True
        self.close_connection = True; self.out(403, {"error":"Local use only."}); return False
    def do_GET(self):
        if not self.local(): return
        p = unquote(self.path.split("?")[0])
        if p == "/": return self.out(200, (APP/"index.html").read_bytes(), "text/html; charset=utf-8", Cache_Control="no-store")
        if p == "/api/songs": return self.out(200, library()+[{k: v for k, v in s.items() if k not in ("curve","path")} for s in mine()], Cache_Control="no-store")
        if p == "/api/moved": return self.out(200, moved(), Cache_Control="no-store")
        if c := re.fullmatch(r"/api/curve/(p?\d+|my-[0-9a-f]{10})", p):   # energy and valence for each second of one song
            q = next((s.get("curve") for s in mine() if s["id"] == c[1]), None) if c[1].startswith("my-") else curves().get(c[1])
            return self.out(200, dict(v=q[0], a=q[1]), Cache_Control="no-store") if q else self.out(404, {"error":"No curve for this song."})
        if c := re.fullmatch(r"/api/similar/(p?\d+|my-[0-9a-f]{10})", p):
            q = similar(c[1]); return self.out(200, q, Cache_Control="no-store") if q is not None else self.out(404, {"error":"No sound saved for this song. Run app/rescore.py once."})
        m = re.fullmatch(r"/audio/(p?\d+|my-[0-9a-f]{10})", p)
        f = m and (AUDIO/f"{m[1]}.mp3" if m[1].isdigit() else POP/f"{m[1][1:]}.mp3" if m[1][0] == "p" else next(iter(MINE.glob(m[1]+".*")), None))
        if not f or not f.exists(): return self.out(404, {"error":"Not found."})
        n = f.stat().st_size; a, b, code = 0, n-1, 200; r = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range",""))
        if r and (r[1] or r[2]):
            a, b = (int(r[1]), min(int(r[2] or n-1), n-1)) if r[1] else (max(0, n-int(r[2])), n-1); code = 206
            if a > b: return self.out(416, b"", Content_Range=f"bytes */{n}")
        self.send_response(code); self.send_header("Content-Type", TYPES[f.suffix]); self.send_header("Accept-Ranges","bytes"); self.send_header("Content-Length", str(b-a+1))
        if code == 206: self.send_header("Content-Range", f"bytes {a}-{b}/{n}")
        self.end_headers(); left = b-a+1
        try:
            with open(f,"rb") as fh:
                fh.seek(a)
                while left and (c := fh.read(min(left, 1<<16))): self.wfile.write(c); left -= len(c)
        except (BrokenPipeError, ConnectionResetError): self.close_connection = True
    def do_POST(self):
        if not self.local(): return
        n = int(self.headers.get("Content-Length") or 0); name = unquote(self.headers.get("X-Filename",""))
        if self.path == "/api/remove":   # only ever touches the app's own copy in data/my_songs
            if self.headers.get("X-Song") is None: self.close_connection = True; return self.out(400, {"error":"No song given."})
            with lock:
                L = mine(); s = next((s for s in L if s["id"] == self.headers["X-Song"]), None)
                if s: save(INDEX, [x for x in L if x is not s]); (MINE/Path(s["file"]).name).unlink(missing_ok=True); (SOUND/f"{s['id']}.npy").unlink(missing_ok=True); q = moved(); q.pop(s["id"], None) and save(MOVED, q)
            return self.out(200 if s else 404, {"removed": bool(s)})
        if self.path == "/api/move":   # X-Place "valence,arousal" puts a song there; empty takes it back
            sid, at = self.headers.get("X-Song",""), self.headers.get("X-Place",""); self.close_connection = True
            m = re.fullmatch(r"(\d\.\d{1,2}),(\d\.\d{1,2})", at); at = m and [float(m[1]), float(m[2])]
            if not re.fullmatch(r"p?\d{1,9}|my-[0-9a-f]{10}", sid) or (self.headers.get("X-Place") and not (at and all(1 <= x <= 9 for x in at))): return self.out(400, {"error":"That isn't a place on the wheel."})
            with lock:
                q = moved(); q.pop(sid, None)
                if at: q[sid] = at
                MINE.mkdir(parents=True, exist_ok=True); save(MOVED, q)
            return self.out(200, q)
        if self.path != "/api/add" or not name or not 0 < n <= MAX:
            self.close_connection = True; return self.out(400, {"error":"Send one audio file under 200 MB."})
        data = self.rfile.read(n)
        try: self.out(200, {k: v for k, v in add(data, name).items() if k not in ("curve","path")})
        except ValueError as e: self.out(400, {"error": str(e)})
        except Exception as e: print("add failed:", repr(e), flush=True); self.out(500, {"error":"The model couldn't process that song. Details are in the terminal."})
class Remote(H):
    """For showing someone through a tunnel: they can browse and play, but not add or remove songs. Anyone with the link can open it."""
    def local(self): return True
    def do_GET(self):
        if self.path.split("?")[0] == "/": return self.out(200, (APP/"index.html").read_bytes().replace(b"</head>", b"<meta name=robots content=noindex><style>#add,#folder,.rm,#move{display:none!important}</style></head>"), "text/html; charset=utf-8", Cache_Control="no-store")
        super().do_GET()
    def do_POST(self): self.close_connection = True; self.out(403, {"error":"Adding and removing songs only works on the computer running the app."})
TRAINED = {"_all":"DEAM, PMEmo and MERGE", "_both":"DEAM and PMEmo", "_merge":"DEAM and MERGE, the published model", "":"DEAM only"}
def which(): return f"Model: {MODEL.name} (trained on {TRAINED[MODEL.stem.removeprefix('mert2fs').removesuffix('_ridge')]})" if MODEL else "No model found in models/, so songs can't be added."
if __name__ == "__main__":
    print(which(), flush=True)
    if "--remote" in sys.argv:   # then: cloudflared tunnel --url http://127.0.0.1:8766
        threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", PORT+1), Remote).serve_forever, daemon=True).start(); print(f"Play-only version for a tunnel on port {PORT+1}", flush=True)
    print(f"Open http://localhost:{PORT}", flush=True); ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
