"""Score every added song again with the current model. Stop the server first.  uv run python app/rescore.py"""
import json, subprocess, tempfile
from pathlib import Path
import server as S
L = S.mine()
for s in L:
    with tempfile.TemporaryDirectory() as d:
        w = Path(d)/"a.wav"; subprocess.run(["ffmpeg","-v","error","-i",str(S.MINE/s["file"]),"-vn",str(w)], check=True); v, a, c, u = S.predict(w)
    S.SOUND.mkdir(exist_ok=True); S.np.save(S.SOUND/f"{s['id']}.npy", u); old = s["v"], s["a"]; s.pop("path", None); s["v"], s["a"], s["curve"] = round(v, 2), round(a, 2), c.T.tolist(); print(s["title"], old, "->", (s["v"], s["a"]), len(c), "seconds", flush=True)
S.INDEX.write_text(json.dumps(L, ensure_ascii=False))
