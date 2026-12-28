"""PMEmo .lrc files -> plain words. Keeps each song's whole lyrics, and separately only the lines sung during the chorus clip."""
import re
from pathlib import Path
import pandas as pd
R = Path("data/raw/pmemo/PMEmo2019"); T = re.compile(r"\[(\d+):(\d+(?:[.:]\d+)?)\]"); sec = lambda s: sum(float(x)*60**k for k, x in enumerate(reversed(str(s).split(":"))))
def read(p):
    b = p.read_bytes()
    for enc in ("utf-8-sig", "gb18030", "latin-1"):
        try: s = b.decode(enc); break
        except UnicodeDecodeError: pass
    out = []
    for line in s.splitlines():
        ts = T.findall(line); w = re.sub(r"\[[^\]]*\]", "", line).strip()
        if w and not re.match(r"^(作词|作曲|编曲|lyrics? by|composed? by|written by|artist|title|album|by)\s*[:：]|^(作词|作曲|编曲)", w, re.I): out += [(int(m)*60+float(x.replace(":", ".")), w) for m, x in ts] or [(None, w)]
    return out
def table():
    M = pd.read_csv(R/"metadata.csv").set_index("musicId"); rows = []
    for p in (R/"lyrics").glob("*.lrc"):
        i = int(p.stem)
        if i not in M.index: continue
        L = read(p); L.sort(key=lambda x: x[0] or 0); a, b = sec(M.chorus_start_time[i]), sec(M.chorus_end_time[i]); tt = [t for t, _ in L]
        ch = [w for k, (t, w) in enumerate(L) if t is not None and t < b and (tt[k+1] if k+1 < len(L) and tt[k+1] is not None else t+5) > a]
        rows.append(dict(id=i, full="\n".join(w for _, w in L), chorus="\n".join(ch)))
    return pd.DataFrame(rows).set_index("id").sort_index()
if __name__ == "__main__":
    d = table(); n = d.full.str.split().str.len(); c = d.chorus.str.split().str.len(); asc = d.full.map(lambda s: sum(ch.isascii() for ch in s)/max(1, len(s)))
    lab = pd.read_csv(R/"annotations/static_annotations.csv").musicId
    print("lyrics files", len(list((R/"lyrics").glob("*.lrc"))), "matched", len(d), "rated", d.index.isin(lab).sum()); print("words full", n.describe()[["min","25%","50%","max"]].tolist(), "chorus", c.describe()[["min","25%","50%","max"]].tolist())
    print("under 20 words", (n < 20).sum(), "| under 5 chorus words", (c < 5).sum(), "| mostly non-English letters", (asc < .8).sum()); sw = d.full.str.lower().str.split().map(lambda w: sum(x in {"the","you","i","and","a","to","me","my","in","it"} for x in w)/max(1, len(w))); print("likely not English", ((sw < .1) & (n >= 20)).sum())
