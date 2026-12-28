"""Read title/artist/album/genre/length from the mp3 tags -> data/tags.csv"""
import json, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
def tag(p):
    f = json.loads(subprocess.run(["ffprobe","-v","error","-show_entries","format=duration:format_tags","-of","json",str(p)],capture_output=True,text=True).stdout)["format"]
    t = {k.lower(): v.strip() for k, v in f.get("tags", {}).items()}
    return dict(song_id=int(p.stem), duration=float(f["duration"]), **{k: t.get(k, "") for k in ("title","artist","album","genre")})
with ThreadPoolExecutor(8) as ex: d = pd.DataFrame(ex.map(tag, Path("data/raw/deam/DEAM_audio/MEMD_audio").glob("*.mp3"))).sort_values("song_id")
d.to_csv("data/tags.csv", index=False)
