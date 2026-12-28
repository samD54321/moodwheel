import sys, json, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
root = Path(sys.argv[1])
frames = []
for f in sorted((root/"DEAM_Annotations/annotations/annotations averaged per song/song_level").glob("*.csv")):
    d = pd.read_csv(f); d.columns = d.columns.str.strip()
    print(f.name, d.shape, list(d.columns)); frames.append(d)
df = pd.concat(frames, ignore_index=True)
cols = ["valence_mean", "arousal_mean", "valence_std", "arousal_std"]
print(df[cols].describe().round(2)); print("V/A corr", round(df.valence_mean.corr(df.arousal_mean), 3))
print("dup ids", df.song_id.duplicated().sum(), "nulls", df[cols].isna().sum().sum())
audio = {int(p.stem): p for p in (root/"DEAM_audio/MEMD_audio").glob("*.mp3")}
ids = set(df.song_id.astype(int))
print("labels", len(ids), "audio", len(audio), "no audio", len(ids-set(audio)), "no label", len(set(audio)-ids))
def probe(kv):
    r = subprocess.run(["ffprobe","-v","error","-show_entries","format=duration:stream=sample_rate,channels","-of","json",str(kv[1])],capture_output=True,text=True)
    try:
        j = json.loads(r.stdout); return kv[0], float(j["format"]["duration"]), j["streams"][0]["sample_rate"], j["streams"][0]["channels"]
    except Exception: return kv[0], None, None, None
with ThreadPoolExecutor(8) as ex: a = pd.DataFrame(ex.map(probe, audio.items()), columns=["song_id","dur","sr","ch"])
print("unreadable", a.loc[a.dur.isna(),"song_id"].tolist()); print(a.dur.describe().round(1)); print("over 60s", (a.dur>60).sum(), "under 40s", (a.dur<40).sum())
print(a.groupby(["sr","ch"]).size())
hi_v, hi_a = df.valence_mean>5, df.arousal_mean>5
print("quadrants (split at 5):", {"happy/excited":int((hi_v&hi_a).sum()),"tense/angry":int((~hi_v&hi_a).sum()),"sad":int((~hi_v&~hi_a).sum()),"calm":int((hi_v&~hi_a).sum())})
