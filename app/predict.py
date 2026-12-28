"""Valence and arousal (1-9) of audio files.  uv run python app/predict.py song.mp3 [more files]"""
import math, subprocess, sys, tempfile
from pathlib import Path
import server as S
MOODS = "happy excited tense uneasy sad melancholy calm content".split()
if sys.argv[1:]: print(S.which(), file=sys.stderr)
for f in sys.argv[1:] or sys.exit(__doc__):
    with tempfile.TemporaryDirectory() as d:
        w = Path(d)/"a.wav"
        if subprocess.run(["ffmpeg","-v","error","-i",f,"-vn",str(w)]).returncode: print(f"{f}: couldn't read it"); continue
        v, a, *_ = S.predict(w)
    mood = "unclear" if math.hypot(v-5, a-5) < .5 else MOODS[int(math.degrees(math.atan2(a-5, v-5)) % 360//45)]
    print(f"{Path(f).name}: valence {v:.2f}, arousal {a:.2f} ({mood})")
