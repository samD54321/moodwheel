"""Checks that stopping after pass 1 and resuming gives the same result as an unbroken run. CPU, tiny data, small MERT."""
import json, os, sys, tempfile
from pathlib import Path
nb, z, w = sys.argv[1:4]
os.environ.update(SMOKE="1", MERT_SIZE="95m", DEAM_ZIP=z, WORK=w+"/work", OUT=w+"/resume")
import numpy as np, torch; torch.set_num_threads(6)
g = {"__name__": "__main__"}; code = ["".join(c["source"]) for c in json.load(open(nb))["cells"] if c["cell_type"] == "code"]
for c in code[:-1]: exec(c, g)
tr, te = np.arange(12), np.arange(12, 16); g["y"][:] = g["y"]; d = Path(tempfile.mkdtemp(dir=w)); real = torch.save
g["EPOCHS"] = 2; a = g["run_fold"](0, tr, te, d/"a.ckpt")
class Stop(Exception): pass
def once(o, p): real(o, p); raise Stop
torch.save = once
try: g["run_fold"](0, tr, te, d/"b.ckpt")
except Stop: print("stopped after pass 1, checkpoint MB", round((d/"b.ckpt").stat().st_size/1e6))
torch.save = real; b = g["run_fold"](0, tr, te, d/"b.ckpt"); print("max difference", np.abs(a-b).max(), "SAME" if np.allclose(a, b, atol=1e-3) else "DIFFERENT")
g["drop"](d/"a.ckpt"); g["drop"](d/"b.ckpt"); print("checkpoints removed", not list(d.iterdir()))
