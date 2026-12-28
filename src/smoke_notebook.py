"""Runs the real notebook cells on ~40 songs, CPU only. smoke_notebook.py <notebook> <zip> <workdir>"""
import json, os, sys, time
nb, z, w = sys.argv[1:4]
os.environ.update(SMOKE="1", DEAM_ZIP=z, WORK=w+"/work", OUT=w+"/results", OMP_NUM_THREADS="4")
import torch; torch.set_num_threads(4)
g = {"__name__": "__main__"}
for i, c in enumerate(json.load(open(nb))["cells"]):
    if c["cell_type"] == "code":
        t = time.time(); exec(compile("".join(c["source"]), f"cell{i}", "exec"), g); print(f"-- cell {i} ok {time.time()-t:.0f}s", flush=True)
net = g["Net"](); tr = sum(p.numel() for p in net.parameters() if p.requires_grad); print(f"trainable {tr/1e6:.1f}M of {sum(p.numel() for p in net.parameters())/1e6:.1f}M")
