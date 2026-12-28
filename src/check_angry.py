"""Does the model mistake energetic negative songs for happy ones? Uses held-out predictions in app/library.json."""
import json
import numpy as np, pandas as pd
d = pd.DataFrame(json.load(open("app/library.json"))); N = "Happy Excited Tense Uneasy Sad Melancholy Calm Content".split()
sec = lambda v, a: np.where(np.hypot(v-5, a-5) < .5, "Mixed", np.array(N)[((np.degrees(np.arctan2(a-5, v-5)) % 360)//45).astype(int)])
d["people"], d["model"], d["dv"], d["da"] = sec(d.hv, d.ha), sec(d.v, d.a), d.v-d.hv, d.a-d.ha
print(pd.crosstab(d.people, d.model).reindex(index=N+["Mixed"], columns=N+["Mixed"], fill_value=0).to_string())
hi = d[d.ha >= 6]; g = {"energetic, people negative (V<=4.5)": hi[hi.hv <= 4.5], "energetic, people positive (V>=5.5)": hi[hi.hv >= 5.5], "quiet, negative": d[(d.ha <= 4) & (d.hv <= 4.5)], "quiet, positive": d[(d.ha <= 4) & (d.hv >= 5.5)]}
for k, s in g.items(): print(f"{k:38s} n={len(s):4d} people V {s.hv.mean():.2f} model V {s.v.mean():.2f} error {s.dv.mean():+.2f} | placed on happy side (V>5): {(s.v>5).mean():.0%}, clearly (V>5.5): {(s.v>5.5).mean():.0%}")
auc = lambda p, n: np.mean([(p.values[:, None] > n.values[None]).mean() + .5*(p.values[:, None] == n.values[None]).mean()])
print("energetic only: valence corr", round(hi.v.corr(hi.hv), 3), "pos vs neg AUC", round(auc(g["energetic, people positive (V>=5.5)"].v, g["energetic, people negative (V<=4.5)"].v), 3), "| quiet AUC", round(auc(g["quiet, positive"].v, g["quiet, negative"].v), 3))
for lo in (6, 6.5, 7): s = d[d.a >= lo]; print(f"model arousal>={lo}: n={len(s)} people V mean {s.hv.mean():.2f}, people V<5: {(s.hv<5).mean():.0%}")
s = g["energetic, people negative (V<=4.5)"].sort_values("dv", ascending=False); print("worst misses\n", s[["id","title","artist","genre","hv","ha","v","a"]].head(8).to_string()); print("best hits\n", s[["id","title","artist","genre","hv","ha","v","a"]].tail(8).to_string())
