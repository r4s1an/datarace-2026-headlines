"""Macro F1 of each model and of averaged probabilities, on the same held-out training rows."""
import argparse
from pathlib import Path
import pandas as pd
from sklearn.metrics import f1_score
p = argparse.ArgumentParser()
p.add_argument("main"); p.add_argument("others", nargs="+")
a = p.parse_args()
m = pd.read_csv(a.main).set_index("id"); cols = [c for c in m if c.startswith("p_")]
f1 = lambda P: f1_score(m.y, P.values.argmax(1), average="macro")
print(f"main model alone: {f1(m[cols]):.4f}")
for o in a.others:
    if not Path(o).exists():
        print("skipped, no result yet:", o); continue
    d = pd.read_csv(o).set_index("id")
    assert set(d.index) == set(m.index), o + " used different validation rows"
    d = d.loc[m.index]; assert (d.y == m.y).all()
    print(o, f"alone {f1(d[cols]):.4f} | blended, main weight:", "  ".join(f"{w}: {f1(w * m[cols] + (1 - w) * d[cols]):.4f}" for w in (.5, .6, .7)))
