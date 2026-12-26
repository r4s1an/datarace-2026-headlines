"""Blend neural probabilities with the TF-IDF model and write a submission.
Weights were chosen on training folds (analysis/val_analysis.py, analysis/blend3.py), never on test. A cutoff added nothing (analysis/fit_blend.py)."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "baseline"))
import joblib
import numpy as np
import pandas as pd
from common import normalize
LABELS = {"sentiment": ["Neqativ", "Neytral", "Pozitiv"], "relevance": [0, 1]}
WEIGHTS = {1: [0.6], 2: [0.5, 0.3]}  # neural models in the order given to --probs, TF-IDF gets the rest
p = argparse.ArgumentParser()
p.add_argument("--task", choices=LABELS, required=True)
p.add_argument("--probs", nargs="+", required=True, help="XLM-R-large first, then mDeBERTa"); p.add_argument("--tfidf")
p.add_argument("--input", required=True); p.add_argument("--output", required=True)
p.add_argument("--weights", type=float, nargs="+", help="one per --probs file, instead of the defaults; TF-IDF gets the rest (none if they sum to 1)")
p.add_argument("--cutoff", type=float, help="relevance only: label 1 if its blended probability is at least this (default: the larger one wins)")
a = p.parse_args()
labels = LABELS[a.task]
df = pd.read_csv(a.input, keep_default_na=False)
w = a.weights or WEIGHTS[len(a.probs)]
assert len(w) == len(a.probs) and sum(w) <= 1 + 1e-9
S = np.zeros((len(df), len(labels)))
if 1 - sum(w) > 1e-9:
    m = joblib.load(a.tfidf); assert list(m.classes_) == labels
    S = (1 - sum(w)) * m.predict_proba(df.title.map(normalize))
for x, f in zip(w, a.probs):
    S = S + x * pd.read_csv(f).set_index("id").loc[df.id, [f"p_{l}" for l in labels]].values
pick = S.argmax(1) if a.cutoff is None else (S[:, 1] >= a.cutoff).astype(int)
assert a.cutoff is None or a.task == "relevance"
out = pd.DataFrame({"id": df.id, "label": np.array(labels)[pick]})
assert out.id.is_unique and out.notna().all().all()
out.to_csv(a.output, index=False, lineterminator="\n"); print("saved", a.output, len(out))
