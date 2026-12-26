"""Predict every test row from its own headline only. Offline, works on CPU or GPU, full precision on both.

Identical headlines are run through the model once and share the result (a prediction depends on the headline alone).
"""
import argparse, os, time, unicodedata

os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = {"sentiment": ["Neqativ", "Neytral", "Pozitiv"], "relevance": [0, 1]}


def clean(title):
    """Must stay identical to clean() in train.py."""
    return " ".join(unicodedata.normalize("NFKC", title).split())


p = argparse.ArgumentParser()
p.add_argument("--task", choices=LABELS, required=True)
p.add_argument("--model", required=True)
p.add_argument("--input", required=True)
p.add_argument("--output", required=True)
p.add_argument("--probs", help="also save class probabilities here")
p.add_argument("--batch", type=int, default=128)
p.add_argument("--max_len", type=int, default=64)
a = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForSequenceClassification.from_pretrained(a.model).float().to(dev).eval()
df = pd.read_csv(a.input, keep_default_na=False)
texts, inverse = np.unique(df.title.map(clean).to_numpy(dtype=object), return_inverse=True)
order = np.argsort([len(t) for t in texts], kind="stable")  # similar lengths together, for speed only
P = np.zeros((len(texts), len(LABELS[a.task])), np.float32)
t0 = time.time()
with torch.no_grad():
    for n, i in enumerate(range(0, len(order), a.batch)):
        j = order[i:i + a.batch]
        enc = tok(list(texts[j]), truncation=True, max_length=a.max_len, padding=True, return_tensors="pt").to(dev)
        P[j] = model(**enc).logits.softmax(-1).cpu().numpy()
        if n % 50 == 0:
            el = (time.time() - t0) / 60
            print(f"{i + len(j)}/{len(texts)} unique headlines, {el:.1f} min, left ~{el / (i + len(j)) * (len(texts) - i - len(j)):.0f} min", flush=True)
P = P[inverse]
out = pd.DataFrame({"id": df.id, "label": np.array(LABELS[a.task])[P.argmax(1)]})
assert len(out) == len(df) and out.id.is_unique and out.notna().all().all()
out.to_csv(a.output, index=False, lineterminator="\n")
if a.probs:
    pd.DataFrame(P, columns=[f"p_{l}" for l in LABELS[a.task]]).assign(id=df.id).to_csv(a.probs, index=False)
print("saved", a.output, "rows", len(out), "parameters", f"{sum(x.numel() for x in model.parameters()):,}")
