"""Sentiment: which large model works best in the blend with mDeBERTa (and TF-IDF)? Same validation rows for all. Training data only.
Usage: blend_large_candidates.py name=val_file.csv ..."""
import sys
sys.path.insert(0, "finetune")
from train import *
L = TASKS["sentiment"][1]; pc = [f"p_{l}" for l in L]
df = pd.read_csv("data/sentiment/train.csv", keep_default_na=False); df["key"] = df.title.map(normalize)
a = pd.read_csv("val/val_sentiment.csv").set_index("id"); y = a.y.values
def load(f):
    d = pd.read_csv(f).set_index("id"); assert set(d.index) == set(a.index) and d.index.is_unique, f + ": different validation rows"
    d = d.loc[a.index]; assert (d.y.values == y).all(); return d[pc].values
B = load("val/val_sentiment_mdeberta.csv"); va = df.set_index("id").loc[a.index]; tr = df[~df.id.isin(a.index)]
C = baseline(42).fit(tr.key, tr.sentiment).predict_proba(va.key); G = near_dup_groups(va.key.values, "sentiment")
F = lambda P: f1_score(y, P.argmax(1), average="macro")
_, gi = np.unique(G, return_inverse=True); n = gi.max() + 1; rng = np.random.default_rng(0); D = [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(500)]
conf = lambda p: np.array([np.bincount(gi, weights=(y * 3 + p == c), minlength=n) for c in range(9)])
def fb(M, w): c = (M @ w).reshape(3, 3); return (2 * np.diag(c) / (c.sum(0) + c.sum(1))).mean()
cands = {"original (3 epochs)": a[pc].values, **{k: load(f) for k, f in (x.split("=") for x in sys.argv[1:])}}
ref = {}
print(f"{'large model':22s} alone   +mDeBERTa .6/.4   +mDeBERTa+TF-IDF .5/.3/.2   gain over original in each blend (95% range)")
for k, A in cands.items():
    S = [A, .6 * A + .4 * B, .5 * A + .3 * B + .2 * C]; M = [conf(s.argmax(1)) for s in S]
    if not ref: ref = M
    d = [[fb(m, x) - fb(r, x) for x in D] for m, r in zip(M, ref)]
    print(f"{k:22s} {F(S[0]):.4f}  {F(S[1]):.4f}            {F(S[2]):.4f}                      " + "  ".join(f"{np.mean(x):+.4f} [{np.percentile(x, 2.5):+.4f}, {np.percentile(x, 97.5):+.4f}]" for x in d))
ks = list(cands)
for i in range(len(ks)):
    for j in range(i + 1, len(ks)): print(f"agreement {ks[i]} vs {ks[j]}: {(cands[ks[i]].argmax(1) == cands[ks[j]].argmax(1)).mean():.3f}")
if len(ks) == 3:
    A2 = .5 * cands[ks[1]] + .5 * cands[ks[2]]; print("for reference only (two large models exceed 1B):", ks[1], "+", ks[2], f"{F(A2):.4f}, with mDeBERTa {F(.6 * A2 + .4 * B):.4f}")
