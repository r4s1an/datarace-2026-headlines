"""Relevance: blends of XLM-R-large (A), mDeBERTa (B) and TF-IDF (C) on the shared validation fold. Training data only."""
import sys
sys.path.insert(0, "finetune")
from train import *
from sklearn.model_selection import GroupKFold
df = pd.read_csv("data/relevance/train.csv", keep_default_na=False); df["key"] = df.title.map(normalize)
a = pd.read_csv("val/val_relevance.csv").set_index("id"); b = pd.read_csv("val/val_relevance_mdeberta.csv").set_index("id")
assert set(a.index) == set(b.index) and a.index.is_unique and b.index.is_unique; b = b.loc[a.index]; assert (a.y == b.y).all()
va = df.set_index("id").loc[a.index]; assert (va.relevant == a.y).all(); tr = df[~df.id.isin(a.index)]
A, B, C, y = a.p_1.values, b.p_1.values, baseline(42).fit(tr.key, tr.relevant).predict_proba(va.key)[:, 1], a.y.values
F = lambda P, i=slice(None): f1_score(y[i], P[i] >= .5, average="macro")
print("rows", len(y), "| A", round(F(A), 4), "B", round(F(B), 4), "C", round(F(C), 4), "| agreement A/B", round(((A >= .5) == (B >= .5)).mean(), 3))
W = [(i / 10, j / 10, round(1 - i / 10 - j / 10, 1)) for i in range(11) for j in range(11 - i)]
S = {w: w[0] * A + w[1] * B + w[2] * C for w in W}; R = sorted(((round(F(S[w]), 4), w) for w in W), reverse=True)
print("top", *R[:8], sep="\n  ")
G = near_dup_groups(va.key.values, "relevance"); o = np.zeros(len(y), bool); ch = []
for p, q in GroupKFold(5).split(A, y, G):
    w = max(W, key=lambda w: F(S[w], p)); ch.append(w); o[q] = S[w][q] >= .5
print("weights chosen on other groups, cross-fitted", round(f1_score(y, o, average="macro"), 4), ch)
_, gi = np.unique(G, return_inverse=True); n = gi.max() + 1; rng = np.random.default_rng(0); D = [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(500)]
conf = lambda p: np.array([np.bincount(gi, weights=(y * 2 + p == c), minlength=n) for c in range(4)])
def fb(M, w): c = (M @ w).reshape(2, 2); return (2 * np.diag(c) / (c.sum(0) + c.sum(1))).mean()
ref = conf(S[(.6, 0., .4)] >= .5)
for k, w in {"A+C .6/.4": (.6, 0., .4), "A+B .5/.5": (.5, .5, 0.), "A+B+C .4/.3/.3": (.4, .3, .3), "A+B+C .5/.2/.3": (.5, .2, .3), "A+B+C .4/.2/.4": (.4, .2, .4), "A+B+C .3/.3/.4": (.3, .3, .4)}.items():
    M = conf(S[w] >= .5); d = [fb(M, x) - fb(ref, x) for x in D]
    print(f"{k:16s} {F(S[w]):.4f} | vs A+C: {np.mean(d):+.4f} {np.round(np.percentile(d, [2.5, 97.5]), 4)}")
