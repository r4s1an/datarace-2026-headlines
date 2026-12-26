"""Sentiment: blends of XLM-R-large (A), mDeBERTa (B) and TF-IDF (C) on the shared validation fold. Training data only."""
import sys
sys.path.insert(0, "finetune")
from train import *
from sklearn.model_selection import GroupKFold
L = TASKS["sentiment"][1]; pc = [f"p_{l}" for l in L]
df = pd.read_csv("data/sentiment/train.csv", keep_default_na=False); df["key"] = df.title.map(normalize)
a = pd.read_csv("val/val_sentiment.csv").set_index("id"); b = pd.read_csv("val/val_sentiment_mdeberta.csv").set_index("id")
assert set(a.index) == set(b.index); b = b.loc[a.index]; assert (a.y == b.y).all()
va = df.set_index("id").loc[a.index]; assert (va.sentiment.map(L.index) == a.y).all(); tr = df[~df.id.isin(a.index)]
A, B, C, y = a[pc].values, b[pc].values, baseline(42).fit(tr.key, tr.sentiment).predict_proba(va.key), a.y.values
F = lambda P, i=slice(None): f1_score(y[i], P[i].argmax(1), average="macro")
print("rows", len(y), "| A", round(F(A), 4), "B", round(F(B), 4), "C", round(F(C), 4))
print("agreement A/B", round((A.argmax(1) == B.argmax(1)).mean(), 3))
W = [(i / 10, j / 10, round(1 - i / 10 - j / 10, 1)) for i in range(11) for j in range(11 - i)]
S = {w: w[0] * A + w[1] * B + w[2] * C for w in W}; R = sorted(((round(F(S[w]), 4), w) for w in W), reverse=True)
print("top", *R[:8], sep="\n  "); fixed = {"A+B .6/.4": (.6, .4, 0.), "A+C .6/.4": (.6, 0., .4), "A+B+C .4/.3/.3": (.4, .3, .3), "A+B+C .5/.3/.2": (.5, .3, .2), "A+B+C .4/.4/.2": (.4, .4, .2)}
G = near_dup_groups(va.key.values, "sentiment"); o = np.zeros(len(y), int); ch = []
for p, q in GroupKFold(5).split(A, y, G):
    w = max(W, key=lambda w: F(S[w], p)); ch.append(w); o[q] = S[w][q].argmax(1)
print("weights chosen on other groups, cross-fitted", round(f1_score(y, o, average="macro"), 4), ch)
_, gi = np.unique(G, return_inverse=True); n = gi.max() + 1; rng = np.random.default_rng(0); D = [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(500)]
conf = lambda p: np.array([np.bincount(gi, weights=(y * 3 + p == c), minlength=n) for c in range(9)])
def fb(M, w): c = (M @ w).reshape(3, 3); return (2 * np.diag(c) / (c.sum(0) + c.sum(1))).mean()
ref = {"A alone": conf(A.argmax(1)), "A+B": conf(S[(.6, .4, 0.)].argmax(1))}
for k, w in fixed.items():
    M = conf(S[w].argmax(1)); print(f"{k:16s} {F(S[w]):.4f}", *[f"| vs {r}: {np.mean(d := [fb(M, x) - fb(Q, x) for x in D]):+.4f} {np.round(np.percentile(d, [2.5, 97.5]), 4)}" for r, Q in ref.items()])
print(classification_report(y, S[(.5, .3, .2)].argmax(1), target_names=L, digits=3))
