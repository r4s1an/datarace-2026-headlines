"""Sentiment: does multiplying class probabilities (the three-class version of a cutoff) raise Macro F1? Training data only, cross-fitted over similar-headline groups."""
import sys, itertools
sys.path.insert(0, "finetune")
from train import *
from sklearn.model_selection import GroupKFold
L = TASKS["sentiment"][1]; pc = [f"p_{l}" for l in L]
df = pd.read_csv("data/sentiment/train.csv", keep_default_na=False); df["key"] = df.title.map(normalize)
a = pd.read_csv("val/val_sentiment.csv").set_index("id"); b = pd.read_csv("val/val_sentiment_mdeberta.csv").set_index("id").loc[a.index]
va = df.set_index("id").loc[a.index]; tr = df[~df.id.isin(a.index)]; y = a.y.values
C = baseline(42).fit(tr.key, tr.sentiment).predict_proba(va.key); G = near_dup_groups(va.key.values, "sentiment")
F = lambda p, i=slice(None): f1_score(y[i], p[i], average="macro")
grid = [np.array([n, t, 1.0]) for n, t in itertools.product([.8, .9, 1, 1.1, 1.2, 1.35, 1.5, 1.7], [.8, .9, 1, 1.1, 1.2, 1.35, 1.5])]
for nm, P in {"XLM-R + mDeBERTa (07)": .6 * a[pc].values + .4 * b[pc].values, "three-model blend (05)": .5 * a[pc].values + .3 * b[pc].values + .2 * C}.items():
    S = [(P * w).argmax(1) for w in grid]; base = P.argmax(1); best = max(range(len(grid)), key=lambda i: F(S[i]))
    o = np.zeros(len(y), int); ch = []
    for p, q in GroupKFold(5).split(P, y, G):
        i = max(range(len(grid)), key=lambda i: F(S[i], p)); ch.append(tuple(grid[i][:2])); o[q] = S[i][q]
    print(f"{nm}: plain {F(base):.4f} | best weights (Neqativ, Neytral) {tuple(grid[best][:2])} {F(S[best]):.4f} | cross-fitted {F(o):.4f} {ch}")
    print("   predicted shares plain", np.round(np.bincount(base, minlength=3) / len(y), 3), "true", np.round(np.bincount(y, minlength=3) / len(y), 3), "| recall per class plain", np.round([((base == k) & (y == k)).sum() / (y == k).sum() for k in range(3)], 3))
