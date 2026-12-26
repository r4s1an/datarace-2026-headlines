"""Can we blend with only the neural model's LABELS (no probabilities)? Training data only.
score = w * onehot(neural label) + (1 - w) * TF-IDF probabilities. With w >= 0.5 the neural label always wins.
"""
import sys
sys.path.insert(0, "finetune")
from train import *
from sklearn.model_selection import GroupKFold
F = lambda y, p: f1_score(y, p, average="macro")
for task, f in [("relevance", "val/val_relevance.csv"), ("sentiment", "val/val_sentiment.csv")]:
    target, labels = TASKS[task]; pc = [f"p_{l}" for l in labels]; K = len(labels)
    df = pd.read_csv(f"data/{task}/train.csv", keep_default_na=False); df["key"] = df.title.map(normalize); df["y"] = df[target].map({l: i for i, l in enumerate(labels)})
    v = pd.read_csv(f).set_index("id"); va = df.set_index("id").loc[v.index]; tr = df[~df.id.isin(v.index)]; y = v.y.values
    A = v[pc].values; H = np.eye(K)[A.argmax(1)]; C = baseline(42).fit(tr.key, tr.y).predict_proba(va.key)
    grid = [.5, .45, .4, .35, .3, .25, .2]; S = {w: (w * H + (1 - w) * C).argmax(1) for w in grid}
    print(f"\n##### {task}: neural labels {F(y, H.argmax(1)):.4f} | TF-IDF {F(y, C.argmax(1)):.4f} | full probability blend .6/.4 {F(y, (.6 * A + .4 * C).argmax(1)):.4f}")
    print("  label blend, neural weight:", "  ".join(f"{w}: {F(y, S[w]):.4f} ({(S[w] != H.argmax(1)).mean():.1%} changed)" for w in grid))
    G = near_dup_groups(va.key.values, task); o = np.zeros(len(y), int); ch = []
    for p, q in GroupKFold(5).split(A, y, G):
        w = max(grid, key=lambda w: F(y[p], S[w][p])); ch.append(w); o[q] = S[w][q]
    print("  weight chosen on other groups, cross-fitted:", round(F(y, o), 4), ch)
    _, gi = np.unique(G, return_inverse=True); n = gi.max() + 1; rng = np.random.default_rng(0); D = [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(500)]
    conf = lambda p: np.array([np.bincount(gi, weights=(y * K + p == c), minlength=n) for c in range(K * K)])
    def fb(M, w): c = (M @ w).reshape(K, K); return (2 * np.diag(c) / (c.sum(0) + c.sum(1))).mean()
    ref = conf(H.argmax(1))
    for w in (.4, .35, .3):
        M = conf(S[w]); d = [fb(M, x) - fb(ref, x) for x in D]; print(f"  weight {w}: vs neural labels {np.mean(d):+.4f} {np.round(np.percentile(d, [2.5, 97.5]), 4)}")
