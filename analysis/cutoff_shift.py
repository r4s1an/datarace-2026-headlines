"""Relevance: best cutoff if the share of relevant headlines were lower than in training. Training data only, cross-fitted over similar-headline groups."""
import sys
sys.path.insert(0, "finetune")
from train import *
from sklearn.model_selection import GroupKFold
df = pd.read_csv("data/relevance/train.csv", keep_default_na=False); df["key"] = df.title.map(normalize)
v = pd.read_csv("val/val_relevance.csv").set_index("id"); va = df.set_index("id").loc[v.index]; tr = df[~df.id.isin(v.index)]
y, A = v.y.values, v.p_1.values; C = baseline(42).fit(tr.key, tr.relevant).predict_proba(va.key)[:, 1]
G = near_dup_groups(va.key.values, "relevance"); grid = np.round(np.arange(.3, .86, .05), 2)
for nm, P in {"neural": A, "blend": .6 * A + .4 * C}.items():
    print(nm, "| cutoffs", *grid)
    for share in (.278, .22, .18, .15, .12):
        w = np.where(y == 1, share / y.mean(), (1 - share) / (1 - y.mean()))
        f = lambda t, i=slice(None): f1_score(y[i], P[i] >= t, average="macro", sample_weight=w[i])
        o = np.zeros(len(y), bool)
        for a, b in GroupKFold(5).split(P, y, G): o[b] = P[b] >= max(grid, key=lambda t: f(t, a))
        print(f"  share {share:.0%}:", *[f"{f(t):.4f}" for t in grid], "| cross-fitted", round(f1_score(y, o, average="macro", sample_weight=w), 4))
