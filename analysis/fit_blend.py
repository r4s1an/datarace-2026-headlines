"""Relevance: fit the single cutoff for the 0.6/0.4 blend on the validation fold, and cross-fit its score."""
import contextlib, io, sys
sys.path.insert(0, "finetune")
from train import *
from sklearn.model_selection import GroupKFold
df = pd.read_csv("data/relevance/train.csv", keep_default_na=False); df["key"] = df.title.map(normalize)
v = pd.read_csv("val/val_relevance.csv"); tr = df[~df.id.isin(v.id)]; va = df.set_index("id").loc[v.id]; y = va.relevant.values
S = np.log(.6 * v[["p_0", "p_1"]].values + .4 * baseline(42).fit(tr.key, tr.relevant).predict_proba(va.key) + 1e-9); d = S[:, 1] - S[:, 0]
grid = np.arange(-1, 1.51, .05); sc = lambda i, t: f1_score(y[i], d[i] + t > 0, average="macro"); al = np.arange(len(y))
G = near_dup_groups(va.key.values, "relevance"); o = np.zeros(len(y), int); T = []
for a, b in GroupKFold(5).split(S, y, G):
    t = max(grid, key=lambda t: sc(a, t)); T.append(round(float(t), 2)); o[b] = d[b] + t > 0
best = max(grid, key=lambda t: sc(al, t))
print("cross-fitted", round(f1_score(y, o, average="macro"), 4), "fold offsets", T, "| all", round(float(best), 2)); print({round(float(t), 2): round(sc(al, t), 4) for t in grid[10::4]})
