"""Read Relevance training headlines: confident validation mistakes of XLM-R-large, and how consistent labels are. Training data only."""
import sys
sys.path.insert(0, "finetune")
from train import *
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 150)
df = pd.read_csv("data/relevance/train.csv", keep_default_na=False); df["key"] = df.title.map(normalize)
v = pd.read_csv("val/val_relevance.csv").set_index("id"); va = df.set_index("id").loc[v.index].assign(p=v.p_1.values)
u = va.groupby("key").agg(title=("title", "first"), y=("relevant", "mean"), n=("relevant", "size"), p=("p", "mean")).reset_index()
print("validation: unique headlines", len(u), "| with mixed labels among copies", int(((u.y > 0) & (u.y < 1)).sum()))
u["err"] = (u.p >= .5) != (u.y >= .5)
print("unique-headline accuracy", round(1 - u.err.mean(), 4), "| mistakes", int(u.err.sum()), "| of them with model confidence >= 90%:", int((u.err & ((u.p > .9) | (u.p < .1))).sum()))
rng = np.random.default_rng(1)
for name, m in [("LABELLED NOT RELEVANT, model >= 95% sure it is relevant", (u.y == 0) & (u.p >= .95)), ("LABELLED RELEVANT, model <= 5%", (u.y == 1) & (u.p <= .05))]:
    s = u[m]; print(f"\n=== {name}: {len(s)} unique headlines; random 22 (copies, model p, headline)")
    for _, r in s.sample(min(22, len(s)), random_state=1).iterrows(): print(f"  x{r.n:<3d} {r.p:.2f}  {r.title[:140]}")
# label consistency inside groups of similar headlines (whole training set)
d = df.drop_duplicates("key").copy(); lab = df.groupby("key").relevant.mean(); d["y"] = d.key.map(lab).round().astype(int)
for th in (.7, .85):
    g = near_dup_groups(d.key.values, "relevance", th); d["g"] = g
    a = d.groupby("g").y.agg(["mean", "size"]); big = a[a["size"] >= 2]
    minority = (np.minimum(big["mean"], 1 - big["mean"]) * big["size"]).sum()
    print(f"\nsimilar-headline groups at {th}: {len(big)} groups with 2+ different headlines, covering {int(big['size'].sum())} headlines | groups with both labels: {(big['mean'].between(.001, .999)).mean():.1%} | headlines on the minority side: {minority / big['size'].sum():.1%}")
g = near_dup_groups(d.key.values, "relevance", .85); d["g"] = g; a = d.groupby("g").y.agg(["mean", "size"]); mixed = a[(a["size"].between(2, 6)) & a["mean"].between(.3, .7)].sample(7, random_state=3).index
print("\n=== examples: nearly identical headlines (0.85+) with different labels")
for k in mixed:
    for _, r in d[d.g == k].iterrows(): print(f"  [{r.y}] {r.title[:140]}")
    print()
