"""Inside groups of nearly identical Relevance headlines with BOTH labels: does the headline's style say which copies were selected? Training data only."""
import sys, re
sys.path.insert(0, "finetune")
from train import *
df = pd.read_csv("data/relevance/train.csv", keep_default_na=False); df["key"] = df.title.map(normalize)
d = df.drop_duplicates("key").copy(); d["y"] = d.key.map(df.groupby("key").relevant.mean()).round().astype(int); d["copies"] = d.key.map(df.key.value_counts())
d["g"] = near_dup_groups(d.key.values, "relevance", .85); a = d.groupby("g").y.agg(["mean", "size"])
d["gmean"], d["gsize"] = d.g.map(a["mean"]), d.g.map(a["size"]); m = d[(d.gsize >= 2) & d.gmean.between(.001, .999)]
print("headlines in mixed groups:", len(m), "| share labelled relevant:", round(m.y.mean(), 3))
t = m.title
feats = {"has FOTO/VIDEO tag": t.str.contains(r"\b(?:FOTO|VİDEO|VIDEO|ФОТО|ВИДЕО)", regex=True), "has a dash part ( - )": t.str.contains(r"\s[-–—]\s"), "has a word in CAPITALS (4+ letters)": t.str.contains(r"\b[A-ZƏÖÜĞIİŞÇ]{4,}\b"),
         "ends with ? or ! or ...": t.str.contains(r"(?:\?|!|\.\.\.|…)\s*$"), "has quotes": t.str.contains(r"[\"“”«»]"), "has a colon": t.str.contains(":"), "Cyrillic": t.str.contains(r"[а-яА-Я]"),
         "exact title appears 2+ times": m.copies >= 2, "exact title appears 4+ times": m.copies >= 4, "longer than its group's median": m.title.str.len() > m.g.map(m.groupby("g").title.apply(lambda s: s.str.len().median()))}
for k, f in feats.items(): print(f"  {k:38s} with: {m.y[f].mean():.3f} ({int(f.sum())})   without: {m.y[~f].mean():.3f}")
print("\nall unique headlines, share relevant by number of exact copies:", d.groupby(pd.cut(d.copies, [0, 1, 2, 3, 5, 10, 10**6])).y.agg(["mean", "size"]).round(3).to_dict("index"))
v = pd.read_csv("val/val_relevance.csv"); print("model p(relevant) on validation: 99th percentile", round(v.p_1.quantile(.99), 3), "max", round(v.p_1.max(), 3), "| share of rows with p >= 0.95:", round((v.p_1 >= .95).mean(), 4))
