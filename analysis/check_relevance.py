"""Read-only data check for Relevance. Test data: aggregate statistics only, nothing is fitted on it."""
import re, sys, unicodedata
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
R = "data/relevance/"
tr = pd.read_csv(R + "train.csv", keep_default_na=False); te = pd.read_csv(R + "test.csv", keep_default_na=False)
ss = pd.read_csv(R + "sample_submission_relevance.csv", keep_default_na=False)
se = pd.read_csv("data/sentiment/train.csv", keep_default_na=False)
def norm(s):
    s = unicodedata.normalize("NFKC", s).replace("İ", "i").replace("I", "ı").lower()
    s = re.sub(r"\b(video|vıdeo|foto|fotolar|açıqlama|yenilənib)\b", " ", s)
    return " ".join(re.findall(r"\w+", s))
def lang(s):
    c = len(re.findall("[а-яё]", s.lower())); l = len(re.findall("[a-zəöüğışç]", s.lower()))
    return "cyr" if c > l else ("none" if l == 0 else "lat")
print("shapes", tr.shape, te.shape, "| dtypes", dict(tr.dtypes), "| sample order ok", (ss.id == te.id).all())
print("id range", tr.id.min(), tr.id.max(), "sorted", tr.id.is_monotonic_increasing, "dup ids", tr.id.duplicated().sum())
print("empty", (tr.title.str.strip() == "").sum(), "U+FFFD", tr.title.str.contains(chr(65533)).sum())
print("labels", tr.relevant.value_counts().to_dict(), "relevant %", round(tr.relevant.mean()*100, 2))
tr["n"] = tr.title.map(norm); tr["lang"] = tr.title.map(lang); te["n"] = te.title.map(norm); te["lang"] = te.title.map(lang)
print("words", tr.title.str.split().str.len().describe(percentiles=[.5, .95, .99]).round(0).to_dict())
print("lang train %", tr.lang.value_counts(normalize=True).mul(100).round(2).to_dict(), "test %", te.lang.value_counts(normalize=True).mul(100).round(2).to_dict())
print("relevant % by lang", tr.groupby("lang").relevant.mean().mul(100).round(1).to_dict())
print("exact dup rows", tr.title.duplicated().sum(), "unique normalized", tr.n.nunique())
for k in ("title", "n"):
    g = tr[tr.n != ""].groupby(k).relevant.agg(["size", "mean"]); d = g[g["size"] > 1]; c = d[(d["mean"] > 0) & (d["mean"] < 1)]
    best = (np.maximum(d["mean"], 1 - d["mean"]) * d["size"]).sum() / d["size"].sum()
    print(f"dup groups by {k}: {len(d)} covering {d['size'].sum()} rows, conflicting {len(c)} ({len(c)/len(d)*100:.1f}%) covering {c['size'].sum()} rows; best possible acc on dup rows {best:.4f}; largest {d['size'].max()}")
print("test rows in train: exact", te.title.isin(set(tr.title)).sum(), "normalized", te.n.isin(set(tr.n)).sum())
rel = tr[tr.relevant == 1]
print("\nSENTIMENT LINK: sentiment ids == relevant ids", set(se.id) == set(rel.id), "| sentiment ids in relevant", se.id.isin(rel.id).sum(), "of", len(se), "| relevant rows without sentiment", (~rel.id.isin(se.id)).sum())
m = se.merge(tr, on="id"); print("same title for shared ids", (m.title_x == m.title_y).mean())
tr["dec"] = pd.qcut(tr.id, 10, labels=False); print("relevant % by id decile", tr.groupby("dec").relevant.mean().mul(100).round(1).tolist())
g = tr.groupby("n").id; gap = (tr.id - g.shift()).dropna()
p = pd.Series(np.random.default_rng(42).permutation(tr.id.values), index=tr.index).sort_values(); pg = (p - p.groupby(tr.n).shift()).dropna()
print("dup id gaps 10/50/90: actual", gap.quantile([.1, .5, .9]).tolist(), "shuffled", pg.quantile([.1, .5, .9]).tolist())
low = tr.title.str.lower()
for w in ("məktəb", "universitet", "müəllim", "şagird", "tələbə", "təhsil", "elm", "imtahan", "школ", "университет"):
    k = low.str.contains(w); print(f"  contains {w:12s} {k.sum():7d} rows, relevant {tr.relevant[k].mean()*100:.1f}%")
for v in (1, 0):
    print("\nrelevant =", v); [print("  -", t[:140]) for t in tr[tr.relevant == v].title.sample(12, random_state=1)]
c = tr.groupby("n").relevant.agg(["size", "sum"]); c = c[(c["size"] > 5) & (c["sum"] > 0) & (c["sum"] < c["size"])]
print("\nconflicts (size, relevant):"); print(c.sample(min(10, len(c)), random_state=1).to_string())
