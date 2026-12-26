"""Read-only data check for Sentiment. Test data: aggregate statistics only, nothing is fitted on it."""
import re, sys, unicodedata
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
D = "data/sentiment/"
tr = pd.read_csv(D + "train.csv", keep_default_na=False)
te = pd.read_csv(D + "test.csv", keep_default_na=False)
ss = pd.read_csv(D + "sample_submission_sentiment.csv", keep_default_na=False)

def norm(s):
    s = unicodedata.normalize("NFKC", s).replace("İ", "i").replace("I", "ı").lower()
    s = re.sub(r"\b(video|vıdeo|foto|fotolar|açıqlama|yenilənib)\b", " ", s)
    return " ".join(re.findall(r"\w+", s))

def lang(s):
    c = len(re.findall("[а-яё]", s.lower())); l = len(re.findall("[a-zəöüğışç]", s.lower()))
    return "cyr" if c > l else ("none" if l == 0 else "lat")

print("shapes", tr.shape, te.shape, ss.shape)
print("dtypes", dict(tr.dtypes), "| sample ids == test ids in order:", (ss.id == te.id).all())
print("dup ids", tr.id.duplicated().sum(), te.id.duplicated().sum(), "| id overlap", len(set(tr.id) & set(te.id)))
print("\nLABELS\n", tr.sentiment.value_counts().to_frame("n").assign(pct=lambda d: (d.n / len(tr) * 100).round(2)))
for n, d in (("train", tr), ("test", te)):
    t = d.title
    d["n"] = t.map(norm); d["lang"] = t.map(lang)
    print(f"\n{n}: empty {(t.str.strip()=='').sum()} | newline {t.str.contains(chr(10)).sum()} | U+FFFD {t.str.contains(chr(65533)).sum()} | html {t.str.contains(r'&[a-z]+;|<[a-z]+', regex=True).sum()}")
    print(" lang", d.lang.value_counts(normalize=True).mul(100).round(2).to_dict())
    print(" chars", t.str.len().describe(percentiles=[.5, .95, .99]).round(0).to_dict())
    print(" words", t.str.split().str.len().describe(percentiles=[.5, .95, .99]).round(0).to_dict())
    print(" id", d.id.min(), d.id.max(), "sorted", d.id.is_monotonic_increasing)
    print(" exact dup rows", t.duplicated().sum(), "| normalized dup rows", d.n.duplicated().sum(), "| unique normalized", d.n.nunique())
    print(" ends ellipsis %", round(t.str.contains(r'(?:\.\.\.|…)\s*$', regex=True).mean()*100, 2))
print("\nLABEL x LANG %\n", pd.crosstab(tr.lang, tr.sentiment, normalize="index").mul(100).round(1))
for k in ("title", "n"):
    g = tr[tr.n != ""].groupby(k).sentiment
    sz, nu = g.size(), g.nunique(); m = sz > 1
    maj = tr[tr.n != ""].groupby([k, "sentiment"]).size().groupby(level=0).max()
    print(f"\ndup groups by {k}: {m.sum()} covering {sz[m].sum()} rows; conflicting {((nu>1)&m).sum()} ({((nu>1)&m).sum()/m.sum()*100:.1f}%); best possible acc on dup rows {maj[m].sum()/sz[m].sum():.4f}; largest {sz.max()}")
print("\ntest rows with headline in train: exact", te.title.isin(set(tr.title)).sum(), "normalized", te.n.isin(set(tr.n)).sum(), "of", len(te))
print("\nLABEL SHARE BY ID DECILE (train)")
tr["dec"] = pd.qcut(tr.id, 10, labels=False)
x = pd.crosstab(tr.dec, tr.sentiment, normalize="index").mul(100).round(1); x["id_min"] = tr.groupby("dec").id.min(); x["id_max"] = tr.groupby("dec").id.max()
print(x)
print("\nconflict examples")
c = tr.groupby("n").filter(lambda g: len(g) > 3 and g.sentiment.nunique() > 1)
for k, g in list(c.groupby("n"))[:400:50]: print(" ", g.sentiment.value_counts().to_dict(), "|", g.title.iloc[0][:130])
for s in ("Pozitiv", "Neytral", "Neqativ"):
    print("\n", s); [print("  -", t[:150]) for t in tr[tr.sentiment == s].title.sample(8, random_state=0)]
