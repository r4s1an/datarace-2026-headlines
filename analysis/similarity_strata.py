"""Sentiment: (1) how close are validation rows and test rows to the nearest training headline, (2) how each model scores on validation rows by that closeness.
Descriptive only. The TF-IDF here is fitted on training headlines; test headlines are only measured against it, and nothing from this feeds a model or a prediction.
Test rows have no labels: for them only the similarity distribution is printed, for all rows and for rows our Relevance model calls relevant (p >= 0.3)."""
import sys
sys.path.insert(0, "finetune")
from train import *
L = TASKS["sentiment"][1]; pc = [f"p_{l}" for l in L]
df = pd.read_csv("data/sentiment/train.csv", keep_default_na=False); df["key"] = df.title.map(normalize)
a = pd.read_csv("val/val_sentiment.csv").set_index("id"); y = a.y.values
va = df.set_index("id").loc[a.index]; tr = df[~df.id.isin(a.index)].drop_duplicates("key"); full = df.drop_duplicates("key")
te = pd.read_csv("data/sentiment/test.csv", keep_default_na=False); te["key"] = te.title.map(normalize)
rel = pd.read_csv("probs/test_probs_relevance_xlmr_large.csv").p_1.values >= 0.3
def nearest(ref, q):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, dtype=np.float32).fit(ref)
    T = vec.transform(ref).T.tocsr(); Q = vec.transform(q); m = np.zeros(len(q), np.float32)
    for i in range(0, len(q), 1000): m[i:i + 1000] = (Q[i:i + 1000] @ T).max(1).toarray().ravel()
    return m
B = [(0, .3), (.3, .4), (.4, .5), (.5, .6), (.6, .7), (.7, .999), (.999, 1.01)]
sv, st = nearest(tr.key, va.key), nearest(full.key, te.key)
share = lambda s: "  ".join(f"{((s >= lo) & (s < hi)).mean():6.3f}" for lo, hi in B)
print("similarity to nearest training headline:   " + "  ".join(f"{lo:.1f}-{min(hi, 1):.1f}" for lo, hi in B[:-1]) + "   exact")
print("validation rows (vs the other 4 folds)     ", share(sv))
print("test, all rows (vs all training rows)      ", share(st))
print("test, rows predicted relevant              ", share(st[rel]))
print("test, predicted relevant, unique headlines ", share(st[rel][~te.key[rel].duplicated().values]))
load = lambda f: pd.read_csv(f).set_index("id").loc[a.index][pc].values
M = {"3 epochs": a[pc].values, **{k: load(f"val/val_sentiment_{f}.csv") for k, f in [("5 epochs", "5ep"), ("pre-trained", "news"), ("from relevance", "from_relevance"), ("mDeBERTa", "mdeberta")]}}
M["TF-IDF"] = baseline(42).fit(df[~df.id.isin(a.index)].key, df[~df.id.isin(a.index)].sentiment).predict_proba(va.key)
M["3 epochs + mDeBERTa"] = .6 * M["3 epochs"] + .4 * M["mDeBERTa"]; M["5 epochs + mDeBERTa"] = .6 * M["5 epochs"] + .4 * M["mDeBERTa"]
M["3 ep + mDeBERTa + TF-IDF"] = .5 * M["3 epochs"] + .3 * M["mDeBERTa"] + .2 * M["TF-IDF"]
F = lambda P, k: f1_score(y[k], P[k].argmax(1), average="macro")
cuts = [("all rows", sv >= 0), ("below 0.6", sv < .6), ("below 0.5", sv < .5), ("0.6 and above", sv >= .6)]
print("\nvalidation Macro F1 by similarity to training:", "  ".join(f"{n} ({k.sum()})" for n, k in cuts))
for n, P in M.items(): print(f"  {n:26s}", "   ".join(f"{F(P, k):.4f}" for _, k in cuts))
