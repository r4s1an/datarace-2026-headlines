"""Sentiment: how often does the nearest OTHER training headline carry the same label, by similarity?
Training data only (one row per unique normalized headline, majority label). Leave-one-out: a headline never matches itself.
For reference, a random 5-fold TF-IDF + logistic regression on the same headlines, scored in the same similarity bins."""
import sys
sys.path.insert(0, "finetune")
from train import *
from sklearn.model_selection import StratifiedKFold
L = TASKS["sentiment"][1]
df = pd.read_csv("data/sentiment/train.csv", keep_default_na=False); df["key"] = df.title.map(normalize)
u = df.groupby("key").sentiment.agg(lambda s: s.value_counts().index[0]).reset_index()
n_rows = df.groupby("key").size().reindex(u.key).values
y = u.sentiment.map({l: i for i, l in enumerate(L)}).values
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, dtype=np.float32).fit(u.key)
X = vec.transform(u.key).tocsr(); XT = X.T.tocsr()
sim = np.zeros(len(u), np.float32); nn = np.zeros(len(u), int)
for i in range(0, len(u), 1000):
    S = (X[i:i + 1000] @ XT).toarray(); S[np.arange(S.shape[0]), np.arange(i, i + S.shape[0])] = -1
    nn[i:i + 1000] = S.argmax(1); sim[i:i + 1000] = S.max(1)
knn = y[nn]
lr = np.zeros(len(u), int)
for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(u.key, y):
    lr[va] = baseline(42).fit(u.key.iloc[tr], u.sentiment.iloc[tr]).predict_proba(u.key.iloc[va]).argmax(1)
B = [(0, .5), (.5, .6), (.6, .7), (.7, .8), (.8, .9), (.9, 1.01)]
print(f"{len(u)} unique headlines")
print("similarity to nearest other headline | headlines | share | neighbour label right | TF-IDF model right (random 5-fold)")
for lo, hi in B:
    k = (sim >= lo) & (sim < hi)
    print(f"  {lo:.1f}-{min(hi,1):.1f}   {k.sum():6d}   {k.mean():.3f}   {(knn[k] == y[k]).mean():.3f}   {(lr[k] == y[k]).mean():.3f}")
k = sim >= .7
print(f"  0.7+      {k.sum():6d}   {k.mean():.3f}   {(knn[k] == y[k]).mean():.3f}   {(lr[k] == y[k]).mean():.3f}")
