"""Near-duplicates, id ordering and split leakage for Sentiment. Uses train.csv only."""
import re, sys, unicodedata
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline, make_union
sys.stdout.reconfigure(encoding="utf-8")
SEED = 42
tr = pd.read_csv("data/sentiment/train.csv", keep_default_na=False)
def norm(s):
    s = unicodedata.normalize("NFKC", s).replace("İ", "i").replace("I", "ı").lower()
    s = re.sub(r"\b(video|vıdeo|foto|fotolar|açıqlama|yenilənib)\b", " ", s)
    return " ".join(re.findall(r"\w+", s))
tr["n"] = tr.title.map(norm)
rng = np.random.default_rng(SEED)

g = tr.groupby("n").id
gap = (tr.id - g.shift()).dropna()
perm = pd.Series(rng.permutation(tr.id.values), index=tr.index)
pgap = (perm.sort_values() - perm.sort_values().groupby(tr.n).shift()).dropna()
print("ID ORDER: gap between consecutive copies of the same headline, quantiles 10/50/90%")
print("  actual  ", gap.quantile([.1, .5, .9]).round().tolist(), "\n  shuffled", pgap.quantile([.1, .5, .9]).round().tolist())

u = tr.drop_duplicates("n").reset_index(drop=True)
X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, dtype=np.float32).fit_transform(u.n)
R, C, S = [], [], []
for i in range(0, len(u), 1000):
    m = (X[i:i+1000] @ X.T).tocoo(); k = (m.data >= .6) & (m.row + i < m.col)
    R.append(m.row[k] + i); C.append(m.col[k]); S.append(m.data[k])
R, C, S = map(np.concatenate, (R, C, S))
lab = tr.groupby("n").sentiment.agg(lambda s: s.mode()[0]).reindex(u.n).values
print("\nNEAR-DUPLICATES among", len(u), "unique headlines")
for lo, hi in ((.9, 1.01), (.8, .9), (.7, .8), (.6, .7)):
    k = (S >= lo) & (S < hi); print(f"  cosine {lo}-{min(hi,1)}: {k.sum()} pairs, same label {np.mean(lab[R[k]] == lab[C[k]])*100:.1f}%")
for t in (.8, .7, .6):
    k = S >= t
    nc, comp = connected_components(coo_matrix((np.ones(k.sum()), (R[k], C[k])), shape=(len(u),)*2), directed=False)
    gid = tr.n.map(dict(zip(u.n, comp))); tr[f"g{int(t*100)}"] = gid
    print(f"  threshold {t}: {nc} groups, largest {gid.value_counts().iloc[0]} rows")

def model():
    return make_pipeline(make_union(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=400000),
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        SGDClassifier(loss="log_loss", alpha=2e-6, class_weight="balanced", random_state=SEED))
print("\nSPLIT LEAKAGE: same simple TF-IDF + logistic model, 5 folds, Macro F1")
y = tr.sentiment.values
for name, grp in (("random", None), ("normalized headline", tr.n), ("near-dup 0.7", tr.g70), ("near-dup 0.6", tr.g60)):
    sp = StratifiedKFold(5, shuffle=True, random_state=SEED).split(tr, y) if grp is None else StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(tr, y, grp)
    oof = np.empty(len(tr), object); f = []
    for a, b in sp:
        oof[b] = model().fit(tr.n.values[a], y[a]).predict(tr.n.values[b]); f.append(f1_score(y[b], oof[b], average="macro"))
    print(f"  {name:20s} {np.mean(f):.4f} +- {np.std(f):.4f}", flush=True)
print(classification_report(y, oof, digits=3)); print(pd.crosstab(y, oof))
