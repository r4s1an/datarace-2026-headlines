"""Near-duplicates and split leakage for Relevance. Uses train.csv only.
Grouping uses word-stem (first 6 letters) TF-IDF, cheaper than the char n-grams used for Sentiment."""
import re, sys, time, unicodedata
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline, make_union
sys.stdout.reconfigure(encoding="utf-8")
SEED = 42; t0 = time.time()
tr = pd.read_csv("data/relevance/train.csv", keep_default_na=False)
def norm(s):
    s = unicodedata.normalize("NFKC", s).replace("İ", "i").replace("I", "ı").lower()
    s = re.sub(r"\b(video|vıdeo|foto|fotolar|açıqlama|yenilənib)\b", " ", s)
    return " ".join(re.findall(r"\w+", s))
tr["n"] = tr.title.map(norm)
u = tr.drop_duplicates("n").reset_index(drop=True)
X = TfidfVectorizer(tokenizer=lambda s: [w[:6] for w in s.split()], token_pattern=None, lowercase=False, sublinear_tf=True, dtype=np.float32).fit_transform(u.n)
XT = X.T.tocsr(); R, C, S = [], [], []
for i in range(0, len(u), 500):
    m = (X[i:i+500] @ XT).tocoo(); k = (m.data >= .6) & (m.row + i < m.col)
    R.append(m.row[k] + i); C.append(m.col[k]); S.append(m.data[k])
R, C, S = map(np.concatenate, (R, C, S)); print(f"similarity done {time.time()-t0:.0f}s", flush=True)
lab = (tr.groupby("n").relevant.mean().reindex(u.n).values >= .5)
for lo, hi in ((.9, 1.01), (.8, .9), (.7, .8), (.6, .7)):
    k = (S >= lo) & (S < hi); print(f"  cosine {lo}-{min(hi,1)}: {k.sum()} pairs, same label {np.mean(lab[R[k]] == lab[C[k]])*100:.1f}%")
for t in (.8, .7, .6):
    k = S >= t
    nc, comp = connected_components(coo_matrix((np.ones(k.sum()), (R[k], C[k])), shape=(len(u),)*2), directed=False)
    tr[f"g{int(t*100)}"] = tr.n.map(dict(zip(u.n, comp))); print(f"  threshold {t}: {nc} groups, largest {tr[f'g{int(t*100)}'].value_counts().iloc[0]} rows", flush=True)
def model():
    return make_pipeline(make_union(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=400000, dtype=np.float32),
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)), SGDClassifier(loss="log_loss", alpha=2e-6, class_weight="balanced", random_state=SEED))
y = tr.relevant.values; print("Macro F1, first 2 of 5 folds")
for name, grp in (("random", None), ("normalized headline", tr.n), ("near-dup 0.7", tr.g70), ("near-dup 0.6", tr.g60)):
    sp = StratifiedKFold(5, shuffle=True, random_state=SEED).split(tr, y) if grp is None else StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(tr, y, grp)
    f, P, Y = [], [], []
    for j, (a, b) in enumerate(sp):
        if j == 2: break
        p = model().fit(tr.n.values[a], y[a]).predict(tr.n.values[b]); f.append(f1_score(y[b], p, average="macro")); P.append(p); Y.append(y[b])
    print(f"  {name:20s} {np.mean(f):.4f}  folds {np.round(f, 4)}  {time.time()-t0:.0f}s", flush=True)
    if grp is not None: print(classification_report(np.concatenate(Y), np.concatenate(P), digits=3))
