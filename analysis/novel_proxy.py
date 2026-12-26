"""Why do blends gain less in public than locally? Check novelty, then re-score options on the most novel validation rows.

Novelty of a headline = word-stem TF-IDF cosine to its closest TRAINING headline (vectorizer fitted on training rows only).
The test file is used for one descriptive histogram only; nothing is fitted on it and no prediction depends on it.
"""
import sys
sys.path.insert(0, "finetune")
from train import *
F = lambda y, p: f1_score(y, p, average="macro")
EDGES = [0, .3, .4, .5, .6, .7, 1.01]
def nearest(vec, A, keys):
    u = pd.Series(keys).drop_duplicates(); Q = vec.transform(u)
    s = np.concatenate([(Q[i:i + 500] @ A).max(axis=1).toarray().ravel() for i in range(0, Q.shape[0], 500)])
    return pd.Series(keys).map(dict(zip(u, s))).values
mk = lambda: TfidfVectorizer(tokenizer=lambda s: [w[:6] for w in s.split()], token_pattern=None, lowercase=False, sublinear_tf=True, dtype=np.float32)
test = pd.read_csv("data/relevance/test.csv", keep_default_na=False).title.map(normalize).values
for task, f, fb in [("relevance", "val/val_relevance.csv", "val/val_relevance_mdeberta.csv"), ("sentiment", "val/val_sentiment.csv", "val/val_sentiment_mdeberta.csv")]:
    target, labels = TASKS[task]; pc = [f"p_{l}" for l in labels]
    df = pd.read_csv(f"data/{task}/train.csv", keep_default_na=False); df["key"] = df.title.map(normalize); df["y"] = df[target].map({l: i for i, l in enumerate(labels)})
    v = pd.read_csv(f).set_index("id"); va = df.set_index("id").loc[v.index]; tr = df[~df.id.isin(v.index)]; y = v.y.values
    A, B = v[pc].values, pd.read_csv(fb).set_index("id").loc[v.index, pc].values; C = baseline(42).fit(tr.key, tr.y).predict_proba(va.key)
    vec = mk(); s = nearest(vec, vec.fit_transform(tr.key.drop_duplicates()).T.tocsr(), va.key.values)
    print(f"\n##### {task}")
    if task == "relevance":
        vt = mk(); st = nearest(vt, vt.fit_transform(df.key.drop_duplicates()).T.tocsr(), test)
        h = lambda x: np.round(np.histogram(x, EDGES)[0] / len(x), 3)
        print("  share of rows by similarity to closest training headline, buckets", EDGES)
        print("   validation:", h(s), "median", round(float(np.median(s)), 3)); print("   test      :", h(st), "median", round(float(np.median(st)), 3))
    if task == "relevance":
        opts = {"TF-IDF": C, "XLM-R": A, "XLM-R .6 + TF-IDF .4 (submitted 04)": .6 * A + .4 * C, "XLM-R .8 + TF-IDF .2": .8 * A + .2 * C, "mDeBERTa": B, "XLM-R .5 + mDeBERTa .5": .5 * A + .5 * B, "XLM-R .6 + mDeBERTa .4": .6 * A + .4 * B, "XLM-R .5 + mDeBERTa .4 + TF-IDF .1": .5 * A + .4 * B + .1 * C}
        cuts = [.5, .45, .4, .35, .3]
    else:
        opts = {"TF-IDF": C, "XLM-R (submitted 02)": A, "mDeBERTa": B, "XLM-R .5 + mDeBERTa .3 + TF-IDF .2 (submitted 05)": .5 * A + .3 * B + .2 * C, "XLM-R .6 + mDeBERTa .4": .6 * A + .4 * B, "XLM-R .5 + mDeBERTa .5": .5 * A + .5 * B, "XLM-R .55 + mDeBERTa .35 + TF-IDF .1": .55 * A + .35 * B + .1 * C, "XLM-R .6 + TF-IDF .4": .6 * A + .4 * C}
        cuts = [None]
    subsets = {"all": s >= 0, "<0.6": s < .6, "<0.5": s < .5, "<0.4": s < .4}
    print("  rows:", {k: int(m.sum()) for k, m in subsets.items()}, "| share of class", labels[-1], {k: round(float((y[m] == len(labels) - 1).mean()), 3) for k, m in subsets.items()})
    for nm, P in opts.items():
        for c in cuts:
            pred = (lambda P: P.argmax(1)) if c is None else (lambda P: (P[:, 1] >= c).astype(int))
            print(f"  {nm + ('' if c is None else f' @ {c}'):52s}", "  ".join(f"{k} {F(y[m], pred(P[m])):.4f}" for k, m in subsets.items()))
