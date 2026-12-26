"""What might we be missing? Training data only.
1. Novelty: score by similarity of each validation headline to its closest training headline.
2. Repeats: does the number of copies per headline in training matter (TF-IDF as a cheap stand-in)?
3. Class share: how Relevance Macro F1 moves if fewer headlines are relevant.
"""
import sys
sys.path.insert(0, "finetune")
from train import *

F = lambda y, p, w=None: f1_score(y, p, average="macro", sample_weight=w)
for task, f, others, wn in [("relevance", "val/val_relevance.csv", [], [.6]), ("sentiment", "val/val_sentiment.csv", ["val/val_sentiment_mdeberta.csv"], [.5, .3])]:
    target, labels = TASKS[task]; pc = [f"p_{l}" for l in labels]
    df = pd.read_csv(f"data/{task}/train.csv", keep_default_na=False)
    df["key"] = df.title.map(normalize); df["y"] = df[target].map({l: i for i, l in enumerate(labels)})
    v = pd.read_csv(f).set_index("id"); va = df.set_index("id").loc[v.index]; tr = df[~df.id.isin(v.index)]
    y = va.y.values; assert (y == v.y.values).all()
    N = [v[pc].values] + [pd.read_csv(o).set_index("id").loc[v.index, pc].values for o in others]
    ded = dedupe(tr); n = tr.key.value_counts()
    T = {}
    m = baseline(42).fit(tr.key, tr.y); T["every copy"] = m.predict_proba(va.key)
    for nm, w in {"each headline once": None, "sqrt(copies)": np.sqrt(ded.key.map(n).values), "copies, max 3": np.minimum(ded.key.map(n).values, 3).astype(float)}.items():
        m = baseline(42); m.fit(ded.key, ded.y, **({} if w is None else {"sgdclassifier__sample_weight": w})); T[nm] = m.predict_proba(va.key)
    neural = N[0]
    mix = lambda C: sum(w * P for w, P in zip(wn, N)) + (1 - sum(wn)) * C
    print(f"\n##### {task}: {len(y)} rows | neural {F(y, neural.argmax(1)):.4f}")
    for nm, C in T.items(): print(f"  TF-IDF trained on {nm:20s} alone {F(y, C.argmax(1)):.4f}  in blend {F(y, mix(C).argmax(1)):.4f}")
    B = mix(T["every copy"])
    vec = TfidfVectorizer(tokenizer=lambda s: [w[:6] for w in s.split()], token_pattern=None, lowercase=False, sublinear_tf=True, dtype=np.float32)
    A = vec.fit_transform(ded.key).T.tocsr(); uq = va.key.drop_duplicates(); Q = vec.transform(uq)
    sim = np.concatenate([(Q[i:i + 500] @ A).max(axis=1).toarray().ravel() for i in range(0, Q.shape[0], 500)])
    s = va.key.map(dict(zip(uq, sim))).values; cp = va.key.map(va.key.value_counts()).values
    print("  closest training headline:  rows  class shares | TF-IDF  neural  blend")
    for lo, hi in [(0, .3), (.3, .4), (.4, .5), (.5, .6), (.6, 1.01)]:
        k = (s >= lo) & (s < hi)
        print(f"   {lo:.1f}-{min(hi, 1):.1f}  {k.sum():6d}  {np.round(np.bincount(y[k], minlength=len(labels)) / k.sum(), 2)} | " + "  ".join(f"{F(y[k], P[k].argmax(1)):.4f}" for P in (T["every copy"], neural, B)))
    print("  copies in validation:")
    for lo, hi in [(1, 1), (2, 3), (4, 9), (10, 10**9)]:
        k = (cp >= lo) & (cp <= hi); print(f"   {lo}-{hi if hi < 10**9 else ''}: {k.sum():6d} rows, shares {np.round(np.bincount(y[k], minlength=len(labels)) / k.sum(), 2)} neural {F(y[k], neural[k].argmax(1)):.4f} blend {F(y[k], B[k].argmax(1)):.4f}")
    if task == "relevance":
        for share in (.278, .22, .18, .15):
            w = np.where(y == 1, share / y.mean(), (1 - share) / (1 - y.mean()))
            print(f"  if {share:.0%} were relevant: TF-IDF {F(y, T['every copy'].argmax(1), w):.4f} neural {F(y, neural.argmax(1), w):.4f} blend {F(y, B.argmax(1), w):.4f}")
