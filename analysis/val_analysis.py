"""Cutoffs, TF-IDF blend and error breakdown for the XLM-R-large validation folds. Training data only.
Anything tuned is tuned on some groups of similar headlines and scored on the others (5-fold cross-fitting)."""
import sys, itertools, json
sys.path.insert(0, "finetune")
from train import *
from sklearn.model_selection import GroupKFold
sys.stdout.reconfigure(encoding="utf-8")
F = lambda y, p: f1_score(y, p, average="macro")
def fast(y, p, k):
    c = np.bincount(y * k + p, minlength=k * k).reshape(k, k); return (2 * np.diag(c) / np.maximum(c.sum(0) + c.sum(1), 1)).mean()
def tune(P, y, k):
    g = np.arange(-1, 1.01, .1); L = np.log(P + 1e-9); best = (-1, None)
    for b in itertools.product(g, repeat=k - 1):
        s = fast(y, (L + np.array((0,) + b)).argmax(1), k)
        if s > best[0]: best = (s, (0,) + b)
    return np.array(best[1])
def crossfit(P, y, G, k):
    o = np.empty(len(y), int); B = []
    for a, b in GroupKFold(5).split(P, y, G):
        w = tune(P[a], y[a], k); B.append(np.round(w, 1).tolist()); o[b] = (np.log(P[b] + 1e-9) + w).argmax(1)
    return o, B
for task in ("sentiment", "relevance"):
    col, labels = TASKS[task]; k = len(labels); print("\n#########", task)
    df = pd.read_csv(f"data/{task}/train.csv", keep_default_na=False); df["key"] = df.title.map(normalize); df["y"] = df[col].map({l: i for i, l in enumerate(labels)})
    v = pd.read_csv(f"val_{task}.csv"); pc = [c for c in v if c.startswith("p_")]
    tr = df[~df.id.isin(v.id)]; va = df.set_index("id").loc[v.id].reset_index(); P, y = v[pc].values, va.y.values
    G = near_dup_groups(va.key.values, task); n = va.key.map(va.key.value_counts()).values
    m = baseline(42).fit(tr.key, tr.y); T = m.predict_proba(va.key)
    base = F(y, P.argmax(1)); print(f"big model {base:.4f} | TF-IDF {F(y, T.argmax(1)):.4f}")
    o, B = crossfit(P, y, G, k); print(f"tuned cutoffs, cross-fitted {F(y, o):.4f}  offsets {B}")
    for w in (.9, .8, .7, .6, .5): print(f"  blend big {w}: {F(y, (w * P + (1 - w) * T).argmax(1)):.4f}", end="")
    W = .7 * P + .3 * T; o2, B2 = crossfit(W, y, G, k); print(f"\nblend 0.7 + cutoffs, cross-fitted {F(y, o2):.4f}")
    # paired bootstrap over groups
    _, gi = np.unique(G, return_inverse=True); rng = np.random.default_rng(0); ng = gi.max() + 1
    def conf(p): return np.array([np.bincount(gi, weights=(y * k + p == c), minlength=ng) for c in range(k * k)])
    def fb(C, w): c = (C @ w).reshape(k, k); return (2 * np.diag(c) / (c.sum(0) + c.sum(1))).mean()
    C0 = conf(P.argmax(1)); Ws = [np.bincount(rng.integers(0, ng, ng), minlength=ng) for _ in range(500)]
    print("big model 95% range", np.round(np.percentile([fb(C0, w) for w in Ws], [2.5, 97.5]), 4))
    for nm, p in (("cutoffs", o), ("blend 0.7", W.argmax(1)), ("blend+cutoffs", o2)):
        C = conf(p); d = [fb(C, w) - fb(C0, w) for w in Ws]; print(f"  {nm}: gain {np.mean(d):+.4f}, 95% range {np.round(np.percentile(d, [2.5, 97.5]), 4)}")
    q = P.argmax(1); u = va.drop_duplicates("key").index.values
    print(f"one row per unique headline: big {F(y[u], q[u]):.4f}, TF-IDF {F(y[u], T.argmax(1)[u]):.4f}")
    ru = va.title.str.contains("[а-яё]{3}", case=False, regex=True).values
    for nm, s in (("appears once", n == 1), ("2-5 copies", (n > 1) & (n < 6)), ("6+ copies", n > 5), ("Cyrillic", ru), ("Latin", ~ru)): print(f"  {nm:13s} rows {s.sum():6d}  F1 {F(y[s], q[s]):.4f}")
    c = P.max(1)
    for a, b in ((0, .6), (.6, .8), (.8, .95), (.95, 1.01)): s = (c >= a) & (c < b); print(f"  confidence {a}-{min(b,1)}: {s.mean()*100:.0f}% of rows, accuracy {np.mean(q[s]==y[s])*100:.1f}%")
    print(pd.crosstab(pd.Series(y, name="true").map(dict(enumerate(labels))), pd.Series(q, name="guess").map(dict(enumerate(labels)))))
    e = va.assign(g=q, c=c, n=n).drop_duplicates("key"); e = e[e.y != e.g]; print("unique wrong", len(e), "of", len(u))
    for (t, g), d in e.groupby(["y", "g"]):
        print(f"\n-- specialists {labels[t]}, model {labels[g]}: {len(d)}")
        for r in d.sample(min(22, len(d)), random_state=3).itertuples(): print(f"  {r.c:.2f} x{r.n} {r.title[:125]}")
