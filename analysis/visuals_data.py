"""Numbers for the data overview page. Training data only; test.csv is not read."""
import json, sys
from collections import Counter
sys.path.insert(0, "finetune")
from train import *
def lang(s):
    c = len(re.findall("[а-яё]", s.lower())); l = len(re.findall("[a-zəöüğışç]", s.lower()))
    return "ru" if c > l else "az"
out = {}
for task in ("sentiment", "relevance"):
    col, labels = TASKS[task]
    df = pd.read_csv(f"data/{task}/train.csv", keep_default_na=False)
    df["key"], df["y"], df["lang"] = df.title.map(normalize), df[col], df.title.map(lang)
    o = out[task] = {"rows": len(df), "unique": int(df.key.nunique()), "labels": [str(l) for l in labels]}
    o["counts"] = {str(l): int((df.y == l).sum()) for l in labels}
    sz = df.groupby("key").size()
    o["repeats"] = [{"bin": n, "rows": int(sz[(sz >= a) & (sz <= b)].sum()), "heads": int(((sz >= a) & (sz <= b)).sum())} for n, a, b in (("1", 1, 1), ("2", 2, 2), ("3-5", 3, 5), ("6-10", 6, 10), ("11+", 11, 10**9))]
    o["lang"] = {g: {"rows": len(d), **{str(l): round(float((d.y == l).mean()) * 100, 1) for l in labels}} for g, d in df.groupby("lang")}
    # words: log-odds z-score with a prior, on unique headlines, then show the label share among headlines containing the word
    u = dedupe(df); tot = Counter(); by = {l: Counter() for l in labels}
    for k, y in zip(u.key, u.y):
        w = {x for x in k.split() if len(x) > 2 and not x.isdigit()}; tot.update(w); by[y].update(w)
    N = sum(tot.values()); nl = {l: sum(by[l].values()) for l in labels}; A = 2000; o["words"] = {}
    for l in labels:
        r = []
        for w, c in tot.items():
            if c < 40: continue
            a = A * c / N; x = by[l][w]; z = c - x; n1, n2 = nl[l], N - nl[l]
            d = np.log((x + a) / (n1 + A - x - a)) - np.log((z + a) / (n2 + A - z - a))
            r.append((d / np.sqrt(1 / (x + a) + 1 / (z + a)), w, c, round(x / c * 100)))
        o["words"][str(l)] = [{"w": w, "n": c, "share": s} for _, w, c, s in sorted(r, reverse=True)[:12]]
    grp = near_dup_groups(df.key.values, task); y = df.y.values
    P = np.zeros((len(df), len(labels))); f = []
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(df, y, grp):
        m = baseline(42).fit(df.key.values[a], y[a]); assert list(m.classes_) == labels
        P[b] = m.predict_proba(df.key.values[b]); f.append(float(f1_score(y[b], np.array(labels)[P[b].argmax(1)], average="macro"))); print(task, f[-1], flush=True)
    df["p"], df["conf"] = np.array(labels)[P.argmax(1)], P.max(1)
    o["folds"] = f; o["cm"] = [[int(((df.y == t) & (df.p == q)).sum()) for q in labels] for t in labels]
    n = df.groupby("key").size()
    e = df.drop_duplicates("key"); e = e[e.y != e.p]; rows = []
    for (t, q), d in e.groupby(["y", "p"]):
        for r in d.sample(min(len(d), 50 if task == "sentiment" else 100), random_state=42).itertuples():
            rows.append({"t": r.title, "y": str(t), "p": str(q), "c": round(r.conf * 100), "n": int(n[r.key])})
    o["wrong_unique"] = len(e); o["confusing"] = rows
json.dump(out, open("analysis/visuals_data.json", "w", encoding="utf-8"), ensure_ascii=False)
for t in out: print(t, {k: v for k, v in out[t].items() if k != "confusing"}, len(out[t]["confusing"]))
