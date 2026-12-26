"""Topic-disjoint validation, stricter: every group of near-duplicate headlines goes wholly to its most common topic, then whole topics are held out. Training data only."""
import sys
sys.path.insert(0, "finetune"); sys.path.insert(0, "analysis")
from train import *
from topic_cv import topic_clusters
df = pd.read_csv("data/relevance/train.csv", keep_default_na=False); df["key"] = df.title.map(normalize); y = df.relevant.values
t = topic_clusters(df.key.values); g = near_dup_groups(df.key.values, "relevance")
split = pd.DataFrame({"g": g, "t": t}).groupby("g").t.nunique()
print("near-duplicate groups spread over 2+ topics:", int((split > 1).sum()), "of", len(split), "| rows in them:", int(pd.Series(g).isin(split[split > 1].index).sum()))
t2 = pd.Series(g).map(pd.DataFrame({"g": g, "t": t}).groupby("g").t.agg(lambda s: s.mode()[0])).values
for name, grp in {"topics only": t, "topics, near-duplicate groups kept whole": t2}.items():
    P = np.zeros(len(df)); fs = []
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(df, y, grp):
        P[b] = baseline(42).fit(df.key.iloc[a], y[a]).predict_proba(df.key.iloc[b])[:, 1]; fs.append(round(f1_score(y[b], P[b] >= .5, average="macro"), 4))
    print(f"{name}: folds {fs} | all rows by cutoff:", {c: round(f1_score(y, P >= c, average="macro"), 4) for c in (.55, .5, .45, .4, .35, .3, .25)}, flush=True)
    if name != "topics only": pd.DataFrame({"id": df.id, "topic": grp, "p_tfidf": P}).to_csv("analysis/topic_folds_relevance.csv", index=False)
