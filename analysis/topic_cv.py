"""Topic-disjoint validation for Relevance (idea from a teammate's briefing): cluster training headlines into 600 topics and hold out whole topics.
Checks our TF-IDF baseline (public 0.80495 at cutoff 0.5) and where its best cutoff lies. Training data only."""
import sys
sys.path.insert(0, "finetune")
from train import *
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize as l2

def topic_clusters(keys, k=600, seed=42):
    u = pd.Series(keys).drop_duplicates().reset_index(drop=True)
    X = TfidfVectorizer(min_df=3, sublinear_tf=True, dtype=np.float32).fit_transform(u)
    Z = l2(TruncatedSVD(128, random_state=seed).fit_transform(X))
    c = MiniBatchKMeans(k, random_state=seed, n_init=3, batch_size=4096).fit_predict(Z)
    return pd.Series(keys).map(dict(zip(u, c))).values

if __name__ == "__main__":
    df = pd.read_csv("data/relevance/train.csv", keep_default_na=False); df["key"] = df.title.map(normalize); y = df.relevant.values
    t = topic_clusters(df.key.values); sz = pd.Series(t).value_counts()
    print("topics", len(sz), "| rows per topic: median", int(sz.median()), "largest", int(sz.max()), "| relevant share per topic: 10th-90th percentile", np.round(df.groupby(t).relevant.mean().quantile([.1, .9]).values, 2))
    P = np.zeros(len(df)); fold = np.zeros(len(df), int)
    for k, (a, b) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(df, y, t)):
        P[b] = baseline(42).fit(df.key.iloc[a], y[a]).predict_proba(df.key.iloc[b])[:, 1]; fold[b] = k
        print(f"  fold {k}: {len(b)} rows, Macro F1 at 0.5: {f1_score(y[b], P[b] >= .5, average='macro'):.4f}", flush=True)
    print("topic-disjoint, all folds, by cutoff:", {c: round(f1_score(y, P >= c, average="macro"), 4) for c in (.6, .55, .5, .45, .4, .35, .3, .25, .2)})
    pd.DataFrame({"id": df.id, "topic": t, "fold": fold, "p_tfidf": P}).to_csv("analysis/topic_folds_relevance.csv", index=False)
