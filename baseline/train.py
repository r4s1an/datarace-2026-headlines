"""TF-IDF (char + word) with logistic regression. Fitted on train.csv only."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline, make_union

from common import TASKS, normalize

p = argparse.ArgumentParser()
p.add_argument("--task", choices=TASKS, required=True)
p.add_argument("--data", required=True)
p.add_argument("--model", required=True)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()

df = pd.read_csv(a.data, keep_default_na=False)
model = make_pipeline(
    make_union(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=400000, dtype=np.float32),
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32),
    ),
    SGDClassifier(loss="log_loss", alpha=2e-6, class_weight="balanced", random_state=a.seed),
)
model.fit(df.title.map(normalize), df[TASKS[a.task]["target"]])
Path(a.model).parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, a.model, compress=3)
clf = model[-1]
print(a.task, "rows", len(df), "classifier parameters", clf.coef_.size + clf.intercept_.size)
