"""Predict each test row from its own headline only. No fitting here."""
import argparse

import joblib
import pandas as pd

from common import TASKS, normalize

p = argparse.ArgumentParser()
p.add_argument("--task", choices=TASKS, required=True)
p.add_argument("--model", required=True)
p.add_argument("--input", required=True)
p.add_argument("--output", required=True)
a = p.parse_args()

df = pd.read_csv(a.input, keep_default_na=False)
out = pd.DataFrame({"id": df.id, "label": joblib.load(a.model).predict(df.title.map(normalize))})
assert out.id.is_unique and set(out.label) <= TASKS[a.task]["labels"]
out.to_csv(a.output, index=False, lineterminator="\n")
print(a.output, len(out))
