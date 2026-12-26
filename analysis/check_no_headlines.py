"""List files that quote a headline from the dataset. Run before sharing: python analysis/check_no_headlines.py FILE..."""
import json, re, sys
import pandas as pd
norm = lambda s: " ".join(re.findall(r"\w+", s.lower()))
T = set()
for f in ("data/sentiment/train.csv", "data/relevance/train.csv", "data/sentiment/test.csv"):
    T |= {norm(t) for t in pd.read_csv(f, keep_default_na=False).title}
# every run of 5 words found in a headline
G = {" ".join(w[i:i + 5]) for t in T for w in [t.split()] for i in range(len(w) - 4)}
T4 = {t for t in T if len(t.split()) >= 3}
bad = 0
for f in sys.argv[1:]:
    try: s = open(f, encoding="utf-8").read()
    except UnicodeDecodeError: print("BINARY", f); bad += 1; continue
    for n, line in enumerate(s.splitlines(), 1):
        w = norm(line).split()
        hit = [" ".join(w[i:i + 5]) for i in range(len(w) - 4) if " ".join(w[i:i + 5]) in G]
        hit += [q for q in map(norm, re.findall(r'["“«|`]([^"”»|`]{8,})["”»|`]', line)) if q in T4]
        if hit: bad += 1; print(f"{f}:{n}: {hit[0]}")
print("lines or files to review:", bad)
