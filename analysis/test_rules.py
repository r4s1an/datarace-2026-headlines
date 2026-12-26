"""Team hypotheses about Sentiment labels, checked on unique training headlines and on the XLM-R-large validation fold."""
import contextlib, sys
sys.path.insert(0, "finetune")
from train import *
sys.stdout.reconfigure(encoding="utf-8")
L = ["Neqativ", "Neytral", "Pozitiv"]
df = pd.read_csv("data/sentiment/train.csv", keep_default_na=False); df["key"] = df.title.map(normalize); df["y"] = df.sentiment.map({l: i for i, l in enumerate(L)})
u = dedupe(df); v = pd.read_csv("val/val_sentiment.csv").set_index("id")
k, t = u.key, u.title
has = lambda p, s=k: s.str.contains(p, regex=True)
NAME = r"\b[A-ZÇƏĞİÖŞÜ][a-zçəğıöşü]+ [A-ZÇƏĞİÖŞÜ][a-zçəğıöşü]+(?:ov|ova|yev|yeva|zadə|lı|li|lu|lü|ski|skaya)(?:a|ə|ya|yə|dan|dən|ın|in|nın|nin|un|ün)?\b"
first = has(r"\b(?:birinci|birincisi|birincilik|ilk|1 ci|1ci)\b"); grade = has(r"\b(?:birinci|1 ci|ilk)\s+(?:sinif|sinfə|sinfin|siniflər|sinfi)")
name = has(NAME, t); minister = has(r"əmrullayev|əmirullayev|\bnazir\b|\bnaziri\b")
periodic = has(r"imtahan|qəbul|buraxılış|bilik günü|son zəng|tətil|dərs ili|qeydiyyat|olimpiada")
R = {"ALL headlines": has(""), "1. first/birinci/ilk, not first grade": first & ~grade, "   of these: 'birinci oldu / birincisi / birincilik'": has(r"birinci ol|birincisi|birincilik"), "   first grade (birinci sinif)": grade,
     "2. periodic events, any": periodic, "   exams (imtahan, buraxılış)": has(r"imtahan|buraxılış"), "   admission (qəbul)": has(r"qəbul"), "   Bilik Günü": has("bilik günü"), "   Son zəng": has("son zəng"), "   holidays (tətil)": has("tətil"), "   olympiad": has("olimpiada"), "   'başa çat / yekunlaş'": has("başa çat|yekunlaş"),
     "3. named person, any": name, "   named person, not minister": name & ~minister, "   minister": minister, "   Əmrullayev": has("əmrullayev|əmirullayev"),
     "   minister took part/visited": minister & has(r"iştirak|görüş|ziyarət|oldu\b|olub|tanış"), "   minister speaking (quote)": minister & has(r"[:\"“”«]", t), "   named non-minister, speaking (quote)": name & ~minister & has(r"[:\"“”«]", t), "   named non-minister, no quote": name & ~minister & ~has(r"[:\"“”«]", t), "   expert (ekspert)": has("ekspert")}
print(f"{'rule':52s} {'unique':>6s}  Neq  Ney  Poz | validation: n, true Poz%, model Poz%, accuracy")
iv = u.id.isin(v.index)
vv = v.loc[u.id[iv]]; G = pd.Series(vv[[c for c in v if c.startswith('p_')]].values.argmax(1), index=u.index[iv])
for n, m in R.items():
    s = u.y[m].value_counts(normalize=True).mul(100); j = m & iv; a, g = u.y[j], G[j[j].index]
    print(f"{n:52s} {m.sum():6d} {s.get(0,0):4.0f} {s.get(1,0):4.0f} {s.get(2,0):4.0f} | {j.sum():5d} {np.mean(a==2)*100:4.0f} {np.mean(g==2)*100:4.0f} {np.mean(a==g)*100:4.0f}")
for q in ("bilik günü", "mühazirə oxu"):
    print("\n", q); m = has(q)
    for r in u[m].sample(min(10, m.sum()), random_state=1).itertuples(): print("  ", r.sentiment, "|", r.title[:120])
