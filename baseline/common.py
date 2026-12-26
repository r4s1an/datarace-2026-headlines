import re
import unicodedata

TASKS = {
    "sentiment": {"target": "sentiment", "labels": {"Pozitiv", "Neytral", "Neqativ"}},
    "relevance": {"target": "relevant", "labels": {0, 1}},
}


def normalize(title):
    """Lowercase with Azerbaijani dotted/dotless i, drop media tags and punctuation."""
    s = unicodedata.normalize("NFKC", title).replace("İ", "i").replace("I", "ı").lower()
    s = re.sub(r"\b(video|vıdeo|foto|fotolar|açıqlama|yenilənib)\b", " ", s)
    return " ".join(re.findall(r"\w+", s))
