"""Fine-tune a multilingual encoder on headlines. Uses train.csv only, never test.csv.

--fold K : hold out near-duplicate fold K, report Macro F1 next to the TF-IDF baseline on the same fold.
--val_ids F : hold out exactly the rows listed in F (e.g. val_probs.csv of an earlier run), to compare or blend models.
--full   : train on all rows and save the model in half precision.
"""
import argparse, json, random, re, time, unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from huggingface_hub import HfApi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline, make_union
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

TASKS = {"sentiment": ("sentiment", ["Neqativ", "Neytral", "Pozitiv"]), "relevance": ("relevant", [0, 1])}


def normalize(title):
    """Key for finding repeated headlines: lowercase, no media tags, no punctuation."""
    s = unicodedata.normalize("NFKC", title).replace("İ", "i").replace("I", "ı").lower()
    s = re.sub(r"\b(video|vıdeo|foto|fotolar|açıqlama|yenilənib)\b", " ", s)
    return " ".join(re.findall(r"\w+", s))


def clean(title):
    """Model input: original casing and punctuation kept, only unicode and spaces tidied."""
    return " ".join(unicodedata.normalize("NFKC", title).split())


def near_dup_groups(keys, task, threshold=0.7):
    u = pd.Series(keys).drop_duplicates().reset_index(drop=True)
    if task == "sentiment":
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, dtype=np.float32)
    else:
        vec = TfidfVectorizer(tokenizer=lambda s: [w[:6] for w in s.split()], token_pattern=None, lowercase=False, sublinear_tf=True, dtype=np.float32)
    X = vec.fit_transform(u)
    XT, R, C = X.T.tocsr(), [], []
    for i in range(0, len(u), 500):
        m = (X[i:i + 500] @ XT).tocoo()
        k = (m.data >= threshold) & (m.row + i < m.col)
        R.append(m.row[k] + i); C.append(m.col[k])
    R, C = np.concatenate(R), np.concatenate(C)
    comp = connected_components(coo_matrix((np.ones(len(R)), (R, C)), shape=(len(u),) * 2), directed=False)[1]
    return pd.Series(keys).map(dict(zip(u, comp))).values


def baseline(seed):
    return make_pipeline(make_union(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=400000, dtype=np.float32),
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)),
        SGDClassifier(loss="log_loss", alpha=2e-6, class_weight="balanced", random_state=seed))


def dedupe(df):
    """One row per repeated headline, with its most common label."""
    lab = df.groupby("key").y.agg(lambda s: s.mode()[0])
    d = df.drop_duplicates("key").copy()
    d["y"] = d.key.map(lab)
    return d.reset_index(drop=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="FacebookAI/xlm-roberta-large", help="hub name, or a folder with a model saved by train.py or pretrain.py")
    p.add_argument("--tag", help="name for the output folder instead of the model name")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--fold", type=int, choices=range(5))
    g.add_argument("--val_ids", help="CSV with an id column")
    g.add_argument("--full", action="store_true")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--max_len", type=int, default=64)
    p.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=0, help="debug: use only this many rows")
    a = p.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if cuda else "cpu")
    print("torch", torch.__version__, "transformers", transformers.__version__, "device", torch.cuda.get_device_name() if cuda else "cpu", flush=True)
    name = "full" if a.full else "valids" if a.val_ids else f"fold{a.fold}"
    amp = cuda and a.precision == "fp16"
    out = Path(a.out) / f"{a.task}_{a.tag or a.model.split('/')[-1]}_{name}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)

    target, labels = TASKS[a.task]
    df = pd.read_csv(a.data, keep_default_na=False)
    if a.limit:
        df = df.sample(a.limit, random_state=a.seed).reset_index(drop=True)
    df["key"], df["text"], df["y"] = df.title.map(normalize), df.title.map(clean), df[target].map({l: i for i, l in enumerate(labels)})
    assert df.y.notna().all()

    info = vars(a).copy()
    if a.full:
        tr, va = df, None
    else:
        if a.val_ids:
            held = df.id.isin(pd.read_csv(a.val_ids).id).values
            tri, vai = np.flatnonzero(~held), np.flatnonzero(held)
            assert len(vai) and not set(df.key.iloc[tri]) & set(df.key.iloc[vai]), "validation ids missing or repeated headlines leak into training"
        else:
            grp = near_dup_groups(df.key.values, a.task)
            tri, vai = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(df, df.y, grp))[a.fold]
        tr, va = df.iloc[tri], df.iloc[vai].reset_index(drop=True)
        info["baseline_f1"] = f1_score(va.y, baseline(42).fit(tr.key, tr.y).predict(va.key), average="macro")
        print(f"{name}: train {len(tr)} rows, validation {len(va)} rows | TF-IDF baseline Macro F1 {info['baseline_f1']:.4f}", flush=True)
    tr = dedupe(tr)
    print("training on", len(tr), "unique headlines", flush=True)

    info["revision"] = None if Path(a.model).is_dir() else HfApi().model_info(a.model).sha
    tok = AutoTokenizer.from_pretrained(a.model, revision=info["revision"] or "main")
    model = AutoModelForSequenceClassification.from_pretrained(a.model, revision=info["revision"] or "main", num_labels=len(labels), ignore_mismatched_sizes=True).float().to(dev)  # a model saved for the other task gets a new output layer
    info["parameters"] = sum(x.numel() for x in model.parameters())
    print("model", a.model, "revision", info["revision"], "parameters", f"{info['parameters']:,}", flush=True)

    def batch(texts):
        return tok(list(texts), truncation=True, max_length=a.max_len, padding=True, pad_to_multiple_of=8, return_tensors="pt").to(dev)

    def predict(texts):
        model.eval()
        texts = np.asarray(texts, dtype=object); order = np.argsort([len(t) for t in texts]); P = np.zeros((len(texts), len(labels)), np.float32)
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            for i in range(0, len(order), 256):
                j = order[i:i + 256]
                P[j] = model(**batch(texts[j])).logits.float().softmax(-1).cpu().numpy()
        return P

    nodecay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    opt = torch.optim.AdamW([
        {"params": [q for n, q in model.named_parameters() if not n.endswith(nodecay)], "weight_decay": 0.01},
        {"params": [q for n, q in model.named_parameters() if n.endswith(nodecay)], "weight_decay": 0.0}], lr=a.lr)
    steps = a.epochs * -(-len(tr) // a.batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    rng, X, Y = np.random.default_rng(a.seed), tr.text.values, torch.tensor(tr.y.values.astype("int64"))
    info["history"], step, t0, run = [], 0, time.time(), 0.0
    for ep in range(a.epochs):
        model.train()
        perm = rng.permutation(len(tr))
        for i in range(0, len(perm), a.batch):
            j = perm[i:i + a.batch]
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                logits = model(**batch(X[j])).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), Y[j].to(dev))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            before = scaler.get_scale(); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            if scaler.get_scale() >= before:
                sched.step()
            step += 1; run += loss.item()
            if step % 100 == 0 or step == steps:
                el = time.time() - t0
                print(f"epoch {ep + 1} step {step}/{steps} loss {run / ((step - 1) % 100 + 1):.4f} elapsed {el / 60:.1f} min, left ~{el / step * (steps - step) / 60:.1f} min", flush=True); run = 0.0
        if va is not None:
            P = predict(va.text.values); f = f1_score(va.y, P.argmax(1), average="macro"); info["history"].append(f)
            print(f"=== epoch {ep + 1}: Macro F1 {f:.4f} (baseline {info['baseline_f1']:.4f})", flush=True)
            pd.DataFrame(P, columns=[f"p_{l}" for l in labels]).assign(id=va.id, y=va.y).to_csv(out / "val_probs.csv", index=False)
            (out / "info.json").write_text(json.dumps(info, indent=2))
    if va is not None:
        print(classification_report(va.y, P.argmax(1), target_names=[str(l) for l in labels], digits=3))
    else:
        model.half().save_pretrained(out / "model"); tok.save_pretrained(out / "model")
    if cuda:
        info["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    (out / "info.json").write_text(json.dumps(info, indent=2))
    print("saved to", out)


if __name__ == "__main__":
    main()
