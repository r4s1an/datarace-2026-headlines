"""Continue masked-language pre-training of an encoder on the unique TRAINING headlines. No labels, never test.csv.

Headlines listed in --exclude (validation rows of the trials) are left out, so later trial scores stay fair.
The encoder is saved after every epoch; pass the output folder to train.py as --model.
"""
import argparse, json, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from huggingface_hub import HfApi
from transformers import AutoModelForMaskedLM, AutoTokenizer, get_linear_schedule_with_warmup

from train import clean, normalize


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True, help="train.csv files")
    p.add_argument("--exclude", nargs="*", default=[], metavar="TRAIN_CSV=IDS_CSV", help="leave out the headlines of these ids")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="FacebookAI/xlm-roberta-large")
    p.add_argument("--lm_head_from", help="for an encoder published without its masked-word output layer (e.g. BAAI/bge-m3): copy that layer from this model of the same architecture and vocabulary, instead of starting it from random weights")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max_len", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=0, help="debug: use only this many headlines")
    a = p.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    amp = torch.cuda.is_available()
    dev = torch.device("cuda" if amp else "cpu")
    print("torch", torch.__version__, "transformers", transformers.__version__, "device", dev, flush=True)

    df = pd.concat([pd.read_csv(f, keep_default_na=False)[["title"]] for f in a.data], ignore_index=True)
    df["key"], df["text"] = df.title.map(normalize), df.title.map(clean)
    df = df[df.text != ""].drop_duplicates("key")
    held = set()
    for pair in a.exclude:
        src, ids = pair.split("=")
        t = pd.read_csv(src, keep_default_na=False)
        t = t[t.id.isin(pd.read_csv(ids).id)]
        assert len(t), f"no ids of {ids} found in {src}"
        held |= set(t.title.map(normalize))
    out_mask = df.key.isin(held).values
    X = df.text.values[~out_mask]
    H = df.text.values[out_mask]
    H = H[np.random.default_rng(0).permutation(len(H))[:2000]]
    if a.limit:
        X, H = X[:a.limit], H[:100]
    print(f"headlines: {len(X)} for training, {out_mask.sum()} left out", flush=True)

    rev = None if Path(a.model).is_dir() else HfApi().model_info(a.model).sha
    tok = AutoTokenizer.from_pretrained(a.model, revision=rev or "main")
    model = AutoModelForMaskedLM.from_pretrained(a.model, revision=rev or "main").float().to(dev)
    if a.lm_head_from:
        src = AutoModelForMaskedLM.from_pretrained(a.lm_head_from).lm_head
        assert src.dense.weight.shape == model.lm_head.dense.weight.shape and src.bias.shape == model.lm_head.bias.shape, "different size or vocabulary"
        with torch.no_grad():
            model.lm_head.dense.load_state_dict(src.dense.state_dict()); model.lm_head.layer_norm.load_state_dict(src.layer_norm.state_dict())
            model.lm_head.bias.copy_(src.bias.to(dev))
        del src
    print("model", a.model, "revision", rev, flush=True)

    def mlm_loss(texts, gen):
        """Hide 15% of the tokens (80% mask, 10% random, 10% unchanged) and score only those."""
        b = tok(list(texts), truncation=True, max_length=a.max_len, padding=True, pad_to_multiple_of=8, return_tensors="pt")
        ids = b["input_ids"]
        special = torch.isin(ids, torch.tensor(tok.all_special_ids))
        pick = (torch.rand(ids.shape, generator=gen) < 0.15) & ~special
        if not pick.any():
            pick[0, 1] = True
        y, r = ids[pick].to(dev), torch.rand(ids.shape, generator=gen)
        x = ids.clone()
        x[pick & (r < 0.8)] = tok.mask_token_id
        rnd = pick & (r >= 0.8) & (r < 0.9)
        x[rnd] = torch.randint(len(tok), (int(rnd.sum()),), generator=gen)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            h = model.base_model(input_ids=x.to(dev), attention_mask=b["attention_mask"].to(dev)).last_hidden_state
            logits = model.lm_head(h[pick.to(dev)])
        return torch.nn.functional.cross_entropy(logits.float(), y)

    def held_loss():
        model.eval(); g = torch.Generator().manual_seed(0)
        with torch.no_grad():
            return float(np.mean([mlm_loss(H[i:i + 64], g).item() for i in range(0, len(H), 64)])) if len(H) else None

    nodecay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    opt = torch.optim.AdamW([
        {"params": [q for n, q in model.named_parameters() if not n.endswith(nodecay)], "weight_decay": 0.01},
        {"params": [q for n, q in model.named_parameters() if n.endswith(nodecay)], "weight_decay": 0.0}], lr=a.lr)
    steps = a.epochs * -(-len(X) // a.batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    info = {**vars(a), "revision": rev, "headlines": len(X), "held_out_loss": [held_loss()]}
    print("=== before: held-out loss", info["held_out_loss"][0], flush=True)
    rng, gen, step, run, t0 = np.random.default_rng(a.seed), torch.Generator().manual_seed(a.seed), 0, 0.0, time.time()
    for ep in range(a.epochs):
        model.train(); perm = rng.permutation(len(X))
        for i in range(0, len(perm), a.batch):
            loss = mlm_loss(X[perm[i:i + a.batch]], gen)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            before = scaler.get_scale(); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            if scaler.get_scale() >= before:
                sched.step()
            step += 1; run += loss.item()
            if step % 100 == 0 or step == steps:
                el = time.time() - t0
                print(f"epoch {ep + 1} step {step}/{steps} loss {run / ((step - 1) % 100 + 1):.4f} elapsed {el / 60:.1f} min, left ~{el / step * (steps - step) / 60:.1f} min", flush=True); run = 0.0
        info["held_out_loss"].append(held_loss()); info["epochs_done"] = ep + 1
        print(f"=== epoch {ep + 1}: held-out loss {info['held_out_loss'][-1]}", flush=True)
        enc = model.base_model
        enc.save_pretrained(out, state_dict={k: v.detach().half().cpu() for k, v in enc.state_dict().items()}); tok.save_pretrained(out)
        (out / "pretrain_info.json").write_text(json.dumps(info, indent=2))
    print("saved to", out)


if __name__ == "__main__":
    main()
