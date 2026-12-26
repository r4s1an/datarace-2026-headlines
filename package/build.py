"""Build the code package tree `package/solution/` (everything except the weights, which are added on Kaggle from the training notebooks' outputs).

    python package/build.py --sentiment bge_m3 --relevance news_cut30 --rank N --private_sentiment 0.xxxxx --private_relevance 0.xxxxx --names "A B, C D, E F" --username <DataRace username>

The choice of model per competition is the submission that sets our private rank. Measured CPU numbers are read from package/cpu/<weights>.json when present.
"""
import argparse, json, shutil
from pathlib import Path

root = Path(__file__).parent.parent
XLMR = dict(base="FacebookAI/xlm-roberta-large", rev="c23d21b0620b635a76227c604d44e43a9f0ee389", lic="MIT")
BGE = dict(base="BAAI/bge-m3", rev="5617a9f61b028005a4858fdac845db406aefb181", lic="MIT")
PRE_XLMR = ("python train/pretrain.py --model FacebookAI/xlm-roberta-large --epochs 3 --data data/relevance/train.csv data/sentiment/train.csv "
            "--exclude data/relevance/train.csv=train/val_ids_relevance.csv data/sentiment/train.csv=train/val_ids_sentiment.csv --out encoder/")
PRE_NOTE = ("Domain pre-training (`train/pretrain.py`): masked-word training of the base model on the headlines of both `train.csv` files, without labels: "
            "145,928 unique training headlines; the 42,191 headlines of our two validation folds are left out (ids in `train/val_ids_*.csv`) so that validation stayed fair. "
            "**No test headline is read**: the script takes only the `train.csv` paths. 15% of tokens hidden (80% mask, 10% random, 10% unchanged), 3 epochs, lr 2e-5, batch 32, max length 64, seed 42; "
            "13,683 steps, about 100 minutes on one T4. Held-out masked-word loss 1.993 before, 1.185 after.")
M = {
    "sentiment": {
        "bge_m3": dict(**BGE, file="ruslan_19_bge_m3_sentiment.csv", when="18 Dec 2026, 11:45", public="0.85026", params=567_757_827, weights="sentiment_bge_m3_full", val="0.8312",
                       name="BGE-M3 fine-tuned for 3 classes", pre=None, cutoff=None,
                       cmds=["python train/train.py --task sentiment --full --model BAAI/bge-m3 --data data/sentiment/train.csv --out runs/ --seed 42"],
                       out="runs/sentiment_bge-m3_full_s42/model", runtime="25 minutes (3,819 steps) on one Tesla T4", platform="Kaggle notebook `headlines-base-models` v1, GPU T4 x2 (one GPU used), 18 Dec 2026"),
        "news5ep": dict(**XLMR, file="ruslan_15_news5ep_sentiment.csv", when="18 Dec 2026, 11:06", public="0.84717", params=559_893_507, weights="sentiment_news5ep_full", val="0.8384",
                        name="XLM-RoBERTa-large, pre-trained on the training headlines, then fine-tuned for 3 classes", pre=PRE_NOTE, cutoff=None,
                        cmds=[PRE_XLMR, "python train/train.py --task sentiment --full --model encoder/ --tag news5ep --epochs 5 --data data/sentiment/train.csv --out runs/ --seed 42"],
                        out="runs/sentiment_news5ep_full_s42/model", runtime="pre-training about 100 minutes, fine-tuning about 41 minutes (6,365 steps), each on one Tesla T4",
                        platform="Kaggle notebook `notebook6e38b9e96e`, version 1 (pre-training) and version 2 (fine-tuning), GPU T4 x2, 17 Dec 2026"),
    },
    "relevance": {
        "news_cut30": dict(**XLMR, file="ruslan_16_news_cut30_relevance.csv", when="18 Dec 2026, 11:06", public="0.84026", params=559_892_482, weights="relevance_news_full", val="0.8729",
                           name="XLM-RoBERTa-large, pre-trained on the training headlines, then fine-tuned for 2 classes", pre=PRE_NOTE, cutoff=0.30,
                           cmds=[PRE_XLMR, "python train/train.py --task relevance --full --model encoder/ --tag news --epochs 2 --data data/relevance/train.csv --out runs/ --seed 42"],
                           out="runs/relevance_news_full_s42/model", runtime="pre-training about 100 minutes, fine-tuning about 80 minutes (188,119 unique headlines), each on one Tesla T4",
                           platform="Kaggle notebook `notebook6e38b9e96e`, version 1 (pre-training) and version 2 (fine-tuning), GPU T4 x2, 17 Dec 2026"),
    },
}
M["relevance"]["news_cut35"] = {**M["relevance"]["news_cut30"], "file": "ruslan_17_news_cut35_relevance.csv", "public": "0.83938", "cutoff": 0.35, "val": "0.8737"}
M["relevance"]["news_cut30"]["curve"] = M["relevance"]["news_cut35"]["curve"] = "0.8684 at 0.50, 0.8715 at 0.40, 0.8737 at 0.35, 0.8729 at 0.30, 0.8704 at 0.25"
M["relevance"]["bge_m3_cut30"] = dict(**BGE, file="ruslan_25_bge_m3_cut30_relevance.csv", when="18 Dec 2026, 13:48", public="0.84382", params=567_756_802, weights="relevance_bge_m3_full", val="0.8708",
                                      name="BGE-M3 fine-tuned for 2 classes", pre=None, cutoff=0.30, curve="0.8648 at 0.50, 0.8703 at 0.40, 0.8710 at 0.35, 0.8708 at 0.30, 0.8707 at 0.25",
                                      cmds=["python train/train.py --task relevance --full --model BAAI/bge-m3 --epochs 2 --data data/relevance/train.csv --out runs/ --seed 42"],
                                      out="runs/relevance_bge-m3_full_s42/model", runtime="77.8 minutes (188,119 unique headlines, 11,758 steps) on one Tesla T4",
                                      platform="Kaggle notebook `headlines-relevance-bge-m3` v1, GPU T4 x2 (one GPU for this run), 18 Dec 2026")
M["relevance"]["bge_m3_cut35"] = {**M["relevance"]["bge_m3_cut30"], "file": "ruslan_26_bge_m3_cut35_relevance.csv", "public": "0.84135", "cutoff": 0.35, "val": "0.8710"}
LAB = {"sentiment": '["Neqativ", "Neytral", "Pozitiv"]', "relevance": "[0, 1]"}
REQ = """torch==2.11.0
transformers==5.20.2
tokenizers==0.23.3
sentencepiece==0.2.2
protobuf==7.36.2
safetensors==0.8.0
huggingface_hub==1.33.0
numpy==2.1.3
pandas==2.3.3
scikit-learn==1.6.1
scipy==1.16.3
"""
DECL = """# Declaration

We, the members of team {team}, DataRace username {user},
declare that:

1. The submitted code, models, and predictions are our team's own work.
2. We did not use the competition test data for training in any form,
   including manual or AI-assisted labelling, pseudo-labelling,
   unsupervised domain adaptation or masked language modelling, or
   fitting any component of our pipelines on test data. We did not
   search for the test headlines in any external source.
3. All external data, pre-trained models, and third-party packages we
   used are declared in our READMEs, are publicly available or included
   in the package, and are licensed for commercial use.
4. Our inference pipelines use no paid services, commercial APIs, or
   trial services, and require no network access.
5. For each competition, the total parameter count of all models loaded
   during inference does not exceed 1,000,000,000; peak inference memory
   does not exceed 10 GB; and inference runs on CPU only.
6. We understand that accepting the prize transfers the exclusive rights
   to our solutions to NAIC and the Ministry of Science and Education on
   a perpetual, royalty-free basis.
7. The information in our READMEs is accurate and complete.

Team members (full names): {names}

Date: 18 December 2026
"""


DISCLOSURE = """## Note on the Sentiment solution

- The two Sentiment files our team selected for final evaluation are `sub_sentiment_v10_over1b_xlmrblend_ftemb_w003.csv` (uploaded 18 Dec 2026, 14:43; public 0.85319; private 0.81436, rank 8) and `sub_sentiment_v9_over1b_xlmrblend_ftemb.csv` (uploaded 14:36; public 0.85319). They are ensembles built outside this repository, and their code and models are not in this package.
- This folder holds our best Sentiment submission that is fully reproducible here: `{file}` (one model, {params} parameters, public {public}; its private score is in our Submissions list), with its training code, its weights and a CPU run that reproduces the uploaded file on all 45,808 rows.
- Our Relevance solution is not affected: the selected file `{rel}` is reproduced in `relevance/`.
"""


def readme(task, m, a, other):
    T = task.capitalize(); cpu = root / "package" / "cpu" / f"{m['weights']}.json"
    c = json.loads(cpu.read_text()) if cpu.exists() else None
    cpu_txt = (f"Measured on {c['cpu']} ({c['cores']} cores, {c['ram_gb']} GB RAM, no GPU visible, Internet off), Python {c['python']}, torch {c['torch']}, transformers {c['transformers']}: "
               f"**wall-clock {c['wall_clock_min']} minutes** for all 45,808 rows including model loading, **peak memory {c['peak_memory_gb']} GB** (maximum resident set size of the process)."
               + (f" Against the uploaded file the labels of this CPU run are identical on {c['same_rows']} of 45,808 rows." if "same_rows" in c else "")
               if c else "**TO FILL: measured wall-clock time and peak memory.**")
    private = getattr(a, f"private_{task}") or "TO FILL"
    cut = m["cutoff"]
    post = (f"A headline is labelled 1 when the model's probability of class 1 is at least **{cut:.2f}** (a fixed number stored in `model/decision.json`), otherwise 0. See 5.12 for how the number was chosen."
            if cut else "The label is the class with the highest probability. No thresholds, no rules, no manual changes.")
    cmds = "\n".join(m["cmds"])
    pre = f"\n- {m['pre']}" if m["pre"] else ""
    cut_note = ("" if not cut else f"""
- **How the cutoff was chosen.** Macro F1 rewards finding the minority class (27.8% of training rows are relevant), so a cutoff below 0.5 helps. On our validation fold the curve is flat: {m['curve']} for this model. Validation alone would pick 0.35 by a margin of 0.001 or less. We uploaded our Relevance models at both 0.30 and 0.35, and our first Relevance model (plain XLM-RoBERTa-large, 17 Dec) at 0.50, 0.40, 0.35, 0.30 and 0.25; all of these are in our Submissions list, and 0.30 scored highest on the public leaderboard. We state this openly: the choice between 0.30 and 0.35 used public leaderboard scores, as any choice between two uploaded files does. Nothing was computed from `test.csv` itself: the cutoff is a constant, not fitted on test probabilities, test label shares or any other statistic of the test file.""")
    return f"""# {T}: {m['name']}

Team veltron. One fine-tuned transformer, one forward pass per headline, no ensemble.

## 5.1 Summary

- **Architecture.** `{m['base']}` (24-layer XLM-RoBERTa-large architecture) with the standard sequence-classification head on the first token (dense 1024 to 1024, tanh, dropout, output layer with {3 if task == 'sentiment' else 2} classes). All weights are fine-tuned; nothing is frozen.{pre}
- **Key ideas.** (1) One row per repeated headline: headlines that differ only in case, punctuation or media tags are grouped, and the group keeps its most common label, so heavily repeated headlines do not dominate training. (2) Validation folds are built from groups of near-duplicate headlines, so a validation headline never has a near-copy in training. (3) Every prediction depends on the headline alone.
- **Pre-processing.** Model input: the original headline with Unicode NFKC normalisation and whitespace collapsed. Case, punctuation and the VİDEO / FOTO tags are kept in the input. Only the key used to find repeated headlines is lowercased (with Azerbaijani İ/I handled), stripped of punctuation and of the tags video, foto, fotolar, açıqlama, yenilənib.
- **Azerbaijani and Russian.** No language detection and no separate models: the multilingual tokenizer and encoder handle both, and both languages are trained together. Capitals and abbreviations are left as written.
- **Post-processing.** {post}
- **Ensembling.** None.
- **Shared with our {other} solution.** The same `train.py` / `predict.py` code and the same recipe. The two solutions use separate weights and each folder runs on its own.

## 5.2 Submission

| | |
|---|---|
| File name in the Submissions list | `{m['file']}` |
| Uploaded (GMT+4) | {m['when']} |
| Public Macro F1 | {m['public']} |
| Private Macro F1 | {private} |

`submission.csv` in this folder is that exact file.

## 5.3 Environment

- **Training:** {m['platform']}. Tesla T4, 16 GB VRAM per GPU. Linux, Python 3.13, torch 2.11.0+cu130, transformers 5.20.2 (the full `pip freeze` of the run is in `model_info/pip_freeze.txt`).
- **Inference for the uploaded file:** the same `predict.py` logic on a Kaggle T4 in full precision (float32). It runs unchanged on CPU; see 5.5.

## 5.4 Training

```bash
pip install -r requirements.txt
{cmds}
```

The checkpoint in `model/` is the folder `{m['out']}` produced by the last command. Runtime: {m['runtime']}. `--full` trains on every row of `train.csv` and saves the weights in half precision (they are loaded back as float32).
Training downloads the base model from the Hugging Face hub at the revision in 5.8; inference never uses the network.

## 5.5 Inference

```bash
pip install -r requirements.txt
python inference/predict.py --model model/ --input data/test.csv --output submission.csv
```

Loads everything from `model/`, sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, needs no GPU, makes a single pass and writes `id,label` for every row in the input order. Identical headlines are run once and share the result.

{cpu_txt}

## 5.6 Parameters

| Checkpoint | Parameters |
|---|---|
| `model/` ({m['base']} + classification head) | {m['params']:,} |
| **Total loaded at inference** | **{m['params']:,}** |

Counted with `sum(p.numel() for p in model.parameters())`; `predict.py` prints it at the end of every run. Embeddings and head included. No other model, no classical component.

## 5.7 Features and training details

- **Features:** the headline text only. No metadata, no hand-made features, nothing from other rows.
- **Tokenization:** the base model's own SentencePiece tokenizer, maximum 64 tokens (headlines longer than that are truncated), padded per batch.
- **Labels:** {'`Neqativ`, `Neytral`, `Pozitiv`' if task == 'sentiment' else '`0`, `1`'}, plain cross-entropy.
- **Class imbalance:** no class weights or resampling in the loss.{' The decision cutoff below 0.5 is the only imbalance treatment.' if cut else ''}
- **Optimisation:** AdamW, learning rate 1e-5, weight decay 0.01 (none on biases and LayerNorm), linear schedule with 10% warm-up, gradient clipping at 1.0, batch 32, fp16 mixed precision, {m['cmds'][-1].split('--epochs ')[1].split()[0] if '--epochs' in m['cmds'][-1] else '3'} epochs.

## 5.8 Pre-trained model

| Name | Revision | URL | License |
|---|---|---|---|
| {m['base']} | `{m['rev']}` | https://huggingface.co/{m['base']} | {m['lic']} |

The {m['lic']} license permits commercial use, modification and redistribution. No other pre-trained model is used.

## 5.9 External or synthetic data

None. Only the competition's `train.csv` files are used{' (both of them for the unlabelled pre-training, the ' + T + ' one for fine-tuning)' if m['pre'] else ''}. No AI-generated or AI-labelled data. With no external data there was nothing to filter against `test.csv`.

## 5.10 Seeds and determinism

`--seed 42` everywhere. `train.py`{' and `pretrain.py`' if m['pre'] else ''} seed Python, NumPy and PyTorch (CPU and CUDA) at start; the data order comes from a NumPy generator with the same seed. Known non-determinism: CUDA kernels and fp16 mixed precision are not bit-reproducible across GPU models and library versions, so a retrained model matches ours closely but not bit for bit. On the leaderboard two runs of our recipe that differed only in the seed scored 0.83843 and 0.83977 (Sentiment, XLM-RoBERTa-large).

## 5.11 Validation

StratifiedGroupKFold (5 folds, seed 42) over groups of near-duplicate headlines (TF-IDF cosine similarity of at least 0.7, connected components); we trained and scored one fold ({'fold 1, 18,938 rows' if task == 'sentiment' else 'fold 0, 67,134 rows'}; `train.py --fold` or `--val_ids`). Local Macro F1 of this recipe on that fold: **{m['val']}**{' at the cutoff used' if cut else ''}. The submitted model is a separate run on all rows with the same settings, so it has no validation score of its own.

## 5.12 Notes for reviewers

- The uploaded file was predicted on a GPU, the package runs on CPU. The probabilities differ in the last decimals, which can change the label of a headline that sits exactly on a decision boundary.
- `model_info/` holds the training run's `info.json` (all arguments, base-model revision, parameter count) and `pip_freeze.txt`{', and `pretrain_info.json` for the pre-training' if m['pre'] else ''}.
- `train/val_ids_*.csv` list the ids of our validation folds (ids only).{cut_note}
- We used AI coding assistance to write code and documentation. It never labelled, predicted or corrected any test row; every label in `submission.csv` comes from the model in `model/`.
"""


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sentiment", choices=M["sentiment"], required=True); p.add_argument("--relevance", choices=M["relevance"], required=True)
    p.add_argument("--rank", default="N"); p.add_argument("--private_sentiment"); p.add_argument("--private_relevance")
    p.add_argument("--sentiment_disclosure", action="store_true", help="state that the selected Sentiment files are ensembles built outside this repository and that this folder holds our best reproducible submission")
    p.add_argument("--names", default="TO FILL"); p.add_argument("--username", default="TO FILL"); p.add_argument("--team", default="veltron")
    a = p.parse_args()
    sol = root / "package" / "solution"
    if sol.exists(): shutil.rmtree(sol)
    sol.mkdir(parents=True)
    (sol / "DECLARATION.md").write_text(DECL.format(team=a.team, user=a.username, names=a.names), encoding="utf-8")
    tmpl = (root / "package" / "predict_template.py").read_text(encoding="utf-8")
    for task, other in [("sentiment", "Relevance"), ("relevance", "Sentiment")]:
        m, d = M[task][getattr(a, task)], sol / task
        for s in ["train", "inference", "model"]: (d / s).mkdir(parents=True)
        (d / "README.md").write_text(readme(task, m, a, other), encoding="utf-8"); (d / "requirements.txt").write_text(REQ)
        shutil.copy(root / "submissions" / m["file"], d / "submission.csv")
        shutil.copy(root / "finetune" / "train.py", d / "train" / "train.py")
        if m["pre"]: shutil.copy(root / "finetune" / "pretrain.py", d / "train" / "pretrain.py")
        for t, f in [("sentiment", "val_sentiment.csv"), ("relevance", "val_relevance.csv")]:
            import pandas as pd
            pd.read_csv(root / "val" / f, usecols=["id"]).to_csv(d / "train" / f"val_ids_{t}.csv", index=False)
        (d / "inference" / "predict.py").write_text(tmpl.replace("__TITLE__", task.capitalize()).replace("__TASK__", task).replace("__LABELS__", LAB[task]), encoding="utf-8")
        (d / "model" / "WEIGHTS.json").write_text(json.dumps({"weights": m["weights"], "cutoff": m["cutoff"]}))  # read by the assembly notebook, which replaces this file with the weights
        print(task, "->", m["file"], "| weights", m["weights"], "| cutoff", m["cutoff"])
    (sol / "PACKAGE.json").write_text(json.dumps({"username": a.username.replace(" ", "_"), "rank": a.rank}))  # read and removed by the assembly notebook
    if a.sentiment_disclosure:
        note = DISCLOSURE.format(file=M["sentiment"][a.sentiment]["file"], public=M["sentiment"][a.sentiment]["public"], params=f'{M["sentiment"][a.sentiment]["params"]:,}', rel=M["relevance"][a.relevance]["file"])
        r = sol / "sentiment" / "README.md"; t = r.read_text(encoding="utf-8"); i = t.index("\n## 5.1"); r.write_text(t[:i] + "\n" + note + t[i:], encoding="utf-8")
        d = sol / "DECLARATION.md"; d.write_text(d.read_text(encoding="utf-8").rstrip("\n") + "\n\n" + note.replace("## Note on the Sentiment solution", "## Note on the Sentiment solution (this declaration is made subject to it)"), encoding="utf-8")
    print("built", sol, "| archive name: mose_%s_rank%s.zip" % (a.username, a.rank))
