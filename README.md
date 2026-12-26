# Team veltron: DataRace news-headline datathon (17 to 18 December 2026)

Code, run logs and results of team veltron (Ruslan Hasanov, Samir Rafigzada, Sanan Mehdiyev) in a two-day datathon run by DataRace for the Azerbaijani Ministry of Science and Education. Two tasks on the same Azerbaijani and Russian news headlines, both scored with Macro F1:

- **Sentiment**: Pozitiv, Neytral or Neqativ (60% of the overall score).
- **Relevance**: is the headline about science and education, 1 or 0 (40%).

Limits at prediction time: CPU only, at most 10 GB of RAM, at most 1 billion parameters in total per task, no network access, only models and libraries whose licences allow commercial use.

**The dataset is not in this repository, and neither are predictions on the test file or trained model weights.** The competition rules do not allow publishing the data. To run the code you need the competition's own `train.csv` and `test.csv`.

## Results

"Local" is Macro F1 on one held-out part of the training data (the same rows for every model in a task). "Public" is the competition's public leaderboard, which scores about 35% of the test rows. All numbers below are reported as they were.

### Sentiment, every file we uploaded

| File | What it is | Local | Public |
|---|---|---|---|
| 01_baseline | TF-IDF + logistic regression | 0.781 | 0.78863 |
| 02 | XLM-RoBERTa-large, 3 epochs | 0.8273 | 0.83843 |
| ruslan_05 | XLM-R-large + mDeBERTa + TF-IDF (0.5 / 0.3 / 0.2) | 0.8438 | 0.84198 |
| ruslan_07 | XLM-R-large + mDeBERTa (0.6 / 0.4) | 0.8402 | 0.84203 |
| ruslan_12 | XLM-R-large 5 epochs + mDeBERTa | 0.8453 | 0.83272 |
| ruslan_13 | XLM-R-large, 5 epochs | 0.8325 | 0.82965 |
| ruslan_14 | Pre-trained XLM-R-large 5 epochs + mDeBERTa | 0.8445 | 0.84699 |
| ruslan_15 | Pre-trained XLM-R-large, 5 epochs | 0.8384 | 0.84717 |
| ruslan_18 | multilingual-e5-large | 0.8315 | 0.83871 |
| **ruslan_19** | **BGE-M3** | 0.8312 | **0.85026** |
| ruslan_20 | e5-large + mDeBERTa | none kept | 0.83697 |
| ruslan_21 | BGE-M3 + mDeBERTa | none kept | 0.84403 |
| ruslan_22 | XLM-R-large, 3 epochs, seed 7 | none | 0.83977 |
| ruslan_23 | XLM-R-large, 2 epochs | none | 0.83640 |
| ruslan_24 | Pre-trained XLM-R-large, 3 epochs | 0.8328 | 0.83517 |
| ruslan_27 | BGE-M3 pre-trained for 1 epoch | none | 0.84653 |
| ruslan_28 | BGE-M3 pre-trained for 2 epochs | none | 0.84655 |

### Relevance, every file we uploaded

| File | What it is | Local | Public |
|---|---|---|---|
| 01_baseline | TF-IDF + logistic regression | 0.848 | 0.80495 |
| ruslan_03 | XLM-R-large, cutoff 0.50 | 0.8654 | 0.82656 |
| ruslan_04 | XLM-R-large 0.6 + TF-IDF 0.4 | 0.8724 | 0.82373 |
| ruslan_06 | XLM-R-large, cutoff 0.40 | 0.8702 | 0.83192 |
| ruslan_08 | XLM-R-large, cutoff 0.35 | 0.8711 | 0.83544 |
| ruslan_09 | XLM-R-large, cutoff 0.30 | 0.8704 | 0.83959 |
| ruslan_10 | XLM-R-large, cutoff 0.25 | 0.8689 | 0.83920 |
| ruslan_16 | Pre-trained XLM-R-large, cutoff 0.30 | 0.8729 | 0.84026 |
| ruslan_17 | Pre-trained XLM-R-large, cutoff 0.35 | 0.8737 | 0.83938 |
| **ruslan_25** | **BGE-M3, cutoff 0.30** | 0.8708 | **0.84382** |
| ruslan_26 | BGE-M3, cutoff 0.35 | 0.8710 | 0.84135 |

### Final submissions and private scores

- **Overall:** 5th place on the private leaderboard (0.4 × Relevance + 0.6 × Sentiment).
- **Relevance:** `ruslan_25` (BGE-M3, cutoff 0.30), private **0.87435**, 11th place in the Relevance competition.
- **Sentiment:** the two files selected for final evaluation were `sub_sentiment_v9_over1b_xlmrblend_ftemb.csv` and `sub_sentiment_v10_over1b_xlmrblend_ftemb_w003.csv` (public 0.85319 both; v10 private 0.81436, 8th). They are ensembles built outside this repository and are not reproduced here. The Sentiment file this repository reproduces is `ruslan_19` (BGE-M3, 567,757,827 parameters, public 0.85026).
- A teammate's file `sub_sentiment_v8_bge_mdeb_under1b.csv`, an ensemble, scored 0.85154 public. It is not part of this repository either.

### Code-package checks on CPU

Each candidate final model was run through the package's `inference/predict.py` on a Kaggle CPU session (4 cores, no GPU, internet off). All four reproduced their uploaded file on all 45,808 test rows.

| Model | Time | Peak memory |
|---|---|---|
| BGE-M3, Sentiment | 86.4 min | 3.99 GB |
| Pre-trained XLM-R-large, Sentiment | 65.2 min | 3.94 GB |
| BGE-M3, Relevance | 65.7 min | 3.99 GB |
| Pre-trained XLM-R-large, Relevance | 70.7 min | 3.94 GB |

## What we tried

Every item is a run or a check; numbers are in the tables above and in `finetune/RUNS.md` and `submissions/LOG.md`.

- **Baseline:** TF-IDF of characters (2 to 5) and words (1 to 2), logistic regression with balanced classes.
- **Fine-tuning** XLM-RoBERTa-large, BGE-M3, multilingual-e5-large and mDeBERTa-v3-base with one recipe: learning rate 1e-5 (3e-5 for mDeBERTa), batch 32, 64 tokens, seed 42, one row per unique headline with its most common label.
- **Number of epochs** for plain XLM-R-large: 2, 3 and 5. A second seed for the 3-epoch run.
- **Pre-training on the training headlines** (masked-word training, no labels; the validation headlines left out) for XLM-R-large and for BGE-M3.
- **Starting Sentiment from the Relevance model.**
- **Blends** of probabilities: two and three models, with and without the TF-IDF model.
- **Relevance decision cutoff** from 0.50 down to 0.25.
- **Checks on training data only:** nearest-headline labels, hand-written label rules, shifted class probabilities, blends of hard labels, topic-based validation, bootstrap ranges of every gain.
- **Validation:** StratifiedGroupKFold (5 folds, seed 42) over groups of near-duplicate headlines (TF-IDF cosine at least 0.7); one fold scored per task.

## Models and licences

| Model | Source | Parameters | Licence |
|---|---|---|---|
| XLM-RoBERTa-large | FacebookAI/xlm-roberta-large | 559,893,507 | MIT |
| BGE-M3 | BAAI/bge-m3 | 567,757,827 | MIT |
| multilingual-e5-large | intfloat/multilingual-e5-large | 559,893,507 | MIT |
| mDeBERTa-v3-base | microsoft/mdeberta-v3-base | 278,811,651 | MIT |

Python libraries (versions pinned in `package/build.py`): PyTorch, Transformers, scikit-learn, pandas, NumPy.

## Repository layout

| Path | What |
|---|---|
| `baseline/` | The TF-IDF baseline |
| `finetune/train.py` | Fine-tuning: one validation fold, given validation rows, or all rows |
| `finetune/pretrain.py` | Masked-word pre-training on training headlines |
| `finetune/predict.py`, `blend_submit.py` | Prediction on the test file, blends and cutoffs |
| `finetune/build_notebook.py` | Generates every Colab and Kaggle notebook in `finetune/*.ipynb` |
| `finetune/RUNS.md` | Every training run, with settings and results |
| `submissions/LOG.md` | Every uploaded file with the code that made it and its scores |
| `analysis/` | Data checks and validation experiments |
| `docs/data-findings.md` | What we found in the training data |
| `package/` | Builder of the code package, the CPU inference script and the measured CPU numbers |

## Running it

1. `pip install` the packages in `baseline/requirements.txt` plus `torch transformers sentencepiece protobuf`.
2. Put the competition files in `data/sentiment/` and `data/relevance/` (`train.csv`, `test.csv`).
3. Train on all rows (one model per task; add `--fold 1` or `--val_ids` for a validation run instead of `--full`):
   `python finetune/train.py --task sentiment --data data/sentiment/train.csv --out runs/ --model BAAI/bge-m3 --full --epochs 3 --seed 42`
   (Relevance: `--task relevance --data data/relevance/train.csv --epochs 2`). The exact commands of each final model are in `package/build.py`.
4. Predict and write class probabilities:
   `python finetune/predict.py --task sentiment --model runs/<model folder> --input data/sentiment/test.csv --output out.csv --probs probs.csv`
5. A single model: `python finetune/blend_submit.py --task sentiment --probs probs.csv --weights 1 --input data/sentiment/test.csv --output submission.csv` (for Relevance add `--cutoff 0.30`).

## Licence

MIT, see `LICENSE`.
