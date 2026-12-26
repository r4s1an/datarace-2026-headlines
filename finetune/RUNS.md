# Fine-tuning runs

Compare a run only with the baseline on its own fold. Colab's fold 1 differs from the local one (18,938 vs 19,845 rows, baseline 0.7812 vs 0.7875), probably because library versions differ. Pin versions for the final package.

| Run | Settings | Fold | Epoch 1 / 2 / 3 | Baseline | Time on T4 |
|---|---|---|---|---|---|
| Sentiment, xlm-roberta-large (MIT, revision c23d21b0, 559,893,507 parameters) | lr 1e-5, batch 32, 3 epochs, max_len 64, seed 42, unique headlines | 1 | 0.7773 / 0.8221 / **0.8273** | 0.7812 | 21.4 min |
| Sentiment, same model, all 40,726 unique headlines | same | full | no validation | | 24.6 min, test prediction 3.7+ min on GPU |
| Relevance, xlm-roberta-large (same revision, 559,892,482 parameters) | lr 1e-5, batch 32, 2 epochs, max_len 64, seed 42, 152,006 unique headlines | 0 | 0.8607 / **0.8654** | 0.8483 | 64.4 min |

Relevance per class F1 at epoch 2: not relevant 0.926, relevant 0.805.

Sentiment per class F1 at epoch 3: Neqativ 0.858, Neytral 0.763, Pozitiv 0.861. Colab: torch 2.14.1+cu130, transformers 5.24.1.

Full model: Drive `datathon/runs/sentiment_xlm-roberta-large_full_s42`. Keep it: it produced `02_xlmr_large_sentiment.csv`.

## Planned: second Sentiment model (teammate's Colab)

`colab_sentiment_second_model.ipynb` trains two candidates on the same validation headlines as the XLM-R-large trial (`--val_ids`), then compares blends. XLM-R-large (560M) plus **one** of them fits the 1B limit; all three do not.

- microsoft/mdeberta-v3-base: MIT, revision a0484667, 278,811,651 parameters
- jhu-clsp/mmBERT-base: MIT, revision c5955035, about 307M parameters (confirm from the run)

### Results (run on Kaggle, T4 x2, torch 2.11.0+cu130, transformers 5.20.2; lr 3e-5, fp32, 3 epochs, seed 42)

Same validation headlines as XLM-R-large (alone 0.8273, baseline 0.7812).

| Model | Parameters | Epoch 1 / 2 / 3 | Blend with XLM-R-large, its weight 0.5 / 0.6 / 0.7 | Time |
|---|---|---|---|---|
| **mDeBERTa-v3-base (chosen)** | 278,811,651 | 0.7847 / 0.8189 / 0.8256 | 0.8375 / **0.8402** / 0.8385 | 22.5 min |
| mmBERT-base | 307,532,547 | 0.7575 / 0.8122 / 0.8202 | 0.8355 / 0.8375 / 0.8348 | 28.8 min |

XLM-R-large + mDeBERTa + TF-IDF is about 839M parameters. Three-way blend not evaluated yet; needs mDeBERTa's `val_probs.csv`.

## Relevance, xlm-roberta-large, full (Colab T4)

188,119 unique headlines, lr 1e-5, batch 32, 2 epochs, seed 42: 77.9 min, final loss 0.236, test prediction about 3.8 min on GPU. Drive `datathon/runs/relevance_xlm-roberta-large_full_s42`. Keep it: it produced `ruslan_03_xlmr_large_relevance.csv`. torch 2.14.1+cu130, transformers 5.24.1.

## Planned: pre-training on training headlines (`kaggle_pretrain.ipynb`, not run yet)

`pretrain.py` continues masked-language training of XLM-R-large on about 146k unique training headlines (no labels, no test.csv; both trials' validation headlines left out), 3 epochs, lr 2e-5. Then, in parallel: Sentiment trial on the same validation rows (compare with 0.8273) and full Sentiment training. The whole notebook flow was tested locally with a tiny stand-in model, not with the real one on a GPU.


## mDeBERTa round 2 (Kaggle T4 x2, 17 Dec, `kaggle_mdeberta_round2.ipynb`)

torch 2.11.0+cu130, transformers 5.20.2, lr 3e-5, batch 32, fp32, seed 42, revision a0484667.

- **Sentiment, full:** 3 epochs, 3,819 steps, about 25 min. Output `sentiment_mdeberta_full.zip` (keep; needed for the three-model Sentiment blend).
- **Relevance trial** (same validation rows as XLM-R-large), 2 epochs, 70.6 min: 0.8630 / **0.8621**, TF-IDF baseline 0.8483, XLM-R-large 0.8654. Blend with XLM-R-large at its weight 0.5 / 0.6 / 0.7: **0.8677** / 0.8671 / 0.8667. That is below XLM-R-large + TF-IDF (0.8724). Three-model blend: 0.8731 at best, no real gain over 0.8724, so mDeBERTa is not used for Relevance (see docs/data-findings.md).

## predict.py change (17 Dec, after submissions 02 and 03)

Identical headlines are now run through the model once and share the result (37% of test rows are exact repeats). Checked against the committed version on 4,000 training rows with a small stand-in model: same labels, probabilities equal to 3e-8. `colab_test_probs_cpu.ipynb` is the same prediction step without the GPU requirement; not run for real yet.

## Round 3 plan (17 Dec evening, neither notebook run for real yet)

- **Colab, `colab_round3.ipynb`:** XLM-R-large test probabilities for Relevance, then Sentiment, then full mDeBERTa Sentiment training (lr 3e-5, fp32, 3 epochs, seed 42) and its test probabilities. Everything lands in Drive. This Colab-trained mDeBERTa is the one used for submissions; the Kaggle zip of the same recipe is a backup only.
- **Kaggle, `kaggle_pretrain.ipynb`:** GPU 0 pre-trains XLM-R-large on training headlines; GPU 1 meanwhile runs the usual Sentiment trial with 5 epochs instead of 3 (`runs_5ep/`, compare with 0.8273). Then the pre-trained Sentiment trial and full training in parallel. Whole flow tested locally with a tiny stand-in model.


### Round 3, Colab: mDeBERTa failed at the tokenizer (17 Dec)

`pip install sentencepiece` brought a build that needs protobuf >= 7.36.1, while Colab had 6.33.6, so the mDeBERTa tokenizer could not load (the tiktoken fallback then fails on `spm.model`). No training happened. Fix: install `protobuf>=7.36.1` (local 7.37.0 loads the tokenizer fine) and check the tokenizer before training. `colab_mdeberta_sentiment.ipynb` is the remaining part alone.

### Round 3, Colab: done (17 Dec, about 19:00)

- After `pip install -U 'protobuf>=7.36.1'` (7.37.0), mDeBERTa Sentiment full trained in 26.2 min (torch 2.14.1+cu130, transformers 5.24.1, T4), 278,811,651 parameters; test prediction 1.2 min for 28,739 unique headlines. Drive `datathon/runs/sentiment_mdeberta-v3-base_full_s42`. Keep it: it is part of `ruslan_05_blend3_sentiment.csv`.
- Test probabilities in `probs/` (3 files, 45,808 rows each, ids in test order). The XLM-R-large files reproduce the labels of `02_xlmr_large_sentiment.csv` and `ruslan_03_xlmr_large_relevance.csv` exactly (100% of rows), although they were made later, on another Google account, with the repeated-headline shortcut in `predict.py`.
- On test, XLM-R-large marks 28.5% of rows relevant (training share 27.8%), so "far fewer relevant headlines on the test days" is not a likely cause of the Relevance local-public gap.


## Sentiment starting from the Relevance model (`colab_sentiment_from_relevance.ipynb`, ran 17 Dec evening on Colab T4)

`train.py --model <Drive relevance_xlm-roberta-large_full_s42/model> --tag from-relevance`: the encoder already fine-tuned on 188k headlines for Relevance, new 3-class output layer, otherwise the usual Sentiment recipe (lr 1e-5, 3 epochs, fp16, seed 42). Trial on the usual validation rows, then full training and test probabilities. Caveat: the Relevance model was trained on all rows, so it has seen the text of the Sentiment validation headlines (never their sentiment labels); the trial may be slightly flattering, so confirm with one public submission. Chain tested locally with a tiny stand-in model. `train.py` gained `--tag` and accepts a model saved for the other task; earlier runs are unaffected.

## Results: pre-training and 5 epochs (Kaggle T4 x2, 17 Dec evening, `kaggle_pretrain.ipynb`)

torch 2.11.0+cu130, transformers 5.20.2. Same Sentiment validation rows as always (XLM-R-large, 3 epochs: 0.8273; baseline 0.7812).

| Run | Epoch scores | Final | vs 0.8273 |
|---|---|---|---|
| XLM-R-large, **5 epochs** (lr 1e-5) | 0.7768 / 0.8121 / 0.8209 / 0.8299 / 0.8325 | **0.8325** | +0.005 |
| XLM-R-large **pre-trained on headlines**, 3 epochs | 0.7962 / 0.8294 / 0.8328 | **0.8328** | +0.006 |

- Pre-training: 145,928 training headlines (42,191 validation headlines of both tasks left out), 3 epochs, 13,683 steps, about 100 min on one T4. Held-out masked-word loss 1.993 before, then 1.384 / 1.258 / 1.185.
- Blended with the original XLM-R-large (0.5 each): pre-trained 0.8366, 5 epochs 0.8390. Not a usable blend (two large models exceed 1B); it only shows the runs differ.
- Outputs on Kaggle: `xlmr-large-news/` (encoder), `sentiment_news_full.zip` (pre-trained, 3 epochs, all rows), `val_sentiment_news.csv`, `val_sentiment_5ep.csv`.
- Next: both together (pre-trained + 5 epochs), `kaggle_round4.ipynb`.

## Round 4 (`kaggle_round4.ipynb`, started 17 Dec about 22:00 as a Kaggle Save & Run All version)

Inputs: both private datasets plus the output of the pre-training notebook (`xlmr-large-news/`). Three phases, each a trial on the usual validation rows (GPU 0) and training on all rows (GPU 1) with the same settings:

1. Sentiment, pre-trained XLM-R-large, **5 epochs** (`news5ep`), about 41 min
2. Relevance, pre-trained XLM-R-large, 2 epochs (`news`), about 80 min
3. Sentiment, mDeBERTa, 5 epochs (`mdeberta5ep`), about 45 min; skipped if its tokenizer cannot load

Outputs: `val_<task>_<tag>.csv` and `<task>_<tag>_full.zip` for each. Whole flow tested locally with a tiny stand-in model.

Started run: the first-cell search for the pre-trained encoder was changed to `os.walk(..., followlinks=True)` (the earlier `rglob` did not find it). The run that is going used the Sentiment validation file from the notebook's own earlier output (`runs_5ep/.../val_probs.csv`), not the one in the dataset: same validation rows, so training is the same; only the `blend.py` lines it prints compare against the 5-epoch model. Recompute them locally with `analysis/blend_large_candidates.py`.

## Results: Sentiment from the Relevance model, and all large candidates compared (17 Dec, 22:40)

Full training: 40,726 unique headlines, 3,819 steps, 25 min, saved to Drive `runs/sentiment_from-relevance_full_s42`; test probabilities `probs/test_probs_sentiment_from_relevance.csv` (45,808 rows, ids in test order). Colab: torch 2.14.1+cu130, transformers 5.24.1.

`analysis/blend_large_candidates.py` on the usual Sentiment validation rows (files in `val/`), Macro F1:

| Large model | Alone | + mDeBERTa (0.6 / 0.4) | + mDeBERTa + TF-IDF (0.5 / 0.3 / 0.2) |
|---|---|---|---|
| Original, 3 epochs | 0.8273 | 0.8402 | 0.8438 |
| 5 epochs | 0.8325 | **0.8453** | 0.8442 |
| Pre-trained on headlines, 3 epochs | 0.8328 | 0.8378 | 0.8382 |
| From the Relevance model, 3 epochs | 0.8252 | 0.8390 | 0.8394 |

- From the Relevance model: no gain (alone -0.002, 95% range -0.013 to +0.010). **Not used, no submission built from it.**
- Any two large runs agree on only 91 to 92% of validation rows.
- For reference only (more than one large model exceeds 1B): the average of all four large models scores 0.8386 alone and 0.8435 with mDeBERTa, no better than the 5-epoch model with mDeBERTa. More models of this kind do not raise the ceiling of about 0.845 on these rows.
- Folder tidy-up: validation probability files moved from the project root to `val/`; analysis scripts and docs updated.


## Planned: different base model for Sentiment (`colab_base_model_trial.ipynb`, written 17 Dec night, not run yet)

Question: is the base model why several teams sit at 0.850 public while our single XLM-R-large gets 0.838? Two candidates with XLM-R-large's shape (24 layers, hidden 1024), so `train.py` and `predict.py` run them unchanged with the usual recipe (lr 1e-5, 3 epochs, fp16, batch 32, max_len 64, seed 42) on the usual validation rows (`--val_ids`, Drive `runs/sentiment_xlm-roberta-large_fold1_s42/val_probs.csv`).

| Model | License (hub card, checked 17 Dec) | Hub revision on 17 Dec | Parameters with our 3-class head (expected; confirm from the run) |
|---|---|---|---|
| intfloat/multilingual-e5-large | MIT | 3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3 | 559,893,507 |
| BAAI/bge-m3 | MIT | 5617a9f61b028005a4858fdac845db406aefb181 | 567,757,827 (8,194 positions instead of 514) |

- Either one would replace XLM-R-large, not join it: with mDeBERTa and TF-IDF the total stays under 1B (about 847M with BGE-M3).
- The headline is given as it is, without the `query: ` prefix these models use for search, and the output layer reads the first token as with XLM-R.
- Rule fixed before the run: if the better candidate's epoch-3 score reaches **0.8325** (our best single large model on these rows), the notebook trains it on all rows with the same settings and saves `test_probs_sentiment_<e5_large|bge_m3>.csv` to Drive. Otherwise it stops. Either way `val_sentiment_e5_large.csv` and `val_sentiment_bge_m3.csv` are saved in the Drive folder for `analysis/blend_large_candidates.py`.
- Tested locally with tiny stand-in models saved under the two names: both outcomes of the rule, validation files, full model, test probabilities. **Not tested: loading the real models** (2.2 GB each). BGE-M3 ships only `pytorch_model.bin`, no safetensors; if it does not load, that trial fails in the first minute and the notebook goes on with the other model.

## Planned: test probabilities for the round 4 models on Kaggle (`kaggle_test_probs.ipynb`, written 17 Dec night, not run yet)

Replaces the plan to move the models to Colab. Inputs: the round 4 notebook's output (the `<task>_<tag>_full.zip` files) and a private Kaggle dataset holding `test.csv` (team decision, see `docs/rules.md`). For every model found it unpacks the zip to `/tmp`, runs the unchanged `predict.py` on the GPU and writes `test_probs_<task>_<tag>.csv` to the output, checked against the ids of `test.csv` in order. Also saves `pip_freeze_predict.txt`. Prediction only: nothing is trained or fitted.

Tested locally on a mock input folder with tiny stand-in models (two zips made the way round 4 makes them, one unpacked folder): all three predicted, files valid.

## Sentiment, XLM-R-large, 5 epochs, all rows (Colab T4, 17 Dec about 23:00, `colab_sentiment_5ep_full.ipynb`)

`train.py --task sentiment --full --epochs 5 --tag xlmr-large-5ep`: FacebookAI/xlm-roberta-large revision c23d21b0620b635a76227c604d44e43a9f0ee389, 559,893,507 parameters, 40,726 unique headlines, 6,365 steps, 40.7 min, last loss 0.2145. torch 2.14.1+cu130, transformers 5.24.1. Saved to Drive `runs/sentiment_xlmr-large-5ep_full_s42` (model, info.json, pip_freeze.txt). Test probabilities: Drive `test_probs_sentiment_xlmr_large_5ep.csv` (45,808 rows; 28,739 unique headlines). Its trial on the usual validation rows is the Kaggle 5-epoch run (0.8325 alone, 0.8453 with mDeBERTa 0.6 / 0.4).

## Result: the 5-epoch blend is worse on the public leaderboard (17 Dec, 23:30)

`ruslan_12` (0.6 x XLM-R-large 5 epochs + 0.4 x mDeBERTa): public **0.83272**, against 0.84203 for the same blend with the 3-epoch model (`ruslan_07`). Validation had said +0.005 (0.8453 against 0.8402).

- No sign of a fault: on test rows our Relevance model calls relevant, the 5-epoch and 3-epoch models agree on 92.4% (validation: 92.3%), class shares are the same to within 0.6 points, and the two blends differ on 5.7% of rows (validation: 5.1%).
- Row sampling does not explain it: on random 4,500-row samples of the validation rows the difference between the two blends has sd 0.003 (95% range -0.000 to +0.011).
- What validation cannot see: (a) the submitted models are separate training runs on all rows, not the trial runs; (b) by design no validation headline has a near-copy in training, while about 20% of test headlines do, so a model that fits the training labels harder (final loss 0.21 after 5 epochs, 0.31 after 3) is not penalised in validation for repeating a noisy training label.
- Consequences: keep `ruslan_07` as the best Sentiment file. A validation gain of 0.005 from a trial run is not evidence for the full model. Round 4's Sentiment models are both 5-epoch runs; judge them by one public submission each, not by validation alone.

## Follow-up: the 5-epoch model alone is also worse on public; two explanations ruled out (17 Dec, 23:50)

`ruslan_13` (5-epoch XLM-R-large alone): public **0.82965**, against 0.83843 for the 3-epoch model alone (`02`). So the model itself is 0.009 lower on public, alone and in the blend; mDeBERTa adds about +0.003 to either.

Checked on training data (`analysis/similarity_strata.py`; test headlines only measured for similarity, never labelled or fitted):

- **Not label noise between copies.** 18,706 headlines have 2+ copies (77,212 rows); only 2.2% of them carry more than one label, and two random copies of a headline agree 98.4% of the time.
- **Not a more novel test set.** Share of rows by similarity to the nearest training headline (below 0.5 / 0.5 to 0.7 / 0.7 and above): validation 37% / 61% / 1%; test rows our Relevance model calls relevant 37% / 38% / 25%. The test has more close neighbours in training than validation, not fewer.
- On validation the 5-epoch gain sits entirely in rows with similarity 0.6+ (0.8627 to 0.8894); below 0.6 it is slightly worse (0.8121 to 0.8086). The pre-trained model shows the same pattern (0.8092 and 0.8894). By this the 5-epoch model should have gained on test, and it lost.
- Left unexplained. The remaining candidate is the difference between separate training runs on all rows (never measured: we have one full run per recipe). If that spread is near 0.009 on the public rows, single-run public differences below about 0.01 mean little, and that includes our own 0.842.
- Direct test, about 25 min of GPU: the 3-epoch recipe on all rows with another seed, uploaded alone, compared with 0.83843.

## Result: base-model trial (Colab T4, night of 17 to 18 Dec, `colab_base_model_trial.ipynb`)

Same recipe and validation rows as XLM-R-large (3 epochs, 33,006 unique training headlines, 18,938 validation rows). torch 2.14.1+cu130, transformers 5.24.1.

| Model | Revision | Parameters (from the run) | Epoch 1 / 2 / 3 Macro F1 |
|---|---|---|---|
| intfloat/multilingual-e5-large | 3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3 (hub, 17 Dec; confirm from the run's info.json) | confirm from info.json | epoch 3: **0.8315** |
| BAAI/bge-m3 | 5617a9f61b028005a4858fdac845db406aefb181 | 567,757,827 | 0.8084 / 0.8303 / **0.8312** (21.9 min) |

- XLM-R-large on the same rows: 0.8273 (3 epochs), 0.8325 (5 epochs). Neither candidate reached the 0.8325 bar fixed before the run, so the notebook stopped as designed and trained nothing on all rows.
- BGE-M3 loaded from `pytorch_model.bin` without trouble. Per class at epoch 3: Neqativ 0.864, Neytral 0.774, Pozitiv 0.855.
- Validation files in Drive: `val_sentiment_e5_large.csv`, `val_sentiment_bge_m3.csv` (runs in `runs/sentiment_multilingual-e5-large_valids_s42`, `runs/sentiment_bge-m3_valids_s42`).
- Reading: with the same 3-epoch recipe both are 0.004 above XLM-R-large. That is inside what we have seen fail to carry over to the leaderboard, so it is a reason to try, not a result.

## Decision, 18 Dec 09:40: train both candidates on all rows anyway (`colab_base_model_full.ipynb`)

The bar (0.8325) was the 5-epoch XLM-R-large, which afterwards scored lower on the public leaderboard than the 3-epoch model (0.82965 against 0.83843). So the bar was not a good judge. Both candidates use the 3-epoch recipe that did carry over, the GPU is idle and we have 44 Sentiment submissions left, so each one is trained on all rows (`train.py --task sentiment --full --model <name>`) and judged by one upload alone and one in the blend with mDeBERTa. Outputs in Drive: `runs/sentiment_multilingual-e5-large_full_s42`, `runs/sentiment_bge-m3_full_s42`, `test_probs_sentiment_e5_large.csv`, `test_probs_sentiment_bge_m3.csv`. Either one would replace XLM-R-large (1B limit).

## Check: label of the nearest training headline (`analysis/neighbour_label.py`, 18 Dec, training data only)

Question: about 25% of the test rows we call relevant have a training headline at similarity 0.7+; would copying that headline's label beat a model there? Leave-one-out on the 40,726 unique Sentiment training headlines (a headline never matches itself), with a random 5-fold TF-IDF model as reference:

| Similarity to nearest other headline | Share of headlines | Neighbour's label right | TF-IDF model right |
|---|---|---|---|
| below 0.5 | 23% | 61.1% | 68.9% |
| 0.5 to 0.6 | 12% | 75.1% | 76.4% |
| 0.6 to 0.7 | 12% | 83.7% | 83.0% |
| 0.7 to 0.8 | 13% | 89.6% | 86.5% |
| 0.8 to 0.9 | 17% | 93.0% | 90.7% |
| 0.9 and above | 24% | 95.9% | 93.4% |

The neighbour's label is only 2 to 3 points better than the simple TF-IDF model on close matches, and TF-IDF added nothing to our blend on the leaderboard (`ruslan_05` against `ruslan_07`). A fine-tuned model that has seen the near-copy is very likely at or above the neighbour rule. Not pursued.

## Result: Kaggle round 4 trials on the shared validation rows (scored 18 Dec 10:50)

Files in `val/`: `val_sentiment_news5ep.csv`, `val_sentiment_mdeberta5ep.csv`, `val_relevance_news.csv` (downloaded as `.txt`, renamed to `.csv`, contents unchanged). Same rows and labels as the other files (checked).

**Sentiment** (`analysis/blend_large_candidates.py`; mDeBERTa 5 epochs scored separately):

| Large model | Alone | 0.6 / 0.4 with mDeBERTa 3 ep | 0.6 / 0.4 with mDeBERTa 5 ep | 0.5 / 0.3 / 0.2 with mDeBERTa 3 ep and TF-IDF |
|---|---|---|---|---|
| XLM-R-large, 3 epochs | 0.8273 | 0.8402 | 0.8395 | 0.8438 |
| XLM-R-large, 5 epochs | 0.8325 | 0.8453 | 0.8430 | 0.8442 |
| Pre-trained on headlines, 5 epochs | **0.8384** | 0.8445 | 0.8471 | 0.8459 |

- Pre-trained + 5 epochs is our best single model on these rows: +0.0116 over the 3-epoch model (95% range -0.0004 to +0.0249 over headline groups). In the blend the gain shrinks to +0.0045 (range -0.005 to +0.015).
- mDeBERTa with 5 epochs: 0.8238 alone against 0.8256 with 3. No gain; keep the 3-epoch mDeBERTa.
- Caution: the plain 5-epoch model looked +0.005 here and came out -0.009 on the public leaderboard. Judge this one by an upload.

**Relevance** (67,134 rows, Macro F1 by cutoff 0.50 / 0.40 / 0.35 / 0.30 / 0.25):

| Model | 0.50 | 0.40 | 0.35 | 0.30 | 0.25 |
|---|---|---|---|---|---|
| XLM-R-large (submitted) | 0.8654 | 0.8702 | 0.8711 | 0.8704 | 0.8689 |
| Pre-trained on headlines, 2 epochs | 0.8684 | 0.8715 | 0.8737 | 0.8729 | 0.8704 |

About +0.002 to +0.003 at every cutoff; the two agree on 96.9% of rows at 0.5. It would replace the current model (two large models exceed 1B).

Next: test probabilities for `sentiment_news5ep` and `relevance_news` with `kaggle_test_probs.ipynb`.

## Kaggle test probabilities for the round 4 models, started through the Kaggle API (18 Dec, 10:55)

- Kaggle command-line tool 2.2.5 (Apache 2.0; a helper on the laptop, not part of the solution) with the user's API token in `~/.kaggle/access_token`. From now on Kaggle runs can be pushed and their small outputs fetched without the browser.
- Private dataset `YOUR_KAGGLE_USER/headlines-c`: `test.csv` only (4,015,849 bytes; `isPrivate: true` confirmed after creation). Team decision in `docs/rules.md`.
- Private notebook `YOUR_KAGGLE_USER/headlines-test-probs`, version 1: `finetune/kaggle_test_probs.ipynb` unchanged, GPU T4 x2, inputs `headlines-c` and the output of `notebook6e38b9e96e` (round 4: `sentiment_news5ep_full.zip`, `relevance_news_full.zip`, `sentiment_mdeberta5ep_full.zip`). Prediction only.
- Finished 11:03, about 8 minutes, `Failed: none`. Kaggle environment for this prediction: torch 2.11.0+cu130, transformers 5.20.2 (full list in `finetune/env/pip_freeze_kaggle_test_probs.txt`). Parameters printed by `predict.py`: sentiment_news5ep 559,893,507; sentiment_mdeberta5ep 278,811,651.
- Files now in `probs/`: `test_probs_sentiment_news5ep.csv`, `test_probs_sentiment_mdeberta5ep.csv`, `test_probs_relevance_news.csv`. Each: 45,808 rows, ids in test order, rows sum to 1, identical cleaned headlines share probabilities (28,739 unique).
- Built `ruslan_14` to `ruslan_17` (see `submissions/LOG.md`). Against our best files the labels match on 88.9% of rows (`ruslan_14` and `ruslan_07`) and 96.8% (`ruslan_16` and `ruslan_09`).

## Candidates on all rows moved to Kaggle (18 Dec, 11:10; Colab unavailable)

`colab_base_model_full.ipynb` was never run. Replaced by `finetune/kaggle_base_models_full.ipynb`, pushed through the API as private notebook `YOUR_KAGGLE_USER/headlines-base-models` v1 (GPU T4 x2, inputs `headlines-a` and `headlines-c`): `train.py --task sentiment --full --model intfloat/multilingual-e5-large` on GPU 0 and `--model BAAI/bge-m3` on GPU 1, each followed by `predict.py` on `test.csv`. Outputs: `test_probs_sentiment_e5_large.csv`, `test_probs_sentiment_bge_m3.csv`, `sentiment_e5_large_full.zip`, `sentiment_bge_m3_full.zip` (model, info.json, pip_freeze.txt), logs. The notebook's `JOBS` list is the only part that changes for later rounds. Kaggle shows no log while a run is in progress.

## Round 2 on Kaggle, started 11:19 beside round 1 (`finetune/kaggle_seed_and_epochs.ipynb`, private notebook `YOUR_KAGGLE_USER/headlines-seed-and-epochs` v1)

Two diagnostics with the recipe of our best single model (XLM-R-large, 3 epochs, seed 42: public 0.83843 as `02`), chosen because they need no leaderboard result to be worth running:

- `xlmr_large_s7`: the same run with `--seed 7`. Uploaded alone, it shows how far apart two identical full-data runs land on the public rows. Until we know that, we cannot tell whether a public difference of 0.005 to 0.009 between two of our files means anything.
- `xlmr_large_2ep`: `--epochs 2 --tag xlmr-large-2ep`. 5 epochs scored lower than 3 on the leaderboard while scoring higher on validation; this checks whether less fitting goes further in the same direction.

Outputs as in round 1: `test_probs_sentiment_<name>.csv`, `sentiment_<name>_full.zip`. Kaggle accepted two GPU notebooks running at the same time.

## 18 Dec, 11:27: the pre-trained 3-epoch model already exists; predicting with it on Kaggle's CPU

Public results of the round 4 models are in `submissions/LOG.md`: the pre-trained 5-epoch Sentiment model alone is our best file (0.84717). Since 5 epochs was worse than 3 for the plain model on the leaderboard, the pre-trained model with 3 epochs is the next thing to try, and it is already trained: version 1 of `notebook6e38b9e96e` (the pre-training run) holds `sentiment_news_full.zip` (pre-trained, 3 epochs, all rows) and the pre-trained encoder `xlmr-large-news/`. Version 2 (round 4) replaced the visible output but version 1 is still listed by the API.

- Kaggle allows two GPU batch sessions at a time and both are in use, so the prediction runs on CPU: `finetune/kaggle_test_probs_cpu.ipynb` (the same notebook without the GPU check), private notebook `YOUR_KAGGLE_USER/headlines-test-probs-cpu` v1, inputs `headlines-c` and `notebook6e38b9e96e/1` (version pinned in the metadata; to be confirmed from the output).

## Round 1 finished (Kaggle, 11:10 to 11:41) and round 3 started (11:43)

- **Round 1** (`headlines-base-models` v1): intfloat/multilingual-e5-large revision 3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3, 559,893,507 parameters; BAAI/bge-m3 revision 5617a9f61b028005a4858fdac845db406aefb181, 567,757,827 parameters. Both: 40,726 unique headlines, 3 epochs, seed 42, torch 2.11.0+cu130, transformers 5.20.2 (`finetune/env/pip_freeze_kaggle_base_models.txt`). Test probabilities validated and copied to `probs/` (`test_probs_sentiment_e5_large.csv`, `test_probs_sentiment_bge_m3.csv`); each gives the same label as the pre-trained 5-epoch model on 84% of test rows. Files `ruslan_18` to `ruslan_21` built.
- **Round 3** (`finetune/kaggle_news_round3.ipynb`, private notebook `YOUR_KAGGLE_USER/headlines-news-round3` v1; inputs `headlines-a`, `headlines-c` and version 1 of `notebook6e38b9e96e` for the pre-trained encoder `xlmr-large-news/`): `news4ep` (`--tag news4ep --epochs 4`) and `news5ep_s7` (`--tag news5ep --epochs 5 --seed 7`, the recipe of our best file with another seed).
- Note: `build_notebook.py` gained the pre-trained-encoder option after rounds 1 and 2 were pushed, so the rebuilt `kaggle_base_models_full.ipynb` and `kaggle_seed_and_epochs.ipynb` differ from the pushed versions by those lines only; the exact notebooks that ran are the saved versions on Kaggle.
- Id check prompted by a teammate's report (his stack scores 0.850 on the newest non-duplicate training headlines, about his public score): test ids (356,780 to 402,587) follow the training ids (up to 356,779), so the test is probably newer. On our validation rows split into fifths by id, every model is 0.005 to 0.010 lower on the newest fifth, and the ranking does not change (pre-trained 5 epochs best: 0.8357 against 0.8245 for the plain 3-epoch model).

## 11:50: round 3 failed at its first step; the API cannot attach an older notebook version

- `headlines-news-round3` v1 stopped after 1 minute with `AssertionError: attach the pre-training notebook output`: nothing was trained. A listing run (`headlines-ls`) showed why: `kernel_sources: ["YOUR_KAGGLE_USER/notebook6e38b9e96e/1"]` is accepted by the API but the latest version (2, round 4) is mounted, and that one does not hold the pre-trained encoder. `kagglehub.notebook_output_download(".../versions/1")` inside a batch run is refused ("New Notebooks cannot be attached in non-interactive sessions").
- For the same reason `headlines-test-probs-cpu` v1 is not predicting with the pre-trained 3-epoch model: it found the three round 4 models again and is repeating them on CPU. Its output is to be ignored.
- Way out that moves no large file through the laptop: on the Kaggle site, turn the output of version 1 of `notebook6e38b9e96e` into a private dataset (holds `xlmr-large-news/` and `sentiment_news_full.zip`), then attach that dataset through the API.

## 11:55: round 2 fetched; three new runs started

- **Round 2** (`headlines-seed-and-epochs` v1, 11:19 to 11:51): both XLM-R-large runs finished (revision c23d21b0620b635a76227c604d44e43a9f0ee389, 559,893,507 parameters, 40,726 unique headlines). Probabilities validated and in `probs/` (`test_probs_sentiment_xlmr_large_s7.csv`, `test_probs_sentiment_xlmr_large_2ep.csv`); files `ruslan_22`, `ruslan_23`. The seed-7 run gives the same test label as the seed-42 run (`02`) on only 90.9% of rows: two identical full-data runs differ on one row in eleven.
- **Public results of round 1** (see `submissions/LOG.md`): BGE-M3 alone 0.85026 (team best), e5-large alone 0.83871, both worse with mDeBERTa.
- The user created the private dataset `YOUR_KAGGLE_USER/headlines-news` from version 1 of `notebook6e38b9e96e` on the Kaggle site (pre-trained encoder `xlmr-large-news/`, the pre-trained 3-epoch model `sentiment_news_full/`).
- **Started 11:53, `headlines-relevance-bge-m3` v1** (`finetune/kaggle_relevance_bge_m3.ipynb`; inputs `headlines-b`, `headlines-c`): BAAI/bge-m3 for Relevance with the settings of our XLM-R-large Relevance model (2 epochs): trial on the usual validation rows on GPU 0, all rows then test prediction on GPU 1. About 85 minutes. Outputs: `val_relevance_bge_m3.csv`, `test_probs_relevance_bge_m3.csv`, `relevance_bge_m3_full.zip`.
- **Started 11:53, `headlines-seeds-round3` v1** (`finetune/kaggle_seeds_round3.ipynb`; inputs `headlines-a`, `headlines-c`, `headlines-news`): our two best public recipes with `--seed 7`: BGE-M3 3 epochs (`bge_m3_s7`) and pre-trained XLM-R-large 5 epochs (`news5ep_s7`).
- **Started 11:56, `headlines-test-probs-news` v1** (`finetune/kaggle_test_probs_cpu.ipynb`, CPU; inputs `headlines-c`, `headlines-news`): test probabilities for the pre-trained 3-epoch model `sentiment_news_full`.

## 12:00: seed round stopped, BGE-M3 pre-training started

- Public results of round 2 (`submissions/LOG.md`): two identical full-data runs differ by 0.0013 (seed 42 0.83843, seed 7 0.83977); 2 epochs 0.83640 against 0.83843 for 3. A second seed is therefore not worth a GPU slot: `headlines-seeds-round3` was deleted on Kaggle 6 minutes into its run (nothing kept), to free the slot. `kaggle_seeds_round3.ipynb` stays in the repo but produced nothing.
- **`headlines-bge-pretrain` v1, started 12:00** (`finetune/kaggle_bge_pretrain.ipynb`; inputs `headlines-a`, `headlines-b`, `headlines-c`). Two chains, one per GPU: `pretrain.py --model BAAI/bge-m3 --lm_head_from FacebookAI/xlm-roberta-large --epochs 1` (and `2`) on the training headlines of both tasks with the same validation headlines left out as for the XLM-R encoder, then `train.py --task sentiment --full --model <encoder> --tag bge-m3-pre1` (`-pre2`), then `predict.py` on `test.csv`. Expected: about 13:05 and 13:40.
- `pretrain.py` gained `--lm_head_from`: BGE-M3 is published as a bare encoder, so its masked-word output layer (dense, layer norm, bias; the decoder is tied to BGE-M3's own embeddings) is copied from XLM-R-large, which has the same architecture and vocabulary, instead of starting from random weights. Default behaviour unchanged. Smoke-tested locally with two tiny random models (pre-train, fine-tune on all rows, save).
- Untested on the real model, no validation trial: it is judged by one upload. Risk: masked-word training is not what BGE-M3 was tuned for and may undo what makes it better than XLM-R-large.

## 12:40: code package work started; CPU inference checks running on Kaggle

- `package/predict_template.py`: the package's `inference/predict.py` (task fixed per folder, default `--model model/`, optional `model/decision.json` holding the Relevance cutoff, offline flags set). On a tiny model its output file is byte-identical to `finetune/predict.py`.
- Three private CPU notebooks, Internet off, no GPU (`finetune/kaggle_cpu_check_<model>.ipynb`): `headlines-cpu-check-bge-m3` (input: output of `headlines-base-models`), `headlines-cpu-check-news5ep` and `headlines-cpu-check-relevance-news` (input: output of `notebook6e38b9e96e`, cutoff 0.30). Each runs the package's predict.py once on `test.csv` and writes `cpu_inference.json` (wall-clock, peak memory of the process, CPU, RAM, versions), `submission.csv` and `probs_cpu.csv`, for the README and for the row-by-row comparison with the uploaded files.
- Do not push new versions to `headlines-base-models` or `notebook6e38b9e96e`: the API only attaches a notebook's latest output, and those hold the weights of our candidate final models.
- The stray CPU run `headlines-test-probs-cpu` (it was repeating the round 4 models) was deleted. `headlines-test-probs-news` (pre-trained 3-epoch model on CPU) is still going after 45 minutes: CPU prediction with a large model takes far longer than the 15 to 20 minutes I estimated.
- `package/build.py` (12:50): generates `package/solution/` without weights: `DECLARATION.md` (wording from the PDF), and per competition `README.md` (sections 5.1 to 5.12), pinned `requirements.txt`, `train/train.py` (+ `pretrain.py` where used), `train/val_ids_*.csv`, `inference/predict.py`, the uploaded `submission.csv`. Candidates known to it so far: Sentiment `bge_m3` (`ruslan_19`), `news5ep` (`ruslan_15`); Relevance `news_cut30` (`ruslan_16`), `news_cut35` (`ruslan_17`). Still to fill: private scores, rank, names, username, measured CPU numbers (`package/cpu/<weights>.json`), and the weights (added on Kaggle).

## 13:05: pre-trained 3-epoch model predicted (CPU), `ruslan_24` built

`headlines-test-probs-news` v1 finished at 13:03 after 69 minutes on Kaggle's CPU (one XLM-R-large, 28,739 unique headlines, `Failed: none`). `probs/test_probs_sentiment_news.csv` validated; same label as the pre-trained 5-epoch model on 91.1% of test rows, as BGE-M3 on 84.9%. At 12:52 the laptop's connection to Kaggle timed out and the status watchers took that for a finished run; they were replaced by `watch.sh` (scratchpad), which only stops on COMPLETE, ERROR or CANCEL.

## 13:22: BGE-M3 for Relevance (`headlines-relevance-bge-m3` v1, 11:53 to 13:19)

BAAI/bge-m3 revision 5617a9f61b028005a4858fdac845db406aefb181, 567,756,802 parameters, 2 epochs, lr 1e-5, seed 42, torch 2.11.0+cu130, transformers 5.20.2. Trial: 152,006 unique headlines, epoch 1 / 2 Macro F1 0.8672 / 0.8647 at cutoff 0.5 (TF-IDF baseline 0.8483). Full: 188,119 unique headlines, 11,758 steps, 77.8 min, last loss 0.217.

| Validation Macro F1 by cutoff | 0.50 | 0.45 | 0.40 | 0.35 | 0.30 | 0.25 | 0.20 |
|---|---|---|---|---|---|---|---|
| XLM-R-large | 0.8654 | 0.8683 | 0.8702 | 0.8711 | 0.8704 | 0.8689 | 0.8648 |
| Pre-trained XLM-R-large | 0.8684 | 0.8710 | 0.8715 | 0.8737 | 0.8729 | 0.8704 | 0.8665 |
| BGE-M3 | 0.8648 | 0.8681 | 0.8703 | 0.8710 | 0.8708 | 0.8707 | 0.8682 |

On validation BGE-M3 is level with plain XLM-R-large and 0.002 to 0.003 under the pre-trained one. (For Sentiment it was +0.004 on validation and +0.012 on the leaderboard, so one upload decides.) Files in `val/` and `probs/`; `ruslan_25` (cutoff 0.30) and `ruslan_26` (0.35) built; on test it gives the same label as the pre-trained model on 96.4% of rows at 0.30.

## 13:47: BGE-M3 pre-trained on the training headlines (`headlines-bge-pretrain` v1, 12:00 to 13:44)

Both chains finished. Pre-training: 145,928 headlines (42,191 left out), held-out masked-word loss 13.39 before (the copied XLM-R output layer does not fit BGE-M3's final layer as it comes, so the start is as from scratch), 1.466 after 1 epoch (chain 1); 1.470 then 1.351 after 2 epochs (chain 2). For comparison XLM-R-large went 1.993 to 1.384 / 1.258 / 1.185. Fine-tuning: 40,726 unique headlines, 3 epochs, 3,819 steps, about 25 min each, last loss 0.264 / 0.274; 567,757,827 parameters. Test probabilities validated, in `probs/` (`test_probs_sentiment_bge_m3_pre1.csv`, `_pre2.csv`); they give the same label as plain BGE-M3 on 90.1% / 88.8% of test rows. Files `ruslan_27`, `ruslan_28`.

## 13:52: CPU inference check, pre-trained XLM-R-large Sentiment (`headlines-cpu-check-news5ep` v1)

Kaggle CPU session, no GPU, Internet off, the package's `inference/predict.py`: **65.2 min wall-clock, peak memory 3.94 GB**, Intel Xeon 2.20 GHz, 4 cores, 31.3 GB RAM, Python 3.13.18, torch 2.11.0+cpu, transformers 5.20.2. Its `submission.csv` is identical to the uploaded `ruslan_15_news5ep_sentiment.csv` on all 45,808 rows. Saved as `package/cpu/sentiment_news5ep_full.json`. A fourth check, `headlines-cpu-check-relevance-bge-m3` (cutoff 0.30), was started at 13:50.
Public results of the last Sentiment files are in `submissions/LOG.md`: pre-training lowered BGE-M3 (0.8465 against 0.8503), and the pre-trained XLM-R-large with 3 epochs scored 0.8352 against 0.8472 with 5.

## 14:05: package pipeline

- CPU check, pre-trained XLM-R-large Relevance (`headlines-cpu-check-relevance-news` v1): 70.7 min wall-clock, peak memory 3.94 GB, 4 cores, Internet off; identical to the uploaded files on all 45,808 rows at cutoff 0.30 (`ruslan_16`) and 0.35 (`ruslan_17`). Saved as `package/cpu/relevance_news_full.json`.
- Relevance public scores: `ruslan_25` (BGE-M3, 0.30) 0.84382, `ruslan_26` (0.35) 0.84135.
- Assembly: `package/build.py` writes the tree without weights; it is uploaded as private dataset `YOUR_KAGGLE_USER/headlines-package` (confirmed private); `finetune/kaggle_package_assemble.ipynb` (private notebook `headlines-package-assemble`, CPU, Internet off) copies the weights in from the training notebooks' outputs, smoke-tests each model on the first 300 test rows against `submission.csv`, and writes `mose_<username>_rank<N>.zip`. A dry run with placeholder username and rank was started at 13:53.
- Transfer: `finetune/colab_fetch_package.ipynb` (Colab CPU) copies the zip from that notebook's output into Google Drive; the Kaggle token is typed into a hidden prompt and removed at the end.
- Team members for the declaration: Ruslan Hasanov, Samir Rafigzada, Sanan Mehdiyev. DataRace username believed to be `veltron` (to confirm).
- **Dry run passed (13:53 to 14:02).** `headlines-package-assemble` v1 found the tree and all weights (`sentiment_bge_m3_full`, `sentiment_news5ep_full`, `relevance_news_full`, `relevance_bge_m3_full`, ...), assembled Sentiment = pre-trained XLM-R-large 5 epochs and Relevance = pre-trained XLM-R-large cutoff 0.30, and wrote `mose_DRYRUN_rank0.zip`, 2.06 GB, one top-level folder `solution/`. Smoke test on the first 300 test rows: 300 of 300 labels equal to `submission.csv` for both models (559,893,507 and 559,892,482 parameters, CPU). Each `model/` holds `config.json`, `model.safetensors` (1.12 GB, half precision), `tokenizer.json`, `tokenizer_config.json` (+ `decision.json` for Relevance).
- CPU check, BGE-M3 Sentiment (`headlines-cpu-check-bge-m3` v1, 12:38 to 14:05): **86.4 min wall-clock, peak memory 3.99 GB**, 4 cores, Internet off, torch 2.11.0+cpu; identical to the uploaded `ruslan_19_bge_m3_sentiment.csv` on all 45,808 rows. Saved as `package/cpu/sentiment_bge_m3_full.json`. (It shared Kaggle's CPU machines with two other checks, so the time is an upper figure.)
- CPU check, BGE-M3 Relevance (`headlines-cpu-check-relevance-bge-m3` v1, 13:50 to 14:57): **65.7 min wall-clock, peak memory 3.99 GB**, 4 cores, Internet off, torch 2.11.0+cpu; identical to the uploaded files on all 45,808 rows at cutoff 0.30 (`ruslan_25`) and 0.35 (`ruslan_26`). Saved as `package/cpu/relevance_bge_m3_full.json`. All four candidate final models are now measured on CPU and reproduce their uploaded files row for row.
