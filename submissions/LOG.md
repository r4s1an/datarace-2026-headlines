# Submission log

Local = Macro F1 on near-duplicate groups (0.7). Limits: 25 per day, 50 in total.

| File | Competition | Code | Local | Public | Uploaded (GMT+4) |
|---|---|---|---|---|---|
| 01_baseline_sentiment.csv | Sentiment | `baseline/`, seed 42 | 0.788 | 0.78863 | 17 Dec, 11:48 |
| 02_xlmr_large_sentiment.csv | Sentiment | `finetune/train.py --full` + `predict.py`, seed 42, weights in Drive | 0.827 on Colab fold 1 (baseline there 0.781) | **0.83843** (1st of 10 shown) | 17 Dec, 13:39 |
| 01_baseline_relevance.csv | Relevance | `baseline/`, seed 42 | 0.847 (5 folds) | 0.80495 | 17 Dec, 11:48 |
| ruslan_03_xlmr_large_relevance.csv | Relevance | `finetune/train.py --full --epochs 2` + `predict.py`, seed 42, weights in Drive | 0.865 on Colab fold 0 (baseline there 0.848) | **0.82656** (team best; file not explicitly confirmed by the user) | 17 Dec, 16:31 |
| ruslan_04_blend_relevance.csv | Relevance | `finetune/blend_submit.py`: 0.6 x XLM-R-large (`probs/test_probs_relevance_xlmr_large.csv`, Drive model `relevance_xlm-roberta-large_full_s42`) + 0.4 x TF-IDF (`baseline/model/relevance.joblib`) | 0.8724 on Colab fold 0 (XLM-R alone 0.8654) | 0.82373 (worse than ruslan_03, 0.82656) | 17 Dec, 19:04 |
| ruslan_05_blend3_sentiment.csv | Sentiment | `finetune/blend_submit.py`: 0.5 x XLM-R-large (Drive `sentiment_xlm-roberta-large_full_s42`) + 0.3 x mDeBERTa (Drive `sentiment_mdeberta-v3-base_full_s42`, trained on Colab 17 Dec evening) + 0.2 x TF-IDF (`baseline/model/sentiment.joblib`) | 0.8438 on Colab fold 1 (XLM-R alone 0.8273) | **0.84198** (9th) | 17 Dec, 19:04 |
| ruslan_06_xlmr_large_cut40_relevance.csv | Relevance | `finetune/blend_submit.py --weights 1 --cutoff 0.4` on `probs/test_probs_relevance_xlmr_large.csv` (XLM-R-large alone, relevant if p >= 0.40) | 0.8702 on Colab fold 0 (0.8654 at 0.5) | **0.83192** (team best; +0.0054 over ruslan_03, as locally) | 17 Dec, about 19:40 |
| ruslan_07_xlmr_mdeberta_sentiment.csv | Sentiment | `finetune/blend_submit.py --weights 0.6 0.4`: XLM-R-large + mDeBERTa, no TF-IDF | 0.8402 on Colab fold 1 | 0.84203 (same as ruslan_05, 0.84198) | 17 Dec, about 19:40 |
| ruslan_08_xlmr_large_cut35_relevance.csv | Relevance | `finetune/blend_submit.py --weights 1 --cutoff 0.35` on the same probabilities | 0.8711 on Colab fold 0 | **0.83544** (team best) | 17 Dec, 19:27 (time as shown on the site) |
| ruslan_09_xlmr_large_cut30_relevance.csv | Relevance | same, `--cutoff 0.30` | 0.8704 on Colab fold 0 | **0.83959** (team best, chosen cutoff) | 17 Dec, 19:30 (site time) |
| ruslan_10_xlmr_large_cut25_relevance.csv | Relevance | same, `--cutoff 0.25` | 0.8689 on Colab fold 0 | 0.83920 | 17 Dec, 19:30 (site time) |
| ruslan_11_xlmr_large_cut28_relevance.csv | Relevance | same, `--cutoff 0.28` (asked for by the team, to see the shape of the curve) | 0.8701 on Colab fold 0 | never uploaded (skipped: 0.25 and 0.30 already showed the curve) | |
| ruslan_12_xlmr5ep_mdeberta_sentiment.csv | Sentiment | `finetune/blend_submit.py --weights 0.6 0.4`: XLM-R-large trained for 5 epochs (`probs/test_probs_sentiment_xlmr_large_5ep.csv`, Drive model `sentiment_xlmr-large-5ep_full_s42`) + mDeBERTa (`probs/test_probs_sentiment_mdeberta.csv`, Drive `sentiment_mdeberta-v3-base_full_s42`), no TF-IDF. Same weights as ruslan_07; on validation 0.5 / 0.6 / 0.7 give 0.8433 / 0.8453 / 0.8392. Differs from ruslan_07 on 7.9% of rows | 0.8453 on Colab fold 1 (ruslan_07: 0.8402) | 0.83272 (**worse** than ruslan_07 by 0.009; local said +0.005) | 17 Dec, 23:30 |
| ruslan_13_xlmr5ep_sentiment.csv | Sentiment | `finetune/blend_submit.py --weights 1` on `probs/test_probs_sentiment_xlmr_large_5ep.csv`: the 5-epoch XLM-R-large alone. Diagnostic: compare with 02 (3 epochs alone, 0.83843) to see whether the 5-epoch model itself is worse on test | 0.8325 on Colab fold 1 (3 epochs: 0.8273) | 0.82965 (02, 3 epochs alone: 0.83843) | 17 Dec, 23:35 |
| ruslan_14_news5ep_mdeberta_sentiment.csv | Sentiment | `finetune/blend_submit.py --weights 0.6 0.4`: XLM-R-large pre-trained on the training headlines, then 5 epochs (`probs/test_probs_sentiment_news5ep.csv`; Kaggle round 4 model `sentiment_news5ep_full.zip` (output of `notebook6e38b9e96e`), test probabilities from Kaggle notebook `headlines-test-probs` v1 (`finetune/kaggle_test_probs.ipynb`, torch 2.11.0+cu130, transformers 5.20.2)) + mDeBERTa 3 epochs (`probs/test_probs_sentiment_mdeberta.csv`) | 0.8445 on fold 1 | 0.84699 | 18 Dec, 11:05 (site time) |
| ruslan_15_news5ep_sentiment.csv | Sentiment | `finetune/blend_submit.py --weights 1` on `probs/test_probs_sentiment_news5ep.csv`: the pre-trained 5-epoch model alone. Compare with 02 (0.83843) | 0.8384 on fold 1 | **0.84717** (team best) | 18 Dec, 11:06 (site time) |
| ruslan_16_news_cut30_relevance.csv | Relevance | `finetune/blend_submit.py --weights 1 --cutoff 0.30` on `probs/test_probs_relevance_news.csv`: XLM-R-large pre-trained on the training headlines, 2 epochs; Kaggle round 4 model `relevance_news_full.zip` (output of `notebook6e38b9e96e`), test probabilities from Kaggle notebook `headlines-test-probs` v1 (`finetune/kaggle_test_probs.ipynb`, torch 2.11.0+cu130, transformers 5.20.2). Compare with `ruslan_09` (0.83959) | 0.8729 on fold 0 | **0.84026** (team best) | 18 Dec, 11:06 (site time) |
| ruslan_17_news_cut35_relevance.csv | Relevance | same, `--cutoff 0.35`. Compare with `ruslan_08` (0.83544) | 0.8737 on fold 0 | 0.83938 | 18 Dec, 11:06 (site time) |
| ruslan_18_e5_large_sentiment.csv | Sentiment | `finetune/blend_submit.py --weights 1` on `probs/test_probs_sentiment_e5_large.csv`: intfloat/multilingual-e5-large alone, Kaggle notebook `headlines-base-models` v1 (`finetune/kaggle_base_models_full.ipynb`; 3 epochs, all rows, seed 42; torch 2.11.0+cu130, transformers 5.20.2; model in that notebook's output as `sentiment_e5_large_full.zip`). Compare with 02 (0.83843) | 0.8315 on fold 1 | 0.83871 | 18 Dec, 11:45 (site time) |
| ruslan_19_bge_m3_sentiment.csv | Sentiment | same for BAAI/bge-m3 (`probs/test_probs_sentiment_bge_m3.csv`), Kaggle notebook `headlines-base-models` v1 (`finetune/kaggle_base_models_full.ipynb`; 3 epochs, all rows, seed 42; torch 2.11.0+cu130, transformers 5.20.2; model in that notebook's output as `sentiment_bge_m3_full.zip`) | 0.8312 on fold 1 | **0.85026** (team best) | 18 Dec, 11:45 (site time) |
| ruslan_20_e5_large_mdeberta_sentiment.csv | Sentiment | `--weights 0.6 0.4`: e5-large + mDeBERTa 3 epochs | validation file not downloaded | 0.83697 | 18 Dec, 11:46 (site time) |
| ruslan_21_bge_m3_mdeberta_sentiment.csv | Sentiment | `--weights 0.6 0.4`: BGE-M3 + mDeBERTa 3 epochs | validation file not downloaded | 0.84403 | 18 Dec, 11:46 (site time) |
| ruslan_22_xlmr_large_seed7_sentiment.csv | Sentiment | `finetune/blend_submit.py --weights 1` on `probs/test_probs_sentiment_xlmr_large_s7.csv`: the recipe of `02` (XLM-R-large, 3 epochs, all rows) with `--seed 7`; Kaggle notebook `headlines-seed-and-epochs` v1 (`finetune/kaggle_seed_and_epochs.ipynb`; torch 2.11.0+cu130, transformers 5.20.2; model in that notebook's output as `sentiment_xlmr_large_s7_full.zip`). Diagnostic: how far apart two identical runs land (02: 0.83843) | none (full-data run) | 0.83977 | 18 Dec, about 11:56 (site time) |
| ruslan_23_xlmr_large_2ep_sentiment.csv | Sentiment | same with `--epochs 2`, seed 42 (`probs/test_probs_sentiment_xlmr_large_2ep.csv`); Kaggle notebook `headlines-seed-and-epochs` v1 (`finetune/kaggle_seed_and_epochs.ipynb`; torch 2.11.0+cu130, transformers 5.20.2; model in that notebook's output as `sentiment_xlmr_large_2ep_full.zip`). Diagnostic: 2 epochs against 3 (0.83843) and 5 (0.82965) | none | 0.83640 | 18 Dec, 11:56 (site time) |
| ruslan_24_news3ep_sentiment.csv | Sentiment | `finetune/blend_submit.py --weights 1` on `probs/test_probs_sentiment_news.csv`: XLM-R-large pre-trained on the training headlines, then 3 epochs on all rows (`sentiment_news_full`, trained in version 1 of Kaggle notebook `notebook6e38b9e96e` on 17 Dec, now in private dataset `headlines-news`); test probabilities from `headlines-test-probs-news` v1 on CPU (`finetune/kaggle_test_probs_cpu.ipynb`). Compare with `ruslan_15` (same with 5 epochs, 0.84717) | 0.8328 on fold 1 | 0.83517 | 18 Dec, 13:47 (site time) |
| ruslan_25_bge_m3_cut30_relevance.csv | Relevance | `finetune/blend_submit.py --weights 1 --cutoff 0.30` on `probs/test_probs_relevance_bge_m3.csv`: BAAI/bge-m3, 2 epochs, all rows (188,119 unique headlines), Kaggle notebook `headlines-relevance-bge-m3` v1 (`finetune/kaggle_relevance_bge_m3.ipynb`; torch 2.11.0+cu130, transformers 5.20.2; model `relevance_bge_m3_full.zip` in its output). Compare with `ruslan_16` (0.84026) | 0.8708 on fold 0 | **0.84382** (team best) | 18 Dec, 13:48 (site time) |
| ruslan_26_bge_m3_cut35_relevance.csv | Relevance | same, `--cutoff 0.35`. Compare with `ruslan_17` (0.83938) | 0.8710 on fold 0 | 0.84135 | 18 Dec, 13:48 (site time) |
| ruslan_27_bge_m3_pre1_sentiment.csv | Sentiment | `finetune/blend_submit.py --weights 1` on `probs/test_probs_sentiment_bge_m3_pre1.csv`: BAAI/bge-m3 pre-trained on the training headlines for 1 epoch (`pretrain.py --lm_head_from FacebookAI/xlm-roberta-large`), then 3 epochs on all rows; Kaggle notebook `headlines-bge-pretrain` v1 (`finetune/kaggle_bge_pretrain.ipynb`; torch 2.11.0+cu130, transformers 5.20.2; model `sentiment_bge_m3_pre1_full.zip` and encoder `enc_bge_m3_pre1/` in its output). Compare with `ruslan_19` (plain BGE-M3, 0.85026) | none (no trial) | 0.84653 | 18 Dec, 13:47 (site time) |
| ruslan_28_bge_m3_pre2_sentiment.csv | Sentiment | same with 2 epochs of pre-training (`probs/test_probs_sentiment_bge_m3_pre2.csv`); Kaggle notebook `headlines-bge-pretrain` v1 (`finetune/kaggle_bge_pretrain.ipynb`; torch 2.11.0+cu130, transformers 5.20.2; model `sentiment_bge_m3_pre2_full.zip` and encoder `enc_bge_m3_pre2/` in its output) | none | 0.84655 | 18 Dec, 13:47 (site time) |

Our username is `veltron` (confirmed by the team).
Public leaderboard = about 35% of test, private = the other 65% (stated on the Relevance page).

## Local vs public

- Sentiment: 0.788 local, 0.789 public. The 0.7 near-duplicate split matches.
- Relevance: 0.847 local (5 folds), 0.805 public. Local is about 0.04 too optimistic, even below the 0.6 split (0.829). Cause unknown; new topics on the test days are a likely one. Compare models by local score, but do not expect the same number in public.

## Leaderboard snapshot, 17 Dec, about 14:03

- Sentiment: top five 0.85305, 0.84265, **veltron 0.83843 (3rd)**, 0.83772, 0.83626.
- Relevance: top three 0.83973, 0.83904, 0.82764. 10th place is 0.80992; veltron 0.80495 is outside the top 10.

## Leaderboard snapshot, 17 Dec, after 16:31

Overall = 0.4 x Relevance + 0.6 x Sentiment: top six 0.850, 0.846, 0.846, 0.845, 0.836, 0.834, **veltron 0.834 (about 7th)**.
The board shows 10 Relevance entries for veltron; only two are in this log. Where the other 8 came from is not recorded.

## Leaderboard snapshot, 17 Dec, 19:04

- Relevance: top five 0.84308, 0.84105, 0.83973, 0.83895, 0.83746; 10th 0.83120. **veltron 0.82656, 15th.**
- Sentiment: veltron 0.84198, 9th (top was 0.85630 at 16:17).
- The TF-IDF blend gained +0.007 locally on Relevance but lost 0.003 in public; on Sentiment the blend gained +0.017 locally and +0.0035 in public.

## Relevance cutoff, XLM-R-large alone (17 Dec evening)

Public by cutoff: 0.50 0.82656, 0.40 0.83192, 0.35 0.83544, **0.30 0.83959**, 0.25 0.83920. Local (fold 0): 0.8654, 0.8702, 0.8711, 0.8704, 0.8689. Both curves are flat between 0.25 and 0.35; keep 0.30 and stop tuning. Overall estimate with `ruslan_09` and `ruslan_07`: about 0.841.


## Sentiment leaderboard, 17 Dec, about 19:30

top nine 0.85630, 0.85544, 0.85389, 0.85153, 0.85112, 0.85066, 0.85052, 0.84736, 0.84423, **veltron 0.84203 (10th)**. Seven teams are at 0.850 or above; we are 0.008 behind that group and 0.014 behind first.

## 18 Dec, 11:25: what the four uploads say

- **Pre-training on the training headlines carries over to the leaderboard.** With 5 epochs: plain XLM-R-large 0.82965 (`ruslan_13`), pre-trained 0.84717 (`ruslan_15`), +0.0175. Against our 3-epoch plain model (`02`, 0.83843) it is +0.0087.
- **mDeBERTa adds nothing to the pre-trained model** on the public rows: 0.84699 with it (`ruslan_14`), 0.84717 without.
- **Relevance:** the pre-trained model is +0.0007 at cutoff 0.30 (`ruslan_16` 0.84026 against `ruslan_09` 0.83959) and +0.0039 at 0.35 (`ruslan_17` 0.83938 against `ruslan_08` 0.83544). Small, same direction at both cutoffs.
- Leaderboard at 11:20: Sentiment 1st 0.86568, 10th 0.85466, veltron 0.84717. Relevance 1st 0.84683, veltron 8th with 0.84026.

## 18 Dec, 11:55: BGE-M3 alone is the best Sentiment file

- `ruslan_19` (BGE-M3 alone, 567,757,827 parameters): **0.85026**. e5-large alone: 0.83871, level with plain XLM-R-large (0.83843).
- mDeBERTa now lowers the score: BGE-M3 0.85026 alone, 0.84403 with it; e5-large 0.83871 alone, 0.83697 with it; pre-trained XLM-R 0.84717 alone, 0.84699 with it. It only helped the plain XLM-R-large (0.83843 to 0.84203).
- The two best files are single models and cannot be blended with each other (568M + 560M exceeds 1B).

## 18 Dec, 12:00: how much two identical runs differ, and the number of epochs

Plain XLM-R-large on all rows, public score: seed 42 **0.83843** (`02`), seed 7 **0.83977** (`ruslan_22`). The two runs give different labels on 9.1% of test rows and still land 0.0013 apart. So the differences we act on are well outside run-to-run noise: BGE-M3 +0.012 over XLM-R-large, pre-training +0.0175 at 5 epochs, mDeBERTa -0.006 on BGE-M3.

Epochs for the plain model: 2 epochs 0.83640 (`ruslan_23`), 3 epochs 0.83843, 5 epochs 0.82965. Three is the best of the three for a model that was not pre-trained on the headlines.

## 18 Dec, 13:50: last Sentiment results

- Pre-training BGE-M3 on the headlines lowers it: 0.84653 (1 epoch) and 0.84655 (2 epochs) against 0.85026 plain (`ruslan_19`). What helped XLM-R-large does not help BGE-M3.
- Pre-trained XLM-R-large with 3 epochs: 0.83517, against 0.84717 with 5 (`ruslan_15`). The pre-trained model wants the longer training; the plain one did not.
- A teammate's file `sub_sentiment_v8_bge_mdeb_under1b.csv` (a stack of BGE-M3, mDeBERTa and small models, stated to be under 1B; not built in this repo): **0.85154**, the team's best public Sentiment score. Other teammate uploads on 18 Dec: `submission.csv` 0.79864, `submission (1).csv` 0.78126, `submission_1.csv` 0.80070.
- Relevance leaderboard at 13:46: veltron 5th with 0.84382 (1st 0.84683). Confirmed: `ruslan_25` (BGE-M3, cutoff 0.30) 0.84382; `ruslan_26` (cutoff 0.35) 0.84135.
