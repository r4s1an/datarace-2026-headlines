# Data findings

## Sentiment (checked 17 Dec 2026)

Files in `data/sentiment/` are the originals, renamed only. Scripts: `analysis/check_sentiment.py`, `analysis/check_sentiment_groups.py`. "Normalized" = lowercased, punctuation and VİDEO/FOTO/AÇIQLAMA-type tags removed.

| | Train | Test |
|---|---|---|
| Rows | 99,232 | 45,808 |
| id range | 2 to 356,775 (with gaps) | 356,780 to 402,587 (no gaps) |
| Exact duplicate rows | 49,578 (50%) | 17,049 (37%) |
| Unique normalized headlines | 40,726 | 24,484 |
| Mostly Cyrillic | 4.1% | 7.2% |
| Words, median / 99% / max | 8 / 15 / 39 | 8 / 16 / 29 |

- No empty titles, duplicate ids, encoding damage or HTML. The sample submission matches the test ids in order.
- **Labels:** Pozitiv 43,690 (44.0%), Neytral 40,527 (40.8%), Neqativ 15,015 (15.1%). Cyrillic headlines skew positive: 68.5% Pozitiv, 6.4% Neqativ.
- **Label noise:** 404 of 18,706 repeated normalized headlines (2.2%) have conflicting labels.
- **Train/test overlap:** 0 exact, 161 test rows after normalization.
- **Train `id` carries no time signal:** gaps between copies of a headline match a random shuffle, so a time-based split is not possible.

### Split leakage

Same simple TF-IDF + logistic model, 5 folds, train only:

| Split | Macro F1 |
|---|---|
| Random | 0.943 |
| Grouped by normalized headline | 0.859 |
| Grouped by near-duplicates, cosine >= 0.7 | 0.788 |
| Grouped by near-duplicates, cosine >= 0.6 | 0.743 |

**Use near-duplicate groups at 0.7** (char 3-5 gram TF-IDF, connected components) with StratifiedGroupKFold. Largest group 6,198 rows. At 0.6 the groups chain together (largest 35,055 rows), so that score is likely too pessimistic. Which split best matches the leaderboard is unknown until we submit.

At 0.6 the main confusion is Neytral vs Pozitiv (about 8,000 rows each way); Neqativ vs Pozitiv is rare.

## Relevance (checked 17 Dec 2026)

Files in `data/relevance/` are the originals. Scripts: `analysis/check_relevance.py`, `analysis/check_relevance_groups.py`.

- **Test set is shared:** `test.csv` is byte-identical in both competitions.
- **Train:** 356,779 rows, ids 1 to 356,779 with no gaps; 188,119 unique normalized headlines; 135,417 exact duplicate rows (38%). No empty titles, duplicate ids or encoding damage.
- **Labels:** 99,232 relevant (27.8%), 257,547 not relevant.
- **The relevant rows are exactly the Sentiment training rows** (same ids, same titles). So every Relevance row with label 1 also has a sentiment label. If the 27.8% rate holds in test, about 12,700 test rows count for Sentiment.
- **Language:** 6.9% mostly Cyrillic in train, 7.2% in test. Cyrillic headlines are relevant less often: 16.8% vs 28.6%.
- **Label noise:** identical titles never conflict; 1,036 of 64,710 repeated normalized headlines (1.6%) do.
- **Train/test overlap:** 0 exact, 364 test rows after normalization.
- **Train `id` carries no time signal** (shuffled), same as Sentiment.
- **Keywords are not enough:** 63% of headlines containing "məktəb", 66% with "universitet" and 69% with "müəllim" are relevant.

### Split leakage

Same simple TF-IDF + logistic model, first 2 of 5 folds, train only:

| Split | Macro F1 |
|---|---|
| Random | 0.917 |
| Grouped by normalized headline | 0.874 |
| Grouped by near-duplicates, cosine >= 0.7 | 0.853 (all 5 folds: 0.847) |
| Grouped by near-duplicates, cosine >= 0.6 | 0.829 |

Groups here use word-stem TF-IDF, so thresholds are not directly comparable with Sentiment. Largest group at 0.7: 19,371 rows. At 0.6 groups chain together (largest 111,242 rows).

## Sentiment baseline per fold (near-duplicate 0.7)

Folds 0-4: 0.820, 0.788, 0.776, 0.786, 0.769. Folds differ a lot, so always compare models on the same fold. Fold 1 is closest to the average.

## Overview page

`analysis/data-overview.html`: charts and confusing training headlines. Confidential, team only. Rebuild: `analysis/visuals_data.py`, then insert the JSON into `analysis/visuals_template.html`.

Relevance folds 0-4 (0.7): 0.844, 0.862, 0.846, 0.844, 0.837.

## XLM-R-large validation analysis (17 Dec, `analysis/val_analysis.py`)

Validation files from Colab: `val/val_sentiment.csv` (fold 1), `val/val_relevance.csv` (fold 0).

| | Sentiment | Relevance |
|---|---|---|
| XLM-R-large alone | 0.8273 | 0.8654 |
| TF-IDF alone | 0.7812 | 0.8483 |
| Blend 0.6 / 0.4 | **0.8378** | **0.8724** |
| Tuned cutoffs, cross-fitted, no blend | 0.8261 | 0.8708 |

- Blend 0.7 / 0.3, bootstrap over similar-headline groups: Sentiment +0.008 (95% range -0.001 to +0.017), Relevance +0.006 (+0.002 to +0.010). The 0.6 weight was picked as the best of five on these same folds, so its gain is slightly flattering.
- Cutoffs do not help Sentiment. For Relevance they help the model alone, but add nothing on top of the 0.6 blend.
- The single-fold Sentiment score is uncertain: 95% range 0.80 to 0.85.
- Most Sentiment errors are Neytral vs Pozitiv (987 of 1,411 wrong unique headlines). Many look like inconsistent labels.
- Relevance is weaker on headlines that appear once (0.820) than on repeated ones (about 0.88).

## Labeling patterns from the team (17 Dec, `analysis/test_rules.py`, unique training headlines)

- Minister took part in or visited something: 96% Pozitiv. Any minister headline: 78%.
- Being first (birinci, ilk, not "first grade"): 66% Pozitiv. Olympiads: 88% Pozitiv.
- Exams: 79% Neytral. Son zəng: 77% Neytral. Admission: 57% Neytral. Bilik Günü: 73% Pozitiv, so "periodic events are Neytral" is not general.
- A named person who is not the minister is no signal: 48% Pozitiv vs 45% overall.
- Experts (ekspert): 69% Neytral, 18% Neqativ.
- XLM-R-large already follows these patterns, so hard-coded rules are not expected to help. Weak spots on validation: minister quotes (guesses 90% Pozitiv, truth 77%) and expert headlines (73% accuracy).

## Sentiment three-model blend (17 Dec, `analysis/blend3.py`, shared fold 1)

| Blend | Macro F1 |
|---|---|
| XLM-R-large alone | 0.8273 |
| XLM-R-large 0.6 + mDeBERTa 0.4 | 0.8402 |
| **XLM-R-large 0.5 + mDeBERTa 0.3 + TF-IDF 0.2 (chosen)** | **0.8438** |

- Versus XLM-R-large alone: +0.017 (95% range +0.009 to +0.028). Versus the two-model blend: +0.004 (-0.000 to +0.009), so TF-IDF's part is likely but not certain.
- Choosing weights on other headline groups gives 0.8392, the more honest estimate.

## What could we be missing? (17 Dec, `analysis/missed_signals.py`, `analysis/cutoff_shift.py`)

- **Copies per headline in training do not matter** (every copy vs once vs weighted: within 0.001 in the Relevance blend and in the Sentiment blend).
- **New topics are harder.** Grouping validation rows by similarity to the closest training headline, the neural model drops from 0.864 (0.6+) to 0.834 (0.3-0.4) and 0.784 (below 0.3) on Relevance, and from 0.848 to 0.738 (0.3-0.4) on Sentiment.
- **A lower share of relevant headlines also lowers Relevance Macro F1:** reweighting validation to 15% relevant gives TF-IDF 0.812 / neural 0.832, close to the public 0.805 / 0.827. New topics or a lower share could each explain the local-public gap; neither is proven.

## Relevance three-model blend (17 Dec, `analysis/blend3_relevance.py`, shared fold 0)

| Blend | Macro F1 |
|---|---|
| XLM-R-large alone | 0.8654 |
| mDeBERTa alone | 0.8621 |
| XLM-R-large 0.5 + mDeBERTa 0.5 | 0.8677 |
| **XLM-R-large 0.6 + TF-IDF 0.4 (chosen)** | **0.8724** |
| Best three-model mix (0.5 / 0.1 / 0.4) | 0.8731 |

- Adding mDeBERTa to the chosen blend: +0.0005 at best (95% range -0.001 to +0.003). Not worth a full training run or 279M parameters. The two neural models agree on 96% of rows.
- Relevance stays XLM-R-large + TF-IDF. No full mDeBERTa training for Relevance.

## Label-only blend (17 Dec, `analysis/hard_blend.py`)

Blending XLM-R-large's hard labels (no probabilities) with TF-IDF probabilities does not help: Relevance +0.0025 at best (95% range -0.001 to +0.006; 0.8656 when the weight is chosen on other groups, vs 0.8654), Sentiment no gain. The full blends need the neural models' test probabilities.

## Local vs public after the first blends (17 Dec evening, `analysis/novel_proxy.py`)

| | Local | Public |
|---|---|---|
| Relevance: TF-IDF / XLM-R-large / 0.6+0.4 blend | 0.848 / 0.865 / 0.872 | 0.805 / 0.827 / 0.824 |
| Sentiment: TF-IDF / XLM-R-large / three-model blend | 0.781 / 0.827 / 0.844 | 0.789 / 0.838 / 0.842 |

- **Relevance validation is about 0.04 too optimistic and ranked the TF-IDF blend wrongly.** Do not trust small local Relevance gains from methods that memorise wording.
- **Test headlines are not more novel in wording than validation:** share of rows by similarity to the closest training headline is almost the same below 0.6 (median 0.525 for both), and 20% of test rows are near-copies (0.7+) of training headlines. Descriptive check only; nothing fitted on test.
- XLM-R-large marks 28.5% of test rows relevant, so a much lower relevant share is unlikely too. Remaining explanation: same-event coverage leaks through the 0.7 word-stem groups (labels follow events), or labelling differs on the test days. Not proven.
- On the most novel validation rows (similarity < 0.4) the TF-IDF blend still looks better than XLM-R alone (0.836 vs 0.831), so no subset of this fold reproduces the public ranking.
- A lower cutoff helps XLM-R-large alone in every subset (0.40: all 0.8702 vs 0.8654; < 0.4: 0.8379 vs 0.8309). Tested in public as `ruslan_06`.
- Sentiment: local and public agree in direction; the public gain of the blend (+0.0035) is smaller than local (+0.017) but within public-board noise (about 4,500 scored rows).

## Reading the Relevance labels (17 Dec evening, `analysis/read_relevance.py`, `analysis/read_relevance_style.py`)

- **Part of the label is not in the headline.** On validation XLM-R-large is right on 88.9% of unique headlines. 270 unique headlines are labelled relevant while the model gives at most 5%: most show no education link at all (metro payments, a cycling race, a prosecutor's statement), so the article body must have decided. The model is never above 0.946 for "relevant".
- **Nearly identical headlines often get different labels.** In groups at similarity 0.85+, 14.2% of groups contain both labels and 6.6% of headlines sit on the minority side (at 0.7: 16.4% and 12.0%). Example groups exist where four wordings of the same event are labelled 1, 1, 0, 0. This caps every team's score.
- Headline style (tags, capitals, dashes, quotes, Cyrillic) barely separates the selected copy from the unselected one inside such groups (44% to 63% against 57% overall).
- **The number of exact copies of a title is a strong signal:** unique titles seen once are 17.6% relevant, 10+ copies 45.6%; inside mixed groups, titles with 4+ copies are 83% relevant against 50%. **We must not use this at prediction time:** counting copies in `test.csv` uses other test rows, which the rules prohibit ("Each test row must be predicted independently, using only its own headline").

## Sentiment: shifting the decision between labels (17 Dec, `analysis/sentiment_class_weights.py`)

Multiplying class probabilities (the three-class version of the Relevance cutoff) gives no real gain: three-model blend 0.8438 plain, 0.8443 cross-fitted (best weights Neqativ x1.2, Neytral x1.1); XLM-R + mDeBERTa 0.8402 plain, 0.8381 cross-fitted. Predicted label shares already match the true ones (Pozitiv 46.2% vs 44.5%). Not worth a submission.

## Topic-disjoint validation for Relevance (17 Dec evening, `analysis/topic_cv.py`, `analysis/topic_cv2.py`)

Idea from a teammate's briefing (his TF-IDF + SVM work): 600 topic clusters (word TF-IDF, SVD-128, MiniBatchKMeans), whole topics held out. For our TF-IDF baseline (public 0.80495):

| Split | Macro F1 at 0.5 |
|---|---|
| Near-duplicate groups at 0.7 (current) | 0.847 |
| Topics only | 0.859 (near-duplicates leak: 11,328 groups span 2+ topics) |
| Topics, near-duplicate groups kept whole | 0.842 (folds 0.862, 0.825, 0.852, 0.824, 0.849) |

- **It does not close our gap:** still 0.037 above public. His briefing reports about 0.81 locally matching 0.81 public; his local figures may be F1 of the relevant class (he says the threshold maximises it), which would make the match a coincidence. Not confirmed with him.
- Fold-to-fold spread is much larger under the topic split (0.824 to 0.862), as he found.
- Best cutoff for TF-IDF under the strict topic split: 0.40 to 0.45 (0.844), not lower. So the board's preference for 0.30 with XLM-R-large is not explained by topic novelty either.
- Fold file: `analysis/topic_folds_relevance.csv` (ignored by git).

## New large Sentiment models inside the blend (17 Dec, 20:30, `analysis/blend_large_candidates.py`)

| Large model | Alone | + mDeBERTa (0.6/0.4) | + mDeBERTa + TF-IDF (0.5/0.3/0.2) |
|---|---|---|---|
| Original, 3 epochs | 0.8273 | 0.8402 | 0.8438 |
| Pre-trained on headlines, 3 epochs | 0.8328 | 0.8378 | 0.8382 |
| **5 epochs** | 0.8325 | **0.8453** | 0.8442 |

- Alone, both new models gain about +0.005, but the 95% range is about -0.006 to +0.017: one fold cannot confirm a gain this small.
- In the blend, only the 5-epoch model helps (+0.005, range -0.002 to +0.014); the pre-trained one does not (-0.002).
- Two runs of the same large model disagree on 7.6% of validation rows, so run-to-run noise is of the same size as these gains.
- Everything lands near 0.844 to 0.845 on this fold; adding a second large model to the mDeBERTa blend gives 0.8452, no more. This fold may be close to its ceiling for this family of models.
- Decision: train the plain XLM-R-large with 5 epochs on all rows (`colab_sentiment_5ep_full.ipynb`) and blend it 0.6/0.4 with mDeBERTa.
