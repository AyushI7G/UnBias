# UnBias — Report draft: Steps 1, 2 and 4 (Member 1)
*Draft written from the project files. Step numbering is assumed: 1 = problem and scope, 2 = data and annotation, 4 = evaluation. Rename to match the report template.*

## Step 1 — Problem definition and scope
Online comments about gender range from neutral discussion to stereotypes to explicit attacks. Moderators need to tell these apart, and in India comments appear in English, Hindi (Devanagari) and Hinglish (Hindi in Latin script). UnBias classifies a comment into three levels:

| Label | Meaning | Example |
|---|---|---|
| 0 Non-stereotypical | Neutral or personal; no generalisation about a gender | "My sister is a doctor." |
| 1 Gender stereotype | Generalises about a gender, positive or negative | "Women are naturally nurturing." |
| 2 Explicit discrimination | Slur, attack, exclusion or call for violence against a gender | "Women shouldn't be allowed to vote." |

The three classes act as severity levels for moderation (allow / review / escalate). Benevolent and hostile stereotypes share label 1, so polarity is not a separate label in this version. We compare three model families (TF-IDF with Logistic Regression and SVM, FastText + Bi-LSTM with attention, and a transformer) and expose them in a moderation dashboard.

## Step 2 — Data and annotation
**2.1 Collection.** Comments were collected from YouTube (5,349) and Reddit (410), plus 800 templated neutral sentences added by augmentation. Total: 6,559 rows.

**2.2 Composition.** Language: English 6,365, Hinglish 189, Hindi 5. Labels: class 0 = 4,806, class 1 = 1,515, class 2 = 238. The data is imbalanced and mostly English.

**2.3 Rubric.** `annotation_rubric_v2.md` applies ordered rules: (1) a specific person means 0; (2) slur, attack or exclusion means 2; (3) a gender generalisation means 1; (4) unsure means 0.

**2.4 Annotation disclosure.**
- Of the 6,559 rows, 300 were labelled by one human annotator (Gauri): 227 class 0, 65 class 1, 8 class 2. The other 6,259 carry labels from an automatic classifier (BART zero-shot), kept in `label_auto`.
- An LLM also labelled the 300 rows for comparison.
- Agreement (Cohen's kappa) on the 300 rows: human vs auto-label 0.24, human vs LLM 0.01, auto vs LLM 0.29. These are all poor, so the automatic labels are noisy.
- A second human annotator has not yet labelled the 300 rows, so human-vs-human kappa has not been measured (target > 0.70). `data/second_annotator_sheet_BLANK.csv` and `src/compute_kappa.py` are ready for it.
- Issue found and fixed: the human labels had been written onto dataset rows 1–300 by position instead of by text, so 129 rows carried labels belonging to other comments. They are now matched by text (299 of 300 matched; one comment was not found in the final file).

**2.5 Split.** Fixed split (`data/split.csv`): train 4,591, validation 984, test 984. Test labels: 719 / 231 / 34. Test languages: 949 English, 35 Hinglish, 0 Hindi. Augmented rows are in train only. Nothing is shared between splits.

**2.6 Preprocessing.** `light_clean` (lower-case, remove URLs and mentions, convert emoji to text) for transformers. `full_clean` adds contraction expansion, a small stopword list that keeps negations, and keeps Devanagari, for TF-IDF and Bi-LSTM.

## Step 4 — Evaluation
**4.1 Method.** All models use the same test set. Metrics: accuracy and macro-averaged precision, recall and F1. Macro-F1 is the main metric because class 2 is rare. We also report per-class F1, per-language results, a human-labelled subset (54 test rows labelled by a person), an 18-sentence test-case table, and a 10-pair gender-swap test.

**4.2 Results (test set, n = 984).**

| Model | Accuracy | Macro-F1 | Hinglish macro-F1 (n = 35) |
|---|---|---|---|
| TF-IDF + LR | 0.706 | 0.496 | 0.467 |
| TF-IDF + SVM | 0.749 | 0.394 | 0.284 |
| FastText + Bi-LSTM (attention) | 0.713 | 0.436 | 0.700 |
| Transformer | *add when available* | | |

Class-2 (explicit discrimination) F1 is 0.14 for LR, 0.00 for SVM and 0.06 for Bi-LSTM. See `results/per_class.csv`.

**4.3 Test cases and gender swap.** On the 18 hand-written sentences the models get 44–50% right. Every non-neutral Hindi and Hinglish sentence is missed except by chance. In the gender-swap test, the Bi-LSTM gives the same label for both versions of every pair (flip rate 0.0), TF-IDF LR flips 20% and the SVM 10%.

**4.4 Interpretation and caveats.**
- The weak scores mostly reflect label noise (kappa 0.24 with humans) and little minority-class data, not only model choice.
- The Hinglish test set has 35 comments and the class-2 test set has 34, so these numbers are noisy.
- No Hindi comments are in the test set.
