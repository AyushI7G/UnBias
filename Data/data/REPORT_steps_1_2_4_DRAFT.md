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
- Of the 6,559 rows, 300 were labelled by one human annotator (Gauri): 227 class 0, 65 class 1, 8 class 2 (299 are in the final file). The other 6,260 carry labels from an automatic classifier (BART zero-shot), kept in `label_auto`.
- Only one human labelled the data, so inter-annotator agreement between humans was not measured. As a reference, Cohen's kappa on the 300 rows is 0.24 for human vs auto-label, 0.01 for human vs an LLM and 0.29 for auto-label vs LLM. The low human-vs-auto value shows the automatic labels are noisy, which is why the human labels are used as the gold test set.
- Issue found and fixed: the human labels had been written onto dataset rows 1–300 by position instead of by text, so 129 rows carried labels belonging to other comments. They are now matched by text.

**2.5 Split.** Because the human labels are the only trustworthy ones, every human-labelled row is held out as the **gold test set** and never used for training (`data/split_gold.csv`):

| Set | Rows | Labels (0 / 1 / 2) | Label source |
|---|---|---|---|
| Train | 4,383 | 3,210 / 1,012 / 161 | auto |
| Validation | 947 | 690 / 221 / 36 | auto |
| Test-silver | 930 | 680 / 217 / 33 | auto |
| **Test-gold** | **299** | **226 / 65 / 8** | **human** |

The earlier split (`data/split.csv`: 4,591 / 984 / 984) is kept unchanged for reference; its test rows without a human label became test-silver. Augmented rows are in train only, and no text appears in more than one set. Test-gold has 290 English, 7 Hinglish and 2 Hindi comments.

**2.6 Preprocessing.** `light_clean` (lower-case, remove URLs and mentions, convert emoji to text) for transformers. `full_clean` adds contraction expansion, a small stopword list that keeps negations, and keeps Devanagari, for TF-IDF and Bi-LSTM.

## Step 4 — Evaluation
**4.1 Method.** All models are scored on the same two test sets. **Test-gold** (299 human-labelled comments) is the main result. **Test-silver** (930 auto-labelled comments) is secondary and only shows agreement with the automatic labels. Metrics: accuracy and macro precision, recall and F1. Macro-F1 is the main metric because class 2 is rare. We also report per-class and per-language results, an 18-sentence test-case table and a 10-pair gender-swap test.

**4.2 Results.**

| Model | Gold acc. | **Gold macro-F1** | Silver acc. | Silver macro-F1 |
|---|---|---|---|---|
| TF-IDF + LR | 0.656 | 0.399 | 0.697 | 0.489 |
| TF-IDF + SVM | 0.739 | 0.367 | 0.746 | 0.401 |
| FastText + Bi-LSTM (attention) | 0.699 | 0.396 | 0.712 | 0.448 |
| Transformer | *add when available* | | | |

Per-class F1 on gold (class 0 / 1 / 2): LR 0.78 / 0.42 / 0.00, SVM 0.85 / 0.25 / 0.00, Bi-LSTM 0.82 / 0.37 / 0.00. No model identifies any of the 8 explicit-discrimination comments. Full tables: `results/gold/` and `results/silver/`.

**4.3 Test cases and gender swap.** On the 18 hand-written sentences the models get 44–50% right, and they miss every non-neutral Hindi and Hinglish sentence. In the gender-swap test the Bi-LSTM gives the same label for both versions of every pair (flip rate 0.0), TF-IDF LR flips 20% of pairs and the SVM 10%.

**4.4 Interpretation and caveats.**
- Scores are lower on gold than silver, so part of the silver score reflects matching the auto-labeller, not the human judgement.
- Test-gold is small: 8 class-2 comments, 7 Hinglish and 2 Hindi. Per-class and per-language scores for these groups are indicative only.
- The models were trained on mostly auto-labelled data (no human-labelled row is used for training), which limits what they can learn about the human labelling standard.
