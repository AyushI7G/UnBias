# UnBias - Member 1 final folder
data/      final_dataset.csv (6,559 rows; label = human label on Gauri's 300 rows matched by text, else auto), split.csv (original split, unchanged), split_gold.csv (FINAL split used for results: train / val / test_silver / test_gold),
           human_labels_gauri.csv, rubric, kappa_summary.json, test_cases.csv (18), gender_swap.csv (10 pairs)
src/       preprocess.py (light_clean, full_clean), evaluate.py, predict.py
results/   comparison / per-class / per-language / human-subset tables, confusion matrices, test-case and gender-swap results, architecture_diagram.png
preds/     put every model's preds_*.csv here (Member 2: preds_tfidf_lr, preds_tfidf_svm, preds_bilstm_attn; Member 3: preds_transformer)
models/    put tfidf_bundle.joblib and bilstm_attn.pt (from Member 2's outputs/) here - needed by predict.py / evaluate.py
archive/   original preprocess.py and the earlier review sheets (not used)
GOLD = the 299 human-labelled rows (main result, never trained on). SILVER = 930 auto-labelled test rows (secondary).
preds/gold and preds/silver: every model must save predictions for BOTH sets (ids in data/split_gold.csv, split = test_gold / test_silver).
Run:  cd src && python evaluate.py ../preds/gold gold && python evaluate.py ../preds/silver silver
REPORT_steps_1_2_4_DRAFT.md = draft text for report Steps 1, 2, 4.
Only one human annotator (Gauri), no second annotator - the report states this. Still for people: check expected labels in test_cases.csv / gender_swap.csv.
