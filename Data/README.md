# UnBias - Member 1 final folder
data/      final_dataset.csv (6,559 rows; label = human label on Gauri's 300 rows matched by text, else auto), split.csv (same + split),
           human_labels_gauri.csv, second_annotator_sheet_BLANK.csv, rubric, kappa_summary.json, test_cases.csv (18), gender_swap.csv (10 pairs)
src/       preprocess.py (light_clean, full_clean), evaluate.py, predict.py, compute_kappa.py
results/   comparison / per-class / per-language / human-subset tables, confusion matrices, test-case and gender-swap results, architecture_diagram.png
preds/     put every model's preds_*.csv here (Member 2: preds_tfidf_lr, preds_tfidf_svm, preds_bilstm_attn; Member 3: preds_transformer)
models/    put tfidf_bundle.joblib and bilstm_attn.pt (from Member 2's outputs/) here - needed by predict.py / evaluate.py
archive/   original preprocess.py and the earlier review sheets (not used)
Run:  cd src && python evaluate.py ../preds
Second-annotator kappa:  cd src && python compute_kappa.py ../data/human_labels_gauri.csv ../data/second_annotator_sheet_BLANK.csv  (after it is filled in)
REPORT_steps_1_2_4_DRAFT.md = draft text for report Steps 1, 2, 4.
Still to do by people: second annotator labels on the 300 rows; check the expected labels in test_cases.csv / gender_swap.csv; rename report steps to match the template.
