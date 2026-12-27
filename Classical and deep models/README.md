# Member 2 - models (UnBias)
Run: prepare_data.py -> train_tfidf.py -> train_bilstm.py -> error_analysis.py   (needs torch, gensim, scikit-learn, emoji, matplotlib, pandas, openpyxl)
Split (split_fixed.csv): train 4383 | val 947 | test_silver 930 (auto labels) | test_gold 299 (all human-labelled rows, never trained on).
Predictions: outputs/gold/preds_<model>.csv and outputs/silver/preds_<model>.csv  (id,text,source,language,true_label,pred_label,model,prob_0..2)
Models: outputs/tfidf_bundle.joblib, outputs/bilstm_attn.pt. Loss curves: outputs/bilstm_loss_curves.png.
prepare_data.py fixes a label bug: human labels were on ids 1-300 but those ids hold different texts; they are re-applied by text match.
preprocess.py = fixed version (negation + Devanagari kept, no NLTK downloads).
