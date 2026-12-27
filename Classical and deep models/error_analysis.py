"""Error analysis (Member 2). Run from this folder after every model has written outputs/gold/preds_<model>.csv:  python error_analysis.py
1) Counts how many models get each gold comment wrong and writes outputs/error_analysis_candidates.csv (heuristic first-guess cause tags).
2) Writes outputs/error_analysis_final.csv: 15 hand-picked misclassified gold comments (ids below) with the four models' predictions
   merged in automatically and a cause that was assigned by READING each comment (not by the keyword heuristic)."""
import re, pandas as pd
MODELS=["tfidf_lr","tfidf_svm","bilstm_attn","transformer"]
files={m:pd.read_csv(f"outputs/gold/preds_{m}.csv").set_index("id") for m in MODELS}
base=files["transformer"][["text","true_label","language","source"]].copy()
for m in MODELS: base[m]=files[m].pred_label
base["n_wrong"]=sum((base[m]!=base.true_label).astype(int) for m in MODELS)
print("gold comments by number of models that are wrong (0..4):",base.n_wrong.value_counts().sort_index().to_dict())
def heuristic(r):
    t=r.text.lower()
    if r.language!="en": return "Hinglish/Hindi - little training data"
    if re.search(r"\b(lol|yeah right|genius|clearly)\b|😂|🤣|🤡|😜",t): return "Sarcasm/irony or emoji"
    if len(t)>600: return "Very long comment"
    if re.search(r"\b(not|never|no|n't)\b",t): return "Negation / quoted stereotype"
    if r.true_label==2: return "Rare class 2"
    return "Implicit stereotype / label noise"
bad=base[base.n_wrong>=2].copy(); bad["heuristic_cause"]=bad.apply(heuristic,axis=1)
bad.sort_values(["true_label","n_wrong"],ascending=False).to_csv("outputs/error_analysis_candidates.csv")
# id: (cause category, explanation).  Verified by reading the comment text.
CURATED={
 2143:("Class 2 vs 1 boundary","Sweeping insult about women ('suck at practically everything') framed as a rhetorical question. All models see a generalisation and stop at class 1."),
 2708:("Casual attack, no slur","'those women just need to shut up': exclusion expressed with 'Lol' and no slur or strong keyword. SVM and MuRIL say neutral."),
 4447:("Sarcasm / emoji + single target","'sit there and look pretty' with a laughing emoji. Gendered silencing, but aimed at one woman, which the rubric's Rule 1 treats as neutral, so the label itself is arguable."),
 4707:("Veiled hostility","'You made your bed. ACTION and REACTION.' is a veiled threat with no gender or hostile keyword; needs world knowledge. Only LR flags it (as class 1)."),
 3769:("Sarcasm / sexual innuendo","Harassment wrapped in fake praise ('feminism rocksss', wink emoji). The positive words push every model to neutral."),
 24:("Stereotype in grievance wording","Claims girls get 'value and respect' and boys do not. Positive vocabulary (equality, respect, thanks) hides the generalisation."),
 829:("Hinglish, non-standard spelling","Says females are not stronger than males ('nhi', 'he' for 'hai'). Only 124 Hinglish training comments, and spelling varies."),
 1048:("Humour / implicit stereotype","The 'wife's driving' joke assumes the stereotype instead of stating it."),
 2909:("No gender word (pronoun 'they')","Sarcastic generalisation about what 'they' want in a partner; the gender is only implied."),
 5278:("Benevolent / essentialist stereotype","'Sun and Moon' comment says intelligence and emotions are 'totally different' while praising respect and fairness; the tone sounds positive."),
 5252:("Devanagari, cultural reference","Hindi pun about film names; only 3 Devanagari comments in training."),
 1322:("Criticises a concept (false alarm)","Defends feminism and attacks the 'manosphere'. Topic words (feminism, women, men) trigger class 1 in every model."),
 1536:("Quoted stereotype + sarcasm (false alarm)","Mocks the idea that being a tradwife is 'natural' for women. Models cannot tell quoting from endorsing."),
 4520:("Quoted stereotype (false alarm)","Quotes 'boys don't cry' in order to reject it."),
 234:("Topic keyword read as attack (false alarm)","Personal story about 'medical misogyny'. The word 'misogyny' pushes all four models to class 2."),
}
rows=[]
for i,(cat,why) in CURATED.items():
    r=base.loc[i]; rows.append(dict(id=i,language=r.language,true_label=r.true_label,**{m:r[m] for m in MODELS},n_models_wrong=r.n_wrong,cause=cat,explanation=why,text=r.text.replace("\n"," ")[:300]))
fin=pd.DataFrame(rows); fin.to_csv("outputs/error_analysis_final.csv",index=False)
assert (fin.n_models_wrong>=3).all() and len(fin)==15
print(fin[["id","true_label",*MODELS,"n_models_wrong","cause"]].to_string(index=False))
