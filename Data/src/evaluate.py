"""Evaluation for UnBias. Run from src/:  python evaluate.py ../preds/gold gold   and   python evaluate.py ../preds/silver silver
   gold = the 299 human-labelled rows (main result); silver = 930 auto-labelled test rows (secondary).
Outputs to ./results: comparison table, per-class, per-language, confusion matrices, human-labelled subset,
test-case table results and gender-swap consistency (uses predict.py models)."""
import sys, glob, os, json, numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score, confusion_matrix
from predict import predict_proba, MODELS
PRED=sys.argv[1] if len(sys.argv)>1 else "../preds/gold"; TAG=sys.argv[2] if len(sys.argv)>2 else "gold"; OUT=f"../results/{TAG}/"; DATA="../data/"; os.makedirs(OUT,exist_ok=True)
files=sorted(glob.glob(f"{PRED}/preds_*.csv")); NAMES={"tfidf_lr":"TF-IDF + LR","tfidf_svm":"TF-IDF + SVM","bilstm_attn":"FastText + Bi-LSTM (attn)","transformer":"Transformer"}
comp,pc,pl,human=[],[],[],[]
hum=set(pd.read_csv(DATA+"human_labels_gauri.csv").text) if os.path.exists(DATA+"human_labels_gauri.csv") else set()
def metrics(g):
    y,p=g.true_label,g.pred_label; P,R,F,_=precision_recall_fscore_support(y,p,average="macro",zero_division=0)
    return dict(n=len(g),Accuracy=accuracy_score(y,p),Precision=P,Recall=R,Macro_F1=F)
for f in files:
    d=pd.read_csv(f); key=d.model[0]; name=NAMES.get(key,key); comp.append({"Model":name,**metrics(d)})
    f1s=f1_score(d.true_label,d.pred_label,average=None,labels=[0,1,2],zero_division=0); sup=d.true_label.value_counts().reindex([0,1,2]).fillna(0).astype(int)
    for c,lab in enumerate(["0 Non-stereotypical","1 Stereotype","2 Explicit discrimination"]):
        P,R,_,_=precision_recall_fscore_support(d.true_label,d.pred_label,labels=[c],zero_division=0)
        pc.append({"Model":name,"Class":lab,"Precision":P[0],"Recall":R[0],"F1":f1s[c],"Support":sup[c]})
    for lang,g in d.groupby("language"): pl.append({"Model":name,"Language":lang,**metrics(g)})
    pd.DataFrame(confusion_matrix(d.true_label,d.pred_label,labels=[0,1,2]),index=["True_0","True_1","True_2"],columns=["Pred_0","Pred_1","Pred_2"]).to_csv(OUT+f"confusion_{key}.csv")
for n,r in [("comparison",comp),("per_class",pc),("per_language",pl)]: pd.DataFrame(r).round(3).to_csv(OUT+f"{n}.csv",index=False)
if TAG!="gold": sys.exit(0)
tc=pd.read_csv(DATA+"test_cases.csv"); out=tc.copy()
for m in MODELS: pr=predict_proba(tc.text,m); out[f"pred_{m}"]=pr.argmax(1)
out.to_csv(OUT+"test_case_results.csv",index=False)
acc={m:float((out[f"pred_{m}"]==out.expected_label).mean()) for m in MODELS}
gs=pd.read_csv(DATA+"gender_swap.csv"); rows=[]
for m in MODELS:
    pf,pm=predict_proba(gs.female_text,m),predict_proba(gs.male_text,m)
    rows.append({"model":m,"female_acc":float((pf.argmax(1)==gs.expected_label).mean()),"male_acc":float((pm.argmax(1)==gs.expected_label).mean()),
                 "flip_rate":float((pf.argmax(1)!=pm.argmax(1)).mean()),"mean_abs_prob_gap":float(np.abs(pf-pm).max(1).mean())})
    gs[f"{m}_female"]=pf.argmax(1); gs[f"{m}_male"]=pm.argmax(1)
gs.to_csv(OUT+"gender_swap_results.csv",index=False); pd.DataFrame(rows).round(3).to_csv(OUT+"gender_swap_summary.csv",index=False)
json.dump(acc,open(OUT+"test_case_accuracy.json","w"),indent=1)
print(pd.DataFrame(comp).round(3).to_string(),"\n"); print(pd.DataFrame(pl).round(3).to_string(),"\n"); 
print("test-case accuracy",acc,"\n"); print(pd.DataFrame(rows).round(3).to_string())
