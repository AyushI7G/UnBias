"""Consolidated 4-model evaluation on gold + silver: comparison, per-class, per-language, bootstrap CIs, paired tests.
Run from this folder:  python final_evaluation.py   (reads outputs/{gold,silver}/preds_*.csv, writes outputs/final_*.csv)"""
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
M={"tfidf_lr":"TF-IDF + LR","tfidf_svm":"TF-IDF + SVM","bilstm_attn":"FastText + Bi-LSTM (attn)","transformer":"MuRIL (transformer)"}
L=[0,1,2]; rng=np.random.default_rng(42)
def load(sub): return {m:pd.read_csv(f"outputs/{sub}/preds_{m}.csv").set_index("id").sort_index() for m in M}
mf1=lambda y,p: f1_score(y,p,average="macro",labels=L,zero_division=0)
rows=[];pc=[];pl=[]
for sub in ("gold","silver"):
    D=load(sub)
    for m,n in M.items():
        d=D[m]; y,p=d.true_label.values,d.pred_label.values
        P,R,F,_=precision_recall_fscore_support(y,p,average="macro",labels=L,zero_division=0)
        rows.append(dict(test_set=sub,model=n,n=len(d),accuracy=accuracy_score(y,p),macro_precision=P,macro_recall=R,macro_f1=F))
        f=f1_score(y,p,average=None,labels=L,zero_division=0); pr,rc,_,sp=precision_recall_fscore_support(y,p,labels=L,zero_division=0)
        for c in L: pc.append(dict(test_set=sub,model=n,cls=c,precision=pr[c],recall=rc[c],f1=f[c],support=sp[c]))
        for lang,g in d.groupby("language"):
            pl.append(dict(test_set=sub,model=n,language=lang,n=len(g),accuracy=accuracy_score(g.true_label,g.pred_label),macro_f1=mf1(g.true_label,g.pred_label)))
pd.DataFrame(rows).round(3).to_csv("outputs/final_comparison.csv",index=False)
pd.DataFrame(pc).round(3).to_csv("outputs/final_per_class.csv",index=False)
pd.DataFrame(pl).round(3).to_csv("outputs/final_per_language.csv",index=False)
# bootstrap CIs of macro-F1 and paired difference vs MuRIL (gold)
G=load("gold"); y=G["transformer"].true_label.values; n=len(y); B=2000
idx=rng.integers(0,n,(B,n)); out=[]
boot={m:np.array([mf1(y[i],G[m].pred_label.values[i]) for i in idx]) for m in M}
for m,nm in M.items():
    lo,hi=np.percentile(boot[m],[2.5,97.5]); r=dict(model=nm,macro_f1=mf1(y,G[m].pred_label.values),ci_low=lo,ci_high=hi)
    if m!="transformer":
        d=boot["transformer"]-boot[m]; r.update(muril_minus_this=np.mean(d),diff_ci_low=np.percentile(d,2.5),diff_ci_high=np.percentile(d,97.5),p_muril_not_better=float((d<=0).mean()))
    out.append(r)
pd.DataFrame(out).round(3).to_csv("outputs/final_bootstrap_gold.csv",index=False)
# gold without the 41 templated (augmentation) rows
src=G["transformer"].source; keep=(src!="augmentation").values; ex=[]
for m,nm in M.items():
    p=G[m].pred_label.values; ex.append(dict(model=nm,n=int(keep.sum()),accuracy=accuracy_score(y[keep],p[keep]),macro_f1=mf1(y[keep],p[keep])))
pd.DataFrame(ex).round(3).to_csv("outputs/final_gold_excl_augmentation.csv",index=False)
# error direction on gold
ed=[]
for m,nm in M.items():
    p=G[m].pred_label.values
    ed.append(dict(model=nm,missed_stereotype_as_neutral=int(((y==1)&(p==0)).sum()),neutral_flagged_stereotype=int(((y==0)&(p==1)).sum()),neutral_flagged_explicit=int(((y==0)&(p==2)).sum()),
                   class2_caught=int(((y==2)&(p==2)).sum()),class2_flagged_at_least_stereotype=int(((y==2)&(p>=1)).sum()),total_pred_flagged=int((p>=1).sum()),flagged_but_neutral=int(((p>=1)&(y==0)).sum())))
pd.DataFrame(ed).to_csv("outputs/final_error_direction_gold.csv",index=False)
for f in ["final_comparison","final_bootstrap_gold","final_gold_excl_augmentation","final_error_direction_gold"]: print(f); print(pd.read_csv(f"outputs/{f}.csv").to_string(),"\n")
print(pd.read_csv("outputs/final_per_language.csv").query("test_set=='gold'").to_string())
