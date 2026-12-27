import joblib, time, numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score
from preprocess import full_clean
from common import *
tr,va,te,go=load()
for d in (tr,va,te,go): d["clean"]=d.text.map(full_clean)
wv=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,max_features=60000)
cv=TfidfVectorizer(analyzer="char_wb",ngram_range=(2,5),min_df=3,sublinear_tf=True,max_features=80000)
X=lambda d,fit=False:hstack([(wv.fit_transform if fit else wv.transform)(d.clean),(cv.fit_transform if fit else cv.transform)(d.clean)]).tocsr()
Xtr,Xva,Xte,Xgo=X(tr,True),X(va),X(te),X(go)
res=[];
def run(name,mk,grid):
    best=(-1,None,None)
    for C in grid:                       # tune C on validation Macro-F1
        m=mk(C).fit(Xtr,tr.label); f=f1_score(va.label,m.predict(Xva),average="macro")
        print(name,"C=",C,"val macro-F1=%.3f"%f)
        if f>best[0]:best=(f,C,m)
    return best
fl,Cl,lr=run("LR",lambda C:LogisticRegression(C=C,class_weight="balanced",max_iter=2000),[0.3,1,3,10,30])
fs,Cs,svm=run("SVM",lambda C:LinearSVC(C=C,class_weight="balanced"),[0.03,0.1,0.3,1,3])
svm_cal=CalibratedClassifierCV(LinearSVC(C=Cs,class_weight="balanced"),cv=5).fit(Xtr,tr.label)  # gives probabilities for dashboard
import os
for sub in ("gold","silver"): os.makedirs(f"outputs/{sub}",exist_ok=True)
for name,m in [("tfidf_lr",lr),("tfidf_svm",svm_cal)]:
    for sub,D,XX in [("gold",go,Xgo),("silver",te,Xte)]:
        t=time.time();P=m.predict_proba(XX);ms=(time.time()-t)/len(D)*1000
        save_preds(D,P,name,f"outputs/{sub}/preds_{name}.csv"); reports(D.label,P.argmax(1),f"{sub}_{name}")
        r=summarize(D.label,P.argmax(1),name);r["test_set"]=sub;r["n"]=len(D);r["ms_per_comment"]=ms;res.append(r)
joblib.dump({"word":wv,"char":cv,"lr":lr,"svm":svm_cal,"clean":"preprocess.full_clean"},"outputs/tfidf_bundle.joblib")
pd.DataFrame(res).to_csv("outputs/tfidf_results.csv",index=False);print(pd.DataFrame(res).round(3).to_string())
print("best C: LR",Cl,"SVM",Cs)
