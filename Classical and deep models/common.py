import pandas as pd, numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
def load():
    df=pd.read_csv("split_fixed.csv"); return df[df.split=="train"],df[df.split=="val"],df[df.split=="test_silver"],df[df.split=="test_gold"]
def save_preds(df,probs,model,path):
    out=pd.DataFrame({"id":df.id.values,"text":df.text.values,"source":df.source.values,"language":df.language.values,"true_label":df.label.values,
                      "pred_label":probs.argmax(1),"model":model})
    for k in range(3): out[f"prob_{k}"]=probs[:,k].round(4)
    out.to_csv(path,index=False)
def summarize(y,p,model):
    pr,rc,f,_=precision_recall_fscore_support(y,p,average="macro",zero_division=0)
    return {"Model":model,"Accuracy":accuracy_score(y,p),"Precision":pr,"Recall":rc,"Macro-F1":f}
def reports(y,p,model):
    pd.DataFrame(classification_report(y,p,output_dict=True,zero_division=0)).T.to_csv(f"outputs/per_class_{model}.csv")
    pd.DataFrame(confusion_matrix(y,p),index=["True_0","True_1","True_2"],columns=["Pred_0","Pred_1","Pred_2"]).to_csv(f"outputs/confusion_{model}.csv")
