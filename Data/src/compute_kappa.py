"""Cohen's kappa between two annotators on the same comments.
python compute_kappa.py ../data/human_labels_gauri.csv ../data/second_annotator_sheet_BLANK.csv   (after the 2nd person fills annotator_label)
Reads label from 'human_label' or 'annotator_label'. Joins on id. Prints kappa, agreement, confusion matrix; writes disagreements."""
import sys, pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix
a,b=pd.read_csv(sys.argv[1]),pd.read_csv(sys.argv[2])
la=[c for c in a if c in("human_label","annotator_label")][0]; lb=[c for c in b if c in("human_label","annotator_label")][0]
m=a[["id","text",la]].merge(b[["id",lb]],on="id",suffixes=("_a","_b")).dropna()
ca,cb=[c for c in m if c.startswith(la) or c.startswith(lb)][:2] if la!=lb else (la+"_a",lb+"_b")
m[ca]=m[ca].astype(int); m[cb]=m[cb].astype(int)
print("n =",len(m),"| agreement = %.3f"%(m[ca]==m[cb]).mean(),"| Cohen's kappa = %.3f"%cohen_kappa_score(m[ca],m[cb]),"(target > 0.70)")
print(pd.DataFrame(confusion_matrix(m[ca],m[cb],labels=[0,1,2]),index=["A_0","A_1","A_2"],columns=["B_0","B_1","B_2"]))
m[m[ca]!=m[cb]].to_csv("kappa_disagreements.csv",index=False); print("disagreements saved to kappa_disagreements.csv")
