"""Picks misclassified test examples across all available models (add preds_transformer.csv later) with a first-guess cause tag."""
import glob, re, pandas as pd
files={f.split("preds_")[1][:-4]:pd.read_csv(f) for f in glob.glob("outputs/gold/preds_*.csv")}
base=next(iter(files.values()))[["id","text","true_label"]].copy()
for m,d in files.items(): base[m]=d.set_index("id").loc[base.id,"pred_label"].values
ms=list(files); base["n_wrong"]=sum((base[m]!=base.true_label).astype(int) for m in ms)
def cause(r):
    t=r.text.lower()
    if re.search(r"\b(hai|nahi|ladki|aurat|kya|hota|hoti|mard|ko|ka|ki)\b",t) or re.search(r"[ऀ-ॿ]",t): return "Hinglish/Hindi - little training data"
    if re.search(r"\b(lol|sure|yeah right|great|genius|clearly)\b|😂|🤡",t) or "oh " in t: return "Sarcasm/irony or emoji"
    if len(t)>600: return "Very long comment - stereotype diluted in neutral text"
    if re.search(r"\b(not|never|no|n't)\b",t): return "Negation / quoted stereotype"
    if r.true_label==2: return "Rare class 2 (few training examples)"
    if len(t)<60: return "Too short - little context"
    return "Implicit stereotype / label noise (auto-label)"
bad=base[base.n_wrong>=len(ms)-0].copy() if False else base[base.n_wrong>=2].copy()
bad["likely_cause"]=bad.apply(cause,axis=1)
bad=bad.sort_values(["true_label","n_wrong"],ascending=False)
sample=pd.concat([bad[bad.true_label==c].head(n) for c,n in [(2,5),(1,5),(0,5)]]).assign(text=lambda d:d.text.str[:300])
sample.to_csv("outputs/error_analysis_candidates.csv",index=False)
print(bad.likely_cause.value_counts().to_string()); print(sample[["true_label",*ms,"likely_cause"]].to_string())
