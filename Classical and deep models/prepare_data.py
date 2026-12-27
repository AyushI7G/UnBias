"""Builds split_fixed.csv from Member 1's split.csv. Fixes a bug: human labels (human_labels_gauri) were written onto
dataset ids 1-300 by row number, but those ids hold DIFFERENT texts. Here human labels are applied by matching text."""
import pandas as pd
D="/tmp/claude-0/-home-claude/174d2772-9dde-51cf-b8b9-1f4fcc538132/scratchpad/unbias2/UnBias_v2/UnBias_v2_share/"
s=pd.read_csv(D+"split.csv"); h=pd.read_excel(D+"human_labels_gauri.csv.xlsx")
s["label_member1"]=s.label
s["label"]=s.label_auto
hm=h.drop_duplicates("text").set_index("text").human_label
m=s.text.isin(hm.index); s.loc[m,"label"]=s.loc[m,"text"].map(hm).astype(int)
s["human_labelled"]=m
print("human labels applied by text:",m.sum(),"| rows where Member1 label != fixed label:",(s.label_member1!=s.label).sum())
print(pd.crosstab(s.split,s.label)); print(s.groupby("split").human_labelled.sum().to_dict())
s["split_original"]=s.split
s["split"]=s.split.replace({"test":"test_silver"})
s.loc[s.human_labelled,"split"]="test_gold"      # every human-labelled row is held out as the GOLD test set (never trained on)
print("FINAL:",s.split.value_counts().to_dict()); print(pd.crosstab(s.split,s.label))
s.to_csv("split_fixed.csv",index=False)
