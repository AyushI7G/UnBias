import json, time, random, numpy as np, pandas as pd, torch, torch.nn as nn
from collections import Counter
from gensim.models import FastText
from sklearn.metrics import f1_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from preprocess import full_clean
from common import *
SEED=42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.set_num_threads(2)
MAXLEN,DIM,HID,EPOCHS,BS=100,100,128,25,64
tr,va,te,go=load()
tok=lambda d:[full_clean(t).split() for t in d.text]
Ttr,Tva,Tte,Tgo=tok(tr),tok(va),tok(te),tok(go)
ft=FastText(Ttr,vector_size=DIM,window=5,min_count=1,epochs=30,min_n=2,max_n=5,seed=SEED,workers=2)  # subword vectors -> handle Hinglish spelling variants
cnt=Counter(w for s in Ttr for w in s); itos=["<pad>","<unk>"]+[w for w,c in cnt.items() if c>=2]; stoi={w:i for i,w in enumerate(itos)}
E_=np.zeros((len(itos),DIM),dtype="float32")
for w,i in stoi.items():
    if i>1:E_[i]=ft.wv[w]
def enc(T):
    X=np.zeros((len(T),MAXLEN),dtype="int64")
    for i,s in enumerate(T):
        ids=[stoi.get(w,1) for w in s][:MAXLEN]; X[i,:len(ids)]=ids
    return torch.tensor(X)
Xtr,Xva,Xte,Xgo=enc(Ttr),enc(Tva),enc(Tte),enc(Tgo); ytr=torch.tensor(tr.label.values)
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.emb=nn.Embedding.from_pretrained(torch.tensor(E_),freeze=False,padding_idx=0)
        s.lstm=nn.LSTM(DIM,HID,batch_first=True,bidirectional=True); s.att=nn.Linear(2*HID,1)
        s.drop=nn.Dropout(0.4); s.out=nn.Linear(2*HID,3)
    def forward(s,x):
        m=(x!=0); h,_=s.lstm(s.drop(s.emb(x)))
        a=s.att(h).squeeze(-1).masked_fill(~m,-1e9).softmax(1)       # attention weights (usable for dashboard highlighting)
        return s.out(s.drop((h*a.unsqueeze(-1)).sum(1))),a
net=Net(); w=torch.tensor(len(tr)/(3*np.bincount(tr.label.values)),dtype=torch.float32).sqrt()  # softened class weights
lossf=nn.CrossEntropyLoss(weight=w); opt=torch.optim.Adam(net.parameters(),lr=2e-3,weight_decay=1e-5)
def predict(X):
    net.eval(); P=[]
    with torch.no_grad():
        for i in range(0,len(X),256):P.append(net(X[i:i+256])[0].softmax(1))
    return torch.cat(P).numpy()
def vloss(X,y):
    net.eval()
    with torch.no_grad(): return lossf(net(X)[0],torch.tensor(y)).item()
hist=[];best=(-1,None,0)
for ep in range(1,EPOCHS+1):
    net.train(); perm=torch.randperm(len(Xtr)); tl=0
    for i in range(0,len(perm),BS):
        b=perm[i:i+BS]; opt.zero_grad(); l=lossf(net(Xtr[b])[0],ytr[b]); l.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.0); opt.step(); tl+=l.item()*len(b)
    pv=predict(Xva); f=f1_score(va.label,pv.argmax(1),average="macro")
    hist.append({"epoch":ep,"train_loss":tl/len(perm),"val_loss":vloss(Xva,va.label.values),"val_macro_f1":f})
    print(hist[-1]);
    if f>best[0]:best=(f,{k:v.clone() for k,v in net.state_dict().items()},ep)
    elif ep-best[2]>=6:break
net.load_state_dict(best[1]); print("best epoch",best[2],"val F1 %.3f"%best[0])
import os; res=[]
for sub in ("gold","silver"): os.makedirs(f"outputs/{sub}",exist_ok=True)
for sub,D,XX in [("gold",go,Xgo),("silver",te,Xte)]:
    t=time.time();P=predict(XX);ms=(time.time()-t)/len(D)*1000
    save_preds(D,P,"bilstm_attn",f"outputs/{sub}/preds_bilstm_attn.csv"); reports(D.label,P.argmax(1),f"{sub}_bilstm_attn")
    r=summarize(D.label,P.argmax(1),"bilstm_attn");r.update(test_set=sub,n=len(D),ms_per_comment=ms,best_epoch=best[2]);res.append(r)
pd.DataFrame(res).to_csv("outputs/bilstm_results.csv",index=False);print(pd.DataFrame(res).round(3).to_string())
h=pd.DataFrame(hist);h.to_csv("outputs/bilstm_history.csv",index=False)
fig,ax=plt.subplots(figsize=(6,3.6));ax.plot(h.epoch,h.train_loss,label="Train loss");ax.plot(h.epoch,h.val_loss,label="Validation loss")
ax.axvline(best[2],ls="--",c="gray",lw=1);ax.set_xlabel("Epoch");ax.set_ylabel("Loss");ax.set_title("FastText + Bi-LSTM + attention: loss curves");ax.legend();fig.tight_layout();fig.savefig("outputs/bilstm_loss_curves.png",dpi=160)
torch.save({"state":net.state_dict(),"itos":itos,"maxlen":MAXLEN,"dim":DIM,"hid":HID},"outputs/bilstm_attn.pt")
