"""Unified inference for the saved models: predict(text, model) -> (label, [p0,p1,p2]). Models: tfidf_lr, tfidf_svm, bilstm."""
import joblib, numpy as np, torch, torch.nn as nn, os
from scipy.sparse import hstack
from preprocess import full_clean
HERE=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","models")  # models/ holds tfidf_bundle.joblib + bilstm_attn.pt (from Member 2)
class Net(nn.Module):
    def __init__(s,V,dim,hid):
        super().__init__(); s.emb=nn.Embedding(V,dim,padding_idx=0); s.lstm=nn.LSTM(dim,hid,batch_first=True,bidirectional=True)
        s.att=nn.Linear(2*hid,1); s.drop=nn.Dropout(0.4); s.out=nn.Linear(2*hid,3)
    def forward(s,x):
        m=(x!=0); h,_=s.lstm(s.emb(x)); a=s.att(h).squeeze(-1).masked_fill(~m,-1e9).softmax(1)
        return s.out((h*a.unsqueeze(-1)).sum(1)),a
_cache={}
def _load(name):
    if name in _cache: return _cache[name]
    if name.startswith("tfidf"):
        _cache[name]=joblib.load(os.path.join(HERE,"tfidf_bundle.joblib"))
    else:
        ck=torch.load(os.path.join(HERE,"bilstm_attn.pt"),map_location="cpu")
        net=Net(len(ck["itos"]),ck["dim"],ck["hid"]); net.load_state_dict(ck["state"]); net.eval()
        _cache[name]=(net,{w:i for i,w in enumerate(ck["itos"])},ck["maxlen"])
    return _cache[name]
def predict_proba(texts,model):
    texts=[texts] if isinstance(texts,str) else list(texts); clean=[full_clean(t) for t in texts]; m=_load(model)
    if model.startswith("tfidf"):
        X=hstack([m["word"].transform(clean),m["char"].transform(clean)]).tocsr()
        return m["lr" if model=="tfidf_lr" else "svm"].predict_proba(X)
    net,stoi,L=m; X=torch.zeros(len(clean),L,dtype=torch.long)
    for i,s in enumerate(clean):
        ids=[stoi.get(w,1) for w in s.split()][:L]; X[i,:len(ids)]=torch.tensor(ids,dtype=torch.long)
    with torch.no_grad(): return net(X)[0].softmax(1).numpy()
def predict(text,model="tfidf_lr"):
    p=predict_proba(text,model)[0]; return int(p.argmax()),p.round(3).tolist()
MODELS=["tfidf_lr","tfidf_svm","bilstm"]
if __name__=="__main__":
    for m in MODELS: print(m,predict("Women can't drive properly.",m))
