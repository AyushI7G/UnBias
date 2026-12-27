import os, time, random, numpy as np, pandas as pd, torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from preprocess import light_clean
from common import *

MODEL_NAME=os.environ.get("MODEL","google/muril-base-cased")
SEED=42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
MAXLEN,BS,LR,WD,EPOCHS,PATIENCE,WARMUP=256,16,2e-5,0.01,6,2,0.1
dev="cuda" if torch.cuda.is_available() else "cpu"
print("model",MODEL_NAME,"| device",dev)
os.makedirs("outputs/gold",exist_ok=True); os.makedirs("outputs/silver",exist_ok=True)

tr,va,te,go=load()
tok=AutoTokenizer.from_pretrained(MODEL_NAME)
def clean(d): return [light_clean(t) for t in d.text]
def encode(texts): return tok(texts,truncation=True,max_length=MAXLEN)
Etr,Eva,Ete,Ego=encode(clean(tr)),encode(clean(va)),encode(clean(te)),encode(clean(go))
ytr=torch.tensor(tr.label.values)

def batchify(enc,idx,device):
    b=tok.pad({"input_ids":[enc["input_ids"][i] for i in idx],"attention_mask":[enc["attention_mask"][i] for i in idx]},return_tensors="pt")
    return {k:v.to(device) for k,v in b.items()}

model=AutoModelForSequenceClassification.from_pretrained(MODEL_NAME,num_labels=3).to(dev)
w=torch.tensor(len(tr)/(3*np.bincount(tr.label.values)),dtype=torch.float32).sqrt()   # same softened class weights as Member 2
lossf=nn.CrossEntropyLoss(weight=w.to(dev))
nd=["bias","LayerNorm.weight"]
params=[{"params":[p for n,p in model.named_parameters() if not any(x in n for x in nd)],"weight_decay":WD},
        {"params":[p for n,p in model.named_parameters() if any(x in n for x in nd)],"weight_decay":0.0}]
opt=torch.optim.AdamW(params,lr=LR)
steps=EPOCHS*((len(tr)+BS-1)//BS); sched=get_linear_schedule_with_warmup(opt,int(WARMUP*steps),steps)
scaler=torch.amp.GradScaler("cuda",enabled=(dev=="cuda"))

@torch.no_grad()
def predict(m,enc,device,bs=64):
    m.eval(); n=len(enc["input_ids"]); P=[]
    for i in range(0,n,bs):
        b=batchify(enc,range(i,min(i+bs,n)),device)
        with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=(device=="cuda")):
            lg=m(**b).logits
        P.append(lg.float().softmax(1).cpu())
    return torch.cat(P).numpy()
def val_loss(P,y): return nn.NLLLoss(weight=w)(torch.log(torch.tensor(P).clamp_min(1e-9)),torch.tensor(y)).item()

hist=[]; best=(-1,None,0)
for ep in range(1,EPOCHS+1):
    model.train(); perm=torch.randperm(len(tr)); tl=0; t0=time.time()
    for i in range(0,len(perm),BS):
        idx=perm[i:i+BS].tolist(); b=batchify(Etr,idx,dev); y=ytr[idx].to(dev)
        opt.zero_grad()
        with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=(dev=="cuda")):
            lg=model(**b).logits
        l=lossf(lg.float(),y)
        scaler.scale(l).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(),1.0)
        scaler.step(opt); scaler.update(); sched.step(); tl+=l.item()*len(idx)
    pv=predict(model,Eva,dev); f=f1_score(va.label,pv.argmax(1),average="macro")
    hist.append({"epoch":ep,"train_loss":tl/len(perm),"val_loss":val_loss(pv,va.label.values),"val_macro_f1":f,"epoch_seconds":time.time()-t0})
    print(hist[-1],flush=True)
    if f>best[0]: best=(f,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},ep)
    elif ep-best[2]>=PATIENCE: break
model.load_state_dict(best[1]); print("best epoch",best[2],"val macro-F1 %.3f"%best[0])

# ---- predictions for gold and silver ----
res=[]
for sub,D,EE in [("gold",go,Ego),("silver",te,Ete)]:
    P=predict(model,EE,dev)
    save_preds(D,P,"transformer",f"outputs/{sub}/preds_transformer.csv"); reports(D.label,P.argmax(1),f"{sub}_transformer")
    r=summarize(D.label,P.argmax(1),"transformer"); r.update(test_set=sub,n=len(D),best_epoch=best[2]); res.append(r)

# ---- inference time per comment (gold set, 299 comments) ----
def sync(d):
    if d=="cuda": torch.cuda.synchronize()
@torch.no_grad()
def time_forward(m,enc,device,bs):
    """Model forward only: batches are tokenised AND padded beforehand, so tokenisation is EXCLUDED (like Member 2's numbers)."""
    n=len(enc["input_ids"]); batches=[batchify(enc,range(i,min(i+bs,n)),device) for i in range(0,n,bs)]
    m.eval(); m(**batches[0]); sync(device)               # warm-up
    t=time.time()
    for b in batches:
        with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=(device=="cuda")): m(**b)
    sync(device); return (time.time()-t)/n*1000
@torch.no_grad()
def time_end2end(m,texts,device,bs):
    """Raw text -> clean -> tokenise -> forward (tokenisation INCLUDED)."""
    n=len(texts); m.eval(); t=time.time()
    for i in range(0,n,bs):
        enc=encode([light_clean(x) for x in texts[i:i+bs]]); b=batchify(enc,range(len(enc["input_ids"])),device)
        with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=(device=="cuda")): m(**b)
    sync(device); return (time.time()-t)/n*1000
gtexts=list(go.text)
rows=[]
if dev=="cuda":
    rows+= [("GPU batch32 forward only (no tokenisation)",time_forward(model,Ego,"cuda",32)),
            ("GPU batch32 end-to-end (with tokenisation)",time_end2end(model,gtexts,"cuda",32)),
            ("GPU single comment (batch 1) forward only",time_forward(model,{k:v[:100] for k,v in Ego.items()},"cuda",1))]
torch.set_num_threads(2); cpu=model.float().to("cpu")      # CPU is what Member 2 measured on (2 threads)
rows+= [("CPU batch32 forward only (no tokenisation)",time_forward(cpu,Ego,"cpu",32)),
        ("CPU batch32 end-to-end (with tokenisation)",time_end2end(cpu,gtexts,"cpu",32)),
        ("CPU single comment (batch 1) forward only, 50 comments",time_forward(cpu,{k:v[:50] for k,v in Ego.items()},"cpu",1))]
pd.DataFrame(rows,columns=["setting","ms_per_comment"]).round(3).to_csv("outputs/transformer_inference_time.csv",index=False)
print(pd.DataFrame(rows,columns=["setting","ms_per_comment"]).round(3).to_string(index=False))
for r in res: r["ms_per_comment_cpu_forward_only"]=rows[-3][1]
pd.DataFrame(res).to_csv("outputs/transformer_results.csv",index=False); print(pd.DataFrame(res).round(3).to_string())

# ---- history + loss curve ----
h=pd.DataFrame(hist); h.to_csv("outputs/transformer_history.csv",index=False)
fig,ax=plt.subplots(figsize=(6,3.6)); ax.plot(h.epoch,h.train_loss,label="Train loss"); ax.plot(h.epoch,h.val_loss,label="Validation loss")
ax.axvline(best[2],ls="--",c="gray",lw=1); ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title("Transformer (MuRIL) fine-tuning: loss curves"); ax.legend(); fig.tight_layout()
fig.savefig("outputs/transformer_loss_curves.png",dpi=160)

# ---- save the fine-tuned model for the dashboard (fp16 to keep it ~half size) ----
cpu.half().save_pretrained("transformer_model"); tok.save_pretrained("transformer_model")
open("outputs/transformer_settings.txt","w").write(
 f"model={MODEL_NAME}\nmax_len={MAXLEN}\nbatch={BS}\nlr={LR}\nweight_decay={WD}\nwarmup={WARMUP}\nmax_epochs={EPOCHS}\npatience={PATIENCE}\n"
 f"loss=weighted CE (sqrt inverse-frequency weights)\noptimizer=AdamW linear schedule fp16 autocast\nseed={SEED}\nbest_epoch={best[2]}\nbest_val_macro_f1={best[0]:.4f}\n")
print("done")
