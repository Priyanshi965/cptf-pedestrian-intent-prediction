"""Train corrected comparisons from newly extracted causal caches."""
import os
os.environ["OMP_NUM_THREADS"]="2"
os.environ["MKL_NUM_THREADS"]="2"
import argparse, sys, json, csv, pickle, time
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"adas_pipeline"))
import numpy as np
import torch
torch.set_num_threads(2)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn import metrics as m
from modules import intent_features as f
from modules.intent_predictor import IntentPredictor
from train_intent import build_net, calibrate_threshold, export_npz
OUT=Path(os.environ.get("CPTF_RESULTS_DIR", str(ROOT/"CPTF_VALIDATED_RESULTS"))).resolve()
def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8")
def writecsv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows: return
    with path.open("w",newline="",encoding="utf-8") as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def load(ds,backend):
    paths=sorted((OUT/"feature_cache"/ds).glob(f"*_causal_v3_{backend}_*.pkl"))
    if not paths: raise RuntimeError("No new causal caches")
    tracks=[]
    for p in paths:
        with p.open("rb") as h: tracks.extend(pickle.load(h))
    ids=[(t["video_id"],t["ped_id"]) for t in tracks]
    if len(ids)!=len(set(ids)): raise RuntimeError("Duplicate tracks or stale caches")
    return sorted(tracks,key=lambda t:(t["video_id"],t["ped_id"]))
def samples(tracks):
    X=[]; y=[]; meta=[]; used=[]
    for t in tracks:
        W,Y,E=f.make_windows(t["feats"],t["cross"],16,15,2,t["frame_ids"],3)
        if not W: continue
        j=len(used); used.append(t)
        for w,lab,e in zip(W,Y,E):
            future=t["cross"][e+1:e+16]
            hits=np.flatnonzero(future==1)
            X.append(w); y.append(lab)
            meta.append(dict(track_index=j,video_id=t["video_id"],track_id=t["ped_id"],
                             frame=int(t["frame_ids"][e]),lead_steps=int(hits[0]+1) if len(hits) else -1))
    return np.asarray(X,dtype=np.float32),np.asarray(y,dtype=np.float32),meta,used
def score(y,p,thr):
    z=p>=thr
    tn,fp,fn,tp=m.confusion_matrix(y,z,labels=[0,1]).ravel()
    both=len(np.unique(y))==2
    return dict(accuracy=float(m.accuracy_score(y,z)),balanced_accuracy=float(m.balanced_accuracy_score(y,z)) if both else None,
                precision=float(m.precision_score(y,z,zero_division=0)),recall=float(m.recall_score(y,z,zero_division=0)),
                f1=float(m.f1_score(y,z,zero_division=0)),roc_auc=float(m.roc_auc_score(y,p)) if both else None,
                average_precision=float(m.average_precision_score(y,p)) if both else None,
                TP=int(tp),TN=int(tn),FP=int(fp),FN=int(fn))
def fit(X,y,ix,iv,it,cols,hidden,epochs,name,deployment=False):
    torch.manual_seed(42); np.random.seed(42)
    a=X[ix][:,:,cols]; mu=a.reshape(-1,len(cols)).mean(0); sd=a.reshape(-1,len(cols)).std(0)+1e-6
    norm=lambda ids: torch.tensor(((X[ids][:,:,cols]-mu)/sd).astype(np.float32))
    xt,xv,xe=norm(ix),norm(iv),norm(it)
    yt=torch.tensor(y[ix]); yv=torch.tensor(y[iv])
    if len(np.unique(y[iv]))<2: raise ValueError("Single-class validation")
    net=build_net(len(cols),hidden)
    pos=max(int(yt.sum()),1); neg=max(len(yt)-pos,1)
    pw=torch.tensor([min(neg/pos,2. if deployment else 8.)])
    def loss(logits,targets):
        ce=torch.nn.functional.binary_cross_entropy_with_logits(logits,targets,pos_weight=pw,reduction="none")
        p=torch.sigmoid(logits); pt=p*targets+(1-p)*(1-targets)
        return ((1-pt)**2*ce).mean()
    weights=np.where(y[ix]==1,len(ix)/(2*pos),len(ix)/(2*neg))
    sampler=torch.utils.data.WeightedRandomSampler(torch.tensor(weights,dtype=torch.float32),len(ix),True)
    dataset=torch.utils.data.TensorDataset(xt,yt)
    loader=(torch.utils.data.DataLoader(dataset,batch_size=64,shuffle=True) if deployment else
            torch.utils.data.DataLoader(dataset,batch_size=64,sampler=sampler))
    opt=torch.optim.Adam(net.parameters(),lr=0.0003,weight_decay=0.0001)
    scheduler=(torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=5,factor=.5) if deployment else None)
    best=-1; wait=0; hist=[]
    for ep in range(1,epochs+1):
        net.train(); total=0
        for xb,yb in loader:
            opt.zero_grad(); l=loss(net(xb),yb); l.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); total+=l.item()*len(xb)
        net.eval()
        with torch.no_grad():
            vl=net(xv); vp=torch.sigmoid(vl).numpy(); vloss=loss(vl,yv).item()
        auc=m.roc_auc_score(y[iv],vp)
        if scheduler is not None: scheduler.step(vloss)
        hist.append(dict(epoch=ep,train_loss=total/len(xt),val_loss=vloss,val_auc=float(auc)))
        if auc>best+1e-4:
            best=auc; state=deepcopy(net.state_dict()); wait=0
        else:
            wait+=1
            if wait>=15: break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        vp=torch.sigmoid(net(xv)).numpy(); prob=torch.sigmoid(net(xe)).numpy()
    thr=calibrate_threshold(y[iv],vp)
    if thr is None: raise ValueError("Cannot calibrate")
    log=OUT/"training_logs"/(name+".csv"); writecsv(log,hist)
    model=OUT/"models"/(name+".npz"); model.parent.mkdir(parents=True,exist_ok=True)
    args=SimpleNamespace(use_kin=bool(np.any(cols<8)),use_pose=bool(np.any(cols>=8)))
    export_npz(net,str(model),mu,sd,cols,args,thr)
    predictor=IntentPredictor(str(model))
    sample=X[it[0]]
    # Measure exported NumPy LSTM on one normalized window, excluding feature extraction.
    win=((sample[:,cols]-mu)/sd).astype(np.float32)
    predictor.model.forward(win)
    t=time.perf_counter()
    for _ in range(30): predictor.model.forward(win)
    latency=(time.perf_counter()-t)*1000/30
    return prob,float(thr),dict(model_bytes=model.stat().st_size,inference_ms=latency,epochs=len(hist))
def run(ds,backend,mode):
    labels = ["trajectory"] if backend == "none" else ["pose", "fusion"]
    if mode == "single": labels = ["fusion"]
    for label in labels:
        name = f"{ds}_{backend}_{mode}_{label}"
        completed = any((OUT / folder / (name + ext)).exists()
                        for folder, ext in [("summaries", ".json"), ("raw_predictions", ".csv"), ("per_fold", ".csv")])
        partial = any((OUT / folder).exists() and any((OUT / folder).glob(name + "_fold*"))
                      for folder in ("models", "training_logs"))
        if completed or partial:
            raise FileExistsError(f"Existing results for {name}. Set CPTF_RESULTS_DIR to a new directory.")
    tracks=load(ds,backend)
    X,y,meta,used=samples(tracks)
    if not len(y): raise ValueError("No windows")
    group=np.array([r["track_index"] for r in meta])
    ids=np.arange(len(used))
    strata=np.array([int(np.any(y[group==i]==1)) for i in ids])
    if mode=="cv":
        folds=StratifiedKFold(5,shuffle=True,random_state=42).split(ids,strata)
        splits=[]
        for tr,te in folds:
            tr,va=train_test_split(tr,test_size=.15,random_state=42,stratify=strata[tr])
            splits.append((tr,va,te))
        configs=([("trajectory",True,False)] if backend=="none" else [("pose",False,True),("fusion",True,True)])
        hidden,epochs=96,150
    else:
        tr,te=train_test_split(ids,test_size=.15,random_state=42,stratify=strata)
        tr,va=train_test_split(tr,test_size=.15/.85,random_state=42,stratify=strata[tr])
        splits=[(tr,va,te)]; configs=[("fusion",True,True)]; hidden,epochs=64,120
    for fi,(tr,va,te) in enumerate(splits,1):
        assert not(set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
    for label,kin,pose in configs:
        name=f"{ds}_{backend}_{mode}_{label}"
        cols=f.active_columns(kin,pose)
        rows=[]; foldrows=[]
        for fi,(tr,va,te) in enumerate(splits,1):
            ix,iv,it=[np.flatnonzero(np.isin(group,g)) for g in (tr,va,te)]
            prob,thr,eff=fit(X,y,ix,iv,it,cols,hidden,epochs,f"{name}_fold{fi}",deployment=(mode=="single"))
            foldrows.append(dict(experiment=name,fold=fi,threshold=thr,**score(y[it],prob,thr),**eff))
            for j,p in zip(it,prob):
                rows.append(dict(**meta[j],fold=fi,label=int(y[j]),probability=float(p),threshold=thr))
        writecsv(OUT/"raw_predictions"/(name+".csv"),rows)
        writecsv(OUT/"per_fold"/(name+".csv"),foldrows)
        dump(OUT/"summaries"/(name+".json"),dict(experiment=name,videos=len(set(t["video_id"] for t in used)),
             tracks=len(used),windows=len(y),positive_windows=int(y.sum()),negative_windows=int(len(y)-y.sum()),
             folds=foldrows,mean_std={k:dict(mean=float(np.mean([r[k] for r in foldrows])),
             std=float(np.std([r[k] for r in foldrows],ddof=1)) if len(foldrows)>1 else None)
             for k in ["accuracy","balanced_accuracy","precision","recall","f1","roc_auc","average_precision"]
             if all(r[k] is not None for r in foldrows)}))
        print(name,foldrows,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--dataset",choices=["jaad","pie"],required=True)
    p.add_argument("--backend",choices=["yolo","rtmpose","none"],required=True)
    p.add_argument("--mode",choices=["cv","single"],required=True)
    a=p.parse_args(); run(a.dataset,a.backend,a.mode)
