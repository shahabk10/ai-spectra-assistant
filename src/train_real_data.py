import json, random, collections, math
import numpy as np
random.seed(42); np.random.seed(42)
def featurize(peaks,lo,hi,bins):
    f=np.zeros(bins)
    for pos,h in peaks:
        if pos<lo or pos>hi: continue
        b=min(bins-1,int((pos-lo)/(hi-lo)*bins)); v=min(h,1.5)
        f[b]=max(f[b],v)
        if b>0: f[b-1]=max(f[b-1],v*.45)
        if b<bins-1: f[b+1]=max(f[b+1],v*.45)
    return f
def augment(peaks,scale):
    out=[]
    for pos,h in peaks:
        if random.random()<0.12: continue
        out.append([pos+random.gauss(0,scale), max(0.05,min(1.2,h*random.uniform(0.75,1.15)))])
    return out or peaks
def train_eval(data,classes,rng,jitter,epochs=1400,lr=0.8,l2=0.001,aug=8):
    lo,hi,bins=rng
    by=collections.defaultdict(list)
    for x in data: by[x['label']].append(x)
    train=[];test=[]
    for k,v in by.items():
        random.shuffle(v); ntest=max(2,int(len(v)*0.25)); test+=v[:ntest]; train+=v[ntest:]
    X=[];y=[]
    for x in train:
        for a in range(aug):
            pk=x['peaks'] if a==0 else augment(x['peaks'],jitter)
            X.append(featurize(pk,lo,hi,bins)); y.append(x['label'])
    X=np.array(X); y=np.array(y); C=len(classes)
    W=np.zeros((bins,C)); b=np.zeros(C)
    Y=np.eye(C)[y]
    for ep in range(epochs):
        z=X@W+b; z-=z.max(1,keepdims=True); e=np.exp(z); p=e/e.sum(1,keepdims=True)
        g=(p-Y)/len(X)
        W-=lr*(X.T@g+l2*W); b-=lr*g.sum(0)
    def acc(ds):
        Xt=np.array([featurize(x['peaks'],lo,hi,bins) for x in ds]); yt=np.array([x['label'] for x in ds])
        pred=(Xt@W+b).argmax(1); return float((pred==yt).mean()), pred, yt
    ta,_,_=acc(train); va,pred,yt=acc(test)
    conf=collections.Counter()
    for t,p in zip(yt,pred):
        if t!=p: conf[f"{classes[t]} -> {classes[p]}"]+=1
    per={}
    for c in range(C):
        idx=[i for i in range(len(test)) if yt[i]==c]
        per[classes[c]]={"test_n":len(idx),"acc":round(float(np.mean([pred[i]==c for i in idx])),3) if idx else None}
    return W,b,{"train_n":len(train),"test_n":len(test),"train_acc":round(ta,4),"heldout_real_acc":round(va,4),"per_class":per,"top_confusions":dict(conf.most_common(6))}

ir=json.load(open("/tmp/spectra_real/ir_real.json"))
h=[x for x in json.load(open("/tmp/spectra_real/h_real.json")) if len(x["peaks"])<=14]
c=[x for x in json.load(open("/tmp/spectra_real/c_real.json")) if len(x["peaks"])<=16]
xrd_raw=json.load(open("/tmp/spectra_real/xrd_real.json"))
XRD_CLASSES=["Cubic","Tetragonal","Hexagonal","Orthorhombic","Monoclinic","Trigonal / triclinic"]
xmap={"Cubic":0,"Tetragonal":1,"Hexagonal":2,"Orthorhombic":3,"Monoclinic":4,"Triclinic/Trigonal":5}
# cap xrd per class 160
by=collections.defaultdict(list)
for x in xrd_raw: by[x['label']].append(x)
xrd=[]
for k,v in by.items(): random.shuffle(v); xrd+=[{"label":xmap[k],"peaks":x['peaks'],"name":x['name']} for x in v[:160]]

specs={
 "IR":(ir,["Primary amide (benzamide-like)","Ketone","Ester","Alcohol","Carboxylic acid","Amine","Nitrile","Aromatic hydrocarbon"],[400,4000,144],"cm-1",18),
 "1H":(h,["Primary amide (benzamide-like)","Ester","Alcohol (ethanol-like)","Ketone (acetone-like)","Carboxylic acid","Amine","Aromatic hydrocarbon"],[0,12,96],"ppm",0.06),
 "13C":(c,["Primary amide (benzamide-like)","Ester","Ketone","Alcohol (ethanol-like)","Carboxylic acid","Aromatic hydrocarbon"],[0,220,88],"ppm",1.2),
 "XRD":(xrd,XRD_CLASSES,[5,80,150],"deg 2theta",0.15),
}
model={}; report={}
for mod,(data,classes,rng,unit,jit) in specs.items():
    W,b,rep=train_eval(data,classes,rng,jit)
    model[mod]={"classes":classes,"W":[[round(float(v),4) for v in row] for row in W],"b":[round(float(v),4) for v in b],"range":rng,"unit":unit}
    report[mod]={**rep,"total_real_spectra":len(data),"classes":classes}
    print(mod,rep)
json.dump(model,open("/tmp/spectra_real/model_real.json","w"))
json.dump(report,open("/tmp/spectra_real/report_real.json","w"),indent=2)
