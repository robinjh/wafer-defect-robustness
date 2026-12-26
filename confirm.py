import argparse, json, time, hashlib, platform
from pathlib import Path
import numpy as np
import torch
from torch import nn

CLASSES = ["center", "edge-ring", "scratch", "two-cluster"]
SIZE=48
Y,X=np.mgrid[-1:1:complex(SIZE),-1:1:complex(SIZE)]
R=np.sqrt(X*X+Y*Y)
MASK=(R<=.94).astype(np.float32)
OFF=np.array([-.30,-.10,.10,.30],dtype=np.float32)

def shapes(n, seed):
    rng=np.random.default_rng(seed)
    labels=np.tile(np.arange(4), n//4)
    rng.shuffle(labels)
    data=[]
    for c in labels:
        angle=rng.uniform(0,2*np.pi)
        u=X*np.cos(angle)+Y*np.sin(angle)
        v=-X*np.sin(angle)+Y*np.cos(angle)
        if c==0:
            d=np.exp(-((X-rng.uniform(-.12,.12))**2+(Y-rng.uniform(-.12,.12))**2)/(2*rng.uniform(.10,.17)**2))
        elif c==1:
            d=np.exp(-((R-rng.uniform(.72,.83))**2)/(2*rng.uniform(.045,.09)**2))
        elif c==2:
            d=np.exp(-((v-rng.uniform(-.2,.2))**2)/(2*rng.uniform(.025,.06)**2))*np.exp(-u**2/(2*.55**2))
        else:
            d=np.exp(-((u-.43)**2+v**2)/(2*.11**2))+np.exp(-((u+.43)**2+v**2)/(2*.11**2))
        data.append(((rng.normal(0,.075,(SIZE,SIZE)) + rng.uniform(.28,.48)*d)*MASK).astype(np.float32))
    return np.stack(data),labels.astype(np.int64)

def view(a, labels, typ, seed):
    rng=np.random.default_rng(seed)
    if typ=='id': bins=labels
    elif typ=='shift': bins=(labels+2)%4
    else:
        bins=np.empty_like(labels)
        for c in range(4):
            idx=np.flatnonzero(labels==c)
            b=np.tile(np.arange(4),len(idx)//4)
            assert len(b)==len(idx)
            rng.shuffle(b)
            bins[idx]=b
    jitter=rng.uniform(-.025,.025,len(labels)).astype(np.float32)
    return (a+((OFF[bins]+jitter)[:,None,None])*MASK)[:,None,:,:].astype(np.float32)

def net():
    return nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                         nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                         nn.Conv2d(32,48,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((4,4)),
                         nn.Flatten(),nn.Linear(48*16,4))

def metrics(y,p):
    m=np.zeros((4,4),dtype=int);np.add.at(m,(y,p),1)
    assert m.sum()==len(y)
    f1=[]
    for i in range(4):
        denom=m[i,:].sum()+m[:,i].sum()
        f1.append(float(2*m[i,i]/denom) if denom else 0.0)
    return dict(accuracy=float((p==y).mean()),macro_f1=float(np.mean(f1)),confusion=m.tolist())

def infer(model, a, device):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(torch.from_numpy(a[i:i+128]).to(device)).argmax(1).cpu().numpy() for i in range(0,len(a),128)])

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='results.json');p.add_argument('--epochs',type=int,default=8);p.add_argument('--device',default='cuda');p.add_argument('--seeds',nargs='+',type=int,default=[11,22,33]);p.add_argument('--arms',nargs='+',choices=['correlated','randomized','centered'],default=['correlated','randomized']);args=p.parse_args()
    dev=torch.device(args.device); torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.manual_seed(0)
    t0=time.perf_counter()
    out=dict(protocol=dict(classes=CLASSES,shape=[48,48],train_n=1600,test_n=800,epochs=args.epochs,seeds=args.seeds,arms=args.arms,batch=128,optimizer='Adam lr=0.001',test='same held-out patterns, ID / shifted / balanced random offset; no test selection',device=str(dev),torch=torch.__version__,numpy=np.__version__,python=platform.python_version(),gpu=torch.cuda.get_device_name(0) if dev.type=='cuda' else None),runs=[])
    for seed in args.seeds:
        tr,y=shapes(1600,seed*100+1);te,z=shapes(800,seed*100+2)
        assert set(map(lambda x:hashlib.sha256(x.tobytes()).digest(),tr)).isdisjoint(set(map(lambda x:hashlib.sha256(x.tobytes()).digest(),te)))
        tests={k:view(te,z,k,seed*100+3) for k in ('id','shift','random')}
        # Background measurement excludes most shapes, not used in CNN.
        annulus=(R>=.87)&(R<=.94)
        bg={k:metrics(z,abs(v[:,0,annulus].mean(1)[:,None]-OFF).argmin(1)) for k,v in tests.items()}
        order_rng=np.random.default_rng(seed*100+4)
        orders=[order_rng.permutation(len(y)) for _ in range(args.epochs)]
        for arm in args.arms:
            a=view(tr,y,'random' if arm=='randomized' else 'id',seed*100+5)
            arm_tests=tests
            if arm=='centered':
                def center(q):
                    mu=q[:,0,MASK.astype(bool)].mean(1)
                    return q-mu[:,None,None,None]*MASK[None,None,:,:]
                a=center(a);arm_tests={k:center(v) for k,v in tests.items()}
            torch.manual_seed(seed)
            if dev.type=='cuda': torch.cuda.manual_seed_all(seed); torch.cuda.reset_peak_memory_stats()
            model=net().to(dev); opt=torch.optim.Adam(model.parameters(),lr=.001); lossfn=nn.CrossEntropyLoss()
            tx=torch.from_numpy(a).to(dev); ty=torch.from_numpy(y).to(dev)
            if dev.type=='cuda': torch.cuda.synchronize()
            start=time.perf_counter(); losses=[]
            for order in orders:
                model.train(); total=0.
                for ix in np.array_split(order, int(np.ceil(len(y)/128))):
                    ids=torch.from_numpy(ix).to(dev)
                    opt.zero_grad(set_to_none=True); loss=lossfn(model(tx[ids]),ty[ids]);loss.backward();opt.step()
                    total+=float(loss.detach())*len(ix)
                losses.append(total/len(y))
            if dev.type=='cuda': torch.cuda.synchronize()
            train_sec=time.perf_counter()-start
            pred={k:infer(model,v,dev) for k,v in arm_tests.items()}
            row=dict(seed=seed,arm=arm,train_seconds=train_sec,loss=losses,metrics={k:metrics(z,v) for k,v in pred.items()},background_only=bg,shift_prediction_agreement=float((pred['id']==pred['shift']).mean()),peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20,2) if dev.type=='cuda' else None)
            out['runs'].append(row)
            print(seed,arm,{k:round(v['accuracy'],4) for k,v in row['metrics'].items()},'seconds',round(train_sec,2),flush=True)
            out['elapsed_sec']=time.perf_counter()-t0
            target=Path(args.out); temp=target.with_suffix('.tmp');temp.write_text(json.dumps(out,indent=2),encoding='utf-8');temp.replace(target)
            del model,opt,tx,ty
    print('COMPLETE',flush=True)
if __name__=='__main__': main()
