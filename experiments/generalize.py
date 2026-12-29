"""Generalization: full pipeline on KMNIST at 154B and 198B."""
import json, time
from pathlib import Path
import numpy as np
from crumbforge import datasets, emit, features, search
HERE=Path('experiments')
xtr,ytr,xte,yte=datasets.load('kmnist')
print('kmnist',xtr.shape,xte.shape,flush=True)
results=[]
for K in (100,):
    F=features.extract('grad2',xtr,K); Fte=features.extract('grad2',xte,K)
    F_fit,y_fit,F_val,y_val=F[:20000],ytr[:20000],F[20000:30000],ytr[20000:30000]
    W,b,mu,sd=search.train_softmax(F_fit,y_fit)
    ceiling=round(search.softmax_acc((W,b,mu,sd),F_val,y_val),2)
    pool=[]
    for seed in range(6):
        t0=time.time(); rng=np.random.default_rng(seed)
        mode='magnitude' if seed%2==0 else 'direction'
        sk=search.snap('pow',W,sd,mode=mode)
        sub=rng.choice(len(F_fit),size=3000,replace=False)
        k=search.evolve('pow',F_fit[sub],y_fit[sub],pop_size=128,generations=120,
                        seed_key=sk,mutation=0.02,seed=seed)
        k=search.hill_climb('pow',k,F_fit[:10000],y_fit[:10000])
        val=round(search.key_acc('pow',k,F_val,y_val),2)
        pool.append((val,k)); print(f'K={K} restart{seed}-{mode}: val {val} ({time.time()-t0:.0f}s)',flush=True)
    parents=[k for _,k in sorted(pool,key=lambda t:-t[0])[:4]]
    for run in range(3):
        rng=np.random.default_rng(100+run); children=[]
        for i in range(len(parents)):
            for j in range(i+1,len(parents)):
                for rep in range(2):
                    c=np.where(rng.random(K)<0.5,parents[i],parents[j])
                    m=rng.random(K)<0.02; c[m]=rng.choice(search.CHARS,size=int(m.sum()))
                    children.append(c)
        sub=rng.choice(len(F_fit),size=3000,replace=False)
        k=search.evolve('pow',F_fit[sub],y_fit[sub],pop_size=160,generations=150,
                        mutation=0.02,seed=run,seed_pop=children+parents)
        k=search.hill_climb('pow',k,F_fit[:10000],y_fit[:10000])
        val=round(search.key_acc('pow',k,F_val,y_val),2)
        pool.append((val,k)); print(f'K={K} cross{run}: val {val}',flush=True)
    val,k=max(pool,key=lambda t:t[0])
    prog=emit.program('pow','grad2',bytes(k.tolist()))
    test=round(search.key_acc('pow',k,Fte,yte),2)
    r={'dataset':'kmnist','features':K,'bytes':emit.byte_count(prog),'ceiling_val':ceiling,
       'val_acc':val,'test_acc':test,'program':prog}
    for px in (1,3):
        Xs=np.zeros_like(xte); Xs[:,px:,:]=xte[:,:-px,:]
        r[f'test_shift{px}px']=round(search.key_acc('pow',k,features.extract('grad2',Xs,K),yte),2)
    results.append(r); print('RESULT',json.dumps({kk:vv for kk,vv in r.items() if kk!='program'}),flush=True)
    (HERE/'generalize_kmnist_198.json').write_text(json.dumps(results,indent=2))
