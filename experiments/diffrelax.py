"""Differentiable relaxation: soft assignment over chars per key position.

Logits L (k, n_chars); P=softmax(L/tau); W = sum_c P_jc * code_c (10,k).
Loss = CE(-S/T), S=W@F.T. Anneal tau 1.0 -> 0.05 so P sharpens to a
hard key; then argmax + hill-climb. Inits: best key, snap, random.
"""
import json, re, time
from pathlib import Path
import numpy as np
from crumbforge import emit, search
from crumbforge.generators import CHARS, codebook
HERE=Path('experiments')
z=np.load(HERE/'cache_mnist_grad2_150.npz')
F_fit,y_fit=z['F_fit'][:,:57],z['y_fit']
F_val,y_val=z['F_val'][:,:57],z['y_val']
code=codebook('pow',10); code=code/np.abs(code).max()   # (94,10)
F=F_fit/F_fit.std(); Fv=F_val/F_fit.std()
pos={int(c):i for i,c in enumerate(CHARS)}
best=json.loads((HERE/'multiseed3_result.json').read_text())
key0=np.array([*re.search(r'b"(.*)"',best['program']).group(1).encode()])
Wc,b,mu,sd=search.train_softmax(F_fit,y_fit)
snapk=search.snap('pow',Wc,sd,mode='magnitude')

def train(L, epochs=60, seed=0, lr=0.5, T=0.02):
    rng=np.random.default_rng(seed); L=L.copy()
    m=np.zeros_like(L); v=np.zeros_like(L); t=0
    for ep in range(epochs):
        tau=max(0.05, 1.0*(0.05)**(ep/max(epochs-1,1)))
        idx=rng.permutation(len(F))
        for s in range(0,len(F),2000):
            t+=1; bidx=idx[s:s+2000]; X,yb=F[bidx],y_fit[bidx]
            P=np.exp(L/tau-(L/tau).max(1,keepdims=True)); P/=P.sum(1,keepdims=True)
            W=np.einsum('kc,ct->tk',P,code)          # (10,k)
            S=W@X.T                                   # (10,n)
            logits=-S/T; logits-=logits.max(0,keepdims=True)
            Pr=np.exp(logits); Pr/=Pr.sum(0,keepdims=True)
            Pr[y_b:=yb,np.arange(len(yb))]-=1
            dS=-Pr/(T*len(yb))                        # (10,n)
            dW=dS@X                                   # (10,k)
            dP=np.einsum('tk,ct->kc',dW,code)         # (k,94)
            dL=P*(dP-(P*dP).sum(1,keepdims=True))/tau
            m=0.9*m+0.1*dL; v=0.999*v+0.001*dL**2
            L-=lr*(m/(1-0.9**t))/(np.sqrt(v/(1-0.999**t))+1e-8)
    return L

def hard_key(L): return CHARS[np.argmax(L,axis=1)].copy()
results=[]
inits={}
for name,k0 in [('best',key0),('snap',snapk)]:
    L=np.zeros((57,len(CHARS))); L[np.arange(57),[pos[int(c)] for c in k0]]=2.0
    inits[name]=L
inits['random']=np.random.default_rng(1).normal(0,0.5,(57,len(CHARS)))
for name,L0 in inits.items():
    for seed in range(2):
        t0=time.time(); L=train(L0,seed=seed)
        k=hard_key(L); val0=round(search.key_acc('pow',k,F_val,y_val),2)
        k2=search.hill_climb('pow',k,F_fit[:10000],y_fit[:10000])
        val=round(search.key_acc('pow',k2,F_val,y_val),2)
        results.append({'init':name,'seed':seed,'val_hard':val0,'val_acc':val,
                        'program':emit.program('pow','grad2',bytes(k2.tolist()))})
        print(f'{name} seed{seed}: hard val {val0} -> hill val {val} ({time.time()-t0:.0f}s)',flush=True)
        (HERE/'diffrelax_pool.json').write_text(json.dumps(results,indent=2))
print('BEST',max(r['val_acc'] for r in results))
